"""T14 正式样本五池隔离、本地镜像盘点与资源预算测算工具（纯离线）。"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _local_sweb_images() -> dict[str, dict[str, str]]:
    out = subprocess.check_output(
        ["docker", "images", "--digests", "--format", "{{.Repository}}\t{{.Tag}}\t{{.Digest}}\t{{.ID}}"],
        text=True,
    )
    mapping: dict[str, dict[str, str]] = {}
    for line in out.splitlines():
        if "sweb.eval" not in line:
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        repo, tag, digest, img_id = parts[:4]
        mapping[repo] = {"repo": repo, "tag": tag, "digest": digest, "id": img_id}
    return mapping


def _find_local_img(iid: str, local_imgs: dict[str, dict[str, str]]) -> dict[str, str] | None:
    slug = iid.replace("__", "_1776_")
    for repo, info in local_imgs.items():
        if slug in repo:
            return info
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="datasets/manifests/datasets_manifest.csv")
    parser.add_argument("--ledger", default="experiments/catalog/native_exposure_ledger_v4.json")
    parser.add_argument("--t13-qual", default="")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    ledger = json.loads((ROOT / args.ledger).read_text(encoding="utf-8"))
    exposed = sorted({x["instance_id"] if isinstance(x, dict) else x for x in ledger.get("instances", [])})
    exposed_set = set(exposed)

    t13_selected: list[str] = []
    if args.t13_qual and Path(args.t13_qual).is_file():
        qdoc = json.loads(Path(args.t13_qual).read_text(encoding="utf-8"))
        t13_selected = list(qdoc.get("qualified_instance_ids", []))[:6]
    t13_set = set(t13_selected)

    local_imgs = _local_sweb_images()
    with (ROOT / args.manifest).open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    django_dev_unexp = []
    django_train_unexp = []
    sympy_final_unexp = []
    for r in rows:
        iid = r["instance_id"]
        if iid in exposed_set or iid in t13_set:
            continue
        repo, split = r.get("repo", ""), r.get("split", "")
        if repo == "django/django" and split == "dev":
            django_dev_unexp.append(iid)
        elif repo == "django/django" and split == "train":
            django_train_unexp.append(iid)
        elif repo == "sympy/sympy" and split == "final":
            sympy_final_unexp.append(iid)

    # 严格隔离 5 题作为 SymPy 适配小样本，其余 70 题保留为正式留出集
    sympy_adapt = sympy_final_unexp[:5]
    sympy_holdout = sympy_final_unexp[5:]

    pools = {
        "exposed_history": exposed,
        "t13_engineering_validation_django": t13_selected,
        "django_formal_holdout_dev": django_dev_unexp,
        "django_formal_holdout_train_reserve": django_train_unexp,
        "sympy_adaptation_isolated": sympy_adapt,
        "sympy_formal_holdout_final": sympy_holdout,
    }
    # 强断言：六池两两零交叠
    names = list(pools.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = set(pools[names[i]]) & set(pools[names[j]])
            if overlap:
                raise RuntimeError(f"POOL_OVERLAP:{names[i]}&{names[j]}:{sorted(overlap)}")

    def _pool_summary(ids: list[str]) -> dict[str, Any]:
        local_ready = [iid for iid in ids if _find_local_img(iid, local_imgs) is not None]
        return {
            "count": len(ids),
            "local_image_ready_count": len(local_ready),
            "missing_image_count": len(ids) - len(local_ready),
            "sample_head": ids[:10],
        }

    # 基于 T09 实测单对成本（B4=$0.004123, B5=$0.003225, B3_fixed≈$0.00370, 共享复现≈$0.0015）估算预算
    def _budget_est(n_tasks: int, repeats: int, arms: int) -> dict[str, Any]:
        sessions = n_tasks * repeats * arms
        # 保守取 2.5x 重尾安全系数 + 复现 RUN (1x 主对比)
        unit_cost = 0.0045
        raw_usd = sessions * unit_cost
        with_margin_usd = raw_usd * 2.5
        wall_hours_seq = sessions * 4.5 / 60.0
        return {
            "n_tasks": n_tasks,
            "repeats": repeats,
            "arms": arms,
            "total_sessions": sessions,
            "estimated_model_cost_usd_expected": round(raw_usd, 3),
            "estimated_model_cost_usd_budget_cap_2p5x": round(with_margin_usd, 3),
            "estimated_wall_hours_sequential": round(wall_hours_seq, 1),
        }

    report = {
        "schema_version": "2.0",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_path": args.manifest,
        "manifest_sha256": hashlib.sha256((ROOT / args.manifest).read_bytes()).hexdigest(),
        "exposure_ledger_path": args.ledger,
        "zero_overlap_verified": True,
        "pool_summaries": {k: _pool_summary(v) for k, v in pools.items()},
        "pools": pools,
        "recommended_formal_scales": {
            "django_primary_tier_min": _budget_est(30, 2, 3),   # B4 + B5 + B3_fixed_order
            "django_primary_dev_full": _budget_est(77, 2, 3),   # 全量未暴露 dev
            "django_primary_powered_100": _budget_est(100, 2, 3),  # dev(77) + train(23)
            "sympy_cross_repo_min": _budget_est(30, 2, 2),      # B4 + B5
            "sympy_cross_repo_full": _budget_est(70, 2, 2),     # 全部未暴露 SymPy 留出集
        },
        "gaps_requiring_explicit_action": [
            "本地未暴露 Django dev 镜像仅 8/77 就绪，正式规模 >=30 需经 bash scripts/fetch_images.sh --explicit 预取镜像并完成 P0+基线资格核验。",
            "本地未暴露 SymPy final 镜像仅 21/70 就绪，正式跨仓库规模 >=30 同样需显式预取并完成 P0+基线资格核验。",
            "正式 paper_primary / paper_supporting RUN 启动前必须满足干净工作树 + owner 签署 _session_authorization.json。",
        ],
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["pool_summaries"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
