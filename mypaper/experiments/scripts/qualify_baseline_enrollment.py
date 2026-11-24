"""入组前无补丁结构化基线资格批量核验工具（离线 Docker，零 LLM 费用）。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runner.evaluator import build_evaluator_image, remove_image, run_evaluation
from experiments.runner.structured_tests import qualify_structured_baseline
from experiments.runner.task_assets import build_task_assets


def _local_sweb_images() -> dict[str, tuple[str, str]]:
    out = subprocess.check_output(
        ["docker", "images", "--digests", "--format", "{{.Repository}}\t{{.Tag}}\t{{.Digest}}\t{{.ID}}"],
        text=True,
    )
    mapping: dict[str, tuple[str, str]] = {}
    for line in out.splitlines():
        if "sweb.eval" not in line:
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        repo, tag, digest, img_id = parts[:4]
        if digest and digest != "<none>":
            ref = f"{repo}@{digest}"
        elif tag and tag != "<none>":
            ref = f"{repo}:{tag}"
        else:
            ref = img_id
        mapping[repo] = (ref, digest if digest and digest != "<none>" else img_id)
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="django/django")
    parser.add_argument("--split", default="train")
    parser.add_argument("--ledger", default="experiments/catalog/native_exposure_ledger_v4.json")
    parser.add_argument("--manifest", default="datasets/manifests/datasets_manifest.csv")
    parser.add_argument("--upstream", default="datasets/baselines/swe-bench-verified_baseline.json")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--target-qualified", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    ledger = json.loads((ROOT / args.ledger).read_text(encoding="utf-8"))
    exposed = {x["instance_id"] if isinstance(x, dict) else x for x in ledger.get("instances", [])}
    local_imgs = _local_sweb_images()

    with (ROOT / args.manifest).open(encoding="utf-8") as fh:
        rows = [
            r for r in csv.DictReader(fh)
            if r.get("repo") == args.repo
            and (args.split == "all" or r.get("split") == args.split)
            and r.get("instance_id") not in exposed
        ]

    candidates: list[tuple[str, str, str, str]] = []
    for r in rows:
        iid = r["instance_id"]
        slug = iid.replace("__", "_1776_")
        match = next((v for k, v in local_imgs.items() if slug in k), None)
        if match:
            candidates.append((iid, r.get("split", ""), match[0], match[1]))

    selected = candidates[: args.limit]
    registry = json.loads((ROOT / args.upstream).read_text(encoding="utf-8"))
    upstream_override = os.environ.get("P8_UPSTREAM_SWEBENCH_PATH")
    upstream_data = Path(upstream_override) if upstream_override else Path(registry["upstream_path"])
    if not upstream_data.is_file():
        # 兼容相对或本地常见镜像路径
        for fallback in (
            ROOT.parent / "datasets/swe-bench-verified/swe_bench_verified.jsonl",
            Path("/home/his_test/datasets/swe_bench_verified.jsonl"),
        ):
            if fallback.is_file():
                upstream_data = fallback
                break
    assets_map = build_task_assets(upstream_data, [c[0] for c in selected])

    def _qualify_one(item: tuple[str, str, str, str]) -> dict:
        iid, split, img_ref, img_id = item
        asset = assets_map.get(iid)
        if asset is None:
            return {"instance_id": iid, "split": split, "qualified": False, "reason_codes": ["ASSET_MISSING"]}
        tag = f"mypaper-qual-{iid.split('-')[-1]}-{uuid.uuid4().hex[:6]}"
        try:
            eimg = build_evaluator_image(
                base_image_ref=img_ref,
                base_digest=img_id,
                test_patch=asset.evaluator.test_patch,
                tag=tag,
                base_commit=asset.agent.base_commit,
            )
            try:
                res = run_evaluation(
                    evaluator_image=eimg,
                    test_command=asset.evaluator.test_command,
                    model_patch="",
                    fail_to_pass=asset.evaluator.fail_to_pass,
                    pass_to_pass=asset.evaluator.pass_to_pass,
                    instance_id=iid,
                    run_id=f"QUAL-{iid}-{uuid.uuid4().hex[:6]}",
                    base_commit=asset.agent.base_commit,
                    structured=True,
                    timeout=args.timeout,
                )
                q = qualify_structured_baseline(
                    list(asset.evaluator.fail_to_pass),
                    list(asset.evaluator.pass_to_pass),
                    res.structured_run,
                )
                return {
                    "instance_id": iid,
                    "split": split,
                    "image_ref": img_ref,
                    "image_id": img_id,
                    "base_commit": asset.agent.base_commit,
                    "qualified": q["qualified"],
                    "pre_suite_crash": q["pre_suite_crash"],
                    "observed_count": q["observed_count"],
                    "inventory_sha256": q["inventory_sha256"],
                    "reason_codes": q["reason_codes"],
                }
            finally:
                remove_image(tag)
        except Exception as exc:
            return {
                "instance_id": iid,
                "split": split,
                "image_ref": img_ref,
                "qualified": False,
                "reason_codes": [f"ERROR:{type(exc).__name__}:{exc}"],
            }

    records = []
    qualified_ids = []
    if args.workers <= 1:
        for item in selected:
            if len(qualified_ids) >= args.target_qualified:
                break
            rec = _qualify_one(item)
            records.append(rec)
            if rec.get("qualified"):
                qualified_ids.append(rec["instance_id"])
            print(
                f"[qualify] {rec['instance_id']}: qualified={rec.get('qualified')} "
                f"obs={rec.get('observed_count')} reasons={rec.get('reason_codes')}",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_qualify_one, item) for item in selected]
            for fut in as_completed(futs):
                rec = fut.result()
                records.append(rec)
                if rec.get("qualified"):
                    qualified_ids.append(rec["instance_id"])
                print(
                    f"[qualify] ({len(qualified_ids)}/{args.target_qualified} ok, {len(records)}/{len(selected)} done) "
                    f"{rec['instance_id']}: qualified={rec.get('qualified')} obs={rec.get('observed_count')} reasons={rec.get('reason_codes')}",
                    flush=True,
                )
        qualified_ids.sort()
        records.sort(key=lambda r: r["instance_id"])

    report = {
        "schema_version": "2.0",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo": args.repo,
        "split": args.split,
        "ledger": args.ledger,
        "candidates_local_unexposed": len(candidates),
        "checked_count": len(records),
        "qualified_count": len(qualified_ids),
        "qualified_instance_ids": qualified_ids,
        "excluded_instance_ids": [r["instance_id"] for r in records if not r.get("qualified")],
        "records": records,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[qualify] DONE: qualified={len(qualified_ids)}/{len(records)} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
