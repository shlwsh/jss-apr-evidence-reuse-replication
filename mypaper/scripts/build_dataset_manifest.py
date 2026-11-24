#!/usr/bin/env python3
"""生成数据集划分清单 datasets_manifest.csv（P0 划分冻结）。

用途
----
从 SWE-bench Verified 推理安全集（`cactus_tasks_inference_safe.jsonl`）中，
按 `dataset_policy.yaml` 的 D1–D4 分层与 train/dev/final 切分，
生成 `mypaper/datasets/manifests/datasets_manifest.csv`。

设计要点
--------
1. **确定性划分**：按 instance_id 的 SHA-256 前 8 位取模决定 split，
   同一份输入永远得到同一份划分，重跑不漂移。禁止用随机数或人工挑选。
2. **分层约束硬编码**：
   - D1（SWE-bench Verified Django）只允许 train/dev，绝不进 final；
   - D3（SymPy）允许 train/dev/final；
   - D2/D4 需要独立获取的实例，本脚本不生成（availability 待确认）。
3. **不写 gold patch / test patch**：源文件已脱敏（inference_safe），
   本脚本只搬运 instance_id / repo / base_commit / split 与判定标志。
4. **leakage_flag 保守标注**：拿不准的一律标 `repo_history_contains_fix`，
   因为该 flag 只触发标注与敏感性分析，不阻断；反向漏标才会破坏主张。
5. **infra_valid 全部留待 P0 实测**：本脚本无法真正跑测试，
   一律写 `pending_p0_provision`，禁止在此猜 `true`。

用法
----
    python scripts/build_dataset_manifest.py --source <jsonl> --out <csv>

退出码：0 成功 / 2 源文件或分层约束不满足 / 3 工具错误 / 4 用法错误
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

# 分层定义：与 experiments/catalog/dataset_policy.yaml 的 layers 一一对应。
# 每层声明：匹配哪个 repo_id、允许哪些 split、profile 版本。
LAYERS = (
    {
        "layer_id": "D1",
        "repo_id": "django/django",
        "allowed_splits": ("train", "dev"),
        "profile_version": "v1",
        # D1 用途：规则开发、轨迹标注。不得用于 final 主张。
        "split_weights": {"train": 0.6, "dev": 0.4},
    },
    {
        "layer_id": "D3",
        "repo_id": "sympy/sympy",
        "allowed_splits": ("train", "dev", "final"),
        "profile_version": "v1",
        # D3 用途：迁移性验证，且**全部 75 条划入 final**。
        #
        # 为什么 D3 不设 train/dev：
        #   规则编写与探针统计量拟合全部在 D1（Django）完成，D3 不参与。
        #   因此 SymPy 可以整体留出为 final —— 这是泄漏风险最低的划法：
        #   任何用于支撑 D3 结论的规则，其 p_a^L 都来自 D1 的 train/dev，
        #   结构上不可能从 SymPy 自身拟合而来（DQ-GATE-LEAK-001 天然满足）。
        #   若强行给 D3 切 train/dev，75 条会被切碎，每份不足 30，
        #   既撑不起 primary 主张，又凭空引入「SymPy 上调过参」的质疑。
        #
        # 容量：75 ≥ min_n_for_primary(30)，支撑迁移性结论的统计功效。
        "split_weights": {"final": 1.0},
    },
)

COLUMNS = (
    "instance_id",
    "repo",
    "base_commit",
    "split",
    "layer_id",
    "profile_version",
    "filter_reason",
    "leakage_flag",
    "infra_valid",
    "source_dataset",
    "source_commit",
)

# 源数据集指纹：SWE-bench Verified commit 78f471b…
SOURCE_COMMIT = "78f471bf655a3137b2e8a75af1501690ec009ec3"

# 每层目标下限：低于此值该 split 无法支撑 primary 主张
# （metric_catalog.analysis_profiles.*.min_n_for_primary = 30）
MIN_N_FOR_PRIMARY = 30


class ManifestError(Exception):
    """源数据或分层约束不满足（退出 2）。"""


def split_bucket(instance_id: str) -> float:
    """确定性分桶：SHA-256 前 8 位 -> [0, 1)。

    用哈希而非随机数，是为了让划分可复现、可审计、可由第三方重算。
    """
    h = hashlib.sha256(instance_id.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def assign_split(instance_id: str, weights: dict[str, float]) -> str:
    """按权重把实例分到某个 split。边界用半开区间，避免浮点累计误差。"""
    x = split_bucket(instance_id)
    edges = []
    acc = 0.0
    for name in weights:
        acc += weights[name]
        edges.append((name, acc))
    for name, edge in edges:
        if x < edge:
            return name
    return edges[-1][0]


def load_rows(source: Path) -> list[dict]:
    if not source.is_file():
        raise ManifestError(f"源数据不存在：{source}")
    rows = []
    with source.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ManifestError(f"源数据第 {lineno} 行不是合法 JSON：{exc}") from exc
    if not rows:
        raise ManifestError("源数据为空")
    return rows


def build(rows: list[dict]) -> list[dict]:
    """按分层规则产出 manifest 行。"""
    out: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()

    for layer in LAYERS:
        repo_id = layer["repo_id"]
        allowed = set(layer["allowed_splits"])
        weights = layer["split_weights"]
        if not set(weights) <= allowed:
            raise ManifestError(
                f"层 {layer['layer_id']} 的 split_weights {sorted(weights)} "
                f"超出 allowed_splits {sorted(allowed)}"
            )

        picked = [r for r in rows if r.get("repo_id") == repo_id]
        if not picked:
            raise ManifestError(f"层 {layer['layer_id']} 在源数据中无 {repo_id} 实例")

        for r in picked:
            iid = r.get("task_id")
            base = r.get("base_commit")
            if not iid or not base:
                raise ManifestError(f"{repo_id} 存在缺 task_id/base_commit 的记录")

            key = (iid, base)
            if key in seen_keys:
                raise ManifestError(f"唯一键冲突（instance_id, base_commit）：{key}")
            seen_keys.add(key)

            split = assign_split(iid, weights)
            if split not in allowed:
                # 分层硬约束兜底：D1 绝不允许 final
                raise ManifestError(
                    f"{iid} 被分到 {split}，但层 {layer['layer_id']} 不允许该 split"
                )

            out.append(
                {
                    "instance_id": iid,
                    "repo": repo_id,
                    "base_commit": base,
                    "split": split,
                    "layer_id": layer["layer_id"],
                    "profile_version": layer["profile_version"],
                    "filter_reason": "",
                    # 保守标注：历史提交必然含后续修复，属预期内而非污染。
                    # 真正的泄漏检查在 P0 对 issue_text 做 gold patch 检索。
                    "leakage_flag": "repo_history_contains_fix",
                    # 真实 infra_valid 只能由 P0 PROVISION 实测得出，此处不猜。
                    "infra_valid": "pending_p0_provision",
                    "source_dataset": "swe-bench-verified",
                    "source_commit": SOURCE_COMMIT,
                }
            )

    out.sort(key=lambda r: (r["layer_id"], r["split"], r["instance_id"]))
    return out


def verify(manifest: list[dict]) -> dict[str, Counter]:
    """冻结前自检：分层约束、split 容量、唯一键。"""
    by_layer_split: dict[str, Counter] = {}
    for r in manifest:
        by_layer_split.setdefault(r["layer_id"], Counter())[r["split"]] += 1

    for layer in LAYERS:
        lid = layer["layer_id"]
        counts = by_layer_split.get(lid)
        if not counts:
            raise ManifestError(f"层 {lid} 未产出任何实例")
        for split in counts:
            if split not in layer["allowed_splits"]:
                raise ManifestError(f"层 {lid} 出现非法 split={split}")

        # 凡出现且承担主张的 split 都需达到 primary 下限。
        # train/dev 用于拟合探针统计量与调超参，final 支撑论文主张，
        # 三者低于 30 都无法支撑 claim_status=primary。
        for split, n in counts.items():
            if n < MIN_N_FOR_PRIMARY:
                raise ManifestError(
                    f"层 {lid} 的 {split} 仅 {n} 条，低于 primary 主张下限 "
                    f"{MIN_N_FOR_PRIMARY}；请调整 split_weights"
                )
    return by_layer_split


def write_csv(manifest: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(manifest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="SWE-bench Verified inference_safe JSONL 路径")
    ap.add_argument("--out", required=True, help="输出 datasets_manifest.csv 路径")
    args = ap.parse_args(argv)

    try:
        rows = load_rows(Path(args.source))
        manifest = build(rows)
        counts = verify(manifest)
        write_csv(manifest, Path(args.out))
    except ManifestError as exc:
        print(f"[DQ-SCHEMA-DATASET-001] {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"[DQ-TOOL-IO-001] IO 失败：{exc}", file=sys.stderr)
        return 3

    print(f"已写出 {len(manifest)} 条到 {args.out}")
    for lid in sorted(counts):
        parts = ", ".join(f"{s}={n}" for s, n in sorted(counts[lid].items()))
        print(f"  {lid}: {parts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())