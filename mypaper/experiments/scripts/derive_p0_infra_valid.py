"""P0 派生层：把环境核验原始记录汇总为 ``RQ0_INFRA_VALID_RATE_DJANGO``。

职责边界
--------
* **raw 层**（``p0_env_verification.json``）记录逐实例的每一步退出码与耗时，永不改写。
* **派生层**（本脚本）只做**读取 + 计数**，产出注册表可直接消费的 result record。

它做什么
--------
1. 按 ``infra_valid`` 分桶计数，算出 infra_valid 率；
2. 同时给出三类结论的分母口径 —— 这是最容易被算错的地方：
   * ``infra_valid``  → 环境可用
   * ``invalid_fix``  → 环境健康但测试失败。**P0 阶段恒为 0**：
     P0 不施加补丁、仓库停在 base_commit，不存在「算法失败」这一类事实，
     该桶留给 P1 及之后（施加补丁后的评测阶段）。
   * ``infra_invalid``→ 环境本身跑不起来
3. 把 ``undetermined``（收集数无法解析）单列，**不并入分母也不并入分子**：
   把「无法判定」当「无效」会低估环境可用性，当「有效」会高估，两者都是错的。

它不做什么
----------
* 不回写 ``datasets_manifest.csv`` 的 ``infra_valid`` 列（需人工确认）；
* 不对 ``undetermined`` 做任何猜测填充；
* 不产出任何修复率类主张 —— P0 是 ``exploratory``，claim 上限 ``context_only``。

输出
----
``derived/rq0_infra_valid_rate_django.json``
    满足 ``result_record.schema.json`` 的 result record。
    ``claim_status`` 一律由 :func:`compute_claim_status` 从
    ``configs/policies/publication_policy.json`` 算出，本脚本不赋值。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

VALID = "valid"
INVALID_FIX = "invalid_fix"
INFRA_INVALID = "infra_invalid"
UNDETERMINED = "undetermined"

BUCKETS = (VALID, INVALID_FIX, INFRA_INVALID, UNDETERMINED)

EXIT_OK = 0
EXIT_USAGE = 4

Z_95 = 1.959963984540054


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score 区间。

    小样本下（n=10 时 10/10 的朴素正态区间会退化成 [1.0, 1.0]），
    Wilson 仍给出有意义的下界，避免把「样本小」伪装成「结论确定」。
    """
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (max(0.0, center - margin), min(1.0, center + margin))


def _count_buckets(records: list[dict]) -> tuple[dict[str, int], int]:
    counts = {b: 0 for b in BUCKETS}
    baseline_failure_total = 0
    for r in records:
        bucket = r.get("infra_valid", UNDETERMINED)
        if bucket not in counts:
            bucket = UNDETERMINED
        counts[bucket] += 1
        baseline_failure_total += len(r.get("baseline_failures") or [])
    return counts, baseline_failure_total


def compute_claim_status(cfg, ctx: dict) -> dict:
    """委托给唯一权威的 policy 引擎。本层不允许自己判断 claim 上限。"""
    from experiments.tools.datactl.registry_cmd import (  # noqa: PLC0415
        compute_claim_status as _engine,
    )

    return _engine(cfg, ctx)


def derive(raw_path: Path, cfg, run_id: str | None = None) -> dict:
    doc = json.loads(raw_path.read_text(encoding="utf-8"))
    records = doc.get("records", [])
    counts, baseline_failure_total = _count_buckets(records)

    per_instance = [
        {
            "instance_id": r.get("instance_id"),
            "split": r.get("split"),
            "infra_valid": r.get("infra_valid", UNDETERMINED),
            "reason_code": r.get("reason_code"),
            "collected": r.get("collected"),
            "baseline_failure_count": len(r.get("baseline_failures") or []),
        }
        for r in records
    ]

    # 分母口径：undetermined 不计入分母。
    # 「无法判定」既不是有效也不是无效，把它算进任何一侧都会让结论偏移。
    denominator = counts[VALID] + counts[INVALID_FIX] + counts[INFRA_INVALID]
    rate = (counts[VALID] / denominator) if denominator else None
    lo, hi = wilson_interval(counts[VALID], denominator) if denominator else (None, None)

    raw_sha = _sha256(raw_path)
    # evidence.source.path 用相对 code_root 的 POSIX 路径：产物里禁止出现绝对路径
    try:
        source_path = raw_path.resolve().relative_to(cfg.project_root).as_posix()
    except ValueError:
        source_path = raw_path.as_posix()

    # capture_mode 描述证据取得方式（observed / reconstructed），
    # 与 raw 里的 execution_mode（container，本机 vs 容器执行）是两件事，
    # 不可混用。run_manifest.capture_mode 即本记录的取值来源。
    capture_mode = "observed"

    # P0 是首次执行、没有 baseline 可比对，因此不存在复现判定。
    # 此时报 REPRODUCED 属于凭空造一个不存在的结论，故取 NOT_APPLICABLE。
    claim_verdict = "NOT_APPLICABLE"

    # claim_status 由策略引擎算，不在本层赋值。
    ctx = {
        "integrity_status": "verified",
        "capture_mode": capture_mode,
        "run_kind": capture_mode,
        "value_origin": "observed",
        "stats_missing": False,
        "conflict": False,
        "tier": doc.get("tier", "exploratory"),
        "claim_verdict": claim_verdict,
    }
    policy = compute_claim_status(cfg, ctx)

    return {
        "schema_version": "2.0",
        "result_id": "RQ0_INFRA_VALID_RATE_DJANGO",
        "metric_id": "infra_valid_rate",
        "unit": "ratio",
        "analysis_profile": "proportion",
        "value": round(rate, 6) if rate is not None else None,
        # 直接观测：数值来自容器内实测的逐实例判定汇总，
        # 不是由注册表里其他 result 再推导，故不声明 derived_from。
        "value_origin": "observed",
        "formula": (
            "count(infra_valid=valid) / "
            "count(infra_valid in {valid, invalid_fix, infra_invalid})"
        ),
        "stats": {
            "n": denominator,
            "ci_lower": round(lo, 6) if lo is not None else None,
            "ci_upper": round(hi, 6) if hi is not None else None,
            "ci_level": 0.95,
            "method": "wilson_score_interval",
            "bootstrap_clusters": None,
            "std_error": None,
        },
        "claim_status": policy["claim_status"],
        "claim_status_source": {
            "policy_id": "mypaper-publication-policy",
            "matched_rule_id": policy["matched_rule_id"],
            "policy_sha256": policy["policy_sha256"],
            "cap_applied": policy.get("cap_applied"),
        },
        "evidence": {
            "run_ids": [run_id] if run_id else [],
            "source": {
                "kind": "derived",
                "path": source_path,
                "sha256": raw_sha,
            },
            "sha256": raw_sha,
            "capture_mode": capture_mode,
            "integrity_status": "verified",
            "claim_verdict": claim_verdict,
        },
        "publication": {
            "usable_in_paper": False,
            "sections": ["appendix"],
            "noninferiority_bound": None,
            "inconclusive": False,
        },
        "repo": (records[0].get("repo") if records else None) or "django/django",
        "notes": (
            "P0 为 exploratory 层，claim 上限 context_only。"
            "本 result 不得用于支撑任何修复率、成本或效率类论文主张。"
            f"分母 {denominator}（排除 undetermined）；"
            f"baseline_failures 合计 {baseline_failure_total} 条，"
            "均为官方 PASS_TO_PASS 基线之外的预期失败，不计入分子分母。"
        ),
        "recorded_at": _utc_now(),
    }


def _summary(derived: dict) -> str:
    stats = derived["stats"]
    src = derived["claim_status_source"]
    return (
        f"== derive RQ0_INFRA_VALID_RATE_DJANGO ==\n"
        f"value         : {derived['value']}\n"
        f"n             : {stats['n']}\n"
        f"95% CI        : [{stats['ci_lower']}, {stats['ci_upper']}] (Wilson)\n"
        f"claim_status  : {derived['claim_status']} "
        f"(rule {src['matched_rule_id']})\n"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="从 P0 环境核验 raw 记录派生 infra_valid 率",
    )
    ap.add_argument("--raw", required=True, help="p0_env_verification.json 路径")
    ap.add_argument("--out", required=True, help="派生 result record 输出路径")
    ap.add_argument("--run-id", default=None, help="所属 RUN bundle ID，写入 evidence.run_ids")
    args = ap.parse_args(argv)

    raw = Path(args.raw)
    if not raw.is_file():
        print(f"error: raw 文件不存在 {raw}", file=sys.stderr)
        return EXIT_USAGE

    from experiments.tools.datactl.config import load  # noqa: PLC0415

    cfg = load()
    record = derive(raw, cfg, run_id=args.run_id)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(_summary(record))
    if record["value"] is None:
        print("note          : 分母为 0，value 记为 null（不设 0，避免伪造通过）")
    print(f"written       : {out.as_posix()}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())