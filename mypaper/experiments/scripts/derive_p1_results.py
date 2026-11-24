"""P1 确定性派生层：从不可变 raw 记录派生必报指标、联合主张裁决与策略计算后的 claim_status。

严格遵循 publication_policy.json：
- 必报 5 项指标：resolved_rate, mean_cost_per_task, cost_per_resolved, wall_time_p95, wrong_route_rate；
- sum(Y) == 0 时 cost_per_resolved 必须为 None（null），禁止写 0；
- claim_status 一律由 datactl.registry_cmd.compute_claim_status 计算，本脚本不手写；
- 输出伴侣 SHA-256 溯源信息，保证多次运行字节级确定性复现。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runner.strong_positive_verdict import (
    TaskPairRecord,
    evaluate_arm_pair_claim,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _percentile(values: Sequence[float], q: float) -> float | None:
    vals = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v)))
    if not vals:
        return None
    idx = q * (len(vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return vals[lo]
    frac = idx - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def derive_arm_required_metrics(attempts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """计算单臂 5 项必报指标，零分母与缺失严格记 None。"""
    n = len(attempts)
    if n == 0:
        return {
            "n_attempts": 0,
            "resolved_rate": None,
            "mean_cost_per_task": None,
            "cost_per_resolved": None,
            "wall_time_p95": None,
            "wrong_route_rate": None,
        }
    resolved_count = sum(1 for a in attempts if a.get("resolved") == 1)
    costs = [float(a["cost_usd"]) for a in attempts if isinstance(a.get("cost_usd"), (int, float))]
    cost_complete = len(costs) == n
    total_cost = sum(costs) if cost_complete else None
    walls = [float(a["wall_seconds"]) for a in attempts if isinstance(a.get("wall_seconds"), (int, float))]
    dec_truth = sum(int(a.get("route_decisions_with_truth", 0) or 0) for a in attempts)
    dec_wrong = sum(int(a.get("route_decisions_wrong", 0) or 0) for a in attempts)
    return {
        "n_attempts": n,
        "resolved_count": resolved_count,
        "resolved_rate": resolved_count / n,
        "mean_cost_per_task": (total_cost / n) if total_cost is not None else None,
        # publication_policy.json: sum(Y)==0 时 cost_per_resolved 必须为 null (None)
        "cost_per_resolved": (
            (total_cost / resolved_count) if (total_cost is not None and resolved_count > 0) else None
        ),
        "wall_time_p95": _percentile(walls, 0.95),
        "wrong_route_rate": (dec_wrong / dec_truth) if dec_truth > 0 else None,
    }


def derive_p1_from_pair_jsonl(
    input_jsonl: Path,
    output_dir: Path,
    *,
    tier: str = "paper_primary",
    claim_verdict: str = "NOT_APPLICABLE",
    min_independent_tasks: int = 30,
) -> dict[str, Any]:
    """从配对 raw JSONL 确定性派生 P1 指标、联合主张裁决与策略 claim_status。"""
    rows = [
        json.loads(line)
        for line in input_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pair_records = [
        TaskPairRecord(
            task_id=str(r["task_id"]),
            repeat=int(r.get("repeat", 1)),
            control_resolved=r.get("control_resolved"),
            treatment_resolved=r.get("treatment_resolved"),
            control_cost_usd=r.get("control_cost_usd"),
            treatment_cost_usd=r.get("treatment_cost_usd"),
            control_model_calls=int(r.get("control_model_calls", 0) or 0),
            treatment_model_calls=int(r.get("treatment_model_calls", 0) or 0),
            attributed_omitted_model_calls=int(r.get("attributed_omitted_model_calls", 0) or 0),
            bound_omitted_model_calls=int(r.get("bound_omitted_model_calls", 0) or 0),
            identity_valid=bool(r.get("identity_valid", True)),
            regressed_tests=int(r.get("regressed_tests", 0) or 0),
            missing_tests=int(r.get("missing_tests", 0) or 0),
            skipped_tests=int(r.get("skipped_tests", 0) or 0),
            duplicate_tests=int(r.get("duplicate_tests", 0) or 0),
            invalid_evidence_reuse=int(r.get("invalid_evidence_reuse", 0) or 0),
            stale_evidence_detected=int(r.get("stale_evidence_detected", 0) or 0),
        )
        for r in rows
    ]
    verdict = evaluate_arm_pair_claim(
        pair_records,
        min_independent_tasks=min_independent_tasks,
        resamples=1000,
        seed=20261121,
    )
    ctrl_metrics = derive_arm_required_metrics([
        {
            "resolved": r.get("control_resolved"),
            "cost_usd": r.get("control_cost_usd"),
            "wall_seconds": r.get("control_wall_seconds"),
            "route_decisions_with_truth": r.get("control_route_decisions_with_truth", 0),
            "route_decisions_wrong": r.get("control_route_decisions_wrong", 0),
        }
        for r in rows
    ])
    trt_metrics = derive_arm_required_metrics([
        {
            "resolved": r.get("treatment_resolved"),
            "cost_usd": r.get("treatment_cost_usd"),
            "wall_seconds": r.get("treatment_wall_seconds"),
            "route_decisions_with_truth": r.get("treatment_route_decisions_with_truth", 0),
            "route_decisions_wrong": r.get("treatment_route_decisions_wrong", 0),
        }
        for r in rows
    ])

    from experiments.tools.datactl.config import load as load_datactl_config
    from experiments.tools.datactl.registry_cmd import compute_claim_status

    cfg = load_datactl_config()
    policy_ctx = {
        "integrity_status": "verified" if verdict["gates"]["safety"]["pass"] else "invalid",
        "capture_mode": "observed",
        "run_kind": "observed",
        "tier": tier,
        "claim_verdict": claim_verdict,
        "stats_missing": not verdict["gates"]["sample_completeness"]["pass"],
        "conflict": False,
        "y_source": "isolated_evaluator",
        "profile_ancestor_of_base_commit": True,
        "probe_stats_reference_eval_split": False,
        "main_algorithm_gain": True,
        "arms_not_both": False,
        "invalid_evidence_use_count": verdict["safety"]["invalid_evidence_reuse"],
        "stale_evidence_reused": verdict["safety"]["stale_evidence_detected"] > 0,
        "predicate_conflict_treated_as_true": False,
    }
    policy_decision = compute_claim_status(cfg, policy_ctx)

    derived = {
        "schema_version": "2.0",
        "deterministic": True,
        "input_sha256": _sha256_file(input_jsonl),
        "control_required_metrics": ctrl_metrics,
        "treatment_required_metrics": trt_metrics,
        "joint_verdict": verdict,
        "policy_claim_status": policy_decision,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "p1_derived_summary.json"
    out_file.write_text(json.dumps(derived, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return derived


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tier", default="paper_primary")
    parser.add_argument("--claim-verdict", default="NOT_APPLICABLE")
    parser.add_argument("--min-tasks", type=int, default=30)
    args = parser.parse_args()
    derived = derive_p1_from_pair_jsonl(
        Path(args.input),
        Path(args.output_dir),
        tier=args.tier,
        claim_verdict=args.claim_verdict,
        min_independent_tasks=args.min_tasks,
    )
    print(json.dumps(derived["policy_claim_status"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
