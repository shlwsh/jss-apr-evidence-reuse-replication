"""T32: 从 mypaper/experiments/runs/ 下九个不可变封存 RUN 确定性复算全部配对统计、分批敏感性与共同裁决敏感性。

完全离线、完全自包含（不依赖 mypaper/ 之外任何目录）。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "experiments/runs"
SPLITS_PATH = ROOT / "experiments/catalog/phase2_subbatch_splits.json"
OUT_PATH = ROOT / "experiments/derived/paired_statistics_recomputed.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_run_map(run_id: str) -> tuple[dict[str, dict[str, Any]], str]:
    raw_p = RUNS_DIR / run_id / "raw/p1_sessions.jsonl"
    if not raw_p.is_file():
        raise FileNotFoundError(f"Missing sealed raw file: {raw_p}")
    rows = [json.loads(ln) for ln in raw_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        tid = str(r["task_id"])
        if tid in out:
            raise ValueError(f"Duplicate task_id={tid} inside {run_id}")
        out[tid] = r
    return out, _sha256_file(raw_p)


def _quantile_linear(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    idx = q * (len(s) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return s[lo] if lo == hi else s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo)


def _p95_linear(vals: list[float]) -> float:
    return _quantile_linear(vals, 0.95)


def _wall_summary(pairs: list[tuple[str, dict[str, Any], dict[str, Any]]], threshold_s: float = 600.0) -> dict[str, Any]:
    w4 = [float(a["wall_seconds"]) for _, a, _ in pairs]
    w5 = [float(b["wall_seconds"]) for _, _, b in pairs]
    diffs = [b - a for a, b in zip(w4, w5)]
    n = len(pairs)
    q25 = _quantile_linear(diffs, 0.25)
    q75 = _quantile_linear(diffs, 0.75)
    b4_gt = sum(1 for v in w4 if v > threshold_s)
    b5_gt = sum(1 for v in w5 if v > threshold_s)
    b4_salv = sum(1 for _, a, _ in pairs if a.get("salvaged_from_limit_exit") is True)
    b5_salv = sum(1 for _, _, b in pairs if b.get("salvaged_from_limit_exit") is True)
    b4_blocked = sum(1 for _, a, _ in pairs if a.get("status") == "blocked")
    b5_blocked = sum(1 for _, _, b in pairs if b.get("status") == "blocked")
    non_blocked = [(tid, a, b) for tid, a, b in pairs if a.get("status") != "blocked" and b.get("status") != "blocked"]
    nb_w4 = [float(a["wall_seconds"]) for _, a, _ in non_blocked]
    nb_w5 = [float(b["wall_seconds"]) for _, _, b in non_blocked]
    nb_diffs = [b - a for a, b in zip(nb_w4, nb_w5)]
    nb_q25 = _quantile_linear(nb_diffs, 0.25)
    nb_q75 = _quantile_linear(nb_diffs, 0.75)
    return {
        "n_pairs": n,
        "unit": "second",
        "diff_direction": "B5 - B4",
        "quantile_method": "linear_interpolation",
        "descriptive_threshold_s": threshold_s,
        "descriptive_threshold_note": "Post-hoc 10-minute descriptive readability threshold (attempt-level).",
        "b4_median_s": round(_quantile_linear(w4, 0.50), 2),
        "b5_median_s": round(_quantile_linear(w5, 0.50), 2),
        "b4_p95_s": round(_quantile_linear(w4, 0.95), 2),
        "b5_p95_s": round(_quantile_linear(w5, 0.95), 2),
        "paired_diff_median_s": round(_quantile_linear(diffs, 0.50), 2),
        "paired_diff_q25_s": round(q25, 2),
        "paired_diff_q75_s": round(q75, 2),
        "paired_diff_iqr_s": round(q75 - q25, 2),
        "b5_slower_count": sum(1 for d in diffs if d > 0),
        "b4_slower_count": sum(1 for d in diffs if d < 0),
        "b4_gt_600s_count": b4_gt,
        "b4_gt_600s_rate": round(b4_gt / n, 6) if n else 0.0,
        "b5_gt_600s_count": b5_gt,
        "b5_gt_600s_rate": round(b5_gt / n, 6) if n else 0.0,
        "b4_limit_exit_salvaged_count": b4_salv,
        "b5_limit_exit_salvaged_count": b5_salv,
        "b4_blocked_count": b4_blocked,
        "b5_blocked_count": b5_blocked,
        "non_blocked_sensitivity": {
            "n_pairs": len(non_blocked),
            "b4_median_s": round(_quantile_linear(nb_w4, 0.50), 2),
            "b5_median_s": round(_quantile_linear(nb_w5, 0.50), 2),
            "b4_p95_s": round(_quantile_linear(nb_w4, 0.95), 2),
            "b5_p95_s": round(_quantile_linear(nb_w5, 0.95), 2),
            "paired_diff_median_s": round(_quantile_linear(nb_diffs, 0.50), 2),
            "paired_diff_q25_s": round(nb_q25, 2),
            "paired_diff_q75_s": round(nb_q75, 2),
            "paired_diff_iqr_s": round(nb_q75 - nb_q25, 2),
        },
    }


def _exact_sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = max(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n))


def compute_paired(
    label: str,
    b4_run_id: str,
    b5_run_id: str,
    b4_map: dict[str, dict[str, Any]],
    b5_map: dict[str, dict[str, Any]],
    task_ids: list[str] | None = None,
    seed: int = 20261123,
    n_boot: int = 5000,
) -> dict[str, Any]:
    if task_ids is None:
        if set(b4_map.keys()) != set(b5_map.keys()):
            raise ValueError(f"Task-ID mismatch between {b4_run_id} and {b5_run_id}")
        tids = sorted(b4_map.keys())
    else:
        tids = sorted(task_ids)
        if len(tids) != len(set(tids)):
            raise ValueError(f"Duplicate task IDs in sub-batch {label}")
        missing = [t for t in tids if t not in b4_map or t not in b5_map]
        if missing:
            raise ValueError(f"Sub-batch {label} missing task IDs in sealed runs: {missing}")

    n = len(tids)
    pairs = [(tid, b4_map[tid], b5_map[tid]) for tid in tids]

    both = sum(1 for _, a, b in pairs if a["resolved"] and b["resolved"])
    b5_only = sum(1 for _, a, b in pairs if (not a["resolved"]) and b["resolved"])
    b4_only = sum(1 for _, a, b in pairs if a["resolved"] and (not b["resolved"]))
    neither = sum(1 for _, a, b in pairs if (not a["resolved"]) and (not b["resolved"]))
    r4_n = both + b4_only
    r5_n = both + b5_only
    mcnemar_p = _exact_sign_p(b5_only, b4_only)

    # Both-evaluated-verdict sensitivity (pairs where BOTH arms have has_evaluation_verdict=True)
    both_eval_pairs = [(tid, a, b) for tid, a, b in pairs if a.get("has_evaluation_verdict") and b.get("has_evaluation_verdict")]
    n_be = len(both_eval_pairs)
    be_r4 = sum(1 for _, a, _ in both_eval_pairs if a["resolved"])
    be_r5 = sum(1 for _, _, b in both_eval_pairs if b["resolved"])
    be_diff_pp = round(100.0 * (be_r5 - be_r4) / n_be, 4) if n_be else 0.0

    # Unrounded cost wins/losses/ties
    wins = sum(1 for _, a, b in pairs if float(b["cost_usd"]) < float(a["cost_usd"]))
    losses = sum(1 for _, a, b in pairs if float(b["cost_usd"]) > float(a["cost_usd"]))
    ties = sum(1 for _, a, b in pairs if float(b["cost_usd"]) == float(a["cost_usd"]))
    p_excl_ties = _exact_sign_p(wins, losses)
    p_all_n = _exact_sign_p(wins, losses + ties)

    c4_sum = sum(float(a["cost_usd"]) for _, a, _ in pairs)
    c5_sum = sum(float(b["cost_usd"]) for _, _, b in pairs)
    k4_sum = sum(int(a["llm_calls"]) for _, a, _ in pairs)
    k5_sum = sum(int(b["llm_calls"]) for _, _, b in pairs)
    agg_cost_red = (1.0 - c5_sum / c4_sum) if c4_sum > 0 else 0.0
    agg_calls_red = (1.0 - k5_sum / k4_sum) if k4_sum > 0 else 0.0

    pos_rels = [(float(a["cost_usd"]) - float(b["cost_usd"])) / float(a["cost_usd"]) for _, a, b in pairs if float(a["cost_usd"]) > 0]
    med_rel = statistics.median(pos_rels) if pos_rels else 0.0

    rng = random.Random(seed)
    c_boot: list[float] = []
    k_boot: list[float] = []
    r_boot: list[float] = []
    for _ in range(n_boot):
        samp = [pairs[rng.randrange(n)] for _ in range(n)]
        sc4 = sum(float(a["cost_usd"]) for _, a, _ in samp)
        sc5 = sum(float(b["cost_usd"]) for _, _, b in samp)
        sk4 = sum(int(a["llm_calls"]) for _, a, _ in samp)
        sk5 = sum(int(b["llm_calls"]) for _, _, b in samp)
        sr4 = sum(int(a["resolved"]) for _, a, _ in samp) / n
        sr5 = sum(int(b["resolved"]) for _, _, b in samp) / n
        if sc4 > 0:
            c_boot.append(1.0 - sc5 / sc4)
        if sk4 > 0:
            k_boot.append(1.0 - sk5 / sk4)
        r_boot.append(sr5 - sr4)
    c_boot.sort()
    k_boot.sort()
    r_boot.sort()
    ci = lambda arr: [round(arr[int(0.025 * len(arr))], 6), round(arr[int(0.975 * len(arr))], 6)]

    max_tid = max(pairs, key=lambda x: float(x[1]["cost_usd"]) + float(x[2]["cost_usd"]))[0]
    loo_pairs = [x for x in pairs if x[0] != max_tid]
    loo_c4 = sum(float(a["cost_usd"]) for _, a, _ in loo_pairs)
    loo_c5 = sum(float(b["cost_usd"]) for _, _, b in loo_pairs)
    loo_red = (1.0 - loo_c5 / loo_c4) if loo_c4 > 0 else 0.0

    return {
        "label": label,
        "b4_run_id": b4_run_id,
        "b5_run_id": b5_run_id,
        "n": n,
        "resolution": {
            "b4": r4_n,
            "b5": r5_n,
            "b4_rate": round(r4_n / n, 6),
            "b5_rate": round(r5_n / n, 6),
            "diff_pp": round(100.0 * (r5_n - r4_n) / n, 4),
            "diff_ci95_pp": [round(100.0 * x, 4) for x in ci(r_boot)],
            "table_2x2": {"both": both, "b5_only": b5_only, "b4_only": b4_only, "neither": neither},
            "mcnemar_exact_p": round(mcnemar_p, 6),
            "both_evaluated_sensitivity": {
                "n_both_evaluated": n_be,
                "b4_resolved": be_r4,
                "b5_resolved": be_r5,
                "diff_pp": be_diff_pp,
            },
        },
        "cost_usd": {
            "b4_sum": round(c4_sum, 6),
            "b5_sum": round(c5_sum, 6),
            "b4_mean": round(c4_sum / n, 6),
            "b5_mean": round(c5_sum / n, 6),
            "b4_cpr": round(c4_sum / r4_n, 6) if r4_n else None,
            "b5_cpr": round(c5_sum / r5_n, 6) if r5_n else None,
            "cpr_reduction": round(1.0 - (c5_sum / r5_n) / (c4_sum / r4_n), 6) if (r4_n and r5_n) else None,
            "agg_reduction": round(agg_cost_red, 6),
            "agg_reduction_ci95": ci(c_boot),
            "median_per_task_reduction": round(med_rel, 6),
            "positive_baseline_n": len(pos_rels),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "sign_test_excl_ties_p": round(p_excl_ties, 6),
            "sign_test_conservative_all_n_p": round(p_all_n, 6),
            "loo_max_cost_task": max_tid,
            "loo_agg_reduction": round(loo_red, 6),
        },
        "llm_calls": {
            "b4_sum": k4_sum,
            "b5_sum": k5_sum,
            "b4_mean": round(k4_sum / n, 4),
            "b5_mean": round(k5_sum / n, 4),
            "agg_reduction": round(agg_calls_red, 6),
            "agg_reduction_ci95": ci(k_boot),
        },
        "wall_seconds_p95_linear": {
            "b4": round(_p95_linear([float(a["wall_seconds"]) for _, a, _ in pairs]), 2),
            "b5": round(_p95_linear([float(b["wall_seconds"]) for _, _, b in pairs]), 2),
        },
        "wall_seconds": _wall_summary(pairs),
    }


def main() -> int:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    run_ids = {
        "p1_dj_b4": "RUN-20261122T113621Z-bc7a84",
        "p1_dj_b5": "RUN-20261122T113621Z-721527",
        "p1_dj_b3": "RUN-20261122T113621Z-f1d635",
        "p1_sy_b4": "RUN-20261122T143905Z-72b84a",
        "p1_sy_b5": "RUN-20261122T143905Z-f5e68a",
        "p2_dj_b4": "RUN-20261123T025819Z-871adf",
        "p2_dj_b5": "RUN-20261123T025819Z-11da32",
        "p2_sy_b4": "RUN-20261123T025819Z-836b7c",
        "p2_sy_b5": "RUN-20261123T025819Z-dd877f",
    }
    maps: dict[str, dict[str, dict[str, Any]]] = {}
    shas: dict[str, str] = {}
    for k, rid in run_ids.items():
        maps[k], shas[rid] = _load_run_map(rid)

    result = {
        "schema_version": "2.0",
        "source_splits_path": "experiments/catalog/phase2_subbatch_splits.json",
        "source_splits_sha256": _sha256_file(SPLITS_PATH),
        "input_run_raw_sha256": shas,
        "supervisor_observability": splits["supervisor_observability_audit"],
        "statistical_protocol": {
            "cost_reduction_direction": "1 - sum(cost_B5) / sum(cost_B4)",
            "resolution_diff_direction": "resolved_rate(B5) - resolved_rate(B4)",
            "bootstrap_rng": "python_random_Random",
            "bootstrap_seed": 20261123,
            "bootstrap_replicates": 5000,
            "task_order": "sorted_task_id",
            "zero_baseline_handling": "excluded_from_median_relative_reduction_and_excl_ties_sign_test",
            "p95_method": "linear_interpolation_q095",
        },
        "comparisons": {
            "p1_django_b5_vs_b4_n32": compute_paired("Phase I Django B5 vs B4 (N=32)", run_ids["p1_dj_b4"], run_ids["p1_dj_b5"], maps["p1_dj_b4"], maps["p1_dj_b5"]),
            "p1_django_b3_vs_b4_n32": compute_paired("Phase I Django B3_fixed vs B4 (N=32)", run_ids["p1_dj_b4"], run_ids["p1_dj_b3"], maps["p1_dj_b4"], maps["p1_dj_b3"]),
            "p1_sympy_b5_vs_b4_n16": compute_paired("Phase I SymPy B5 vs B4 (N=16)", run_ids["p1_sy_b4"], run_ids["p1_sy_b5"], maps["p1_sy_b4"], maps["p1_sy_b5"]),
            "p2_django_v33_full_n27": compute_paired("Phase II Django v33 Full (N=27)", run_ids["p2_dj_b4"], run_ids["p2_dj_b5"], maps["p2_dj_b4"], maps["p2_dj_b5"]),
            "p2_django_v33_t20_prelim_n12": compute_paired("Phase II Django v33 T20 Prelim (N=12)", run_ids["p2_dj_b4"], run_ids["p2_dj_b5"], maps["p2_dj_b4"], maps["p2_dj_b5"], splits["phase2_django_t20_prelim_12"]),
            "p2_django_v33_t21_expansion_n15": compute_paired("Phase II Django v33 T21 Expansion (N=15)", run_ids["p2_dj_b4"], run_ids["p2_dj_b5"], maps["p2_dj_b4"], maps["p2_dj_b5"], splits["phase2_django_t21_expansion_15"]),
            "p2_sympy_v33_full_n16": compute_paired("Phase II SymPy v33 Full (N=16)", run_ids["p2_sy_b4"], run_ids["p2_sy_b5"], maps["p2_sy_b4"], maps["p2_sy_b5"]),
            "p2_sympy_v33_t20_prelim_n6": compute_paired("Phase II SymPy v33 T20 Prelim (N=6)", run_ids["p2_sy_b4"], run_ids["p2_sy_b5"], maps["p2_sy_b4"], maps["p2_sy_b5"], splits["phase2_sympy_t20_prelim_6"]),
            "p2_sympy_v33_t21_expansion_n10": compute_paired("Phase II SymPy v33 T21 Expansion (N=10)", run_ids["p2_sy_b4"], run_ids["p2_sy_b5"], maps["p2_sy_b4"], maps["p2_sy_b5"], splits["phase2_sympy_t21_expansion_10"]),
        },
    }
    OUT_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    dj = result["comparisons"]["p2_django_v33_full_n27"]["resolution"]["both_evaluated_sensitivity"]
    sy = result["comparisons"]["p2_sympy_v33_full_n16"]["resolution"]["both_evaluated_sensitivity"]
    print(f"Wrote {OUT_PATH} (sha256={_sha256_file(OUT_PATH)[:12]}...)")
    print(f"Both-evaluated sensitivity: Django v33 n_be={dj['n_both_evaluated']} ({dj['b4_resolved']} vs {dj['b5_resolved']}, diff={dj['diff_pp']:+.2f} pp) | SymPy v33 n_be={sy['n_both_evaluated']} ({sy['b4_resolved']} vs {sy['b5_resolved']}, diff={sy['diff_pp']:+.2f} pp)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
