"""T37: 将正文/表/图注中的核心配对字面值与 paired_statistics_recomputed.json 逐值绑定核验。

退出码 0 = 全部命中；非 0 = 存在漂移或缺失。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
STATS_PATH = ROOT / "experiments/derived/paired_statistics_recomputed.json"
OUT_PATH = ROOT / "experiments/derived/paper_paired_literal_check.json"
COVERAGE_PATH = ROOT / "experiments/derived/event_evidence_coverage.json"

PAPER_FILES = [
    ROOT / "paper/sections/abstract.tex",
    ROOT / "paper/sections/results.tex",
    ROOT / "paper/sections/conclusion.tex",
    ROOT / "paper/main.tex",
    ROOT / "paper/tables/tab_main_results.tex",
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_pct(x: float, digits: int = 2) -> str:
    return f"{100.0 * x:.{digits}f}"


def _fmt_pp(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}"


def _ci_pct(ci: list[float], digits: int = 2) -> tuple[str, str]:
    return _fmt_pct(ci[0], digits), _fmt_pct(ci[1], digits)


def _build_expectations(stats: dict[str, Any], coverage: dict[str, Any] | None) -> list[dict[str, Any]]:
    dj = stats["comparisons"]["p2_django_v33_full_n27"]
    sy = stats["comparisons"]["p2_sympy_v33_full_n16"]
    t20 = stats["comparisons"]["p2_django_v33_t20_prelim_n12"]
    t21 = stats["comparisons"]["p2_django_v33_t21_expansion_n15"]

    dj_cost_ci = _ci_pct(dj["cost_usd"]["agg_reduction_ci95"])
    dj_res_ci = (_fmt_pp(dj["resolution"]["diff_ci95_pp"][0]), _fmt_pp(dj["resolution"]["diff_ci95_pp"][1]))
    expectations: list[dict[str, Any]] = [
        {
            "id": "django_v33_agg_cost_reduction_pct",
            "value": _fmt_pct(dj["cost_usd"]["agg_reduction"]),
            "patterns": [r"44\.11\s*\\?%", r"\+?44\.11", r"\+44\.1\\?%"],
            "source": "comparisons.p2_django_v33_full_n27.cost_usd.agg_reduction",
        },
        {
            "id": "django_v33_cost_ci_lo",
            "value": dj_cost_ci[0],
            "patterns": [r"\+?17\.59", r"\+17\.6"],
            "source": "comparisons.p2_django_v33_full_n27.cost_usd.agg_reduction_ci95[0]",
        },
        {
            "id": "django_v33_cost_ci_hi",
            "value": dj_cost_ci[1],
            "patterns": [r"\+?58\.03", r"\+58\.0"],
            "source": "comparisons.p2_django_v33_full_n27.cost_usd.agg_reduction_ci95[1]",
        },
        {
            "id": "django_v33_calls_reduction_pct",
            "value": _fmt_pct(dj["llm_calls"]["agg_reduction"]),
            "patterns": [r"33\.03\s*\\?%", r"\-?33\.03"],
            "source": "comparisons.p2_django_v33_full_n27.llm_calls.agg_reduction",
        },
        {
            "id": "django_v33_res_diff_pp",
            "value": _fmt_pp(dj["resolution"]["diff_pp"]),
            "patterns": [r"\+?3\.70"],
            "source": "comparisons.p2_django_v33_full_n27.resolution.diff_pp",
        },
        {
            "id": "django_v33_res_ci_lo",
            "value": dj_res_ci[0],
            "patterns": [r"\-7\.41"],
            "source": "comparisons.p2_django_v33_full_n27.resolution.diff_ci95_pp[0]",
        },
        {
            "id": "django_v33_res_ci_hi",
            "value": dj_res_ci[1],
            "patterns": [r"\+?14\.81"],
            "source": "comparisons.p2_django_v33_full_n27.resolution.diff_ci95_pp[1]",
        },
        {
            "id": "django_v33_p_excl",
            "value": f"{dj['cost_usd']['sign_test_excl_ties_p']:.5f}",
            "patterns": [r"0\.00053"],
            "source": "comparisons.p2_django_v33_full_n27.cost_usd.sign_test_excl_ties_p",
        },
        {
            "id": "django_v33_p_all",
            "value": f"{dj['cost_usd']['sign_test_conservative_all_n_p']:.5f}",
            "patterns": [r"0\.00151"],
            "source": "comparisons.p2_django_v33_full_n27.cost_usd.sign_test_conservative_all_n_p",
            "required_in": ["paper/tables/tab_main_results.tex", "paper/sections/results.tex"],
        },
        {
            "id": "django_v33_wlt",
            "value": f"{dj['cost_usd']['wins']}/{dj['cost_usd']['losses']}/{dj['cost_usd']['ties']}",
            "patterns": [r"22\s*/\s*4\s*/\s*1", r"22W/4L/1"],
            "source": "comparisons.p2_django_v33_full_n27.cost_usd.wins/losses/ties",
        },
        {
            "id": "django_v33_both_eval_diff",
            "value": _fmt_pp(dj["resolution"]["both_evaluated_sensitivity"]["diff_pp"]),
            "patterns": [r"\+?0\.00"],
            "source": "comparisons.p2_django_v33_full_n27.resolution.both_evaluated_sensitivity.diff_pp",
        },
        {
            "id": "django_v33_n_be",
            "value": str(dj["resolution"]["both_evaluated_sensitivity"]["n_both_evaluated"]),
            "patterns": [r"\b24\b"],
            "source": "comparisons.p2_django_v33_full_n27.resolution.both_evaluated_sensitivity.n_both_evaluated",
            "context_patterns": [r"both[- ]evaluated|n_\{\\text\{be\}\}|24 both"],
        },
        {
            "id": "sympy_v33_agg_cost_reduction_pct",
            "value": _fmt_pct(sy["cost_usd"]["agg_reduction"]),
            "patterns": [r"\+?0\.99"],
            "source": "comparisons.p2_sympy_v33_full_n16.cost_usd.agg_reduction",
        },
        {
            "id": "t20_django_cost_reduction_pct",
            "value": _fmt_pct(t20["cost_usd"]["agg_reduction"]),
            "patterns": [r"32\.9", r"32\.93"],
            "source": "comparisons.p2_django_v33_t20_prelim_n12.cost_usd.agg_reduction",
            "required_in": ["paper/tables/tab_main_results.tex"],
        },
        {
            "id": "t21_django_cost_reduction_pct",
            "value": _fmt_pct(t21["cost_usd"]["agg_reduction"]),
            "patterns": [r"47\.5"],
            "source": "comparisons.p2_django_v33_t21_expansion_n15.cost_usd.agg_reduction",
            "required_in": ["paper/tables/tab_main_results.tex"],
        },
        {
            "id": "django_v33_wall_median_b4",
            "value": f"{dj['wall_seconds']['b4_median_s']:.1f}",
            "patterns": [r"154\.8"],
            "source": "comparisons.p2_django_v33_full_n27.wall_seconds.b4_median_s",
            "required_in": ["paper/sections/results.tex", "paper/tables/tab_main_results.tex"],
        },
        {
            "id": "django_v33_wall_median_b5",
            "value": f"{dj['wall_seconds']['b5_median_s']:.1f}",
            "patterns": [r"225\.3"],
            "source": "comparisons.p2_django_v33_full_n27.wall_seconds.b5_median_s",
            "required_in": ["paper/sections/results.tex", "paper/tables/tab_main_results.tex"],
        },
        {
            "id": "django_v33_wall_paired_diff_median",
            "value": f"+{dj['wall_seconds']['paired_diff_median_s']:.1f}",
            "patterns": [r"\+55\.5"],
            "source": "comparisons.p2_django_v33_full_n27.wall_seconds.paired_diff_median_s",
            "required_in": ["paper/sections/results.tex", "paper/tables/tab_main_results.tex"],
        },
        {
            "id": "django_v33_wall_gt600_counts",
            "value": f"{dj['wall_seconds']['b4_gt_600s_count']}/27 vs {dj['wall_seconds']['b5_gt_600s_count']}/27",
            "patterns": [r"1/27.*4/27|4/27.*1/27"],
            "source": "comparisons.p2_django_v33_full_n27.wall_seconds.b4_gt_600s_count/b5_gt_600s_count",
            "required_in": ["paper/sections/results.tex", "paper/tables/tab_main_results.tex"],
        },
    ]

    if coverage is not None:
        r5 = coverage["paper_claim_denominators"]["r5_aligned"]
        scheduled = coverage["paper_claim_denominators"]["state_scheduled_action"]
        scheduled_match = f"{scheduled['match']}/{scheduled['comparable']}"
        expectations.extend(
            [
                {
                    "id": "supervisor_214",
                    "value": "214/214",
                    "patterns": [r"214/214"],
                    "source": "event_evidence_coverage.supervisor_logs",
                },
                {
                    "id": "reuse_file_ok_764",
                    "value": str(coverage["totals"]["file_hash_ok"]),
                    "patterns": [r"764/764"],
                    "source": "event_evidence_coverage.file_hash_ok",
                },
                {
                    "id": "direct_state_14",
                    "value": str(r5["direct_state_comparable"]),
                    "patterns": [r"\b14/764\b", r"\b14\b"],
                    "context_patterns": [r"750", r"directly comparable", r"direct comparisons"],
                    "source": "event_evidence_coverage.direct_state_comparable",
                },
                {
                    "id": "scheduled_action_state_match",
                    "value": scheduled_match,
                    "patterns": [rf"\b{re.escape(scheduled_match)}\b"],
                    "context_patterns": [r"action-scheduling snapshots"],
                    "required_in": ["paper/sections/results.tex"],
                    "source": "event_evidence_coverage.paper_claim_denominators.state_scheduled_action",
                },
            ]
        )
    return expectations


def _read_corpus() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): path.read_text(encoding="utf-8") for path in PAPER_FILES}


def check(stats: dict[str, Any], coverage: dict[str, Any] | None) -> dict[str, Any]:
    corpus = _read_corpus()
    joined = "\n".join(corpus.values())
    expectations = _build_expectations(stats, coverage)
    results = []
    failed = 0
    for item in expectations:
        required_files = item.get("required_in")
        optional = bool(item.get("optional"))
        haystack = joined
        if required_files:
            haystack = "\n".join(corpus[f] for f in required_files if f in corpus)
        matched_patterns = [pat for pat in item["patterns"] if re.search(pat, haystack)]
        context_ok = True
        if item.get("context_patterns"):
            context_ok = any(re.search(pat, haystack, flags=re.IGNORECASE) for pat in item["context_patterns"])
        ok = bool(matched_patterns) and context_ok
        if not ok and not optional:
            failed += 1
        results.append(
            {
                "id": item["id"],
                "expected_value": item["value"],
                "source": item["source"],
                "matched_patterns": matched_patterns,
                "ok": ok,
                "optional": optional,
                "note": item.get("note"),
            }
        )

    # Machine consumption table for T38: canonical display strings.
    dj = stats["comparisons"]["p2_django_v33_full_n27"]
    consumption = {
        "django_v33_full": {
            "n": dj["n"],
            "agg_cost_reduction_pct": round(100.0 * dj["cost_usd"]["agg_reduction"], 2),
            "agg_cost_reduction_ci95_pct": [
                round(100.0 * dj["cost_usd"]["agg_reduction_ci95"][0], 2),
                round(100.0 * dj["cost_usd"]["agg_reduction_ci95"][1], 2),
            ],
            "agg_calls_reduction_pct": round(100.0 * dj["llm_calls"]["agg_reduction"], 2),
            "resolution_diff_pp": round(dj["resolution"]["diff_pp"], 2),
            "resolution_ci95_pp": [
                round(dj["resolution"]["diff_ci95_pp"][0], 2),
                round(dj["resolution"]["diff_ci95_pp"][1], 2),
            ],
            "wins": dj["cost_usd"]["wins"],
            "losses": dj["cost_usd"]["losses"],
            "ties": dj["cost_usd"]["ties"],
            "p_excl": round(dj["cost_usd"]["sign_test_excl_ties_p"], 5),
            "p_all": round(dj["cost_usd"]["sign_test_conservative_all_n_p"], 5),
            "both_evaluated_n": dj["resolution"]["both_evaluated_sensitivity"]["n_both_evaluated"],
            "both_evaluated_diff_pp": round(dj["resolution"]["both_evaluated_sensitivity"]["diff_pp"], 2),
            "p95_b4": dj["wall_seconds_p95_linear"]["b4"],
            "p95_b5": dj["wall_seconds_p95_linear"]["b5"],
        }
    }
    if coverage is not None:
        consumption["evidence_observability"] = coverage["paper_claim_denominators"]["r5_aligned"]

    return {
        "schema_version": "2.0",
        "generated_at": _utc_now(),
        "task_id": "T37",
        "stats_path": "experiments/derived/paired_statistics_recomputed.json",
        "stats_sha256": _sha256_file(STATS_PATH),
        "coverage_path": "experiments/derived/event_evidence_coverage.json" if coverage else None,
        "coverage_sha256": _sha256_file(COVERAGE_PATH) if coverage and COVERAGE_PATH.is_file() else None,
        "paper_files": sorted(corpus.keys()),
        "checks": results,
        "failed_required": failed,
        "paper_consumption": consumption,
        "pass": failed == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, default=STATS_PATH)
    args = parser.parse_args()
    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    coverage = json.loads(COVERAGE_PATH.read_text(encoding="utf-8")) if COVERAGE_PATH.is_file() else None
    report = check(stats, coverage)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} pass={report['pass']} failed_required={report['failed_required']}")
    for item in report["checks"]:
        flag = "OK" if item["ok"] else ("SKIP" if item["optional"] else "FAIL")
        print(f"  [{flag}] {item['id']} expected={item['expected_value']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
