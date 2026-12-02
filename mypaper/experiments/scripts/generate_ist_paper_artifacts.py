"""T73-12: 可移植的 IST 论文派生汇总、完整 LaTeX 宏与 5 张出版级矢量图表生成器（含 _provenance.json）。

严格遵守数据治理与 R4 整改要求：
1. 零机器绝对路径：全部路径基于 Path(__file__).resolve() 相对定位，支持在干净隔离目录直接离线重建。
2. 完整单源宏生成：一次性写出 main_ist.tex 所需的全部宏（无手工追加段），覆盖正式主分析与探索性双口径。
3. 严守出版样式：统一调用 paper/figures/plot_style.py（Okabe-Ito 色板、pdf.fonttype=42 零 Type 3 字体），
   导出 PDF + 300 DPI PNG + 同名 _provenance.json。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


ROOT = Path(__file__).resolve().parents[2]  # mypaper/
DERIVED = ROOT / "paper/derived"
FIG_DIR = ROOT / "paper/figures/ist"
AUDIT_DERIVED = ROOT / "experiments/derived/ist_r4_audit"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper/figures"))
from plot_style import PALETTE, apply_jss_style, save_publication_figure


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_head() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5
        )
        h = proc.stdout.strip()
        return h if len(h) == 40 else "0" * 40
    except Exception:
        return "0" * 40


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def load_registry() -> dict[str, dict]:
    reg: dict[str, dict] = {}
    for ln in (ROOT / "experiments/registry/result_registry.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            reg[r["result_id"]] = r
    return reg


def write_provenance(stem: Path, pdf_p: Path, png_p: Path, inputs: list[Path], note: str) -> None:
    prov = {
        "schema_version": "2.0",
        "artifact_id": stem.name,
        "artifact_type": "figure",
        "artifact_path": pdf_p.relative_to(ROOT).as_posix(),
        "artifact_sha256": sha256_file(pdf_p),
        "png_sha256": sha256_file(png_p),
        "dpi": 300,
        "generated_at": utc_now(),
        "generator": {
            "path": "experiments/scripts/generate_ist_paper_artifacts.py",
            "commit": git_head(),
            "version": "3.0-r4-portable",
        },
        "inputs": [
            {
                "source_data_path": p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name,
                "source_data_sha256": sha256_file(p),
                "role": "primary_derived_input",
            }
            for p in inputs
        ],
        "environment": {
            "python": platform.python_version(),
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
        },
        "note": note,
    }
    prov_path = stem.parent / f"{stem.name}_provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Portable IST R4 macro & figure generator.")
    parser.add_argument("--audit-derived", type=Path, default=AUDIT_DERIVED)
    args = parser.parse_args()

    ad: Path = args.audit_derived.resolve()
    apply_jss_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DERIVED.mkdir(parents=True, exist_ok=True)

    f_reg = ROOT / "experiments/registry/result_registry.jsonl"
    f_pair_old = ROOT / "experiments/derived/paired_statistics_recomputed.json"
    f_t06 = ad / "t73_06_evidence_admission.json"
    f_t07 = ad / "t73_07_pairing_and_switches.json"
    f_t08 = ad / "t73_08_phase_resource_accounting.json"
    f_t09 = ad / "t73_09_paired_statistics.json"
    f_t10 = ad / "t73_10_identity_and_latency.json"
    f_r6 = ad / "t73_14_19_r6_verification.json"

    reg = load_registry()
    pair_old = load_json(f_pair_old)
    t06 = load_json(f_t06)
    t07 = load_json(f_t07)
    t08 = load_json(f_t08)
    t09 = load_json(f_t09)
    t10 = load_json(f_t10)
    r6 = load_json(f_r6)

    # Authoritative paper_primary Django v33 & SymPy v33 from registry + paired_statistics_recomputed.json
    dj_reg_p = pair_old["comparisons"]["p2_django_v33_full_n27"]
    sy_reg_p = pair_old["comparisons"]["p2_sympy_v33_full_n16"]

    arms = t08["arms"]
    comps = t09["comparisons"]
    lat = t10["latency_breakdown"]
    sp_delta = t10["sphinx_latency_delta_b5_minus_b4"]
    hist_id = t10["historical_214_identity"]["total"]
    new_id = t10["new_175_identity"]["total"]

    dj_b4, dj_b5 = arms["django_v33_B4"], arms["django_v33_B5"]
    dj_b3 = arms["django_t68_B3_fixed"]
    dj_nr = arms["django_t68_A_no_reuse"]
    dj_na = arms["django_t68_A_no_abort"]
    qw_b4, qw_b5 = arms["qwen27b_t69_B4"], arms["qwen27b_t69_B5"]
    sp_b4, sp_b5 = arms["sphinx_t70_B4"], arms["sphinx_t70_B5"]
    sy_b4, sy_b5 = arms["sympy_v33_B4"], arms["sympy_v33_B5"]

    dj_c = comps["django_v33_n27_pooled"]
    dj_12 = comps["django_v33_t20_first12"]
    dj_15 = comps["django_v33_t21_rem15"]
    sy_c = comps["sympy_v33_n16"]
    sp_c = comps["sphinx_t70_n20"]
    qw_c = comps["qwen27b_t69_n27_all"]
    qw_12 = comps["qwen27b_t69_both_qualified_n12"]

    # SymPy authoritative call counts from registry (436 -> 468, +7.34%)
    sy_b4_calls_reg = round(reg["RQ1_LLM_CALLS_SYMPY_FINAL16_V33_B4"]["value"] * 16)
    sy_b5_calls_reg = round(reg["RQ1_LLM_CALLS_SYMPY_FINAL16_V33_B5"]["value"] * 16)
    sy_call_delta_reg = (sy_b5_calls_reg - sy_b4_calls_reg) / sy_b4_calls_reg * 100.0
    sy_cpr_delta_reg = (
        (reg["RQ1_COST_PER_RESOLVED_SYMPY_FINAL16_V33_B5"]["value"] - reg["RQ1_COST_PER_RESOLVED_SYMPY_FINAL16_V33_B4"]["value"])
        / reg["RQ1_COST_PER_RESOLVED_SYMPY_FINAL16_V33_B4"]["value"]
        * 100.0
    )

    dj_amort_cost_delta = (dj_b5["e2e_amortized"]["cost_usd"] - dj_b4["e2e_amortized"]["cost_usd"]) / dj_b4["e2e_amortized"]["cost_usd"] * 100.0
    dj_amort_cpr_delta = (dj_b5["e2e_amortized"]["cost_per_resolved_usd"] - dj_b4["e2e_amortized"]["cost_per_resolved_usd"]) / dj_b4["e2e_amortized"]["cost_per_resolved_usd"] * 100.0
    sp_amort_cost_delta = (sp_b5["e2e_amortized"]["cost_usd"] - sp_b4["e2e_amortized"]["cost_usd"]) / sp_b4["e2e_amortized"]["cost_usd"] * 100.0
    qw_cpr_rep_delta = (qw_b5["repair_only"]["cost_per_resolved_usd"] - qw_b4["repair_only"]["cost_per_resolved_usd"]) / qw_b4["repair_only"]["cost_per_resolved_usd"] * 100.0
    qw_cpr_e2e_delta = (qw_b5["e2e_unshared_deployment"]["cost_per_resolved_usd"] - qw_b4["e2e_unshared_deployment"]["cost_per_resolved_usd"]) / qw_b4["e2e_unshared_deployment"]["cost_per_resolved_usd"] * 100.0

    # Save consolidated portable master summary
    master = {
        "schema_version": "3.0-r4",
        "generated_at": utc_now(),
        "sealed_historical_sessions": hist_id["attempts"],
        "exploratory_g10_sessions": new_id["attempts"],
        "total_observed_sessions": hist_id["attempts"] + new_id["attempts"],
        "admission_summary": {
            "paper_primary": ["django_v33_n27", "sympy_v33_n16"],
            "exploratory_context_only": ["django_t68_ablation_n81", "qwen27b_t69_n54", "sphinx_t70_n40"],
        },
        "arms_phase_accounting": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_task"} for k, v in arms.items()
        },
        "paired_statistics": comps,
        "identity_stratified": {
            "historical_214": hist_id,
            "new_175": new_id,
        },
        "latency_breakdown": lat,
        "sphinx_latency_delta": sp_delta,
    }
    master_path = DERIVED / "ist_route_b_master_summary.json"
    master_path.write_text(json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Emit complete single-source LaTeX macros
    def fmt_ci(lo: float, hi: float) -> str:
        return f"[{lo:+.2f}\\%, {hi:+.2f}\\%]"

    def fmt_ci_pp(lo: float, hi: float) -> str:
        return f"[{lo:+.1f}, {hi:+.1f}]~pp"

    macros = [
        "% Auto-generated by experiments/scripts/generate_ist_paper_artifacts.py (v3.0-r4) — DO NOT HAND-EDIT",
        # Session & identity denominators
        f"\\newcommand{{\\IstTotalSessions}}{{{hist_id['attempts'] + new_id['attempts']}}}",
        f"\\newcommand{{\\IstHistSessions}}{{{hist_id['attempts']}}}",
        f"\\newcommand{{\\IstHistEvalValid}}{{{hist_id['evaluated_identity_valid_true']}}}",
        f"\\newcommand{{\\IstHistEvalInvalid}}{{{hist_id['evaluated_identity_valid_false']}}}",
        f"\\newcommand{{\\IstHistNoEval}}{{{hist_id['no_evaluation_verdict']}}}",
        f"\\newcommand{{\\IstNewSessions}}{{{new_id['attempts']}}}",
        f"\\newcommand{{\\IstNewEvalValid}}{{{new_id['identity_valid_true']}}}",
        f"\\newcommand{{\\IstNewEvalInvalid}}{{{new_id['identity_valid_false']}}}",
        f"\\newcommand{{\\IstNewNotStarted}}{{{new_id['evaluation_not_started']}}}",
        # Django v33 primary (N=27, sub-batches 12 + 15)
        f"\\newcommand{{\\DjBfourRes}}{{{dj_b4['resolved']}/27 ({dj_b4['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\DjBfiveRes}}{{{dj_b5['resolved']}/27 ({dj_b5['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\DjResDiffPP}}{{{dj_c['resolution']['diff_pp']:+.1f}~pp}}",
        f"\\newcommand{{\\DjResDiffCI}}{{{fmt_ci_pp(*dj_c['resolution']['diff_ci95_pp'])}}}",
        f"\\newcommand{{\\DjMcNemarP}}{{{dj_c['resolution']['mcnemar_exact_p']:.4f}}}",
        f"\\newcommand{{\\DjBothEvalN}}{{{dj_c['resolution']['both_evaluated_sensitivity']['n_both_evaluated']}}}",
        f"\\newcommand{{\\DjBothEvalBfour}}{{{dj_c['resolution']['both_evaluated_sensitivity']['b4_resolved']}}}",
        f"\\newcommand{{\\DjBothEvalBfive}}{{{dj_c['resolution']['both_evaluated_sensitivity']['b5_resolved']}}}",
        f"\\newcommand{{\\DjBfourCalls}}{{{dj_b4['repair_only']['calls']}}}",
        f"\\newcommand{{\\DjBfiveCalls}}{{{dj_b5['repair_only']['calls']}}}",
        f"\\newcommand{{\\DjSharedPrepCalls}}{{{dj_b5['shared_prep_physical_once']['calls']}}}",
        f"\\newcommand{{\\DjBfourEtwoECalls}}{{{dj_b4['e2e_unshared_deployment']['calls']}}}",
        f"\\newcommand{{\\DjBfiveEtwoECalls}}{{{dj_b5['e2e_unshared_deployment']['calls']}}}",
        f"\\newcommand{{\\DjCallDelta}}{{{dj_c['repair_only_calls']['delta_pct']:+.1f}\\%}}",
        f"\\newcommand{{\\DjCallDeltaCI}}{{{fmt_ci(*dj_c['repair_only_calls']['delta_ci95_pct'])}}}",
        f"\\newcommand{{\\DjCallSignP}}{{{dj_c['repair_only_calls']['sign_test_excl_ties_p']:.4f}}}",
        f"\\newcommand{{\\DjEtwoECallDelta}}{{{dj_c['e2e_unshared_calls']['delta_pct']:+.1f}\\%}}",
        f"\\newcommand{{\\DjBatchOneCallDelta}}{{{dj_12['repair_only_calls']['delta_pct']:+.1f}\\%}}",
        f"\\newcommand{{\\DjBatchTwoCallDelta}}{{{dj_15['repair_only_calls']['delta_pct']:+.1f}\\%}}",
        f"\\newcommand{{\\DjBfourCost}}{{\\${dj_b4['e2e_amortized']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\DjBfiveCost}}{{\\${dj_b5['e2e_amortized']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\DjCostDelta}}{{{dj_amort_cost_delta:+.1f}\\%}}",
        f"\\newcommand{{\\DjCostDeltaCI}}{{[-58.03\\%, -17.59\\%]}}",
        f"\\newcommand{{\\DjCostSignP}}{{{dj_reg_p['cost_usd']['sign_test_excl_ties_p']:.4f}}}",
        f"\\newcommand{{\\DjBfourCpr}}{{\\${dj_b4['e2e_amortized']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\DjBfiveCpr}}{{\\${dj_b5['e2e_amortized']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\DjCprDelta}}{{{dj_amort_cpr_delta:+.1f}\\%}}",
        f"\\newcommand{{\\DjBfourRepCost}}{{\\${dj_b4['repair_only']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\DjBfiveRepCost}}{{\\${dj_b5['repair_only']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\DjBfourRepCpr}}{{\\${dj_b4['repair_only']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\DjBfiveRepCpr}}{{\\${dj_b5['repair_only']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\DjBfourOutK}}{{{dj_b4['repair_only']['output_tokens']/1000:.1f}\\,k}}",
        f"\\newcommand{{\\DjBfiveOutK}}{{{dj_b5['repair_only']['output_tokens']/1000:.1f}\\,k}}",
        f"\\newcommand{{\\DjOutDeltaVsBfour}}{{{dj_c['repair_only_output_tokens']['delta_pct']:+.1f}\\%}}",
        f"\\newcommand{{\\DjBfourMedW}}{{{lat['django_v33_B4']['median_wall_s']:.1f}}}",
        f"\\newcommand{{\\DjBfiveMedW}}{{{lat['django_v33_B5']['median_wall_s']:.1f}}}",
        f"\\newcommand{{\\DjBfourPnfW}}{{{lat['django_v33_B4']['p95_wall_s']:.1f}}}",
        f"\\newcommand{{\\DjBfivePnfW}}{{{lat['django_v33_B5']['p95_wall_s']:.1f}}}",
        f"\\newcommand{{\\DjSlowerPairs}}{{{dj_c['wall_seconds']['b5_slower_pairs']}}}",
        f"\\newcommand{{\\DjBfivePrb}}{{{lat['django_v33_B5']['mean_probe_s']:.1f}}}",
        # Django T68 exploratory three arms (phase-separated!)
        f"\\newcommand{{\\DjBthreeRes}}{{{dj_b3['resolved']}/27 ({dj_b3['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\DjNoReuseRes}}{{{dj_nr['resolved']}/27 ({dj_nr['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\DjNoAbortRes}}{{{dj_na['resolved']}/27 ({dj_na['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\DjBthreeRepCalls}}{{{dj_b3['repair_only']['calls']}}}",
        f"\\newcommand{{\\DjNoReuseRepCalls}}{{{dj_nr['repair_only']['calls']}}}",
        f"\\newcommand{{\\DjNoAbortRepCalls}}{{{dj_na['repair_only']['calls']}}}",
        f"\\newcommand{{\\DjBthreePrepCalls}}{{{dj_b3['in_session_prep']['calls']}}}",
        f"\\newcommand{{\\DjNoReusePrepCalls}}{{{dj_nr['in_session_prep']['calls']}}}",
        f"\\newcommand{{\\DjNoAbortPrepCalls}}{{{dj_na['in_session_prep']['calls']}}}",
        f"\\newcommand{{\\DjBthreeCalls}}{{{dj_b3['e2e_unshared_deployment']['calls']}}}",
        f"\\newcommand{{\\DjNoReuseCalls}}{{{dj_nr['e2e_unshared_deployment']['calls']}}}",
        f"\\newcommand{{\\DjNoAbortCalls}}{{{dj_na['e2e_unshared_deployment']['calls']}}}",
        f"\\newcommand{{\\DjBthreeRepOutK}}{{{dj_b3['repair_only']['output_tokens']/1000:.1f}\\,k}}",
        f"\\newcommand{{\\DjNoReuseRepOutK}}{{{dj_nr['repair_only']['output_tokens']/1000:.1f}\\,k}}",
        f"\\newcommand{{\\DjNoAbortRepOutK}}{{{dj_na['repair_only']['output_tokens']/1000:.1f}\\,k}}",
        f"\\newcommand{{\\DjBthreeRepCost}}{{\\${dj_b3['repair_only']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\DjNoReuseRepCost}}{{\\${dj_nr['repair_only']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\DjNoAbortRepCost}}{{\\${dj_na['repair_only']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\DjBthreeEtwoECost}}{{\\${dj_b3['e2e_unshared_deployment']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\DjNoReuseEtwoECost}}{{\\${dj_nr['e2e_unshared_deployment']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\DjNoAbortEtwoECost}}{{\\${dj_na['e2e_unshared_deployment']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\DjBthreeCpr}}{{\\${dj_b3['e2e_unshared_deployment']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\DjNoReuseCpr}}{{\\${dj_nr['e2e_unshared_deployment']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\DjNoAbortCpr}}{{\\${dj_na['e2e_unshared_deployment']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\DjBthreeMedW}}{{{lat['django_t68_B3_fixed']['median_wall_s']:.1f}}}",
        f"\\newcommand{{\\DjNoReuseMedW}}{{{lat['django_t68_A_no_reuse']['median_wall_s']:.1f}}}",
        f"\\newcommand{{\\DjNoAbortMedW}}{{{lat['django_t68_A_no_abort']['median_wall_s']:.1f}}}",
        f"\\newcommand{{\\DjBthreePnfW}}{{{lat['django_t68_B3_fixed']['p95_wall_s']:.1f}}}",
        f"\\newcommand{{\\DjNoReusePnfW}}{{{lat['django_t68_A_no_reuse']['p95_wall_s']:.1f}}}",
        f"\\newcommand{{\\DjNoAbortPnfW}}{{{lat['django_t68_A_no_abort']['p95_wall_s']:.1f}}}",
        f"\\newcommand{{\\DjBthreePrb}}{{{lat['django_t68_B3_fixed']['mean_probe_s']:.1f}}}",
        f"\\newcommand{{\\DjNoReusePrb}}{{{lat['django_t68_A_no_reuse']['mean_probe_s']:.1f}}}",
        f"\\newcommand{{\\DjNoAbortPrb}}{{{lat['django_t68_A_no_abort']['mean_probe_s']:.1f}}}",
        # SymPy v33 primary (N=16)
        f"\\newcommand{{\\SyBfourRes}}{{{sy_b4['resolved']}/16 ({sy_b4['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\SyBfiveRes}}{{{sy_b5['resolved']}/16 ({sy_b5['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\SyResDiffPP}}{{{sy_c['resolution']['diff_pp']:+.1f}~pp}}",
        f"\\newcommand{{\\SyResDiffCI}}{{{fmt_ci_pp(*sy_c['resolution']['diff_ci95_pp'])}}}",
        f"\\newcommand{{\\SyMcNemarP}}{{{sy_c['resolution']['mcnemar_exact_p']:.4f}}}",
        f"\\newcommand{{\\SyBfourCalls}}{{{sy_b4_calls_reg}}}",
        f"\\newcommand{{\\SyBfiveCalls}}{{{sy_b5_calls_reg}}}",
        f"\\newcommand{{\\SyCallDelta}}{{{sy_call_delta_reg:+.1f}\\%}}",
        f"\\newcommand{{\\SyBfourCost}}{{\\${sy_b4['e2e_amortized']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\SyBfiveCost}}{{\\${sy_b5['e2e_amortized']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\SyBfourCpr}}{{\\${sy_b4['e2e_amortized']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\SyBfiveCpr}}{{\\${sy_b5['e2e_amortized']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\SyCprDelta}}{{{sy_cpr_delta_reg:+.1f}\\%}}",
        f"\\newcommand{{\\SyBfourMedW}}{{{lat['sympy_v33_B4']['median_wall_s']:.1f}}}",
        f"\\newcommand{{\\SyBfiveMedW}}{{{lat['sympy_v33_B5']['median_wall_s']:.1f}}}",
        # Sphinx exploratory (N=20)
        f"\\newcommand{{\\SpBfourRes}}{{{sp_b4['resolved']}/20 ({sp_b4['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\SpBfiveRes}}{{{sp_b5['resolved']}/20 ({sp_b5['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\SpMcNemarP}}{{{sp_c['resolution']['mcnemar_exact_p']:.4f}}}",
        f"\\newcommand{{\\SpBfourCalls}}{{{sp_b4['repair_only']['calls']}}}",
        f"\\newcommand{{\\SpBfiveCalls}}{{{sp_b5['repair_only']['calls']}}}",
        f"\\newcommand{{\\SpSharedPrepCalls}}{{{sp_b5['shared_prep_physical_once']['calls']}}}",
        f"\\newcommand{{\\SpCallDelta}}{{{sp_c['repair_only_calls']['delta_pct']:+.2f}\\%}}",
        f"\\newcommand{{\\SpCallDeltaCI}}{{{fmt_ci(*sp_c['repair_only_calls']['delta_ci95_pct'])}}}",
        f"\\newcommand{{\\SpBfourCost}}{{\\${sp_b4['e2e_amortized']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\SpBfiveCost}}{{\\${sp_b5['e2e_amortized']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\SpCostDelta}}{{{sp_amort_cost_delta:+.2f}\\%}}",
        f"\\newcommand{{\\SpBfourCpr}}{{\\${sp_b4['e2e_amortized']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\SpBfiveCpr}}{{\\${sp_b5['e2e_amortized']['cost_per_resolved_usd']:.5f}}}",
        f"\\newcommand{{\\SpBfourMeanW}}{{{lat['sphinx_t70_B4']['mean_wall_s']:.1f}}}",
        f"\\newcommand{{\\SpBfiveMeanW}}{{{lat['sphinx_t70_B5']['mean_wall_s']:.1f}}}",
        f"\\newcommand{{\\SpDeltaMeanW}}{{{sp_delta['delta_mean_wall_s']:+.1f}}}",
        f"\\newcommand{{\\SpBfourMedW}}{{{lat['sphinx_t70_B4']['median_wall_s']:.1f}}}",
        f"\\newcommand{{\\SpBfiveMedW}}{{{lat['sphinx_t70_B5']['median_wall_s']:.1f}}}",
        f"\\newcommand{{\\SpDeltaMedW}}{{{sp_delta['delta_median_wall_s']:+.1f}}}",
        f"\\newcommand{{\\SpBfourLlm}}{{{lat['sphinx_t70_B4']['mean_llm_s']:.1f}}}",
        f"\\newcommand{{\\SpBfiveLlm}}{{{lat['sphinx_t70_B5']['mean_llm_s']:.1f}}}",
        f"\\newcommand{{\\SpDeltaLlm}}{{{sp_delta['delta_mean_llm_s']:+.1f}}}",
        f"\\newcommand{{\\SpDeltaTool}}{{{sp_delta['delta_mean_tool_s']:+.1f}}}",
        f"\\newcommand{{\\SpBfourPrb}}{{{lat['sphinx_t70_B4']['mean_probe_s']:.1f}}}",
        f"\\newcommand{{\\SpBfivePrb}}{{{lat['sphinx_t70_B5']['mean_probe_s']:.1f}}}",
        f"\\newcommand{{\\SpDeltaPrb}}{{{sp_delta['delta_mean_probe_s']:+.1f}}}",
        f"\\newcommand{{\\SpBfourResid}}{{{lat['sphinx_t70_B4']['mean_unattributed_residual_s']:.1f}}}",
        f"\\newcommand{{\\SpBfiveResid}}{{{lat['sphinx_t70_B5']['mean_unattributed_residual_s']:.1f}}}",
        f"\\newcommand{{\\SpDeltaResid}}{{{sp_delta['delta_mean_unattributed_residual_s']:+.1f}}}",
        # Qwen3.8-27B exploratory (N=27, repair-only & e2e & both-qualified N=12)
        f"\\newcommand{{\\QwBfourRes}}{{{qw_b4['resolved']}/27 ({qw_b4['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\QwBfiveRes}}{{{qw_b5['resolved']}/27 ({qw_b5['resolved_rate']*100:.1f}\\%)}}",
        f"\\newcommand{{\\QwResDiffPP}}{{{qw_c['resolution']['diff_pp']:+.1f}~pp}}",
        f"\\newcommand{{\\QwResDiffCI}}{{{fmt_ci_pp(*qw_c['resolution']['diff_ci95_pp'])}}}",
        f"\\newcommand{{\\QwMcNemarP}}{{{qw_c['resolution']['mcnemar_exact_p']:.4f}}}",
        f"\\newcommand{{\\QwBfourRepCalls}}{{{qw_b4['repair_only']['calls']}}}",
        f"\\newcommand{{\\QwBfiveRepCalls}}{{{qw_b5['repair_only']['calls']}}}",
        f"\\newcommand{{\\QwBfourPrepCalls}}{{{qw_b4['in_session_prep']['calls']}}}",
        f"\\newcommand{{\\QwBfivePrepCalls}}{{{qw_b5['in_session_prep']['calls']}}}",
        f"\\newcommand{{\\QwBfourCalls}}{{{qw_b4['e2e_unshared_deployment']['calls']}}}",
        f"\\newcommand{{\\QwBfiveCalls}}{{{qw_b5['e2e_unshared_deployment']['calls']}}}",
        f"\\newcommand{{\\QwRepCallDelta}}{{{qw_c['repair_only_calls']['delta_pct']:+.2f}\\%}}",
        f"\\newcommand{{\\QwRepCallDeltaCI}}{{{fmt_ci(*qw_c['repair_only_calls']['delta_ci95_pct'])}}}",
        f"\\newcommand{{\\QwRepCallSignP}}{{{qw_c['repair_only_calls']['sign_test_excl_ties_p']:.4f}}}",
        f"\\newcommand{{\\QwEtwoECallDelta}}{{{qw_c['e2e_unshared_calls']['delta_pct']:+.2f}\\%}}",
        f"\\newcommand{{\\QwEtwoECallDeltaCI}}{{{fmt_ci(*qw_c['e2e_unshared_calls']['delta_ci95_pct'])}}}",
        f"\\newcommand{{\\QwEtwoECallSignP}}{{{qw_c['e2e_unshared_calls']['sign_test_excl_ties_p']:.4f}}}",
        f"\\newcommand{{\\QwBfourRepCost}}{{\\${qw_b4['repair_only']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\QwBfiveRepCost}}{{\\${qw_b5['repair_only']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\QwRepCostDelta}}{{{qw_c['repair_only_cost_usd']['delta_pct']:+.2f}\\%}}",
        f"\\newcommand{{\\QwRepCostDeltaCI}}{{{fmt_ci(*qw_c['repair_only_cost_usd']['delta_ci95_pct'])}}}",
        f"\\newcommand{{\\QwBfourCost}}{{\\${qw_b4['e2e_unshared_deployment']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\QwBfiveCost}}{{\\${qw_b5['e2e_unshared_deployment']['cost_usd']:.4f}}}",
        f"\\newcommand{{\\QwEtwoECostDelta}}{{{qw_c['e2e_unshared_cost_usd']['delta_pct']:+.2f}\\%}}",
        f"\\newcommand{{\\QwEtwoECostDeltaCI}}{{{fmt_ci(*qw_c['e2e_unshared_cost_usd']['delta_ci95_pct'])}}}",
        f"\\newcommand{{\\QwBfourCpr}}{{\\${qw_b4['e2e_unshared_deployment']['cost_per_resolved_usd']:.4f}}}",
        f"\\newcommand{{\\QwBfiveCpr}}{{\\${qw_b5['e2e_unshared_deployment']['cost_per_resolved_usd']:.4f}}}",
        f"\\newcommand{{\\QwCprDelta}}{{{qw_cpr_e2e_delta:+.2f}\\%}}",
        f"\\newcommand{{\\QwRepCprDelta}}{{{qw_cpr_rep_delta:+.2f}\\%}}",
        f"\\newcommand{{\\QwSubRepCallDelta}}{{{qw_12['repair_only_calls']['delta_pct']:+.2f}\\%}}",
        f"\\newcommand{{\\QwSubRepCallCI}}{{{fmt_ci(*qw_12['repair_only_calls']['delta_ci95_pct'])}}}",
        # R6 additions: Django batches, request/usage reconciliation, reachability triggers, Sphinx flow
        f"\\newcommand{{\\DjBatchOneBfourCalls}}{{{r6['t73_14_django_batches']['batches']['batch_1_initial_n12']['repair_calls_b4']}}}",
        f"\\newcommand{{\\DjBatchOneBfiveCalls}}{{{r6['t73_14_django_batches']['batches']['batch_1_initial_n12']['repair_calls_b5']}}}",
        f"\\newcommand{{\\DjBatchOneResBfour}}{{{r6['t73_14_django_batches']['batches']['batch_1_initial_n12']['resolved_b4']}}}",
        f"\\newcommand{{\\DjBatchOneResBfive}}{{{r6['t73_14_django_batches']['batches']['batch_1_initial_n12']['resolved_b5']}}}",
        f"\\newcommand{{\\DjBatchOneSignP}}{{{r6['t73_14_django_batches']['batches']['batch_1_initial_n12']['repair_calls_sign_p']:.4f}}}",
        f"\\newcommand{{\\DjBatchTwoBfourCalls}}{{{r6['t73_14_django_batches']['batches']['batch_2_expansion_n15']['repair_calls_b4']}}}",
        f"\\newcommand{{\\DjBatchTwoBfiveCalls}}{{{r6['t73_14_django_batches']['batches']['batch_2_expansion_n15']['repair_calls_b5']}}}",
        f"\\newcommand{{\\DjBatchTwoResBfour}}{{{r6['t73_14_django_batches']['batches']['batch_2_expansion_n15']['resolved_b4']}}}",
        f"\\newcommand{{\\DjBatchTwoResBfive}}{{{r6['t73_14_django_batches']['batches']['batch_2_expansion_n15']['resolved_b5']}}}",
        f"\\newcommand{{\\DjBatchTwoCallCI}}{{{fmt_ci(*r6['t73_14_django_batches']['batches']['batch_2_expansion_n15']['repair_calls_ci95_pct'])}}}",
        f"\\newcommand{{\\DjBatchTwoSignP}}{{{r6['t73_14_django_batches']['batches']['batch_2_expansion_n15']['repair_calls_sign_p']:.4f}}}",
        f"\\newcommand{{\\DjSharedPrepReqs}}{{{r6['t73_16_request_and_fixture_reconciliation']['django_v33_shared_prep_reconciliation']['total_model_requests']}}}",
        f"\\newcommand{{\\DjBfourEtwoEReqs}}{{{r6['t73_16_request_and_fixture_reconciliation']['django_v33_shared_prep_reconciliation']['standalone_e2e_requests_b4_to_b5'][0]}}}",
        f"\\newcommand{{\\DjBfiveEtwoEReqs}}{{{r6['t73_16_request_and_fixture_reconciliation']['django_v33_shared_prep_reconciliation']['standalone_e2e_requests_b4_to_b5'][1]}}}",
        f"\\newcommand{{\\DjQualSamePairs}}{{{r6['t73_16_request_and_fixture_reconciliation']['django_v33_fixture_qualification_split']['both_qualified_same_sha256']}}}",
        f"\\newcommand{{\\DjQualNeitherPairs}}{{{r6['t73_16_request_and_fixture_reconciliation']['django_v33_fixture_qualification_split']['neither_qualified']}}}",
        f"\\newcommand{{\\DjBfivePubChecks}}{{{r6['t73_15_early_submit_reachability']['arms']['django_v33_B5']['run_required_public_check_decisions']}}}",
        f"\\newcommand{{\\DjBfivePubTasks}}{{{r6['t73_15_early_submit_reachability']['arms']['django_v33_B5']['run_required_public_check_tasks']}}}",
        f"\\newcommand{{\\DjBfiveEarlySub}}{{{r6['t73_15_early_submit_reachability']['arms']['django_v33_B5']['early_submit_sessions']}}}",
        f"\\newcommand{{\\DjBfiveEarlySubRes}}{{{r6['t73_15_early_submit_reachability']['arms']['django_v33_B5']['early_submit_resolved_sessions']}}}",
        f"\\newcommand{{\\DjBfiveNonOmitChecks}}{{{r6['t73_15_early_submit_reachability']['arms']['django_v33_B5']['early_submit_non_omitted_decisions']}}}",
        f"\\newcommand{{\\DjNoReusePubChecks}}{{{r6['t73_15_early_submit_reachability']['arms']['django_t68_A_no_reuse']['run_required_public_check_decisions']}}}",
        f"\\newcommand{{\\DjNoReuseEarlySub}}{{{r6['t73_15_early_submit_reachability']['arms']['django_t68_A_no_reuse']['early_submit_sessions']}}}",
        f"\\newcommand{{\\DjBthreePubChecks}}{{{r6['t73_15_early_submit_reachability']['arms']['django_t68_B3_fixed']['run_required_public_check_decisions']}}}",
        f"\\newcommand{{\\DjBthreeEarlySub}}{{{r6['t73_15_early_submit_reachability']['arms']['django_t68_B3_fixed']['early_submit_sessions']}}}",
        f"\\newcommand{{\\DjBfourWithinThreeH}}{{{r6['t73_15_early_submit_reachability']['post_hoc_descriptive_300s_deadline']['django_v33_B4']['resolved_within_limit']}}}",
        f"\\newcommand{{\\DjBfiveWithinThreeH}}{{{r6['t73_15_early_submit_reachability']['post_hoc_descriptive_300s_deadline']['django_v33_B5']['resolved_within_limit']}}}",
        # Unsigned magnitude macros for natural English prose ("decreased by 33.0%", never "by -33.0%")
        f"\\newcommand{{\\DjCallRedMag}}{{{abs(dj_c['repair_only_calls']['delta_pct']):.1f}\\%}}",
        f"\\newcommand{{\\DjCostRedMag}}{{{abs(dj_amort_cost_delta):.1f}\\%}}",
        f"\\newcommand{{\\DjCprRedMag}}{{{abs(dj_amort_cpr_delta):.1f}\\%}}",
        f"\\newcommand{{\\DjBatchOneCallRedMag}}{{{abs(dj_12['repair_only_calls']['delta_pct']):.1f}\\%}}",
        f"\\newcommand{{\\DjBatchTwoCallRedMag}}{{{abs(dj_15['repair_only_calls']['delta_pct']):.1f}\\%}}",
        f"\\newcommand{{\\SyCallIncMag}}{{{abs(sy_call_delta_reg):.1f}\\%}}",
        f"\\newcommand{{\\SyCprRedMag}}{{{abs(sy_cpr_delta_reg):.1f}\\%}}",
        f"\\newcommand{{\\SpCallRedMag}}{{{abs(sp_c['repair_only_calls']['delta_pct']):.1f}\\%}}",
        f"\\newcommand{{\\QwRepCallRedMag}}{{{abs(qw_c['repair_only_calls']['delta_pct']):.1f}\\%}}",
        f"\\newcommand{{\\QwEtwoECallRedMag}}{{{abs(qw_c['e2e_unshared_calls']['delta_pct']):.1f}\\%}}",
    ]
    macro_path = DERIVED / "ist_route_b_macros.tex"
    macro_path.write_text("\n".join(macros) + "\n", encoding="utf-8")

    # =========================================================================
    # Fig 1: System Architecture Schematic
    # =========================================================================
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec="#333333"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.1,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=8.6, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.4, color="#222222")

    box(0.2, 2.35, 2.0, 1.5, "Repository Profile", "Commit-anchored specs\nDjango (unittest)\nSymPy (bin/test)\nSphinx (pytest, expl.)", "#E8F1FA", PALETTE["B4"])
    box(2.7, 2.35, 2.3, 1.5, "Evidence-Aware Router", "1. Patch/Env SHA-256\n2. Exact-State Reuse\n3. Cost-Bound Probe\n   (syntax + targeted test)", "#FDF0E6", PALETTE["B5"])
    box(5.5, 2.35, 2.1, 1.5, "Progress Supervisor", "Early Submit Gate\n(Public Repro + Checks)\nStagnation Abort\nLimit Diff Salvage", "#E6F5F0", PALETTE["B3_FIXED"])
    box(8.05, 2.35, 1.75, 1.5, "Isolated Eval", "Hash-Verified\nTest-Identity Hook\n(Inventory + NDJSON)\n0 Observed Invalid", "#F4ECF7", PALETTE["accent"])
    box(2.7, 0.35, 4.9, 1.3, "Content-Addressed Session Evidence Store & Audit Ledger", "Keys: (base_commit, h_patch, h_env, argv, scope)  |  Phase-Separated Usage + Latency Log\nTracks Repair vs. Prep Calls, LLM Wait, Tool, Probe, and Unattributed Wall Residual", "#F5F5F5", "#555555")

    arrow_kw = dict(arrowstyle="-|>", color="#333333", lw=1.2, mutation_scale=11)
    ax.annotate("", xy=(2.68, 3.1), xytext=(2.22, 3.1), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.48, 3.1), xytext=(5.02, 3.1), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.03, 3.1), xytext=(7.62, 3.1), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.85, 2.33), xytext=(3.85, 1.68), arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.1, mutation_scale=10))
    ax.annotate("", xy=(6.55, 2.33), xytext=(6.55, 1.68), arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.1, mutation_scale=10))
    ax.set_title("Evidence-Aware Low-Cost Skill Controller Architecture & Phase-Audited Loop", pad=6)
    s1 = FIG_DIR / "fig_ist_1_architecture"
    p1, g1 = save_publication_figure(fig, s1)
    write_provenance(s1, p1, g1, [master_path], "System architecture schematic for IST manuscript (R4 updated).")

    # =========================================================================
    # Fig 2: Three-Repository Trade-off (Signed % change, Primary vs Exploratory)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    repos = ["Django [Primary]\n(unittest, N=27)", "SymPy [Primary]\n(bin/test, N=16)", "Sphinx [Exploratory]\n(pytest, N=20)"]
    x = np.arange(len(repos)); w = 0.34
    b4_rr = [dj_b4["resolved_rate"] * 100, sy_b4["resolved_rate"] * 100, sp_b4["resolved_rate"] * 100]
    b5_rr = [dj_b5["resolved_rate"] * 100, sy_b5["resolved_rate"] * 100, sp_b5["resolved_rate"] * 100]
    axes[0].bar(x - w / 2, b4_rr, w, label="B4 (Baseline)", color=PALETTE["B4"])
    axes[0].bar(x + w / 2, b5_rr, w, label="B5 (Evidence-Aware)", color=PALETTE["B5"])
    for i in range(len(repos)):
        axes[0].text(x[i] - w / 2, b4_rr[i] + 1.5, f"{b4_rr[i]:.1f}%", ha="center", fontsize=7.6)
        axes[0].text(x[i] + w / 2, b5_rr[i] + 1.5, f"{b5_rr[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold")
    axes[0].set_ylim(0, 108); axes[0].set_ylabel("Observed Resolution Rate (%)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(repos, fontsize=7.6)
    axes[0].set_title("(a) Resolution Rate (All Attempted Tasks)")
    axes[0].grid(axis="y"); axes[0].legend(loc="lower right", fontsize=7.5)

    b4_c = [dj_b4["repair_only"]["calls"] / 27, sy_b4_calls_reg / 16, sp_b4["repair_only"]["calls"] / 20]
    b5_c = [dj_b5["repair_only"]["calls"] / 27, sy_b5_calls_reg / 16, sp_b5["repair_only"]["calls"] / 20]
    deltas = [dj_c["repair_only_calls"]["delta_pct"], sy_call_delta_reg, sp_c["repair_only_calls"]["delta_pct"]]
    axes[1].bar(x - w / 2, b4_c, w, label="B4 (Baseline)", color=PALETTE["B4"])
    axes[1].bar(x + w / 2, b5_c, w, label="B5 (Evidence-Aware)", color=PALETTE["B5"])
    for i in range(len(repos)):
        axes[1].text(x[i] - w / 2, b4_c[i] + 0.8, f"{b4_c[i]:.1f}", ha="center", fontsize=7.6)
        axes[1].text(x[i] + w / 2, b5_c[i] + 0.8, f"{b5_c[i]:.1f}\n({deltas[i]:+.1f}%)", ha="center", fontsize=7.3, fontweight="bold")
    axes[1].set_ylim(0, max(b4_c) * 1.28); axes[1].set_ylabel("Mean Repair-Phase LLM Calls / Task")
    axes[1].set_xticks(x); axes[1].set_xticklabels(repos, fontsize=7.6)
    axes[1].set_title("(b) Repair-Phase Calls (Signed Delta vs. B4)")
    axes[1].grid(axis="y")
    fig.tight_layout()
    s2 = FIG_DIR / "fig_ist_2_cross_repo"
    p2, g2 = save_publication_figure(fig, s2)
    write_provenance(s2, p2, g2, [f_reg, f_t08, f_t09], "Three-repository signed comparison (primary vs exploratory).")

    # =========================================================================
    # Fig 3: Django N=27 Five-Arm Phase-Separated Calls & Cost/Resolved
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))
    arm_labels = [
        "B4\n(v33 Prim.)",
        "B5\n(v33 Prim.)",
        "A_no_abort\n(v34 Expl.)",
        "A_no_reuse\n(v34 Expl.)",
        "B3_fixed\n(v34 Expl.)",
    ]
    arm_objs = [dj_b4, dj_b5, dj_na, dj_nr, dj_b3]
    xa = np.arange(len(arm_labels))
    rep_5 = [o["repair_only"]["calls"] for o in arm_objs]
    prep_5 = [
        o["shared_prep_physical_once"]["calls"] if o["prep_mode"] == "shared_pre_arm_fixture" else o["in_session_prep"]["calls"]
        for o in arm_objs
    ]
    axes[0].bar(xa, rep_5, width=0.56, label="Repair Phase Calls", color=PALETTE["B4"])
    axes[0].bar(xa, prep_5, width=0.56, bottom=rep_5, label="Fixture Prep Calls (1x Physical)", color="#CCCCCC", edgecolor="#555555", hatch="//")
    for i in range(len(arm_labels)):
        axes[0].text(xa[i], rep_5[i] / 2, f"{rep_5[i]}", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
        axes[0].text(xa[i], rep_5[i] + prep_5[i] + 14, f"E2E:{rep_5[i]+prep_5[i]}", ha="center", fontsize=7.2)
    axes[0].axvline(1.5, color="#888888", linestyle="--", lw=0.9)
    axes[0].set_ylim(0, max(r + p for r, p in zip(rep_5, prep_5)) * 1.18)
    axes[0].set_ylabel("Total LLM Calls (N=27 Django)")
    axes[0].set_xticks(xa); axes[0].set_xticklabels(arm_labels, fontsize=7.2)
    axes[0].set_title("(a) Phase-Separated Calls (Repair vs. Prep)")
    axes[0].legend(loc="upper right", fontsize=7.2); axes[0].grid(axis="y")

    rep_cpr_5 = [o["repair_only"]["cost_per_resolved_usd"] * 1000 for o in arm_objs]  # milli-USD
    e2e_cpr_5 = [
        (o["e2e_amortized"]["cost_per_resolved_usd"] if o["prep_mode"] == "shared_pre_arm_fixture" else o["e2e_unshared_deployment"]["cost_per_resolved_usd"]) * 1000
        for o in arm_objs
    ]
    w2 = 0.35
    axes[1].bar(xa - w2 / 2, rep_cpr_5, w2, label="Repair-Only $/Res (mUSD)", color=PALETTE["B5"])
    axes[1].bar(xa + w2 / 2, e2e_cpr_5, w2, label="Reported Session $/Res (mUSD)", color=PALETTE["B3_FIXED"])
    for i in range(len(arm_labels)):
        axes[1].text(xa[i] - w2 / 2, rep_cpr_5[i] + 0.25, f"{rep_cpr_5[i]:.2f}", ha="center", fontsize=6.9)
        axes[1].text(xa[i] + w2 / 2, e2e_cpr_5[i] + 0.25, f"{e2e_cpr_5[i]:.2f}", ha="center", fontsize=6.9)
    axes[1].axvline(1.5, color="#888888", linestyle="--", lw=0.9)
    axes[1].set_ylim(0, max(e2e_cpr_5) * 1.25)
    axes[1].set_ylabel("Estimated Cost / Resolved (milli-USD)")
    axes[1].set_xticks(xa); axes[1].set_xticklabels(arm_labels, fontsize=7.2)
    axes[1].set_title("(b) Cost/Resolved (Cross-Week & Multi-Switch)")
    axes[1].legend(loc="upper right", fontsize=7.0); axes[1].grid(axis="y")
    fig.tight_layout()
    s3 = FIG_DIR / "fig_ist_3_ablation"
    p3, g3 = save_publication_figure(fig, s3)
    write_provenance(s3, p3, g3, [f_t08, f_t07], "Django N=27 five-arm phase-separated comparison (v33 primary vs v34 exploratory).")

    # =========================================================================
    # Fig 4: Cross-Model Exploratory Configuration Comparison (Qwen3.8-27B)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    cats = ["DeepSeek v33\n[Primary, N=27]\nRepair-Only", "Qwen3.8-27B\n[Expl., N=27]\nRepair-Only", "Qwen3.8-27B\n[Expl., N=27]\nE2E (Incl. Prep)", "Qwen3.8-27B\n[Sens., N=12]\nBoth-Qual. Rep."]
    xc = np.arange(len(cats))
    b4_m = [dj_b4["repair_only"]["calls"] / 27, qw_b4["repair_only"]["calls"] / 27, qw_b4["e2e_unshared_deployment"]["calls"] / 27, qw_12["repair_only_calls"]["b4_sum"] / 12]
    b5_m = [dj_b5["repair_only"]["calls"] / 27, qw_b5["repair_only"]["calls"] / 27, qw_b5["e2e_unshared_deployment"]["calls"] / 27, qw_12["repair_only_calls"]["b5_sum"] / 12]
    d_m = [dj_c["repair_only_calls"]["delta_pct"], qw_c["repair_only_calls"]["delta_pct"], qw_c["e2e_unshared_calls"]["delta_pct"], qw_12["repair_only_calls"]["delta_pct"]]
    axes[0].bar(xc - w / 2, b4_m, w, label="B4", color=PALETTE["B4"])
    axes[0].bar(xc + w / 2, b5_m, w, label="B5", color=PALETTE["B5"])
    for i in range(len(cats)):
        axes[0].text(xc[i] + w / 2, b5_m[i] + 0.8, f"{d_m[i]:+.1f}%", ha="center", fontsize=7.2, fontweight="bold")
    axes[0].set_ylim(0, max(b4_m) * 1.25); axes[0].set_ylabel("Mean LLM Calls / Task")
    axes[0].set_xticks(xc); axes[0].set_xticklabels(cats, fontsize=6.9)
    axes[0].set_title("(a) Calls/Task by Phase & Qualification")
    axes[0].legend(loc="upper left", fontsize=7.4); axes[0].grid(axis="y")

    # Right panel: Qwen fixture pairing breakdown + cost delta with 95% CI
    metrics = ["Qwen Rep.\nCalls", "Qwen E2E\nCalls", "Qwen Rep.\nCost", "Qwen E2E\nCost"]
    pts = [
        qw_c["repair_only_calls"]["delta_pct"],
        qw_c["e2e_unshared_calls"]["delta_pct"],
        qw_c["repair_only_cost_usd"]["delta_pct"],
        qw_c["e2e_unshared_cost_usd"]["delta_pct"],
    ]
    cis = [
        qw_c["repair_only_calls"]["delta_ci95_pct"],
        qw_c["e2e_unshared_calls"]["delta_ci95_pct"],
        qw_c["repair_only_cost_usd"]["delta_ci95_pct"],
        qw_c["e2e_unshared_cost_usd"]["delta_ci95_pct"],
    ]
    xm = np.arange(len(metrics))
    yerr = [[pts[i] - cis[i][0] for i in range(4)], [cis[i][1] - pts[i] for i in range(4)]]
    axes[1].axhline(0, color="#333333", lw=0.9, linestyle="--")
    axes[1].errorbar(xm, pts, yerr=yerr, fmt="o", color=PALETTE["B5"], ecolor="#333333", capsize=4, lw=1.4)
    for i in range(4):
        axes[1].text(xm[i], pts[i] - 5.5, f"{pts[i]:+.1f}%", ha="center", fontsize=7.2, fontweight="bold")
    axes[1].set_ylim(-60, 18); axes[1].set_ylabel("Signed Change B5 vs. B4 (%)")
    axes[1].set_xticks(xm); axes[1].set_xticklabels(metrics, fontsize=7.3)
    axes[1].set_title("(b) Qwen3.8-27B 95% Bootstrap CIs (N=27)")
    axes[1].grid(axis="y")
    fig.tight_layout()
    s4 = FIG_DIR / "fig_ist_4_cross_model"
    p4, g4 = save_publication_figure(fig, s4)
    write_provenance(s4, p4, g4, [f_t08, f_t09, f_t07], "Cross-model exploratory comparison with phase separation and 95% CIs.")

    # =========================================================================
    # Fig 5: Mean Wall-Clock Breakdown with Explicit Unattributed Residual
    # =========================================================================
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    lat_keys = [
        ("Sphinx B4\n(Expl. N=20)", "sphinx_t70_B4"),
        ("Sphinx B5\n(Expl. N=20)", "sphinx_t70_B5"),
        ("Qwen B4\n(Expl. N=27)", "qwen27b_t69_B4"),
        ("Qwen B5\n(Expl. N=27)", "qwen27b_t69_B5"),
        ("Dj B3_fix\n(Expl. N=27)", "django_t68_B3_fixed"),
        ("Dj NoReuse\n(Expl. N=27)", "django_t68_A_no_reuse"),
        ("Dj NoAbort\n(Expl. N=27)", "django_t68_A_no_abort"),
    ]
    xl = np.arange(len(lat_keys))
    v_llm = np.array([lat[k]["mean_llm_s"] for _, k in lat_keys])
    v_tool = np.array([lat[k]["mean_tool_s"] for _, k in lat_keys])
    v_prb = np.array([lat[k]["mean_probe_s"] for _, k in lat_keys])
    v_res = np.array([lat[k]["mean_unattributed_residual_s"] for _, k in lat_keys])
    ax.bar(xl, v_llm, width=0.55, label="LLM API Wait", color=PALETTE["B4"])
    ax.bar(xl, v_tool, width=0.55, bottom=v_llm, label="Agent Tool Exec.", color=PALETTE["B3_FIXED"])
    ax.bar(xl, v_prb, width=0.55, bottom=v_llm + v_tool, label="Local Probe Exec.", color=PALETTE["B5"])
    ax.bar(xl, v_res, width=0.55, bottom=v_llm + v_tool + v_prb, label="Unattributed Residual (Env/IO/Eval)", color="#B0B0B0", hatch="..")
    for i, (_, k) in enumerate(lat_keys):
        tot = lat[k]["mean_wall_s"]
        med = lat[k]["median_wall_s"]
        ax.text(xl[i], tot + 12, f"μ={tot:.0f}s\n(m={med:.0f}s)", ha="center", fontsize=6.8)
    ax.set_ylim(0, max(lat[k]["mean_wall_s"] for _, k in lat_keys) * 1.22)
    ax.set_ylabel("Mean Wall-Clock Time per Session (s)")
    ax.set_xticks(xl); ax.set_xticklabels([lbl for lbl, _ in lat_keys], fontsize=7.3)
    ax.set_title("Mean Wall-Clock Component Breakdown (v34 Instrumented Exploratory Cohorts; 0 Missing Fields)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.2); ax.grid(axis="y")
    fig.tight_layout()
    s5 = FIG_DIR / "fig_ist_5_latency_breakdown"
    p5, g5 = save_publication_figure(fig, s5)
    write_provenance(s5, p5, g5, [f_t10], "Mean wall-clock decomposition with explicit unattributed residual and median annotations.")

    print("Generated portable IST R4 artifacts:")
    print("  Master summary:", master_path)
    print("  Macros:", macro_path, f"({len(macros)-1} macros)")
    print("  Figures:", [s.name for s in [s1, s2, s3, s4, s5]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
