"""把原生 B4/B5 配对证据折算为可审计的价值指标与统计检验。

用法
----
    python scripts/evaluate_native_value.py \\
        --pairs-root docs-md/audit-evidence/native_v62_pilot_round3_20261029 \\
        --plan experiments/catalog/native_value_plan_v1.json \\
        --output docs-md/audit-evidence/native_value_report_<stamp>

该入口只读已封存证据，只写指标报告；不修改历史结果、不写 registry、
不生成正式 RUN，也不改变任何实验对象。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from experiments.runner.native_metrics import build_pairs, compute_metrics, render_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-root", required=True, help="配对输出根目录（含 task_*/repeat_*）")
    parser.add_argument("--plan", default="experiments/catalog/native_value_plan_v1.json")
    parser.add_argument("--output", required=True, help="指标报告输出目录")
    args = parser.parse_args()

    plan_path = Path(args.plan)
    if not plan_path.is_absolute():
        candidate = (ROOT / args.plan).resolve()
        plan_path = candidate if candidate.is_file() else (WORKSPACE / args.plan).resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    root = (WORKSPACE / args.pairs_root).resolve()
    if not root.is_dir():
        raise SystemExit("pairs_root_missing: {}".format(root))
    output = Path(args.output)
    if not output.is_absolute():
        output = (WORKSPACE / output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(root)
    if not pairs:
        raise SystemExit("no_pairs_found")
    report = compute_metrics(pairs, plan)
    report["plan_sha256"] = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    report["pairs_root"] = str(root)
    report["pair_directories"] = [str(pair.directory) for pair in pairs]

    (output / "value_metrics_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "value_metrics_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({
        "claim_level": report["claim_level"],
        "pairs_comparable": report["metrics"]["sample"]["pairs_comparable"],
        "gates": {name: gate["pass"] for name, gate in report["gates"].items()},
        "all_gates_pass": report["all_gates_pass"],
        "generated_at": report["generated_at"],
    }, ensure_ascii=False))
    engineering = all(report["gates"][name]["pass"] for name in
                      ("effectiveness_non_inferiority", "cost_reduction", "mechanism_attribution", "safety"))
    return 0 if engineering else 2


if __name__ == "__main__":
    raise SystemExit(main())
