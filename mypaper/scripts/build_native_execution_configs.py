"""从明确指定的历史配置派生新活动版本；只写新文件，绑定当前实现字节。"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))


def derive(source: Path, target: Path, *, disabled: bool = False, public_reproduction: bool = False,
           early_submit: bool = False, stagnation_control: str = "off",
           arm_override: str | None = None, routing_policy: str | None = None,
           probe_stats_override: str | None = None):
    if stagnation_control not in {"off", "shadow", "on"}:
        raise ValueError("stagnation_control_mode_invalid")
    doc = yaml.safe_load(source.read_text(encoding="utf-8"))
    if probe_stats_override:
        ps_path = WORKSPACE / probe_stats_override
        doc["references"]["probe_stats"] = {
            "path": probe_stats_override,
            "sha256": hashlib.sha256(ps_path.read_bytes()).hexdigest(),
        }
    for name, ref in doc["references"].items():
        path = WORKSPACE / ref["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if name in {"manifest", "baseline_registry", "p0_evidence", "pricing", "probe_stats"} and ref["sha256"] != digest:
            raise ValueError("frozen_data_drift:" + name)
        ref["sha256"] = digest
    sources = [ROOT / "experiments/runner" / name for name in (
        "evaluator.py", "structured_tests.py", "public_result_sink.py", "native_pair.py", "native_session_summary.py",
        "native_lookup.py", "native_public_validation.py", "public_verification.py", "native_metrics.py")]
    sources += [ROOT / "src/evaluation_adapter.py", ROOT / "src/stagnation_control.py",
                ROOT / "experiments/schemas/evaluation_verdict.schema.json",
                ROOT / "experiments/catalog/native_value_plan_v1.json",
                ROOT / "experiments/catalog/native_value_plan_v2.json"]
    for path in sources:
        key = "stagnation_control_implementation" if path.name == "stagnation_control.py" else path.stem + "_implementation"
        doc["references"][key] = {
            "path": path.relative_to(WORKSPACE).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if arm_override is not None:
        doc["features"]["arm"] = arm_override
    if routing_policy is not None:
        doc["features"]["routing_policy"] = routing_policy
    doc["features"]["early_submit"] = early_submit
    doc["features"]["public_reproduction"] = public_reproduction
    doc["features"]["stagnation_control"] = "off" if disabled else stagnation_control
    doc["runtime"]["reproduction_step_limit"] = 20
    doc["runtime"]["reproduction_repeat_limit"] = 3
    doc["runtime"]["reproduction_exploration_steps"] = 4
    # 辅助生成连续无进展时提前终止，避免把两臂共同预算耗尽在重复调查上。
    doc["runtime"]["reproduction_stagnation_abort_notices"] = 2
    doc["runtime"]["reproduction_stagnation_abort_min_step_fraction"] = 0.5
    # 主修复环停滞控制（默认关闭；窗口由开发集校准锁定）。
    doc["runtime"]["repair_stagnation_window_w"] = 5
    doc["runtime"]["repair_stagnation_hits_k"] = 2
    # 瞬时模型故障的有界重试：两臂一致，只覆盖可重试的连接/限流/5xx 类错误。
    doc["runtime"]["model_max_attempts"] = 3
    doc["runtime"]["model_retry_backoff_seconds"] = 5
    if disabled:
        doc["features"] = {
            key: (value if key == "arm" else ("off" if key == "stagnation_control" else False))
            for key, value in doc["features"].items()
            if key != "routing_policy"
        }
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(doc, stream, allow_unicode=True, sort_keys=False)
    from experiments.runner.native_execution import load_config
    load_config(target)
    return str(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b4-source", required=True)
    parser.add_argument("--b5-source", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--public-reproduction", action="store_true")
    parser.add_argument("--early-submit", action="store_true")
    parser.add_argument("--stagnation-control", default="off", choices=["off", "shadow", "on"])
    parser.add_argument("--include-strong-controls", action="store_true")
    parser.add_argument("--probe-stats", default=None)
    args = parser.parse_args()
    if not args.version.isdigit():
        parser.error("version must be numeric")
    rows = []
    for arm, source in (("b4", args.b4_source), ("b5", args.b5_source)):
        for disabled in (False, True):
            label = "off" if disabled else ("evidence" if arm == "b4" else "features")
            # B4 无 cost_router，停滞控制必须保持 off 以满足 pair 共同特征一致。
            mode = "off" if arm == "b4" or disabled else args.stagnation_control
            rows.append(derive(Path(source), ROOT / "configs/execution" / f"native_{arm}_{label}_v{args.version}.yaml",
                disabled=disabled, public_reproduction=args.public_reproduction, early_submit=args.early_submit,
                stagnation_control=mode, probe_stats_override=args.probe_stats))
    if args.include_strong_controls:
        b5_src = Path(args.b5_source)
        extra_specs = [
            ("b3_fixed_order", "B3_fixed_order", "fixed_order", args.early_submit, "off"),
            ("a_cheapest_first", "A_cheapest_first", "cheapest_first", args.early_submit, "off"),
            ("a_reuse_only", "A_reuse_only", "reuse_only", args.early_submit, "off"),
            ("a_no_stagnation", "A_no_stagnation", "dynamic_cost", args.early_submit, "off"),
            ("a_no_early_submit", "A_no_early_submit", "dynamic_cost", False, args.stagnation_control),
        ]
        for slug, arm_name, policy, es, stag in extra_specs:
            rows.append(derive(
                b5_src,
                ROOT / "configs/execution" / f"native_{slug}_v{args.version}.yaml",
                disabled=False,
                public_reproduction=args.public_reproduction,
                early_submit=es,
                stagnation_control=stag,
                arm_override=arm_name,
                routing_policy=policy,
                probe_stats_override=args.probe_stats,
            ))
    print(json.dumps(rows, ensure_ascii=False))
