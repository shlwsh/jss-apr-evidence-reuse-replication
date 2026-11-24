"""配对探索验证：先完成 B4，再以独立会话运行 B5。"""
from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runner.native_execution import WORKSPACE, load_config, run


_CONTROL_ARMS = {"B4", "B3_fixed_order", "A_cheapest_first", "A_reuse_only", "A_no_stagnation", "A_no_early_submit"}
_TREATMENT_ARMS = {"B5", "B3_fixed_order", "A_cheapest_first", "A_reuse_only", "A_no_stagnation", "A_no_early_submit"}
_POLICY_DIFF_KEYS = {"arm", "cost_router", "routing_policy", "stagnation_control"}


def validate_pair(b4: dict, b5: dict) -> None:
    f4, f5 = b4.get("features", {}), b5.get("features", {})
    if f4.get("arm") != "B4" or f5.get("arm") != "B5":
        raise ValueError("pair_arm_mismatch")
    if f4.get("cost_router") or f4.get("evidence_check") != f5.get("evidence_check"):
        raise ValueError("pair_features_mismatch")
    # stagnation_control / cost_router / routing_policy 同属单侧路由机制，不要求与 B4 字面相等。
    if {key: value for key, value in f4.items()
            if key not in _POLICY_DIFF_KEYS} != {
            key: value for key, value in f5.items()
            if key not in _POLICY_DIFF_KEYS}:
        raise ValueError("pair_common_features_mismatch")
    if {k: v for k, v in b4.items() if k != "features"} != {k: v for k, v in b5.items() if k != "features"}:
        raise ValueError("pair_common_configuration_mismatch")


def validate_arm_comparison(control: dict, treatment: dict) -> None:
    """校验任意强对照/组件消融双臂配对：除策略开关外，模型、预算、安全义务完全一致。"""
    fc, ft = control.get("features", {}), treatment.get("features", {})
    if fc.get("arm") not in _CONTROL_ARMS or ft.get("arm") not in _TREATMENT_ARMS:
        raise ValueError("comparison_arm_invalid")
    if fc.get("arm") == ft.get("arm") and fc.get("routing_policy") == ft.get("routing_policy"):
        raise ValueError("comparison_arms_identical")
    if fc.get("evidence_check") != ft.get("evidence_check"):
        raise ValueError("comparison_evidence_obligation_mismatch")
    allowed = _POLICY_DIFF_KEYS | ({"early_submit"} if "A_no_early_submit" in {fc.get("arm"), ft.get("arm")} else set())
    if {k: v for k, v in fc.items() if k not in allowed} != {k: v for k, v in ft.items() if k not in allowed}:
        raise ValueError("comparison_common_features_mismatch")
    if {k: v for k, v in control.items() if k != "features"} != {k: v for k, v in treatment.items() if k != "features"}:
        raise ValueError("comparison_common_configuration_mismatch")


def run_pair(b4_path: Path, b5_path: Path, output: Path, *, task_id: str | None = None,
             qualification: str = "patch_ready", b5_gate: str = "b4_qualified") -> dict:
    """执行一次配对。

    ``b5_gate`` 取值：

    * ``b4_qualified``：B4 通过资格后才启动 B5（默认，保持既有授权语义）。
    * ``independent``：两臂独立运行，B5 不以 B4 结果为前提；B5 仍不接收 B4 的
      补丁、轨迹或评测结果，因此不产生跨臂信息泄漏。
    """
    if b5_gate not in {"b4_qualified", "independent"}:
        raise ValueError("unknown_b5_gate")
    b4, b5 = load_config(b4_path), load_config(b5_path)
    validate_pair(b4, b5)
    output = output.resolve()
    if not output.is_relative_to((WORKSPACE / "docs-md/audit-evidence").resolve()):
        raise ValueError("output_outside_audit_root")
    output.mkdir(parents=True, exist_ok=False)
    task_options = {"task_id": task_id} if task_id else {}
    arm_options = dict(task_options)
    shared = None
    if b4.get("features", {}).get("public_reproduction"):
        shared = run(b4_path, output / "public_fixture", operation="public_reproduction", **task_options)
        reference = {"path": str(output / "public_fixture"), "sha256": hashlib.sha256(
            (output / "public_fixture/artifact_hashes.json").read_bytes()).hexdigest()}
        arm_options["shared_public_reproduction"] = reference
    first = run(b4_path, output / "b4", **arm_options)
    summary = {"tier": "exploratory", "paper_evidence": False,
               "b4_patch_ready": first.get("patch_ready") is True,
               "b4_status": first.get("status"), "b5_status": "not_started"}
    if shared is not None:
        summary["public_fixture"] = {"status": shared["status"],
            "model_calls": shared.get("agent_model_calls"), "model_cost_usd": shared.get("model_estimated_cost_usd"),
            "wall_seconds": shared.get("wall_seconds"), "reference": reference,
            "cost_allocation": "equal_half_to_each_of_two_arms"}
    if qualification not in {"patch_ready", "resolved"}:
        raise ValueError("unknown_pair_qualification")
    qualified = summary["b4_patch_ready"] and (qualification == "patch_ready" or (
        first.get("evaluation", {}).get("resolved") == 1
        and first.get("evaluation", {}).get("identity_valid") is True
        and first.get("evaluation", {}).get("baseline_qualified") is True))
    summary.update(qualification=qualification, baseline_qualified=qualified)
    summary["b5_gate"] = b5_gate
    if qualified or b5_gate == "independent":
        # 隔离会话；不向 B5 传递 B4 的补丁、轨迹或评测结果。
        second = run(b5_path, output / "b5", **arm_options)
        summary.update(b5_status=second.get("status"), b5_patch_ready=second.get("patch_ready") is True)
    else:
        summary["b5_skip_reason"] = "b4_did_not_meet_qualification"
    (output / "pair_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b4-config", required=True)
    parser.add_argument("--b5-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task-id", help="仅用于探索性小样本；实际 task_id 写入会话配置快照")
    parser.add_argument("--qualification", choices=["patch_ready", "resolved"], default="resolved")
    parser.add_argument("--b5-gate", choices=["b4_qualified", "independent"], default="b4_qualified")
    args = parser.parse_args()
    summary = run_pair(WORKSPACE / args.b4_config, WORKSPACE / args.b5_config, Path(args.output),
                       task_id=args.task_id, qualification=args.qualification, b5_gate=args.b5_gate)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary.get("b5_patch_ready") else 2


if __name__ == "__main__":
    raise SystemExit(main())
