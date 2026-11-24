"""T12 统计功效与强阳性联合裁决引擎单元测试（含全负例与边界对照）。"""
from __future__ import annotations

import unittest

from experiments.runner.strong_positive_verdict import (
    TaskPairRecord,
    evaluate_arm_pair_claim,
    evaluate_joint_paper_claims,
    simulate_joint_power,
)


def _make_clean_records(
    n_tasks: int = 35,
    *,
    repeats: int = 2,
    rel_saving: float = 0.20,
    resolved_ctrl: int = 1,
    resolved_trt: int = 1,
    omitted_per_rec: int = 2,
    bound_per_rec: int = 2,
    ctrl_calls: int = 12,
    trt_calls: int = 8,
) -> list[TaskPairRecord]:
    rows = []
    for i in range(n_tasks):
        for r in range(1, repeats + 1):
            base_cost = 0.010 + (i % 5) * 0.001
            rows.append(
                TaskPairRecord(
                    task_id=f"django__django-{10000 + i}",
                    repeat=r,
                    control_resolved=resolved_ctrl,
                    treatment_resolved=resolved_trt,
                    control_cost_usd=base_cost,
                    treatment_cost_usd=base_cost * (1.0 - rel_saving),
                    control_model_calls=ctrl_calls,
                    treatment_model_calls=trt_calls,
                    attributed_omitted_model_calls=omitted_per_rec,
                    bound_omitted_model_calls=bound_per_rec,
                )
            )
    return rows


class StrongPositiveVerdictTests(unittest.TestCase):
    def test_full_strong_positive_passes_all_gates(self) -> None:
        main = _make_clean_records(n_tasks=35, rel_saving=0.20)
        fixed = _make_clean_records(n_tasks=35, rel_saving=0.10)
        sympy = _make_clean_records(n_tasks=35, rel_saving=0.12)
        res = evaluate_joint_paper_claims(
            django_b4_b5=main,
            django_fixed_order_b5=fixed,
            sympy_b4_b5=sympy,
            resamples=500,
        )
        self.assertEqual(res["strong_positive_tier"], "full_strong_positive")
        self.assertEqual(res["claims"]["django_main_b4_vs_b5"]["verdict"], "SUPPORTED")
        self.assertEqual(res["claims"]["django_strong_control_fixed_order_vs_b5"]["verdict"], "SUPPORTED")
        self.assertEqual(res["claims"]["sympy_cross_repo_b4_vs_b5"]["verdict"], "SUPPORTED")

    def test_zero_discordant_pairs_is_handled_explicitly(self) -> None:
        recs = _make_clean_records(n_tasks=30, resolved_ctrl=1, resolved_trt=1)
        out = evaluate_arm_pair_claim(recs, resamples=300)
        self.assertTrue(out["quality"]["zero_discordant_pairs"])
        self.assertEqual(out["quality"]["one_sided_95_low"], 0.0)
        self.assertEqual(out["verdict"], "SUPPORTED")

    def test_zero_resolved_records_null_cost_per_resolved(self) -> None:
        recs = _make_clean_records(n_tasks=30, resolved_ctrl=0, resolved_trt=0)
        out = evaluate_arm_pair_claim(recs, resamples=300)
        self.assertIsNone(out["cost"]["cost_per_resolved_control"])
        self.assertIsNone(out["cost"]["cost_per_resolved_treatment"])

    def test_missing_cost_or_zero_control_cost_fails_closed(self) -> None:
        recs = _make_clean_records(n_tasks=30)
        recs[0] = TaskPairRecord(
            task_id=recs[0].task_id,
            repeat=recs[0].repeat,
            control_resolved=1,
            treatment_resolved=1,
            control_cost_usd=None,
            treatment_cost_usd=0.005,
            control_model_calls=10,
            treatment_model_calls=6,
            attributed_omitted_model_calls=2,
            bound_omitted_model_calls=2,
        )
        out = evaluate_arm_pair_claim(recs, resamples=300)
        self.assertEqual(out["verdict"], "INSUFFICIENT_EVIDENCE")
        self.assertIn("MISSING_OR_INVALID_COST_RECORDS", out["reason_codes"])

        recs2 = _make_clean_records(n_tasks=30)
        recs2[0] = TaskPairRecord(
            task_id=recs2[0].task_id,
            repeat=recs2[0].repeat,
            control_resolved=1,
            treatment_resolved=1,
            control_cost_usd=0.0,
            treatment_cost_usd=0.005,
            control_model_calls=10,
            treatment_model_calls=6,
            attributed_omitted_model_calls=2,
            bound_omitted_model_calls=2,
        )
        out2 = evaluate_arm_pair_claim(recs2, resamples=300)
        self.assertEqual(out2["verdict"], "INSUFFICIENT_EVIDENCE")
        self.assertIn("MISSING_OR_INVALID_COST_RECORDS", out2["reason_codes"])

    def test_zero_denominator_or_low_auditable_share_fails_mechanism_gate(self) -> None:
        # 配对模型调用无减少 -> 分母为 0 -> 机制门禁 FAIL
        recs = _make_clean_records(n_tasks=30, ctrl_calls=8, trt_calls=8)
        out = evaluate_arm_pair_claim(recs, resamples=300)
        self.assertEqual(out["verdict"], "NOT_SUPPORTED")
        self.assertIsNone(out["mechanism"]["auditable_share_of_paired_model_call_reduction"])
        self.assertIn("AUDITABLE_SHARE_BELOW_THRESHOLD", out["reason_codes"])

        # 可审计份额仅 10% (< 25%) -> 机制门禁 FAIL
        recs_low = _make_clean_records(n_tasks=30, ctrl_calls=20, trt_calls=10, omitted_per_rec=1, bound_per_rec=1)
        out_low = evaluate_arm_pair_claim(recs_low, resamples=300)
        self.assertEqual(out_low["verdict"], "NOT_SUPPORTED")
        self.assertAlmostEqual(out_low["mechanism"]["auditable_share_of_paired_model_call_reduction"], 0.10)
        self.assertIn("AUDITABLE_SHARE_BELOW_THRESHOLD", out_low["reason_codes"])

    def test_identity_invalid_blocks_safety_even_when_cost_and_quality_pass(self) -> None:
        recs = _make_clean_records(n_tasks=35)
        recs[3] = TaskPairRecord(
            task_id=recs[3].task_id,
            repeat=recs[3].repeat,
            control_resolved=1,
            treatment_resolved=1,
            control_cost_usd=0.01,
            treatment_cost_usd=0.007,
            control_model_calls=12,
            treatment_model_calls=8,
            attributed_omitted_model_calls=2,
            bound_omitted_model_calls=2,
            identity_valid=False,
        )
        out = evaluate_arm_pair_claim(recs, resamples=300)
        self.assertEqual(out["verdict"], "BLOCKED_SAFETY")
        self.assertIn("IDENTITY_INVALID_PRESENT", out["reason_codes"])

    def test_power_simulation_runs_deterministically(self) -> None:
        p1 = simulate_joint_power(n_tasks=40, repeats=2, n_trials=60, boot_resamples=100, seed=42)
        p2 = simulate_joint_power(n_tasks=40, repeats=2, n_trials=60, boot_resamples=100, seed=42)
        self.assertEqual(p1, p2)
        self.assertGreaterEqual(p1["power_joint_co_primary"], 0.0)
        self.assertLessEqual(p1["power_joint_co_primary"], 1.0)


if __name__ == "__main__":
    unittest.main()
