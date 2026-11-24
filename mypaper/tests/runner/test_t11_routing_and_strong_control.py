"""T11 证据路由增强、固定顺序强对照与组件消融单元测试。"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import NormalDist
import tempfile
import unittest

from experiments.runner.native_router import NativeRouter
from experiments.runner.native_pair import validate_arm_comparison, validate_pair
from experiments.runner.native_metrics import read_arm
from src.fact_probes import Probe


def _wilson_lb(successes: int, n: int, confidence: float = 0.9) -> float:
    p = successes / n
    z = NormalDist().inv_cdf(confidence)
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


@dataclass
class _FakeProbeItem:
    probe_id: str
    argv: list[str]
    probe: Probe


def _make_probe(probe_id: str, cost_usd: float) -> _FakeProbeItem:
    return _FakeProbeItem(
        probe_id=probe_id,
        argv=["python", "-m", probe_id],
        probe=Probe(
            probe_id=probe_id,
            family="test",
            kind="probe",
            description=probe_id,
            expects="exit_zero",
            command_template=["python", "-m", probe_id],
            estimated_cost_usd=cost_usd,
            cost_measured=True,
        ),
    )


class T11RoutingAndStrongControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.stats_path = Path(self._tmp.name) / "probe_stats.json"
        lb_exp = _wilson_lb(9, 10, 0.9)
        lb_cheap = _wilson_lb(1, 10, 0.9)
        self.stats_path.write_text(
            json.dumps({
                "schema_version": "2.0",
                "status": "measured",
                "simulated": False,
                "estimator_policy": {"minimum_n": 2, "confidence_level": 0.9},
                "probes": [
                    {
                        "probe_id": "P_EXPENSIVE",
                        "p": 0.9,
                        "se": 0.05,
                        "n": 20,
                        "n_tasks": 10,
                        "successful_tasks": 9,
                        "p_lower_bound": lb_exp,
                        "estimator": "task_cluster_wilson_v1",
                        "confidence_level": 0.9,
                        "derived_from": [{"split": "train", "source": "s1", "sha256": "a" * 64}],
                    },
                    {
                        "probe_id": "P_CHEAP",
                        "p": 0.1,
                        "se": 0.05,
                        "n": 20,
                        "n_tasks": 10,
                        "successful_tasks": 1,
                        "p_lower_bound": lb_cheap,
                        "estimator": "task_cluster_wilson_v1",
                        "confidence_level": 0.9,
                        "derived_from": [{"split": "train", "source": "s2", "sha256": "b" * 64}],
                    },
                ],
            }),
            encoding="utf-8",
        )
        self.probes = [
            _make_probe("P_EXPENSIVE", cost_usd=0.002),
            _make_probe("P_CHEAP", cost_usd=0.0005),
        ]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_all_policies_enforce_identical_safety_obligations(self) -> None:
        for policy in ("dynamic_cost", "fixed_order", "cheapest_first", "reuse_only"):
            router = NativeRouter(stats_path=self.stats_path, c_llm_usd=0.01, routing_policy=policy)
            # 1. Zero budget -> BLOCKED
            d_budget = router.decide(self.probes, budget_remaining_usd=0.0, context={"state_hash": "s1"})
            self.assertEqual(d_budget["decision"]["action"], "BLOCKED")
            self.assertEqual(d_budget["routing_policy"], policy)

            # 2. Required public check -> RUN_REQUIRED_PUBLIC_CHECK
            d_req = router.decide(
                self.probes,
                budget_remaining_usd=1.0,
                context={"state_hash": "s1", "required_public_check": True},
            )
            self.assertEqual(d_req["decision"]["action"], "RUN_REQUIRED_PUBLIC_CHECK")

            # 3. Reusable evidence -> REUSE_EVIDENCE
            d_reuse = router.decide(
                self.probes,
                budget_remaining_usd=1.0,
                context={
                    "state_hash": "s1",
                    "reusable_evidence": {"probe_id": "P_CHEAP", "evidence_id": "EV-1"},
                },
            )
            self.assertEqual(d_reuse["decision"]["action"], "REUSE_EVIDENCE")
            self.assertEqual(d_reuse["evidence_id"], "EV-1")

    def test_fixed_order_cheapest_first_reuse_only_and_dynamic_cost_differ_as_expected(self) -> None:
        # fixed_order picks declaration order probes[0] = P_EXPENSIVE
        r_fixed = NativeRouter(stats_path=self.stats_path, c_llm_usd=0.01, routing_policy="fixed_order")
        d_fixed = r_fixed.decide(self.probes, budget_remaining_usd=1.0, context={"state_hash": "s1"})
        self.assertEqual(d_fixed["decision"]["action"], "RUN_PROBE")
        self.assertEqual(d_fixed["decision"]["chosen_probe"], "P_EXPENSIVE")

        # cheapest_first picks P_CHEAP (0.0005 < 0.002)
        r_cheap = NativeRouter(stats_path=self.stats_path, c_llm_usd=0.01, routing_policy="cheapest_first")
        d_cheap = r_cheap.decide(self.probes, budget_remaining_usd=1.0, context={"state_hash": "s1"})
        self.assertEqual(d_cheap["decision"]["action"], "RUN_PROBE")
        self.assertEqual(d_cheap["decision"]["chosen_probe"], "P_CHEAP")

        # reuse_only abstains from optional probes
        r_reuse = NativeRouter(stats_path=self.stats_path, c_llm_usd=0.01, routing_policy="reuse_only")
        d_reuse = r_reuse.decide(self.probes, budget_remaining_usd=1.0, context={"state_hash": "s1"})
        self.assertEqual(d_reuse["decision"]["action"], "CALL_LLM_OR_BLOCK")

        # dynamic_cost picks P_EXPENSIVE because p_L * c_LLM = 0.8 * 0.01 = 0.008 > 0.002,
        # whereas P_CHEAP has 0.01 * 0.01 = 0.0001 < 0.0005
        r_dyn = NativeRouter(stats_path=self.stats_path, c_llm_usd=0.01, routing_policy="dynamic_cost")
        d_dyn = r_dyn.decide(self.probes, budget_remaining_usd=1.0, context={"state_hash": "s1"})
        self.assertEqual(d_dyn["decision"]["action"], "RUN_PROBE")
        self.assertEqual(d_dyn["decision"]["chosen_probe"], "P_EXPENSIVE")

    def test_validate_arm_comparison_enforces_common_config_parity(self) -> None:
        base = {
            "model": {"name": "deepseek/deepseek-flash", "temperature": 0.0},
            "runtime": {"cost_limit": 3.0, "step_limit": 80},
            "features": {
                "arm": "B3_fixed_order",
                "evidence_check": True,
                "supervisor": True,
                "probe_execution": True,
                "cost_router": True,
                "routing_policy": "fixed_order",
                "early_submit": True,
                "public_reproduction": True,
                "stagnation_control": "off",
            },
        }
        b5 = copy.deepcopy(base)
        b5["features"].update({"arm": "B5", "routing_policy": "dynamic_cost", "stagnation_control": "on"})
        validate_arm_comparison(base, b5)

        bad = copy.deepcopy(b5)
        bad["runtime"]["cost_limit"] = 5.0
        with self.assertRaisesRegex(ValueError, "comparison_common_configuration_mismatch"):
            validate_arm_comparison(base, bad)

    def test_omission_deduplication_and_stagnation_basis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "result.json").write_text(json.dumps({
                "status": "completed",
                "patch_ready": True,
                "wall_seconds": 10.0,
                "model_estimated_cost_usd": 0.002,
            }), encoding="utf-8")
            events = [
                {
                    "kind": "route_effect",
                    "data": {
                        "decision_id": "D1",
                        "model_call_omitted": True,
                        "omission_basis": "stagnation_control_abort",
                        "omitted_action_id": "S1-STAG-ABORT-5",
                        "evidence_ids": ["STAG-S1-5"],
                        "state_hash": "abc",
                        "omitted_model_call_index": 5,
                        "model_calls_used_at_submit": 5,
                    },
                },
                # 重复同一 omitted_action_id，必须被去重
                {
                    "kind": "route_effect",
                    "data": {
                        "decision_id": "D1",
                        "model_call_omitted": True,
                        "omission_basis": "stagnation_control_abort",
                        "omitted_action_id": "S1-STAG-ABORT-5",
                        "evidence_ids": ["STAG-S1-5"],
                        "state_hash": "abc",
                        "omitted_model_call_index": 5,
                        "model_calls_used_at_submit": 5,
                    },
                },
                {
                    "kind": "evidence_reuse",
                    "data": {
                        "omitted_action_id": "S1-TOOL-1",
                        "omission_basis": "exact_same_state_fact",
                        "evidence_id": "EV-1",
                        "state_hash": "abc",
                    },
                },
            ]
            (d / "session_events.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
            )
            ev = read_arm(d, arm="B5", task_id="django__django-11211", repeat=1)
            model_omissions = [o for o in ev.omissions if o["saving_type"] == "model_call"]
            tool_omissions = [o for o in ev.omissions if o["saving_type"] == "tool_or_probe_action"]
            self.assertEqual(len(model_omissions), 1)
            self.assertEqual(model_omissions[0]["omission_basis"], "stagnation_control_abort")
            self.assertEqual(len(tool_omissions), 1)


if __name__ == "__main__":
    unittest.main()
