import json
from pathlib import Path
import tempfile
import unittest

from experiments.runner import native_metrics
from experiments.runner.native_metrics import (
    ArmEvidence, PairEvidence, compute_metrics, exact_permutation_test, exact_sign_test,
    mcnemar_exact, task_clustered_bootstrap, wilson_interval)


def _arm(cost=None, resolved=True, requests=0, omissions=None, decisions=None, arm="B5"):
    evidence = ArmEvidence(arm=arm, task_id="t", repeat=1, directory=Path("."))
    evidence.present = True
    evidence.trajectory_observed = True
    evidence.allocated_cost_usd = cost
    evidence.local_cost_usd = cost
    evidence.resolved = resolved
    evidence.repair_gate = bool(resolved)
    evidence.model_requests = requests
    evidence.omissions = omissions or []
    evidence.decisions = decisions or []
    evidence.evaluation = {"resolved": 1 if resolved else 0, "regressed": 0, "missing": 0,
                           "skipped": 0, "duplicates": 0, "identity_valid": True}
    return evidence


def _pair(b4_cost, b5_cost, task="t1", repeat=1, b4_resolved=True, b5_resolved=True):
    return PairEvidence(
        task_id=task, repeat=repeat, directory=Path("."),
        b4=_arm(b4_cost, b4_resolved, requests=10, arm="B4"),
        b5=_arm(b5_cost, b5_resolved, requests=5, arm="B5"))


PLAN = {
    "plan_id": "unit_plan",
    "sample_plan": {"min_n_for_primary": 30},
    "statistics": {"seed": 20261029, "resamples": 200, "confidence": 0.95},
    "acceptance": {
        "engineering_signal": {
            "effectiveness_non_inferiority_margin": 0.1,
            "minimum_cost_reduction": 0.1,
            "minimum_improved_tasks": 2,
            "minimum_attributed_model_call_omissions": 1,
            "require_omission_evidence_binding": True,
            "require_zero_regression_and_missing": True,
        },
        "primary_claim": {"minimum_cost_reduction": 0.05, "require_ci_lower_bound_above_zero": True},
    },
}


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_cluster_aware(self):
        groups = {"a": [1.0, 1.0], "b": [2.0], "c": [0.5, 0.5]}
        first = task_clustered_bootstrap(groups, seed=7, resamples=200)
        second = task_clustered_bootstrap(groups, seed=7, resamples=200)
        self.assertEqual(first["point"], second["point"])
        self.assertEqual(first["low"], second["low"])
        self.assertEqual(first["clusters"], 3)
        self.assertEqual(first["samples"], 5)
        self.assertLessEqual(first["low"], first["point"])
        self.assertGreaterEqual(first["high"], first["point"])

    def test_bootstrap_on_empty_input_returns_null(self):
        result = task_clustered_bootstrap({}, seed=1, resamples=10)
        self.assertIsNone(result["point"])
        self.assertIsNone(result["low"])

    def test_sign_and_permutation_tests_are_one_sided_consistent(self):
        sign = exact_sign_test([-1.0, -2.0, -0.5, 0.0])
        self.assertEqual(sign["n"], 3)
        self.assertLess(sign["p_value"], 0.5)
        permutation = exact_permutation_test([-1.0, -2.0, -0.5])
        self.assertLess(permutation["p_value"], 0.5)

    def test_mcnemar_exact_detects_direction(self):
        result = mcnemar_exact(0, 5)
        self.assertEqual(result["discordant"], 5)
        self.assertLess(result["p_value"], 0.1)

    def test_wilson_interval_never_zero_substitutes(self):
        result = wilson_interval(0, 0)
        self.assertIsNone(result["point"])
        self.assertIsNone(result["low"])


class MetricsTests(unittest.TestCase):
    def test_cost_reduction_gate_and_claim_level(self):
        pairs = [_pair(0.004, 0.002, task="t1"), _pair(0.004, 0.002, task="t2"),
                 _pair(0.004, 0.002, task="t3")]
        report = compute_metrics(pairs, PLAN)
        self.assertEqual(report["claim_level"], "engineering_signal_only")
        self.assertTrue(report["gates"]["cost_reduction"]["pass"])
        self.assertFalse(report["gates"]["primary_claim"]["pass"])
        self.assertEqual(report["gates"]["primary_claim"]["reason"], "独立任务数不足 min_n_for_primary，只能作为工程信号")

    def test_effectiveness_non_inferiority_margin(self):
        pairs = [_pair(0.004, 0.002, task="t1"), _pair(0.004, 0.002, task="t2", b5_resolved=False)]
        report = compute_metrics(pairs, PLAN)
        gate = report["gates"]["effectiveness_non_inferiority"]
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["discordant_pairs"], 1)

    def test_mechanism_gate_requires_evidence_binding(self):
        b5 = _arm(0.002, True, requests=5)
        b5.omissions = [{"omitted_action_id": "A1", "saving_type": "model_call", "evidence_ids": []}]
        pair = PairEvidence(task_id="t1", repeat=1, directory=Path("."),
                            b4=_arm(0.004, True, requests=10, arm="B4"), b5=b5)
        report = compute_metrics([pair], PLAN)
        gate = report["gates"]["mechanism_attribution"]
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["observed"], 1)

    def test_attribution_separates_model_call_and_tool_omissions(self):
        b5 = _arm(0.002, True, requests=5)
        b5.omissions = [
            {"omitted_action_id": "A1", "saving_type": "model_call", "evidence_ids": ["EV-1"]},
            {"omitted_action_id": "A2", "saving_type": "tool_or_probe_action", "evidence_ids": ["EV-2"]},
        ]
        pair = PairEvidence(task_id="t1", repeat=1, directory=Path("."),
                            b4=_arm(0.004, True, requests=10, arm="B4"), b5=b5)
        report = compute_metrics([pair], PLAN)
        mechanism = report["metrics"]["mechanism"]
        self.assertEqual(mechanism["attributed_omitted_model_calls"], 1)
        self.assertEqual(mechanism["attributed_omitted_tool_or_probe_actions"], 1)
        self.assertEqual(mechanism["attributed_omitted_actions"], 2)
        self.assertEqual(mechanism["omission_evidence_binding_rate"], 1.0)

    def test_cost_ratio_uses_aggregate_totals(self):
        pairs = [_pair(0.004, 0.002, task="t1"), _pair(0.006, 0.003, task="t2")]
        report = compute_metrics(pairs, PLAN)
        self.assertAlmostEqual(report["metrics"]["cost"]["cost_ratio_b5_over_b4"], 0.5, places=6)
        self.assertEqual(report["metrics"]["cost"]["cost_ratio_definition"], "aggregate_total_b5_over_b4")
        self.assertAlmostEqual(report["metrics"]["cost"]["cost_per_resolved_ratio_b5_over_b4"], 0.5, places=6)

    def test_primary_eligibility_counts_independent_tasks_not_repetitions(self):
        pairs = [_pair(0.004, 0.002, task="t1", repeat=i) for i in range(1, 21)] + [
            _pair(0.004, 0.002, task="t2", repeat=i) for i in range(1, 21)]
        report = compute_metrics(pairs, PLAN)
        self.assertEqual(report["metrics"]["sample"]["pairs_comparable"], 40)
        self.assertEqual(report["metrics"]["sample"]["independent_task_count"], 2)
        self.assertEqual(report["claim_level"], "engineering_signal_only")
        self.assertFalse(report["gates"]["primary_claim"]["sample_eligible"])
        self.assertFalse(report["gates"]["primary_claim"]["pass"])

    def test_zero_resolved_missing_cost_and_blocked_arm_separations(self):
        p1 = _pair(0.004, 0.002, task="t1", b4_resolved=False, b5_resolved=False)
        p2 = _pair(None, 0.002, task="t2", b4_resolved=True, b5_resolved=None)
        p2.b5.evaluation = {"status": "not_started"}
        report = compute_metrics([p1, p2], PLAN)
        self.assertIsNone(report["metrics"]["cost"]["cost_per_resolved_b5"])
        self.assertIsNone(report["metrics"]["cost"]["cost_per_resolved_ratio_b5_over_b4"])
        self.assertEqual(report["metrics"]["cost"]["paired_cost_delta"]["samples"], 1)
        self.assertEqual(report["metrics"]["sample"]["b5_evaluated"], 1)
        self.assertEqual(report["metrics"]["sample"]["b5_blocked_or_unevaluated"], 1)
        self.assertEqual(report["metrics"]["sample"]["pairs_evaluated_both"], 1)
        self.assertEqual(report["metrics"]["effectiveness"]["resolved_rate_b5_evaluated"]["n"], 1)


class EvidenceReadingTests(unittest.TestCase):
    def _write_session(self, directory: Path, events: list[dict], result: dict) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "result.json").write_text(json.dumps(result), encoding="utf-8")
        (directory / "session_events.jsonl").write_text(
            "\n".join(json.dumps(item) for item in events), encoding="utf-8")

    def test_read_arm_extracts_usage_and_omissions(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "b5"
            events = [
                {"kind": "model_request", "data": {"call_id": "c1", "phase": "repair"}},
                {"kind": "model_response", "data": {"call_id": "c1", "phase": "repair", "response": {
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10,
                              "prompt_tokens_details": {"cached_tokens": 40}}}}},
                {"kind": "cost_route", "data": {"decision_id": "d1", "decision": {"action": "REUSE_EVIDENCE"},
                                                "evidence_id": "EV-1", "state_hash": "h1"}},
                {"kind": "evidence_reuse", "data": {"omitted_action_id": "A1",
                                                    "omission_basis": "exact_state_fact", "evidence_id": "EV-1"}},
            ]
            result = {"status": "resolved", "patch_ready": True, "model_estimated_cost_usd": 0.001,
                      "local_model_estimated_cost_usd": 0.001, "wall_seconds": 12.5,
                      "evaluation": {"resolved": 1, "identity_valid": True, "infrastructure_valid": True,
                                     "execution_valid": True, "baseline_qualified": True,
                                     "missing": 0, "skipped": 0, "duplicates": 0, "regressed": 0}}
            self._write_session(directory, events, result)
            evidence = native_metrics.read_arm(directory, arm="B5", task_id="t", repeat=1)
            self.assertEqual(evidence.input_tokens, 100)
            self.assertEqual(evidence.output_tokens, 10)
            self.assertEqual(evidence.cached_tokens, 40)
            self.assertEqual(evidence.model_requests, 1)
            self.assertEqual(evidence.omission_count, 1)
            self.assertEqual(evidence.omission_with_evidence, 1)
            self.assertTrue(evidence.repair_gate)

    def test_invalid_evidence_reuse_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "b5"
            events = [
                {"kind": "model_request", "data": {"call_id": "c1", "phase": "repair"}},
                {"kind": "model_response", "data": {"call_id": "c1", "phase": "repair", "response": {
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}}},
                {"kind": "evidence_reuse", "data": {"omitted_action_id": "A1", "evidence_id": "EV-1"}},
            ]
            result = {"status": "resolved", "patch_ready": True, "model_estimated_cost_usd": 0.001,
                      "evaluation": {"resolved": 1}}
            self._write_session(directory, events, result)
            (directory / "session_evidence.json").write_text(json.dumps({"records": [{
                "evidence_id": "EV-1", "h_patch": "h1",
                "source": {"path": "probe_00001_x.json", "sha256": "0" * 64}}]}), encoding="utf-8")
            (directory / "probe_00001_x.json").write_text("{}", encoding="utf-8")
            evidence = native_metrics.read_arm(directory, arm="B5", task_id="t", repeat=1)
            self.assertEqual(evidence.invalid_evidence_reuse, 1)


if __name__ == "__main__":
    unittest.main()
