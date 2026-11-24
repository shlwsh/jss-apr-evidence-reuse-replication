import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_native_three_task_pilot import _repair_gate, _route_stats


class NativeThreeTaskPilotTests(unittest.TestCase):
    def test_repair_gate_requires_complete_independent_evaluation(self):
        base = {"patch_ready": True, "evaluation": {"resolved": 1, "infrastructure_valid": True,
            "missing": 0, "skipped": 0, "duplicates": 0, "regressed": 0,
            "execution_valid": True, "identity_valid": True, "baseline_qualified": True}}
        self.assertTrue(_repair_gate(base))
        base["evaluation"]["missing"] = 1
        self.assertFalse(_repair_gate(base))

    def test_route_stats_distinguishes_probe_and_model_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.jsonl"
            events = [
                {"kind": "cost_route", "data": {"decision": {"action": "RUN_PROBE"}}},
                {"kind": "cost_route", "data": {"decision": {"action": "CALL_LLM_OR_BLOCK"}}},
                {"kind": "model_request", "data": {}}, {"kind": "probe_executed", "data": {}},
            ]
            path.write_text("\n".join(json.dumps(item) for item in events), encoding="utf-8")
            result = _route_stats(path)
            self.assertEqual((result["run_probe"], result["call_llm_or_block"], result["model_requests"], result["probe_executed"]), (1, 1, 1, 1))
