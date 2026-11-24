"""R10/T49: first execution then same-action reuse must not double-count as executed."""

from __future__ import annotations

import unittest

from experiments.scripts.audit_route_event_coverage import _bind_pre_model, _bind_terminal


def _event(kind: str, **data):
    return {"kind": kind, "data": data}


class RouteEventExecutionReuseTests(unittest.TestCase):
    def test_pre_model_first_execute_then_reuse_same_action(self):
        events = [
            _event(
                "cost_route",
                decision_id="d1",
                phase="pre_model",
                decision={"action": "RUN_PROBE", "chosen_probe": "SY-P02"},
            ),
            _event("probe_executed", probe_id="SY-P02", evidence_id="EV-1", status="PASS"),
            _event("route_effect", decision_id="d1", action_ids=["ACT-1"], evidence_ids=["EV-1"]),
            _event(
                "cost_route",
                decision_id="d2",
                phase="pre_model",
                decision={"action": "RUN_PROBE", "chosen_probe": "SY-P02"},
            ),
            _event("evidence_reuse", probe_id="SY-P02", evidence_id="EV-1"),
            _event("route_effect", decision_id="d2", action_ids=["ACT-1"], evidence_ids=["EV-1"]),
        ]
        self.assertEqual(_bind_pre_model(events, 0, "d1", "SY-P02"), "executed")
        self.assertEqual(_bind_pre_model(events, 3, "d2", "SY-P02"), "reused")

    def test_pre_model_missing_effect_is_unknown(self):
        events = [
            _event(
                "cost_route",
                decision_id="d1",
                phase="pre_model",
                decision={"action": "RUN_PROBE", "chosen_probe": "DJ-P02"},
            ),
            _event("probe_executed", probe_id="DJ-P02"),
        ]
        self.assertEqual(_bind_pre_model(events, 0, "d1", "DJ-P02"), "unknown")

    def test_pre_model_mismatched_evidence_id_is_unknown(self):
        events = [
            _event(
                "cost_route",
                decision_id="d1",
                phase="pre_model",
                decision={"action": "RUN_PROBE", "chosen_probe": "SY-P02"},
            ),
            _event("probe_executed", probe_id="SY-P02", evidence_id="EV-OTHER"),
            _event("route_effect", decision_id="d1", action_ids=["ACT-1"], evidence_ids=["EV-1"]),
        ]
        self.assertEqual(_bind_pre_model(events, 0, "d1", "SY-P02"), "unknown")

    def test_terminal_reuse_batch(self):
        events = [
            _event("probe_executed", probe_id="DJ-P02"),
            _event("evidence_reuse", probe_id="DJ-P02"),
            _event(
                "cost_route",
                decision_id="t1",
                phase="terminal_verification",
                decision={"action": "RUN_PROBE", "chosen_probe": "DJ-P02"},
            ),
        ]
        self.assertEqual(_bind_terminal(events, 2, "DJ-P02"), "mixed")


if __name__ == "__main__":
    unittest.main()
