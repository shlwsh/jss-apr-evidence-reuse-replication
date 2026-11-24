from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

from experiments.scripts.derive_probe_stats import ProbeObservation, ProbeStatsError, derive_probe_stats
from experiments.runner.native_supervisor import NativeSupervisor
from experiments.runner.native_evidence import EvidenceSnapshot
from src.cost_router import load_probe_stats_from_document


class NativeProbeStatsTests(unittest.TestCase):
    def test_all_success_small_sample_is_not_certain_and_duplicates_are_removed(self):
        row = ProbeObservation("p", "train", "task-a", True, False, True, "source", "a"*64, "d1", "s", "act")
        other = replace(row, task_key="task-b", decision_id="d2")
        doc = derive_probe_stats([row, row, other], {"minimum_n": 2})
        probe = doc["probes"][0]
        self.assertEqual((probe["n_decisions"], probe["n_tasks"]), (2, 2))
        self.assertGreater(probe["p_lower_bound"], 0)
        self.assertLess(probe["p_lower_bound"], 1)
        self.assertEqual(load_probe_stats_from_document(doc)["p"].p_lower, probe["p_lower_bound"])
        with self.assertRaises(ProbeStatsError):
            derive_probe_stats([row, replace(row, avoided_llm_action=False)], {"minimum_n": 2})

    def test_exposed_and_unmeasured_observations_do_not_fit(self):
        row = ProbeObservation("p", "train", "task", True, True, True, "source", "a"*64)
        doc = derive_probe_stats([row, replace(row, exposed=False, avoided_llm_action=None)], {"minimum_n": 2})
        self.assertEqual(doc["status"], "unmeasured")

    def test_supervisor_rebinds_patch_environment_and_command(self):
        snapshot = EvidenceSnapshot("task", "a"*40, "b"*64, "c"*64, "now")
        probe = SimpleNamespace(probe_id="p", argv=("python", "x.py"), scope="package:x")
        supervisor = NativeSupervisor("task")
        old = supervisor.schedule_terminal([probe], snapshot, "plan")[0]
        supervisor.settle(old.action_id, evidence_id="ev", passed=True)
        self.assertTrue(supervisor.succeeded([old.action_id], snapshot))
        newer = replace(snapshot, h_patch="d"*64)
        self.assertFalse(supervisor.succeeded([old.action_id], newer))
        action = supervisor.schedule_terminal([probe], newer, "plan")[0]
        self.assertNotEqual(action.action_id, old.action_id)
        supervisor.settle(action.action_id, evidence_id="fail", passed=False)
        third = supervisor.schedule_terminal([probe], replace(newer, h_env="e"*64), "plan")[0]
        self.assertNotEqual(third.action_id, action.action_id)
