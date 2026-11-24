import json
from pathlib import Path
import tempfile
import unittest

from experiments.runner.native_profile import NativeProfileManager
from experiments.runner.native_router import NativeRouter
from experiments.runner.native_supervisor import NativeSupervisor
from experiments.runner.native_execution import _candidate_paths_allowed


ROOT = Path(__file__).resolve().parents[2]


class NativeSupervisorRouterTests(unittest.TestCase):
    def test_early_submit_candidate_boundary_excludes_test_and_build_files(self):
        self.assertTrue(_candidate_paths_allowed(["django/db/models/base.py"]))
        self.assertFalse(_candidate_paths_allowed(["tests/test_models.py"]))
        self.assertFalse(_candidate_paths_allowed(["setup.py"]))
    def test_supervisor_settles_terminal_actions(self):
        manager = NativeProfileManager(profile_path=ROOT / "profiles/django.yaml", repo="django/django", task_id="django__django-11211")
        probes = manager.executable({}, changed_files=["django/a.py"], terminal_only=True)
        supervisor = NativeSupervisor("django__django-11211")
        action = supervisor.schedule_terminal(probes)[0]
        supervisor.settle(probes[0].probe_id, evidence_id="EV-20261028T000000Z-00001", passed=True)
        self.assertTrue(supervisor.succeeded())
        self.assertEqual(action.action_id, "ACT-00001")

    def test_router_uses_measured_document_and_unmeasured_document_falls_back(self):
        manager = NativeProfileManager(profile_path=ROOT / "profiles/django.yaml", repo="django/django", task_id="django__django-11211")
        probe = manager.executable({}, changed_files=["django/a.py"], terminal_only=True)
        with tempfile.TemporaryDirectory() as temp:
            stats = Path(temp) / "stats.json"
            stats.write_text(json.dumps({"status": "measured", "probes": [{"probe_id": "DJ-P02", "p": 0.9, "se": 0.01,
                "n": 20, "derived_from": [{"split": "train"}]}]}), encoding="utf-8")
            decision = NativeRouter(stats_path=stats, c_llm_usd=1.0).decide(probe, budget_remaining_usd=1.0)
            self.assertEqual(decision["decision"]["action"], "RUN_PROBE")
            stats.write_text(json.dumps({"status": "unmeasured", "probes": []}), encoding="utf-8")
            fallback = NativeRouter(stats_path=stats, c_llm_usd=1.0).decide(probe, budget_remaining_usd=1.0)
            self.assertEqual(fallback["decision"]["action"], "CALL_LLM_OR_BLOCK")
