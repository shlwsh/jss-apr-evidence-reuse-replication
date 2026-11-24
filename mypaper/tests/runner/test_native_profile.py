from pathlib import Path
import unittest

from experiments.runner.native_profile import NativeProfileManager


ROOT = Path(__file__).resolve().parents[2]


class NativeProfileTests(unittest.TestCase):
    def test_django_profile_has_renderable_terminal_syntax_probe(self):
        manager = NativeProfileManager(profile_path=ROOT / "profiles/django.yaml", repo="django/django", task_id="django__django-11211")
        all_probes = manager.executable({"module": "prefetch_related", "test_class": "Tests", "test_name": "test_case"}, changed_files=["django/a.py"])
        self.assertTrue({"DJ-P01", "DJ-P02", "DJ-P03", "DJ-P04"}.issubset({probe.probe_id for probe in all_probes}))
        terminal = manager.executable({}, changed_files=["django/a.py"], terminal_only=True)
        self.assertEqual(len(terminal), 1)
        self.assertEqual(list(terminal[0].argv), ["python", "-m", "compileall", "-q", "django/a.py"])
        self.assertNotIn("bash", terminal[0].argv)

    def test_public_test_context_is_profile_derived(self):
        manager = NativeProfileManager(profile_path=ROOT / "profiles/django.yaml", repo="django/django", task_id="django__django-11211")
        self.assertEqual(manager.public_test_context(["django/contrib/contenttypes/fields.py"]), {"module": "prefetch_related"})
        self.assertIsNone(manager.public_test_context(["django/utils/html.py"]))

    def test_public_plan_discovers_imports_and_keeps_all_labels(self):
        manager = NativeProfileManager(profile_path=ROOT / "profiles/django.yaml", repo="django/django", task_id="any")
        plan = manager.discover_public_plan(["django/utils/html.py", "django/other.py"], "", {
            "tests/utils_tests/test_html.py": "from django.utils.html import escape",
            "tests/forms_tests/test_forms.py": "import django.utils.html",
            "tests/irrelevant/test_x.py": "import os"})
        self.assertEqual(plan["labels"], ["forms_tests", "utils_tests"])
        self.assertEqual(plan["uncovered_paths"], ["django/other.py"])

    def test_declared_obligation_probes_target_discovered_modules_only(self):
        manager = NativeProfileManager(profile_path=ROOT / "profiles/django.yaml", repo="django/django", task_id="django__django-11211")
        empty = manager.declared_obligation_probes({"changed_files": ["django/utils/html.py"], "public_plan": {"labels": []}})
        self.assertEqual(empty, [])
        probes = manager.declared_obligation_probes({"changed_files": ["django/utils/html.py"], "public_plan": {"labels": ["utils_tests", "forms_tests"]}})
        p04 = [probe for probe in probes if probe.probe_id == "DJ-P04"]
        self.assertEqual(len(p04), 1)
        self.assertEqual(list(p04[0].argv), [
            "python", "tests/runtests.py", "forms_tests",
            "--settings=test_sqlite", "--parallel", "4", "--verbosity", "1",
        ])

    def test_build_route_context_payload_always_returns_dict(self):
        from experiments.runner.native_execution import _build_route_context_payload
        manager = NativeProfileManager(profile_path=ROOT / "profiles/django.yaml", repo="django/django", task_id="django__django-11211")
        inventory = {"tests/utils_tests/test_html.py": "from django.utils.html import escape"}
        ctx_no_repro, _ = _build_route_context_payload(
            profile_manager=manager, pyfiles=["django/utils/html.py"], issue_text="",
            public_inventory=inventory, snapshot_h_patch="a" * 64,
            reproduction_artifact=None, early_submit=True, reproduction_checks=set())
        self.assertIsInstance(ctx_no_repro, dict)
        self.assertEqual(ctx_no_repro["changed_files"], ["django/utils/html.py"])
        self.assertFalse(ctx_no_repro["required_public_check"])

        ctx_repro, _ = _build_route_context_payload(
            profile_manager=manager, pyfiles=["django/utils/html.py"], issue_text="",
            public_inventory=inventory, snapshot_h_patch="b" * 64,
            reproduction_artifact={"source": "from django.utils.html import escape"},
            early_submit=True, reproduction_checks=set())
        self.assertIsInstance(ctx_repro, dict)
        self.assertTrue(ctx_repro["required_obligations_complete"])
        self.assertTrue(ctx_repro["required_public_check"])
        self.assertEqual(ctx_repro["required_obligation_probe_ids"], ["DJ-P03", "DJ-P04"])
