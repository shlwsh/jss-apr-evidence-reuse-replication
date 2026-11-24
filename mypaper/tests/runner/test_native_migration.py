"""原生入口唯一性、配对隔离和保留的证据契约回归。"""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jsonschema

from experiments.runner import native_pair
from experiments.runner.arms import arm_config
from experiments.runner.execution_config import ExecutionConfigError, validate_source_context_budget
from src.evidence_store import build_evidence
from src.rule_engine import _c_environment_failure


ROOT = Path(__file__).resolve().parents[2]


class NativeMigrationTests(unittest.TestCase):
    def test_public_fixture_precedes_both_repairs_and_never_reads_b4_output(self):
        b4 = {"features": {"arm": "B4", "evidence_check": True, "cost_router": False, "public_reproduction": True}}
        b5 = {"features": {"arm": "B5", "evidence_check": True, "cost_router": True, "public_reproduction": True}}
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            output = workspace / "docs-md/audit-evidence/pair"
            def execute(path, target, **kwargs):
                if kwargs.get("operation") == "public_reproduction":
                    target.mkdir()
                    (target / "artifact_hashes.json").write_text("{}")
                    return {"status": "public_reproduction_ready", "agent_model_calls": 8,
                            "model_estimated_cost_usd": .02, "wall_seconds": 10}
                return {"patch_ready": True, "status": "resolved", "patch": "arm-private"}
            with patch.object(native_pair, "WORKSPACE", workspace), patch.object(
                    native_pair, "load_config", side_effect=[b4, b5]), patch.object(
                    native_pair, "run", side_effect=execute) as runner:
                result = native_pair.run_pair(Path("b4.yaml"), Path("b5.yaml"), output)
            self.assertEqual(runner.call_args_list[0].kwargs["operation"], "public_reproduction")
            references = [call.kwargs["shared_public_reproduction"] for call in runner.call_args_list[1:]]
            self.assertEqual(references[0], references[1])
            self.assertEqual(Path(references[0]["path"]).name, "public_fixture")
            self.assertEqual(result["public_fixture"]["model_cost_usd"], .02)

    def test_no_legacy_generator_files_or_imports_remain(self):
        removed = {"agent_loop", "mini_swe_bridge", "mini_swe_loop", "diag_real_django_b5_engineering",
                   "diag_mini_paired", "diag_deepseek_mini_generation", "run_synthetic_b5_poc",
                   "run_synthetic_b5_poc_with_modelkey", "run_real_django_b5_diag_with_modelkey"}
        for directory in (ROOT / "experiments/runner", ROOT / "scripts"):
            for path in directory.glob("*.py"):
                self.assertNotIn(path.stem, removed)
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                    names = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                             else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
                    for name in names:
                        self.assertFalse(removed.intersection(name.split(".")), str(path))

    def test_b4_failure_does_not_start_b5(self):
        common = {"backend": "mini-swe-agent-native"}
        b4 = common | {"features": {"arm": "B4", "evidence_check": False, "cost_router": False}}
        b5 = common | {"features": {"arm": "B5", "evidence_check": False, "cost_router": False}}
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            output = workspace / "docs-md/audit-evidence/pair"
            with patch.object(native_pair, "WORKSPACE", workspace), patch.object(
                    native_pair, "load_config", side_effect=[b4, b5]), patch.object(
                    native_pair, "run", return_value={"patch_ready": False, "status": "completed_not_resolved"}) as runner:
                result = native_pair.run_pair(Path("b4.yaml"), Path("b5.yaml"), output)
            self.assertEqual(runner.call_count, 1)
            self.assertEqual(result["b5_status"], "not_started")

    def test_pair_does_not_pass_b4_artifacts_to_b5(self):
        b4 = {"features": {"arm": "B4", "evidence_check": True, "cost_router": False}}
        b5 = {"features": {"arm": "B5", "evidence_check": True, "cost_router": True}}
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            output = workspace / "docs-md/audit-evidence/pair"
            with patch.object(native_pair, "WORKSPACE", workspace), patch.object(
                    native_pair, "load_config", side_effect=[b4, b5]), patch.object(
                    native_pair, "run", side_effect=[{"patch_ready": True, "status": "resolved", "patch": "private-b4"},
                                                    {"patch_ready": True, "status": "resolved"}]) as runner:
                result = native_pair.run_pair(Path("b4.yaml"), Path("b5.yaml"), output)
            self.assertTrue(result["b5_patch_ready"])
            self.assertEqual(runner.call_args.args, (Path("b5.yaml"), output.resolve() / "b5"))

    def test_exploratory_task_override_is_forwarded_to_isolated_arms(self):
        b4 = {"features": {"arm": "B4", "evidence_check": True, "cost_router": False}}
        b5 = {"features": {"arm": "B5", "evidence_check": True, "cost_router": True}}
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            output = workspace / "docs-md/audit-evidence/pair"
            with patch.object(native_pair, "WORKSPACE", workspace), patch.object(
                    native_pair, "load_config", side_effect=[b4, b5]), patch.object(
                    native_pair, "run", side_effect=[{"patch_ready": True, "status": "resolved"},
                                                        {"patch_ready": True, "status": "resolved"}]) as runner:
                native_pair.run_pair(Path("b4.yaml"), Path("b5.yaml"), output, task_id="django__django-10554")
            self.assertEqual(runner.call_args_list[0].kwargs["task_id"], "django__django-10554")
            self.assertEqual(runner.call_args_list[1].kwargs["task_id"], "django__django-10554")

    def test_research_arm_difference_is_only_cost_router(self):
        b4, b5 = arm_config("B4").to_dict(), arm_config("B5").to_dict()
        for key in ("arm", "label", "use_cost_router", "notes"):
            b4.pop(key); b5.pop(key)
        self.assertEqual(b4, b5)

    def test_context_budget_still_rejects_incomplete_windows(self):
        with self.assertRaises(ExecutionConfigError):
            validate_source_context_budget({"window_max_chars": 24000, "source_context_max_chars": 16000})

    def test_public_environment_failure_requires_attribution(self):
        evidence = {"evidence_kind": "public_test", "status": "COLLECT_FAIL"}
        self.assertFalse(_c_environment_failure({"latest_evidence": evidence}))
        evidence["failure_domain"] = "environment_import_failure"
        self.assertTrue(_c_environment_failure({"latest_evidence": evidence}))

    def test_partial_public_test_counts_are_preserved(self):
        record = build_evidence(
            evidence_id="EV-20261027T000000Z-00000", task_id="dev-task", base_commit="a" * 40,
            h_patch="b" * 64, h_env="c" * 64, command=["python", "tests.py"], scope="package:public",
            exit_code=1, status="ASSERT_FAIL", executed_at="2026-10-27T00:00:00Z",
            source={"kind": "structured_stdout", "path": "raw/log", "sha256": "d" * 64},
            valid_until={"h_patch": "b" * 64, "h_env": "c" * 64}, evidence_kind="public_test",
            tests_collected=2, tests_expected=2, tests_observed=1, failure_domain="patch_induced_import_failure")
        schema = json.loads((ROOT / "experiments/schemas/evidence_record.schema.json").read_text(encoding="utf-8"))
        jsonschema.validate(record, schema)
        self.assertEqual((record["tests_expected"], record["tests_observed"]), (2, 1))
