"""辅助模板边界与公开复现脚本篡改必须影响真实准入结果。"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from experiments.runner.native_public_validation import (
    compare_public_runs, install_public_reproduction, reproduction_agent_settings, verify_public_reproduction,
    RepeatedObservationGuard, validate_reproduction_source,
    load_shared_public_reproduction,
)
from experiments.runner.native_execution import write_snapshot
from tests.runner.test_structured_tests import capture, entry


class NativePublicValidationTests(unittest.TestCase):
    def shared_fixture(self, root, *, qualified=True):
        directory = root / "public_fixture"
        directory.mkdir()
        source = ('import unittest\nimport api\nclass T(unittest.TestCase):\n'
                  ' def test_bug(self): self.assertEqual(api.value(),1)\n'
                  ' def test_guard(self): self.assertTrue(api.stable())\nunittest.main()\n')
        baseline, _ = self.runs()
        files = {"result.json": json.dumps({"task_id": "task", "image_id": "image", "operation": "public_reproduction",
            "public_reproduction_qualified": qualified, "agent_runtime_sealed": True, "wall_seconds": 10,
            "public_reproduction_sha256": hashlib.sha256(source.encode()).hexdigest()}),
            "agent_task.json": json.dumps({"base_commit": "base"}),
            "session_summary.json": json.dumps({"estimated_model_cost_usd": .02, "model_requests": 8, "model_responses": 8}),
            "public_reproduction.py": source, "public_reproduction_baseline.ndjson": baseline.raw,
            "public_reproduction_baseline.log": "actual baseline"}
        for name, data in files.items(): (directory / name).write_bytes(data.encode())
        manifest = json.dumps({name: hashlib.sha256(data.encode()).hexdigest() for name, data in files.items()})
        (directory / "artifact_hashes.json").write_bytes(manifest.encode())
        return {"path": str(directory), "sha256": hashlib.sha256(manifest.encode()).hexdigest()}

    def load_shared(self, reference, root, **kwargs):
        return load_shared_public_reproduction(reference, audit_root=root, task_id=kwargs.get("task_id", "task"),
            base_commit="base", image_id="image", issue_text="public issue", expected_import_root="api")

    def test_shared_fixture_has_identical_bytes_and_conserves_physical_cost(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = self.shared_fixture(root)
            first, cost4 = self.load_shared(reference, root)
            second, cost5 = self.load_shared(reference, root)
            self.assertEqual(first["source_sha256"], second["source_sha256"])
            self.assertEqual(cost4["allocated_model_cost_usd"] + cost5["allocated_model_cost_usd"], .02)
            self.assertEqual(first["baseline"].results, second["baseline"].results)
            with self.assertRaisesRegex(ValueError, "identity_invalid"):
                self.load_shared(reference, root, task_id="other-task")
            (Path(reference["path"]) / "public_reproduction.py").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "bytes_changed"):
                self.load_shared(reference, root)

    def test_failed_common_authoring_still_charges_both_arms(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = self.shared_fixture(root, qualified=False)
            artifact, allocation = self.load_shared(reference, root)
            self.assertIsNone(artifact)
            self.assertEqual(allocation["allocated_model_cost_usd"], .01)

    def test_repeated_observation_requires_same_command_output_and_source(self):
        guard = RepeatedObservationGuard(3)
        observation = {"output": "unchanged", "returncode": 0, "timestamp": 1}
        self.assertIsNone(guard.observe("read", observation, "base"))
        self.assertIsNone(guard.observe("read", dict(observation, timestamp=2), "base"))
        self.assertEqual(guard.observe("read", observation, "base")["repetitions"], 3)
        self.assertIsNone(guard.observe("read", observation, "changed-patch"))
        self.assertIsNone(guard.observe("other", observation, "changed-patch"))

    def test_reported_default_cannot_be_pinned_in_global_setup(self):
        source = ('import unittest\nimport api\n'
                  'class T(unittest.TestCase):\n'
                  ' def test_bug(self): self.assertEqual(api.value(),1)\n'
                  ' def test_guard(self): self.assertTrue(api.stable())\n'
                  'unittest.main()\n')
        issue = "Change the default FEATURE_SETTING value."
        self.assertTrue(validate_reproduction_source(source, issue_text=issue))
        for setup in ('api.configure(FEATURE_SETTING=None)\n',
                      'def configure():\n api.configure(FEATURE_SETTING=None)\nconfigure()\n'):
            self.assertFalse(validate_reproduction_source(setup + source, issue_text=issue))
        # 显式配置的 guard 可以放在独立测试中，不冻结全局缺陷测试。
        isolated = source.replace('self.assertTrue(api.stable())',
                                  'api.configure(FEATURE_SETTING=None); self.assertTrue(api.stable())')
        self.assertTrue(validate_reproduction_source(isolated, issue_text=issue))

    def test_failed_snapshot_replacement_keeps_last_complete_file(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "trajectory.json"
            write_snapshot(target, '{"old": true}')
            with patch.object(Path, "replace", side_effect=OSError(22, "simulated write error")):
                with self.assertRaises(OSError):
                    write_snapshot(target, '{"new": true}')
            self.assertEqual(target.read_text(), '{"old": true}')
            self.assertEqual(list(target.parent.glob("*.tmp")), [])
            write_snapshot(target, '{"new": true}')
            self.assertEqual(target.read_text(), '{"new": true}')

    def test_auxiliary_task_does_not_inherit_repair_instructions(self):
        upstream = {"system_template": "native system", "instance_template": "Fix non-test files: {{task}}"}
        settings = reproduction_agent_settings(upstream,
            {"cost_limit": 3, "wall_time_limit_seconds": 1200}, Path("trajectory.json"))
        self.assertEqual(settings["instance_template"], "{{task}}")
        self.assertEqual(settings["system_template"], upstream["system_template"])
        self.assertIn("Fix non-test files", upstream["instance_template"])

    def runs(self):
        inv = [entry("bug"), entry("guard")]
        return (capture(inv, {"bug": "FAILED", "guard": "PASSED"}, exit_code=1),
                capture(inv, {"bug": "PASSED", "guard": "PASSED"}))

    def artifact(self):
        baseline, _ = self.runs()
        source = "test source\n"
        return {"source": source, "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "baseline": baseline, "argv": ["python", "/tmp/p8_public_reproduction.py"]}

    def test_plan_binds_reproduction_bytes(self):
        baseline, candidate = self.runs()
        args = dict(command=["python", "test.py"], base_commit="a"*40, environment_sha256="b"*64)
        first = compare_public_runs(baseline, candidate, reproduction_sha256="c"*64, **args)
        second = compare_public_runs(baseline, candidate, reproduction_sha256="d"*64, **args)
        self.assertTrue(first["admitted"])
        self.assertNotEqual(first["plan"], second["plan"])
        self.assertFalse(compare_public_runs(baseline, candidate, reproduction_sha256="", **args)["admitted"])

    def test_changed_script_is_rejected_before_any_test_execution(self):
        artifact = self.artifact()
        container = Mock()
        container.exec.return_value = Mock(exit_code=0, stdout="f"*64 + "  script.py\n")
        with patch("experiments.runner.native_public_validation.run_structured_tests") as execute:
            result = verify_public_reproduction(artifact=artifact, container=container, base_commit="a"*40,
                environment_sha256="b"*64, timeout=10, output_dir=Path("unused"), emit=Mock())
        execute.assert_not_called()
        self.assertFalse(result["admitted"])
        self.assertIn("public_reproduction_bytes_changed", result["reason_codes"])

    def test_script_rewriting_itself_cannot_supply_valid_pass(self):
        artifact = self.artifact()
        _, candidate = self.runs()
        container = Mock()
        container.worktree_hash.return_value = "unchanged-repair"
        with tempfile.TemporaryDirectory() as temp, \
                patch("experiments.runner.native_public_validation.reproduction_sha256",
                      side_effect=[artifact["source_sha256"], "f"*64]), \
                patch("experiments.runner.native_public_validation.run_structured_tests", return_value=candidate):
            result = verify_public_reproduction(artifact=artifact, container=container, base_commit="a"*40,
                environment_sha256="b"*64, timeout=10, output_dir=Path(temp), emit=Mock())
        self.assertFalse(result["admitted"])
        self.assertIn("public_reproduction_bytes_changed", result["reason_codes"])

    def test_transfer_requires_exact_script_bytes(self):
        artifact = self.artifact()
        container = Mock()
        container.exec.return_value = Mock(exit_code=0, stdout="f"*64 + "  script.py\n")
        with self.assertRaisesRegex(RuntimeError, "transfer_integrity_failed"):
            install_public_reproduction(artifact, container)
