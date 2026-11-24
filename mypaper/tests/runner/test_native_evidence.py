import json
from pathlib import Path
import tempfile
import unittest

from experiments.runner.native_evidence import NativeEvidenceManager


ROOT = Path(__file__).resolve().parents[2]


class _Container:
    def __init__(self):
        self.patch = "a" * 64
        self.env = "b" * 64
        self._env_hash = self.env

    def worktree_hash(self):
        return self.patch

    def env_hash(self):
        return self.env


class NativeEvidenceTests(unittest.TestCase):
    def test_zero_exit_without_structured_test_evidence_is_not_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            manager = NativeEvidenceManager(session_id="session", task_id="task", base_commit="c"*40,
                container=_Container(), evidence_schema_path=ROOT / "experiments/schemas/evidence_record.schema.json",
                output_dir=Path(temp))
            before = manager.capture()
            record = manager.record(probe_id="p", fact_key="test_result", expected_parser="django_tests_v1",
                command=["python", "tests.py"], scope="package:x", exit_code=0, stdout="OK", stderr="",
                before=before, after=before, arm="B5")
            self.assertEqual(record["status"], "COLLECT_FAIL")

    def test_record_reuses_only_same_state_and_preserves_raw_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            container = _Container()
            manager = NativeEvidenceManager(session_id="session", task_id="task", base_commit="c" * 40,
                container=container, evidence_schema_path=ROOT / "experiments/schemas/evidence_record.schema.json", output_dir=root)
            before = manager.capture()
            record = manager.record(probe_id="P1", fact_key="syntax_ok", expected_parser="compileall_v1",
                command=["python", "-m", "compileall", "-q", "x.py"], scope="package:/testbed", exit_code=0,
                stdout="", stderr="", before=before, after=manager.capture(), arm="B4")
            self.assertTrue((root / record["source"]["path"]).is_file())
            self.assertEqual(manager.reusable(fact_key="syntax_ok", command=record["command"],
                             scope="package:/testbed", snapshot=manager.capture())["evidence_id"], record["evidence_id"])
            container.patch = "d" * 64
            self.assertIsNone(manager.reusable(fact_key="syntax_ok", command=record["command"],
                              scope="package:/testbed", snapshot=manager.capture()))

    def test_conflicts_are_scoped_to_same_execution_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            container = _Container()
            manager = NativeEvidenceManager(session_id="session", task_id="task", base_commit="c" * 40,
                container=container, evidence_schema_path=ROOT / "experiments/schemas/evidence_record.schema.json", output_dir=root)
            before = manager.capture()
            command = ["python", "-m", "compileall", "-q", "x.py"]
            manager.record(probe_id="P1", fact_key="syntax_ok", expected_parser="compileall_v1", command=command,
                scope="package:/testbed", exit_code=0, stdout="", stderr="", before=before, after=manager.capture(), arm="B4")
            manager.record(probe_id="P1", fact_key="syntax_ok", expected_parser="compileall_v1", command=command,
                scope="package:/testbed", exit_code=1, stdout="", stderr="", before=before, after=manager.capture(), arm="B4")
            self.assertEqual(len(manager.conflicts(command=command, scope="package:/testbed", snapshot=manager.capture())), 2)
