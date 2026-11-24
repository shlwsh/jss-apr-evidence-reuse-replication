import json
import unittest
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import jsonschema
from src.evaluation_adapter import EvaluationOutcome, build_verdict
from experiments.runner.native_public_validation import compare_public_runs, validate_reproduction_source
from experiments.runner.structured_tests import parse_structured_run, classify_test_execution


def capture(entries, statuses, *, exit_code=0, duplicate=None):
    rows = [{"sink_version": "2", "record_type": "inventory", "tests": entries}]
    rows += [{"sink_version": "2", "record_type": "test", "test_id": key, "status": value}
             for key, value in statuses.items()]
    if duplicate:
        rows.append({"sink_version": "2", "record_type": "test", "test_id": duplicate, "status": "PASSED"})
    rows.append({"sink_version": "2", "record_type": "summary", "reported_tests_run": len(entries)})
    return parse_structured_run("\n".join(json.dumps(row) for row in rows), exit_code=exit_code)


def entry(key, description=None):
    return {"test_id": key, "display_name": key, "short_description": description}


class StructuredTests(unittest.TestCase):
    def test_reproduction_requires_behavior_assertions_and_rejects_source_inspection(self):
        source = 'import unittest\nclass T(unittest.TestCase):\n def test_x(self):\n  self.assertEqual(api.x(),1)\n  self.assertTrue(api.y())\nunittest.main()'
        self.assertTrue(validate_reproduction_source(source))
        self.assertFalse(validate_reproduction_source(source.replace('api.x()', 'open("module.py").read()')))
        self.assertFalse(validate_reproduction_source('print("OK")'))

    def test_public_reproduction_requires_real_baseline_failure(self):
        inv = [entry("new"), entry("old")]
        baseline = capture(inv, {"new": "FAILED", "old": "PASSED"}, exit_code=1)
        candidate = capture(inv, {"new": "PASSED", "old": "PASSED"})
        args = dict(command=["python", "tests.py"], base_commit="a"*40, environment_sha256="b"*64,
                    reproduction_sha256="c"*64)
        self.assertTrue(compare_public_runs(baseline, candidate, **args)["admitted"])
        self.assertFalse(compare_public_runs(candidate, candidate, **args)["admitted"])

    def test_clean_and_invalid_evaluation_verdict_schema(self):
        root = Path(__file__).resolve().parents[2]
        schema = json.loads((root / "experiments/schemas/evaluation_verdict.schema.json").read_text())
        outcome = EvaluationOutcome(task_id="task", run_id="RUN-20261028T000000Z-abcdef", base_commit="a"*40,
            resolved=1, fail_to_pass=("new",), pass_to_pass=("old",), resolved_tests=("new",),
            passed_tests=("new", "old"), regressed_tests=(), evaluator_image_digest="sha256:"+"b"*64,
            evaluated_at="2026-10-28T00:00:00Z", evaluator_version="test", infrastructure_valid=True, patch_applied=True)
        verdict = build_verdict(outcome, agent_image_digest="sha256:"+"c"*64, runtime_sealed_before_evaluate=True)
        jsonschema.validate(verdict, schema)
        for key in ("expected_missing", "expected_skipped", "duplicate_expected", "duplicate_output"):
            damaged = dict(verdict, **{key: ["test"]})
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(damaged, schema)

    def test_real_unittest_nested_runner_and_failed_subtest_parent(self):
        program = '''
from experiments.runner import public_result_sink
import unittest, io
class Inner(unittest.TestCase):
    def test_inner(self): pass
class Outer(unittest.TestCase):
    def test_nested(self):
        unittest.TextTestRunner(stream=io.StringIO()).run(unittest.defaultTestLoader.loadTestsFromTestCase(Inner))
    def test_subtest(self):
        with self.subTest(value=1): self.assertEqual(1, 2)
unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Outer))
'''
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "sink.ndjson"
            env = dict(os.environ, B5_SINK_STRICT="1", B5_RESULT_SINK=str(target))
            result = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True)
            run = parse_structured_run(target.read_text(), exit_code=1)
            self.assertEqual(run.reported_tests_run, 2)
            self.assertEqual(len(run.inventory), 2)
            self.assertFalse(run.reasons, result.stderr)
            self.assertEqual(run.results["__main__.Outer.test_subtest"], "FAILED")

    def test_extra_inventory_skip_is_not_missing_expected(self):
        inv = [entry("new"), entry("old"), entry("extra")]
        base = capture(inv, {"new": "FAILED", "old": "PASSED", "extra": "SKIPPED"}, exit_code=1)
        candidate = capture(inv, {"new": "PASSED", "old": "PASSED", "extra": "SKIPPED"})
        result = classify_test_execution(["new"], ["old"], candidate, base)
        self.assertEqual(result["resolved"], 1)
        self.assertEqual(result["extras"], {"extra": "SKIPPED"})

    def test_same_description_retains_all_canonical_members(self):
        inv = [entry("a", "same"), entry("b", "same")]
        run = capture(inv, {"a": "PASSED", "b": "PASSED"})
        self.assertEqual(classify_test_execution(["same"], [], run)["f2p"], ["a", "b"])
        self.assertEqual(classify_test_execution(["same"], [], run)["resolved"], 1)

    def test_true_duplicate_and_conflict_rejected(self):
        run = capture([entry("a")], {"a": "PASSED"}, duplicate="a")
        self.assertFalse(classify_test_execution(["a"], [], run)["identity_valid"])

    def test_required_skip_and_xfail_not_passed(self):
        for status in ("SKIPPED", "XFAIL", "XPASS", "ERROR"):
            run = capture([entry("a")], {"a": status}, exit_code=int(status in {"XPASS", "ERROR"}))
            self.assertEqual(classify_test_execution(["a"], [], run)["resolved"], 0)

    def test_missing_extra_failure_and_changed_inventory_rejected(self):
        inv = [entry("a"), entry("extra")]
        run = capture(inv, {"a": "PASSED"})
        self.assertTrue(run.reasons)
        run = capture(inv, {"a": "PASSED", "extra": "ERROR"}, exit_code=1)
        self.assertIn("EXTRA_TEST_FAILED_OR_UNKNOWN", classify_test_execution(["a"], [], run)["reason_codes"])

    def test_nonzero_process_with_all_pass_is_invalid(self):
        run = capture([entry("a")], {"a": "PASSED"}, exit_code=1)
        self.assertIn("PROCESS_RESULT_MISMATCH", run.reasons)
