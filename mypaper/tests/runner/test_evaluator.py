"""评测完整性回归：测试集覆盖不完整时绝不产生 resolved=1。"""

from __future__ import annotations

import hashlib
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.runner import evaluator
from src.evaluation_adapter import EvaluationOutcome, build_verdict


class _Command:
    def __init__(self, stdout: str = "", exit_code: int = 0, timed_out: bool = False):
        self.stdout = stdout
        self.stderr = ""
        self.exit_code = exit_code
        self.timed_out = timed_out

    def truncated(self, _limit: int) -> str:
        return self.stdout[:_limit]


class _Container:
    def __init__(self, output: str, patch_exit: int = 0, test_exit: int = 0):
        self.output = output
        self.patch_exit = patch_exit
        self.test_exit = test_exit
        self.removed = False

    def apply_patch(self, _patch: str, timeout: int):
        return _Command("apply failed" if self.patch_exit else "", self.patch_exit)

    def exec(self, _command: str, timeout: int):
        return _Command(self.output, exit_code=self.test_exit)

    def remove(self):
        self.removed = True


class EvaluatorCompletenessTests(unittest.TestCase):
    def evaluate(
        self, output: str, *, patch_exit: int = 0, test_exit: int = 0,
        fail_to_pass=None, pass_to_pass=None,
    ):
        container = _Container(output, patch_exit, test_exit)
        image = evaluator.EvaluatorImage(
            tag="evaluator:test",
            image_id="sha256:" + "a" * 64,
            base_image_ref="base@sha256:" + "b" * 64,
            base_digest="sha256:" + "b" * 64,
            dockerfile="FROM base",
            test_patch_sha256="c" * 64,
        )
        with patch.object(evaluator.Container, "start", return_value=container):
            result = evaluator.run_evaluation(
                evaluator_image=image,
                test_command="python -m unittest -v",
                model_patch="diff --git a/a b/a",
                fail_to_pass=(
                    ["test_new (app.tests.NewTests)"]
                    if fail_to_pass is None else fail_to_pass
                ),
                pass_to_pass=(
                    ["test_old (app.tests.OldTests)"]
                    if pass_to_pass is None else pass_to_pass
                ),
                instance_id="example-1",
                run_id="RUN-test",
            )
        self.assertTrue(container.removed)
        return result

    @staticmethod
    def log(*lines: str) -> str:
        return "\n".join([*lines, "Ran 2 tests in 0.1s", "OK"])

    def test_no_candidate_is_not_sent_to_evaluator(self):
        image = evaluator.EvaluatorImage(
            tag="evaluator:test",
            image_id="sha256:" + "a" * 64,
            base_image_ref="base@sha256:" + "b" * 64,
            base_digest="sha256:" + "b" * 64,
            dockerfile="FROM base",
            test_patch_sha256="c" * 64,
        )
        with patch.object(evaluator.Container, "start") as start:
            with self.assertRaisesRegex(
                    evaluator.EvaluatorError, "NOT_EVALUATED_NO_CANDIDATE"):
                evaluator.run_evaluation(
                    evaluator_image=image,
                    test_command="python -m unittest",
                    model_patch="",
                    fail_to_pass=(),
                    pass_to_pass=(),
                    instance_id="example-1",
                    run_id="ENG-B5-NO-CANDIDATE",
                    require_candidate=True,
                )
        start.assert_not_called()

    def test_baseline_evaluation_may_run_without_a_candidate_patch(self):
        container = _Container(self.log(
            "test_new (app.tests.NewTests) ... ok",
            "test_old (app.tests.OldTests) ... ok",
        ))
        image = evaluator.EvaluatorImage(
            tag="evaluator:test",
            image_id="sha256:" + "a" * 64,
            base_image_ref="base@sha256:" + "b" * 64,
            base_digest="sha256:" + "b" * 64,
            dockerfile="FROM base",
            test_patch_sha256="c" * 64,
        )
        with patch.object(evaluator.Container, "start", return_value=container):
            result = evaluator.run_evaluation(
                evaluator_image=image,
                test_command="python -m unittest",
                model_patch="",
                fail_to_pass=["test_new (app.tests.NewTests)"],
                pass_to_pass=["test_old (app.tests.OldTests)"],
                instance_id="example-1",
                run_id="ENG-B5-BASELINE",
            )
        self.assertTrue(result.outcome.infrastructure_valid)
        self.assertEqual(result.outcome.resolved, 1)

    def test_complete_f2p_and_p2p_pass_resolves(self):
        result = self.evaluate(self.log(
            "test_new (app.tests.NewTests) ... ok",
            "test_old (app.tests.OldTests) ... ok",
        ))
        self.assertEqual(result.outcome.resolved, 1)
        self.assertEqual(set(result.outcome.passed_tests), set(result.outcome.fail_to_pass + result.outcome.pass_to_pass))

    def test_description_only_django_rows_match_exact_expected_ids(self):
        result = self.evaluate(
            self.log("new behavior ... ok", "existing behavior ... ok"),
            fail_to_pass=["new behavior"],
            pass_to_pass=["existing behavior"],
        )
        self.assertEqual(result.outcome.resolved, 1)

    def test_description_only_unexpected_rows_and_duplicates_fail_closed(self):
        complete = self.log("new behavior ... ok", "existing behavior ... ok")
        extra = self.evaluate(
            complete + "\nunregistered behavior ... ok",
            fail_to_pass=["new behavior"],
            pass_to_pass=["existing behavior"],
        )
        self.assertEqual(extra.outcome.resolved, 0)

        duplicate = self.evaluate(
            self.log("new behavior ... ok", "new behavior ... ok", "existing behavior ... ok"),
            fail_to_pass=["new behavior"],
            pass_to_pass=["existing behavior"],
        )
        self.assertEqual(duplicate.outcome.resolved, 0)

    def test_missing_f2p_does_not_resolve(self):
        result = self.evaluate(self.log("test_old (app.tests.OldTests) ... ok"))
        self.assertEqual(result.outcome.resolved, 0)

    def test_missing_p2p_does_not_resolve(self):
        result = self.evaluate(self.log("test_new (app.tests.NewTests) ... ok"))
        self.assertEqual(result.outcome.resolved, 0)

    def test_skipped_or_xfailed_required_test_does_not_resolve(self):
        for status in ("skipped 'not available'", "expected failure"):
            with self.subTest(status=status):
                result = self.evaluate(self.log(
                    f"test_new (app.tests.NewTests) ... {status}",
                    "test_old (app.tests.OldTests) ... ok",
                ))
                self.assertEqual(result.outcome.resolved, 0)

    def test_duplicate_output_name_does_not_resolve(self):
        result = self.evaluate(self.log(
            "test_new (app.tests.NewTests) ... ok",
            "test_new (app.tests.NewTests) ... ok",
            "test_old (app.tests.OldTests) ... ok",
        ))
        self.assertEqual(result.outcome.resolved, 0)

    def test_zero_collected_tests_is_infrastructure_invalid(self):
        result = self.evaluate("Ran 0 tests in 0.0s\nOK")
        self.assertEqual(result.outcome.resolved, 0)
        self.assertFalse(result.outcome.infrastructure_valid)

    def test_expected_baseline_failure_with_complete_summary_is_infrastructure_valid(self):
        result = self.evaluate(
            "test_new (app.tests.NewTests) ... FAIL\n"
            "test_old (app.tests.OldTests) ... ok\n"
            "Ran 2 tests in 0.1s\nFAILED (failures=1)",
            test_exit=1,
        )

        self.assertFalse(result.outcome.resolved)
        self.assertTrue(result.outcome.infrastructure_valid)

    def test_missing_summary_remains_infrastructure_invalid(self):
        result = self.evaluate(
            "test_old (app.tests.OldTests) ... ok",
            test_exit=1,
        )

        self.assertFalse(result.outcome.resolved)
        self.assertFalse(result.outcome.infrastructure_valid)
        self.assertIn("摘要行", result.infra_reason)

    def test_patch_application_failure_is_infrastructure_invalid(self):
        result = self.evaluate(self.log(
            "test_new (app.tests.NewTests) ... ok",
            "test_old (app.tests.OldTests) ... ok",
        ), patch_exit=1)
        self.assertEqual(result.outcome.resolved, 0)
        self.assertFalse(result.outcome.infrastructure_valid)

    def test_adapter_rechecks_p2p_coverage(self):
        outcome = EvaluationOutcome(
            task_id="example-1", run_id="RUN-test", base_commit="",
            resolved=1, fail_to_pass=("f2p",), pass_to_pass=("p2p",),
            resolved_tests=("f2p",), passed_tests=("f2p",),
            regressed_tests=(), evaluator_image_digest="sha256:" + "a" * 64,
            evaluated_at="2026-10-24T00:00:00Z", evaluator_version="test",
            infrastructure_valid=True, patch_applied=True,
        )
        verdict = build_verdict(
            outcome, agent_image_digest="sha256:" + "b" * 64,
            runtime_sealed_before_evaluate=True,
        )
        self.assertEqual(verdict["resolved"], 0)


class EvaluatorImageBuildTests(unittest.TestCase):
    def test_build_preserves_hidden_test_patch_bytes(self):
        patch_text = (
            "diff --git a/tests/example.py b/tests/example.py\n"
            "index 1111111..2222222 100644\n"
            "--- a/tests/example.py\n"
            "+++ b/tests/example.py\n"
            "@@ -1 +1,2 @@\n"
            "-old\n"
            "+new\n"
        )
        expected = patch_text.encode("utf-8")
        observed_context = []

        def fake_run(args, **kwargs):
            if args[:2] == ["docker", "build"]:
                context = Path(kwargs["cwd"])
                observed_context.append(context)
                self.assertEqual((context / "test_patch.diff").read_bytes(), expected)
                self.assertIn("--network=none", args)
                return subprocess.CompletedProcess(args, 0, "build ok", "")
            if args[:3] == ["docker", "image", "inspect"]:
                return subprocess.CompletedProcess(args, 0, "sha256:" + "a" * 64, "")
            self.fail("unexpected subprocess call: {}".format(args))

        with patch.object(evaluator.subprocess, "run", side_effect=fake_run):
            result = evaluator.build_evaluator_image(
                base_image_ref="base@sha256:" + "b" * 64,
                base_digest="sha256:" + "b" * 64,
                test_patch=patch_text,
                tag="evaluator:bytes-test",
            )

        self.assertEqual(result.test_patch_sha256, hashlib.sha256(expected).hexdigest())
        self.assertEqual(len(observed_context), 1)
        self.assertFalse(observed_context[0].exists())

    def test_build_failure_does_not_echo_hidden_test_context(self):
        hidden_context = "SENSITIVE_HIDDEN_TEST_CONTEXT"

        with patch.object(
            evaluator.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(
                ["docker", "build"], 1, "", hidden_context,
            ),
        ):
            with self.assertRaises(evaluator.EvaluatorError) as caught:
                evaluator.build_evaluator_image(
                    base_image_ref="base@sha256:" + "b" * 64,
                    base_digest="sha256:" + "b" * 64,
                    test_patch="diff --git a/tests/x.py b/tests/x.py\n",
                    tag="evaluator:error-redaction-test",
                )

        self.assertNotIn(hidden_context, str(caught.exception))

    def test_build_materializes_exact_shallow_source_before_hidden_patch(self):
        base_commit = "e7fd69d051eaa67cb17f172a39b57253e9cb831a"
        patch_text = "diff --git a/tests/example.py b/tests/example.py\n"

        def fake_run(args, **kwargs):
            if args[:2] == ["docker", "build"]:
                dockerfile = (Path(kwargs["cwd"]) / "Dockerfile").read_text()
                self.assertIn("fetch --depth=1 /testbed {}".format(base_commit), dockerfile)
                self.assertLess(dockerfile.index("checkout --detach"), dockerfile.index("COPY test_patch.diff"))
                self.assertIn("--network=none", args)
                return subprocess.CompletedProcess(args, 0, "build ok", "")
            if args[:3] == ["docker", "image", "inspect"]:
                return subprocess.CompletedProcess(args, 0, "sha256:" + "a" * 64, "")
            self.fail("unexpected subprocess call: {}".format(args))

        with patch.object(evaluator.subprocess, "run", side_effect=fake_run):
            result = evaluator.build_evaluator_image(
                base_image_ref="base@sha256:" + "b" * 64,
                base_digest="sha256:" + "b" * 64,
                test_patch=patch_text,
                tag="evaluator:source-lock-test",
                base_commit=base_commit,
            )
        self.assertEqual(result.base_commit, base_commit)


if __name__ == "__main__":
    unittest.main()
