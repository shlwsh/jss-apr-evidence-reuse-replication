import hashlib
import io
import json
import os
import shlex
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.runner.public_result_sink import (
    build_sink_command,
    install_public_result_sink,
    parse_sink_ndjson,
    validate_identity_completeness,
)
from experiments.runner.public_verification import (
    PublicBaseline,
    PublicSignalPolicy,
    PublicVerificationError,
    TestResultSet,
    build_localized_plan,
    evaluate_public_signal,
    parse_public_results,
    preflight_public_scope,
    resolve_localized_scope,
)


class FakeContainer:
    def __init__(self, sink_bytes):
        self.files = {}
        self.sink_bytes = sink_bytes
        self.exec_commands = []
        self.model_calls = 0
        self.result_path = None
        self.baseline_statuses = None

    def exec(self, command, timeout=600, stdin_data=None):
        self.exec_commands.append(command)
        if "cat >" in command and stdin_data is not None:
            path = shlex.split(command)[-1]
            self.files[path] = stdin_data
            self.result_path = str(Path(path).parent / "results.jsonl").replace("\\", "/")
            return SimpleNamespace(exit_code=0, stdout="", stderr="", timed_out=False)
        if command.startswith("cat "):
            path = command.split(" ", 1)[1].strip("'\"")
            return SimpleNamespace(
                exit_code=0 if path in self.files else 1,
                stdout=self.files.get(path, b"").decode("utf-8"),
                stderr="", timed_out=False,
            )
        if command.startswith(": > "):
            path = command[4:].strip("'\"")
            self.files[path] = b""
            return SimpleNamespace(exit_code=0, stdout="", stderr="", timed_out=False)
        if "git ls-files" in command:
            return SimpleNamespace(exit_code=0, stdout="tests/pkg/test_public.py\n", stderr="", timed_out=False)
        if "sitecustomize.source_sha256" in command:
            digest = hashlib.sha256(self.sink_bytes).hexdigest()
            return SimpleNamespace(exit_code=0, stdout=digest + "\n", stderr="", timed_out=False)
        if "B5_RESULT_PHASE=baseline-0" in command:
            statuses = self.baseline_statuses or {
                "tests.pkg.test_public.Sample.test_ok": "PASSED"}
            rows = [
                {"record_type": "test", "test_id": test_id, "status": status, "phase": "baseline-0", "sink_version": "1", "pid": 23}
                for test_id, status in statuses.items()
            ] + [
                {"record_type": "summary", "reported_tests_run": len(statuses), "phase": "baseline-0", "sink_version": "1", "pid": 23},
            ]
            self.files[self.result_path] = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
            return SimpleNamespace(
                exit_code=0, stdout="Ran {} tests in 0.001s\nOK\n".format(len(statuses)),
                stderr="", timed_out=False)
        if "B5_RESULT_PHASE=model" in command:
            self.model_calls += 1
        return SimpleNamespace(exit_code=0, stdout="", stderr="", timed_out=False)


class PublicResultSinkTests(unittest.TestCase):
    def _event(self, test_id, status="PASSED", phase="candidate"):
        return {"record_type": "test", "test_id": test_id, "status": status,
                "phase": phase, "sink_version": "1", "pid": 10}

    def _summary(self, count=1, phase="candidate"):
        return {"record_type": "summary", "reported_tests_run": count,
                "phase": phase, "sink_version": "1", "pid": 10}

    def _payload(self, rows):
        return "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n"

    def test_install_rejects_wrong_source_hash_and_verifies_readback(self):
        source = b"sink source"
        container = FakeContainer(source)
        rejected = install_public_result_sink(
            container, source, sink_dir="/tmp/sink", sink_sha256="0" * 64,
            timeout_seconds=10)
        self.assertFalse(rejected.present)
        digest = hashlib.sha256(source).hexdigest()
        installed = install_public_result_sink(
            container, source, sink_dir="/tmp/sink", sink_sha256=digest,
            timeout_seconds=10)
        self.assertTrue(installed.present)
        self.assertEqual(installed.source_sha256, digest)

    def test_parse_tracks_occurrences_and_summaries(self):
        parsed = parse_sink_ndjson(self._payload([
            self._event("tests.pkg.Case.test_one"), self._summary()]),
            duplicate_policy="reject")
        self.assertEqual(parsed.occurrences["tests.pkg.Case.test_one"], 1)
        self.assertEqual(len(parsed.summary_records), 1)
        self.assertEqual(parsed.reported_tests_run, 1)

    def test_identical_duplicates_can_be_deduplicated(self):
        parsed = parse_sink_ndjson(self._payload([
            self._event("tests.pkg.Case.test_one"),
            self._event("tests.pkg.Case.test_one"),
            self._summary(2),
        ]), duplicate_policy="dedupe_identical_id")
        self.assertEqual(parsed.results["tests.pkg.Case.test_one"], "PASSED")
        self.assertEqual(parsed.occurrences["tests.pkg.Case.test_one"], 2)
        self.assertFalse(parsed.duplicates)

    def test_conflicting_duplicate_statuses_are_reported(self):
        parsed = parse_sink_ndjson(self._payload([
            self._event("tests.pkg.Case.test_one", "PASSED"),
            self._event("tests.pkg.Case.test_one", "FAILED"), self._summary(2)]),
            duplicate_policy="dedupe_identical_id")
        self.assertEqual(parsed.conflicts, ("tests.pkg.Case.test_one",))

    def test_reject_policy_marks_any_duplicate(self):
        parsed = parse_sink_ndjson(self._payload([
            self._event("tests.pkg.Case.test_one"),
            self._event("tests.pkg.Case.test_one"), self._summary(2)]),
            duplicate_policy="reject")
        self.assertEqual(parsed.duplicates, ("tests.pkg.Case.test_one",))

    def test_summary_must_match_runner_summary_and_identity_rows(self):
        parsed = parse_sink_ndjson(self._payload([
            self._event("tests.pkg.Case.test_one"), self._summary(2)]),
            duplicate_policy="reject")
        checked = validate_identity_completeness(
            parsed, ["tests.pkg.Case.test_one"], ran_count=1,
            duplicate_policy="reject", present=True)
        self.assertFalse(checked.complete)
        self.assertIn("sink_record_count_mismatch", checked.reason_codes)

    def test_invalid_ndjson_is_not_silently_dropped(self):
        with self.assertRaisesRegex(ValueError, "invalid_ndjson"):
            parse_sink_ndjson("{bad json}\n", duplicate_policy="reject")

    def test_build_command_preserves_path_and_argument_order(self):
        command = build_sink_command(
            ["python", "tests/runtests.py", "pkg.with space", "--verbosity=2"],
            "/tmp/sink", "/tmp/sink/results.jsonl", "candidate")
        self.assertIn("PYTHONPATH=/tmp/sink:$PYTHONPATH", command)
        self.assertLess(command.index("tests/runtests.py"), command.index("'pkg.with space'"))
        self.assertLess(command.index("'pkg.with space'"), command.index("--verbosity=2"))

    def test_missing_sink_is_structured_identity_failure(self):
        parsed = parse_sink_ndjson("", duplicate_policy="reject")
        checked = validate_identity_completeness(
            parsed, ["tests.pkg.Case.test_one"], duplicate_policy="reject",
            present=False)
        self.assertIn("public_scope_identity_unavailable", checked.reason_codes)

    def test_subtest_ids_are_stable_across_baseline_and_candidate_phases(self):
        class SubtestCase(unittest.TestCase):
            def test_subtests(self):
                for value in (1, 2):
                    with self.subTest(value=value):
                        self.assertGreater(value, 0)

        with tempfile.TemporaryDirectory() as root:
            sink_path = str(Path(root) / "results.jsonl")
            with patch.dict(os.environ, {"B5_RESULT_SINK": sink_path,
                                         "B5_RESULT_PHASE": "baseline"}):
                import experiments.runner.public_result_sink as sink_module
                sink_module.install()
                for phase in ("baseline", "candidate"):
                    os.environ["B5_RESULT_PHASE"] = phase
                    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SubtestCase)
                    result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
                    self.assertTrue(result.wasSuccessful())
            records = Path(sink_path).read_text(encoding="utf-8")
        baseline = parse_sink_ndjson(records, duplicate_policy="reject", phase="baseline")
        candidate = parse_sink_ndjson(records, duplicate_policy="reject", phase="candidate")
        self.assertEqual(set(baseline.results), set(candidate.results))
        self.assertEqual(len(baseline.results), 3)
        self.assertEqual(baseline.reported_tests_run, 1)

    def test_preflight_runs_before_any_model_call(self):
        import experiments.runner.public_result_sink as sink_module
        source = Path(sink_module.__file__).read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        container = FakeContainer(source)
        profile = SimpleNamespace(
            raw={"test_discovery": {
                "framework": "django_custom_runner",
                "related_test_labels_by_source_path": {"pkg/module.py": ["pkg"]},
                "identity_source": "structured_sink",
                "result_sink_contract_version": "1",
            }},
            test_command_form="python tests/runtests.py <test_label>",
        )
        policy = PublicSignalPolicy(
            "regression_guard", "structured_sink", "dedupe_identical_id",
            False, True, 4, 30, "a" * 64, digest, tuple(
                "infrastructure_failure qualification_failure archive_failure "
                "public_verification_failure protocol_failure precheck_failure "
                "independent_evaluation_failure budget_exhausted".split()),
        )
        with tempfile.TemporaryDirectory() as root:
            result = preflight_public_scope(
                container, profile, object(), execute=lambda command, **kwargs:
                    container.exec(command, timeout=kwargs.get("timeout", 600)),
                evidence_root=Path(root), source_snapshot_sha256="b" * 64,
                environment_sha256="c" * 64, policy=policy,
                sink_dir="/tmp/public-result-sink",
            )
        self.assertEqual(result.signal_mode, "regression_guard")
        self.assertEqual(container.model_calls, 0)
        self.assertEqual(result.expected_test_ids, ("tests.pkg.test_public.Sample.test_ok",))


OK_ID = "tests.pkg.test_public.Sample.test_ok"
SKIP_ID = "tests.pkg.test_public.Sample.test_skip"
BAD_ID = "tests.pkg.test_public.Sample.test_bad"
_PRECEDENCE = tuple(
    "infrastructure_failure qualification_failure archive_failure "
    "public_verification_failure protocol_failure precheck_failure "
    "independent_evaluation_failure budget_exhausted".split())


class BaselineSkippedPolicyTests(unittest.TestCase):
    def _preflight(self, statuses, skipped_policy=None):
        import experiments.runner.public_result_sink as sink_module
        source = Path(sink_module.__file__).read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        container = FakeContainer(source)
        container.baseline_statuses = statuses
        profile = SimpleNamespace(
            raw={"test_discovery": {
                "framework": "django_custom_runner",
                "related_test_labels_by_source_path": {"pkg/module.py": ["pkg"]},
                "identity_source": "structured_sink",
                "result_sink_contract_version": "1",
            }},
            test_command_form="python tests/runtests.py <test_label>",
        )
        kwargs = {} if skipped_policy is None else {"baseline_skipped_policy": skipped_policy}
        policy = PublicSignalPolicy(
            "regression_guard", "structured_sink", "dedupe_identical_id",
            False, True, 4, 30, "a" * 64, digest, _PRECEDENCE, **kwargs)
        with tempfile.TemporaryDirectory() as root:
            result = preflight_public_scope(
                container, profile, object(), execute=lambda command, **kw:
                    container.exec(command, timeout=kw.get("timeout", 600)),
                evidence_root=Path(root), source_snapshot_sha256="b" * 64,
                environment_sha256="c" * 64, policy=policy,
                sink_dir="/tmp/public-result-sink")
        return result, profile, digest

    def test_default_policy_still_rejects_skipped_baseline(self):
        with self.assertRaises(PublicVerificationError) as ctx:
            self._preflight({OK_ID: "PASSED", SKIP_ID: "SKIPPED"})
        self.assertIn("public_scope_status_skipped", str(ctx.exception))
        self.assertEqual(ctx.exception.status_counts, {"PASSED": 1, "SKIPPED": 1})

    def test_exclude_policy_drops_only_skipped_ids(self):
        result, _, _ = self._preflight(
            {OK_ID: "PASSED", SKIP_ID: "SKIPPED"}, "exclude_non_signal")
        self.assertEqual(result.expected_test_ids, (OK_ID,))
        self.assertEqual(dict(result.baseline_status), {OK_ID: "PASSED"})
        self.assertEqual(result.excluded_test_ids, (SKIP_ID,))
        self.assertIn("baseline_skipped_excluded", result.reasons)
        self.assertNotIn(SKIP_ID, result.label_test_ids["pkg"])

    def test_exclude_policy_keeps_error_and_unknown_fail_closed(self):
        for status, code in (("ERROR", "public_scope_status_error"),
                             ("UNKNOWN", "public_scope_status_unknown")):
            with self.subTest(status=status):
                with self.assertRaises(PublicVerificationError) as ctx:
                    self._preflight(
                        {OK_ID: "PASSED", SKIP_ID: "SKIPPED", BAD_ID: status},
                        "exclude_non_signal")
                self.assertIn(code, str(ctx.exception))
                self.assertNotIn("public_scope_status_skipped", str(ctx.exception))

    def test_exclude_policy_rejects_when_nothing_left(self):
        with self.assertRaises(PublicVerificationError) as ctx:
            self._preflight({SKIP_ID: "SKIPPED"}, "exclude_non_signal")
        self.assertIn("public_scope_identity_unavailable", str(ctx.exception))

    def test_exclude_policy_without_skips_keeps_hash_stable(self):
        baseline, _, _ = self._preflight({OK_ID: "PASSED"})
        enabled, _, _ = self._preflight({OK_ID: "PASSED"}, "exclude_non_signal")
        self.assertEqual(baseline.preflight_sha256, enabled.preflight_sha256)
        self.assertEqual(enabled.excluded_test_ids, ())

    def test_invalid_skipped_policy_is_rejected_by_resolver(self):
        from experiments.runner.public_verification import resolve_public_signal_policy
        document = {
            "schema_version": "2.0", "policy_id": "X", "scope": "exploratory_engineering_only",
            "mode": "regression_guard", "identity_source": "structured_sink",
            "duplicate_policy": "reject", "require_public_discrimination": False,
            "fail_on_baseline_scope_red": True, "max_scope_labels": 1,
            "scope_timeout_seconds": 1, "result_sink_sha256": "a" * 64,
            "failure_domain_precedence": list(_PRECEDENCE),
            "baseline_skipped_policy": "ignore_everything",
        }
        profile = SimpleNamespace(raw={"test_discovery": {
            "identity_source": "structured_sink", "result_sink_contract_version": "1"}})
        config = {"public_signal_policy_ref": {}, "result_sink_ref": {}}
        with self.assertRaises(PublicVerificationError):
            resolve_public_signal_policy(profile, config, document)
        document["baseline_skipped_policy"] = "exclude_non_signal"
        self.assertEqual(
            resolve_public_signal_policy(profile, config, document).baseline_skipped_policy,
            "exclude_non_signal")
        del document["baseline_skipped_policy"]
        self.assertEqual(
            resolve_public_signal_policy(profile, config, document).baseline_skipped_policy,
            "reject")

    def test_candidate_reporting_excluded_id_is_not_extra_or_missing(self):
        result, profile, digest = self._preflight(
            {OK_ID: "PASSED", SKIP_ID: "SKIPPED"}, "exclude_non_signal")
        localized = resolve_localized_scope(result, ["pkg/module.py"], profile)
        self.assertEqual(localized.excluded_test_ids, (SKIP_ID,))
        plan = build_localized_plan(result, localized, scope_label="package:public-x")
        self.assertEqual(plan.excluded_test_ids, (SKIP_ID,))
        baseline = PublicBaseline(
            plan=plan,
            result_set=TestResultSet(dict(localized.baseline_status), (), (),
                                     {OK_ID: 1}, (), (), 1, plan.identity_source),
            public_f2p=(), public_p2p=(OK_ID,), signal_mode=plan.signal_mode,
            scope_preflight_sha256=result.preflight_sha256,
            signal_policy=result.signal_policy)

        def candidate(rows):
            body = [{"record_type": "test", "test_id": test_id, "status": status,
                     "phase": "candidate", "sink_version": "1", "pid": 1}
                    for test_id, status in rows.items()]
            body.append({"record_type": "summary", "reported_tests_run": len(rows),
                         "phase": "candidate", "sink_version": "1", "pid": 1})
            return "\n".join(json.dumps(row) for row in body) + "\n"

        for rows in ({OK_ID: "PASSED", SKIP_ID: "SKIPPED"}, {OK_ID: "PASSED"}):
            with self.subTest(rows=sorted(rows)):
                parsed = parse_public_results(
                    candidate(rows), plan.parser_ref, result_sink_sha256=digest,
                    duplicate_policy=plan.duplicate_policy,
                    identity_source=plan.identity_source, phase="candidate",
                    expected_test_ids=plan.expected_test_ids, ran_count=len(rows),
                    excluded_test_ids=plan.excluded_test_ids)
                self.assertEqual(parsed.results, {OK_ID: "PASSED"})
                self.assertFalse(parsed.reason_codes)
                delta = evaluate_public_signal(baseline, parsed, result.signal_policy)
                self.assertTrue(delta.coverage_complete)
                self.assertEqual(delta.guard_status, "passed")
                self.assertFalse(delta.skipped or delta.duplicates or delta.missing)

        # 未剔除的预期项被跳过时仍然判定覆盖不完整。
        parsed = parse_public_results(
            candidate({OK_ID: "SKIPPED"}), plan.parser_ref, result_sink_sha256=digest,
            duplicate_policy=plan.duplicate_policy, identity_source=plan.identity_source,
            phase="candidate", expected_test_ids=plan.expected_test_ids, ran_count=1,
            excluded_test_ids=plan.excluded_test_ids)
        delta = evaluate_public_signal(baseline, parsed, result.signal_policy)
        self.assertFalse(delta.coverage_complete)
        self.assertEqual(delta.skipped, (OK_ID,))

        # 未声明剔除时，候选额外上报的 ID 仍被判为 extra。
        parsed = parse_public_results(
            candidate({OK_ID: "PASSED", SKIP_ID: "SKIPPED"}), plan.parser_ref,
            result_sink_sha256=digest, duplicate_policy=plan.duplicate_policy,
            identity_source=plan.identity_source, phase="candidate",
            expected_test_ids=plan.expected_test_ids, ran_count=2)
        self.assertIn("expected_set_mismatch", parsed.reason_codes)


if __name__ == "__main__":
    unittest.main()
