from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jsonschema

from experiments.runner.candidate_store import (
    CandidateArchive,
    CandidateRecord,
    CandidateRef,
    CandidateStoreError,
    admit_independent_evaluation,
    archive_candidate,
    build_finalization_evidence,
    check_candidate_archive,
    export_final_candidate,
    select_parent,
    update_public_verification,
)
from experiments.runner.edit_transaction import (
    EditTransactionError,
    SourceSnapshot,
    build_candidate_diff,
    validate_edit_transaction,
)
from experiments.runner.execution_config import (
    ExecutionConfigError,
    load_execution_config,
    resolve_public_verification_policy,
    resolve_config_snapshot,
    validate_execution_config,
)
from experiments.runner.public_verification import (
    PublicBaseline,
    TestResultSet,
    build_public_verification_plan,
    compare_public_results,
    has_discriminating_public_evidence,
)
from experiments.runner.source_windows import extract_source_windows
from experiments.runner.task_qualification import (
    build_agent_admission,
    classify_baseline,
    qualify_task,
)
from experiments.scripts.derive_probe_stats import (
    derive_probe_stats,
    load_probe_observations,
    validate_probe_stats_sources,
)
from src.evidence_store import EvidenceStore, build_evidence
from src.rule_engine import CONFLICT, evaluate_predicate


ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 64
ENV = "b" * 64
BASE = "c" * 40


def evidence(eid: str, status: str, command: str, *, patch: str = SHA, env: str = ENV):
    return build_evidence(
        evidence_id=eid,
        task_id="task-key",
        base_commit=BASE,
        h_patch=patch,
        h_env=env,
        command=[command],
        scope="package:public",
        exit_code=0 if status == "PASS" else 1,
        status=status,
        executed_at="2026-10-25T00:00:00Z",
        source={"kind": "structured_stdout", "path": "raw/log.txt", "sha256": SHA},
        valid_until={"h_patch": patch, "h_env": env},
        tests_collected=1,
        tests_passed=1 if status == "PASS" else 0,
        tests_failed=0 if status == "PASS" else 1,
    )


class ExecutionConfigTests(unittest.TestCase):
    def test_draft_config_only_allows_synthetic_mode_and_redacts_nested_secrets(self):
        config = load_execution_config(ROOT, "configs/execution/b5_engineering_v1.yaml")
        validate_execution_config(config, "synthetic", "B5")
        with self.assertRaises(ExecutionConfigError):
            validate_execution_config(config, "engineering", "B5")
        self.assertFalse(config.executable)
        self.assertEqual(config.document["execution_enabled"], False)

    @staticmethod
    def _engineering_config_versions():
        pattern = re.compile(r"^b5_engineering_v(\d+)\.yaml$")
        found = sorted(
            int(m.group(1))
            for p in (ROOT / "configs" / "execution").iterdir()
            if (m := pattern.match(p.name)))
        return found

    def test_historical_configs_fail_closed_after_algorithm_sources_change(self):
        """已退役的历史工程配置必须因源码漂移或删除而 fail-closed。

        版本号不在测试中写死：新增派生版本后，上一版自动变为历史版本，
        不需要再改本测试（本测试在源码清单内，改动会使哈希再次失效）。
        """
        workspace_root = ROOT.parent
        versions = self._engineering_config_versions()
        # v1 是 draft 配置；历史冻结配置取 v15 起（W5 起绑定算法源码）。
        historical = [v for v in versions if 15 <= v]
        self.assertTrue(historical, "至少应存在一个历史冻结配置")
        for version in historical:
            with self.subTest(version=version):
                with self.assertRaisesRegex(ExecutionConfigError, "SHA-256 不匹配|文件不存在"):
                    load_execution_config(
                        workspace_root,
                        "mypaper/configs/execution/b5_engineering_v{}.yaml".format(version))

    def test_active_native_config_binds_sources_and_rejects_formal_tier(self):
        from experiments.runner.native_execution import active_config_version, load_config
        from unittest.mock import patch
        native_path = ROOT / f"configs/execution/native_b5_features_v{active_config_version()}.yaml"
        config = load_config(native_path)
        self.assertEqual(config["backend"], "mini-swe-agent-native")
        self.assertEqual(config["tier"], "exploratory")
        self.assertTrue(config["features"]["evidence_check"])
        config["tier"] = "paper_primary"
        with patch("experiments.runner.native_execution.yaml.safe_load", return_value=config):
            with self.assertRaises(jsonschema.ValidationError):
                load_config(native_path)


class QualificationTests(unittest.TestCase):
    def test_expected_f2p_failure_is_admissible_but_p2p_failure_is_not(self):
        task = {"f2p_ids": ["new.test"], "p2p_ids": ["old.test"]}
        baseline = classify_baseline(task, {"results": [
            {"test_id": "new.test", "status": "FAILED"},
            {"test_id": "old.test", "status": "PASSED"},
        ]})
        self.assertTrue(baseline.admissible)
        assets = {key: SHA for key in (
            "dataset_sha256", "source_sha256", "profile_sha256", "parser_sha256",
            "environment_sha256", "command_sha256")}
        assets.update({"base_commit": BASE, "image_digest": "sha256:" + SHA})
        record = qualify_task(assets, {"admissible": True}, baseline, {})
        admission = build_agent_admission(record, "profiles/example.yaml")
        self.assertTrue(admission.admitted)
        self.assertFalse(hasattr(admission, "hidden_test_ids"))
        self.assertIn("new.test", record.hidden_test_ids)
        blocked = classify_baseline(task, {"results": [
            {"test_id": "new.test", "status": "FAILED"},
            {"test_id": "old.test", "status": "FAILED"},
        ]})
        self.assertFalse(blocked.admissible)

    def test_qualification_rejects_missing_extra_duplicate_skip_zero_and_timeout(self):
        task = {"f2p_ids": ["new.test"], "p2p_ids": ["old.test"]}
        cases = [
            {"results": [{"test_id": "old.test", "status": "PASSED"}],
             "tests_collected": 1},
            {"results": [
                {"test_id": "new.test", "status": "FAILED"},
                {"test_id": "old.test", "status": "PASSED"},
                {"test_id": "extra.test", "status": "PASSED"}],
             "tests_collected": 3},
            {"results": [
                {"test_id": "new.test", "status": "FAILED"},
                {"test_id": "new.test", "status": "FAILED"},
                {"test_id": "old.test", "status": "PASSED"}],
             "tests_collected": 3},
            {"results": [
                {"test_id": "new.test", "status": "FAILED"},
                {"test_id": "old.test", "status": "SKIPPED"}],
             "tests_collected": 2},
            {"results": [], "tests_collected": 0},
            {"results": [
                {"test_id": "new.test", "status": "FAILED"},
                {"test_id": "old.test", "status": "PASSED"}],
             "tests_collected": 2, "timed_out": True},
        ]
        for result in cases:
            with self.subTest(result=result):
                self.assertFalse(classify_baseline(task, result).admissible)
        self.assertFalse(classify_baseline(
            {"f2p_ids": [], "p2p_ids": ["old.test"]},
            {"results": [{"test_id": "old.test", "status": "PASSED"}],
             "tests_collected": 1},
        ).admissible)


class PublicVerificationTests(unittest.TestCase):
    def setUp(self):
        self.plan = build_public_verification_plan(
            {"public_command": ["python", "-m", "pytest"], "parser_ref": "parser:v1"},
            {"environment_sha256": ENV, "source_sha256": SHA},
            {"expected_test_ids": ["f2p", "p2p"], "scope": "package:public"},
            identity_source="text_verbose", result_sink_sha256=None,
            signal_mode="baseline_failure_required", duplicate_policy="reject",
        )
        self.baseline = PublicBaseline(
            self.plan,
            TestResultSet({"f2p": "FAILED", "p2p": "PASSED"}, identity_source="text_verbose"),
            ("f2p",),
            ("p2p",),
            "baseline_failure_required",
        )

    def test_only_complete_delta_with_same_plan_identity_is_discriminating(self):
        delta = compare_public_results(self.baseline, TestResultSet(
            {"f2p": "PASSED", "p2p": "PASSED"}, identity_source="text_verbose"))
        proof = {"verification_plan_sha256": self.plan.verification_plan_sha256,
                 "command_sha256": self.plan.command_sha256, "h_env": ENV,
                 "scope": "package:public", "status": "PASS", "evidence_kind": "public_test"}
        self.assertTrue(has_discriminating_public_evidence(delta, [proof]))
        self.assertFalse(has_discriminating_public_evidence(delta, [{**proof, "command_sha256": SHA}]))
        partial = compare_public_results(self.baseline, TestResultSet(
            {"f2p": "PASSED"}, identity_source="text_verbose"))
        self.assertFalse(has_discriminating_public_evidence(partial, [proof]))

    def test_missing_policy_inputs_and_identity_source_mismatch_fail_closed(self):
        from experiments.runner.public_verification import (
            PublicVerificationError, PublicSignalPolicy, evaluate_public_signal,
            resolve_public_signal_policy,
        )
        failure_domains = [
            "infrastructure_failure", "qualification_failure", "archive_failure",
            "public_verification_failure", "protocol_failure", "precheck_failure",
            "independent_evaluation_failure", "budget_exhausted",
        ]
        document = {
            "schema_version": "2.0", "policy_id": "test-policy",
            "scope": "exploratory_engineering_only", "mode": "regression_guard",
            "identity_source": "structured_sink", "duplicate_policy": "dedupe_identical_id",
            "require_public_discrimination": False,
            "fail_on_baseline_scope_red": True,
            "max_scope_labels": 4, "scope_timeout_seconds": 60,
            "result_sink_sha256": SHA,
            "failure_domain_precedence": failure_domains,
        }
        profile = {"test_discovery": {
            "identity_source": "structured_sink", "result_sink_contract_version": "1"}}
        policy = resolve_public_signal_policy(
            profile, {"public_signal_policy_ref": "policy", "result_sink_ref": "sink"}, document)
        with self.assertRaises(PublicVerificationError):
            resolve_public_signal_policy(
                profile, {"public_signal_policy_ref": "policy", "result_sink_ref": "sink"},
                {key: value for key, value in document.items() if key != "mode"})
        with self.assertRaises(PublicVerificationError):
            resolve_public_signal_policy(
                {"test_discovery": {"identity_source": "text_verbose"}},
                {"public_signal_policy_ref": "policy", "result_sink_ref": "sink"},
                document)
        candidate = TestResultSet(
            {"f2p": "PASSED", "p2p": "PASSED"}, identity_source="structured_sink")
        delta = compare_public_results(self.baseline, candidate)
        self.assertFalse(delta.coverage_complete)
        self.assertIn("result_sink_identity_mismatch", delta.reason_codes)

    def test_plan_identity_changes_with_sink_policy_and_preflight(self):
        from experiments.runner.public_verification import build_public_verification_plan
        common = (
            {"public_command": ["python", "tests/runtests.py", "pkg"],
             "parser_ref": "sink_ndjson@" + SHA},
            {"environment_sha256": ENV, "source_sha256": SHA},
            {"expected_test_ids": ["tests.pkg.Case.test_one"], "scope": "public:pkg"},
        )
        first = build_public_verification_plan(
            *common, identity_source="structured_sink", result_sink_sha256=SHA,
            signal_mode="regression_guard", scope_preflight_sha256="1" * 64,
            duplicate_policy="dedupe_identical_id")
        changed = build_public_verification_plan(
            *common, identity_source="structured_sink", result_sink_sha256=SHA,
            signal_mode="regression_guard", scope_preflight_sha256="2" * 64,
            duplicate_policy="dedupe_identical_id")
        self.assertNotEqual(first.verification_plan_sha256, changed.verification_plan_sha256)

    def test_regression_guard_allows_empty_public_f2p_but_never_claims_public_fix(self):
        from experiments.runner.public_verification import (
            PublicSignalPolicy, evaluate_public_signal, public_signal_satisfied,
        )
        policy = PublicSignalPolicy(
            "regression_guard", "structured_sink", "dedupe_identical_id", False,
            True, 4, 60, "a" * 64, SHA, (),
        )
        plan = build_public_verification_plan(
            {"public_command": ["python", "tests/runtests.py", "pkg"],
             "parser_ref": "sink_ndjson@" + SHA},
            {"environment_sha256": ENV, "source_sha256": SHA},
            {"expected_test_ids": ["tests.pkg.Case.test_one"], "scope": "public:pkg"},
            identity_source="structured_sink", result_sink_sha256=SHA,
            signal_mode="regression_guard", scope_preflight_sha256="b" * 64,
            duplicate_policy="dedupe_identical_id")
        baseline = PublicBaseline(
            plan, TestResultSet({"tests.pkg.Case.test_one": "PASSED"}, identity_source="structured_sink"), (),
            ("tests.pkg.Case.test_one",), "regression_guard", "b" * 64, policy)
        delta = evaluate_public_signal(
            baseline, TestResultSet({"tests.pkg.Case.test_one": "PASSED"}, identity_source="structured_sink"), policy)
        self.assertEqual(delta.f2p_passed, ())
        self.assertEqual(delta.guard_status, "passed")
        self.assertEqual(delta.discrimination_source, "independent_evaluator")
        proof = {"verification_plan_sha256": plan.verification_plan_sha256,
                 "command_sha256": plan.command_sha256, "h_env": ENV,
                 "scope": plan.scope, "status": "PASS", "evidence_kind": "public_test",
                 "scope_preflight_sha256": "b" * 64}
        self.assertTrue(public_signal_satisfied(delta, [proof]))

    def test_regression_guard_regression_and_baseline_mode_without_f2p_fail_closed(self):
        from experiments.runner.public_verification import (
            PublicSignalPolicy, evaluate_public_signal,
        )
        guard = PublicSignalPolicy(
            "regression_guard", "structured_sink", "dedupe_identical_id", False,
            True, 4, 60, "a" * 64, SHA, (),
        )
        plan = build_public_verification_plan(
            {"public_command": ["python", "tests/runtests.py", "pkg"],
             "parser_ref": "sink_ndjson@" + SHA},
            {"environment_sha256": ENV, "source_sha256": SHA},
            {"expected_test_ids": ["tests.pkg.Case.test_one"], "scope": "public:pkg"},
            identity_source="structured_sink", result_sink_sha256=SHA,
            signal_mode="regression_guard", scope_preflight_sha256="b" * 64,
            duplicate_policy="dedupe_identical_id")
        baseline = PublicBaseline(
            plan, TestResultSet({"tests.pkg.Case.test_one": "PASSED"}, identity_source="structured_sink"), (),
            ("tests.pkg.Case.test_one",), "regression_guard", "b" * 64, guard)
        regressed = evaluate_public_signal(
            baseline, TestResultSet({"tests.pkg.Case.test_one": "FAILED"}, identity_source="structured_sink"), guard)
        self.assertEqual(regressed.guard_status, "regressed")
        self.assertIn("public_scope_guard_regressed", regressed.reason_codes)
        discriminating = replace(guard, mode="baseline_failure_required")
        plan_f2p = replace(plan, signal_mode="baseline_failure_required")
        baseline_no_failure = PublicBaseline(
            plan_f2p, baseline.result_set, (), ("tests.pkg.Case.test_one",),
            "baseline_failure_required", "b" * 64, discriminating)
        without_f2p = evaluate_public_signal(baseline_no_failure,
                                             baseline.result_set, discriminating)
        self.assertEqual(without_f2p.guard_status, "incomplete")
        self.assertIn("public_scope_not_discriminating", without_f2p.reason_codes)


class EditTransactionTests(unittest.TestCase):
    def test_snapshot_hash_and_all_ops_are_checked_before_diff(self):
        source = "first = 1\nsecond = 2\n"
        source_hash = hashlib.sha256(source.encode()).hexdigest()
        snapshot = SourceSnapshot("pkg/mod.py", source, source_hash, SHA)
        old = "first = 1\n"
        action = {"base_candidate_sha256": SHA, "source_sha256": source_hash,
                  "operations": [{"path": "pkg/mod.py", "start_line": 1,
                                  "delete_count": 1,
                                  "original_sha256": hashlib.sha256(old.encode()).hexdigest(),
                                  "new_lines": ["first = 3"]}]}
        validated = validate_edit_transaction(action, snapshot)
        self.assertIn("first = 3", build_candidate_diff(validated, snapshot))
        with self.assertRaises(EditTransactionError):
            validate_edit_transaction({**action, "source_sha256": ENV}, snapshot)


class CandidateStoreTests(unittest.TestCase):
    def _candidate_fixture(self, root: str, *, partial: bool = False):
        from experiments.runner.public_verification import (
            PublicBaseline, TestResultSet, build_public_verification_plan,
            compare_public_results,
        )

        policy = {
            "backend": "content_addressed", "object_root": "raw/candidates",
            "on_write_failure": "block_before_apply",
            "on_index_failure": "continue_with_object",
            "preserve_objects": True, "deduplicate": True,
        }
        plan = build_public_verification_plan(
            {"public_command": ["python", "-m", "pytest"], "parser_ref": "parser:v1"},
            {"environment_sha256": ENV, "source_sha256": SHA},
            {"expected_test_ids": ["f2p", "p2p"], "scope": "package:public"},
            identity_source="text_verbose", result_sink_sha256=None,
            signal_mode="baseline_failure_required", duplicate_policy="reject",
        )
        baseline = PublicBaseline(
            plan, TestResultSet({"f2p": "FAILED", "p2p": "PASSED"}, identity_source="text_verbose"),
            ("f2p",), ("p2p",), "baseline_failure_required",
        )
        archive = CandidateArchive(
            Path(root), SHA, BASE, plan.verification_plan_sha256,
            plan.parser_ref, policy,
        )
        patch = "diff --git a/src/example.py b/src/example.py\n+value = 2\n"
        metadata = {
            "source_sha256": SHA, "base_commit": BASE,
            "image_digest": "sha256:" + SHA,
            "changed_paths": ["src/example.py"], "full_diff": patch,
            "delta_diff": patch, "verification_plan_sha256": plan.verification_plan_sha256,
            "command_sha256": plan.command_sha256, "environment_sha256": ENV,
            "parser_ref": plan.parser_ref, "verification_scope": plan.scope,
            "expected_public_test_ids": list(plan.expected_test_ids),
            "attempt": 1,
        }
        ref = archive.put(patch, parent_sha256=None, delta_diff=patch, metadata=metadata)
        ref = archive.record_event(
            ref.candidate_sha256, "precheck_result", status="precheck_passed",
            outcome={"precheck_status": "passed", "metadata": {"behavioral_change": True}},
        )
        candidate_results = TestResultSet(
            {"f2p": "PASSED"} if partial else {"f2p": "PASSED", "p2p": "PASSED"},
            identity_source="text_verbose",
        )
        delta = compare_public_results(baseline, candidate_results)
        qualification_baseline = classify_baseline(
            {"f2p_ids": ["f2p"], "p2p_ids": ["p2p"]},
            {"results": [
                {"test_id": "f2p", "status": "FAILED"},
                {"test_id": "p2p", "status": "PASSED"},
            ]},
        )
        qualification = qualify_task(
            {
                "dataset_sha256": SHA, "source_sha256": SHA, "base_commit": BASE,
                "image_digest": "sha256:" + SHA, "profile_sha256": SHA,
                "parser_sha256": SHA, "environment_sha256": ENV,
                "command_sha256": plan.command_sha256,
            }, {"admissible": True}, qualification_baseline, {},
        )
        ref = update_public_verification(
            archive, ref.candidate_sha256, plan, delta, "EV-test",
            "PASS" if delta.coverage_complete else "COLLECT_FAIL",
        )
        return archive, ref, qualification, delta, plan, metadata

    def test_content_addressed_archive_public_admission_and_final_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe = check_candidate_archive(Path(tmp) / "probe", {
                "backend": "content_addressed", "object_root": "raw/candidates",
                "on_write_failure": "block_before_apply",
                "on_index_failure": "continue_with_object",
                "preserve_objects": True, "deduplicate": True,
            })
            self.assertTrue(probe.admissible)
            archive, ref, qualification, delta, plan, metadata = self._candidate_fixture(tmp)
            self.assertEqual(ref.record.candidate_status, "public_passed")
            self.assertTrue(admit_independent_evaluation(ref, qualification, delta).admitted)
            selected = select_parent(
                [ref.record], SimpleNamespace(plan=plan), {"retry_base": "best_public"})
            self.assertEqual(selected.candidate_sha256, ref.candidate_sha256)
            original = Path(ref.path).read_bytes()
            duplicate = archive.put(
                original.decode(), parent_sha256=None, delta_diff=original.decode(),
                metadata={**metadata, "attempt": 2},
            )
            self.assertEqual(duplicate.candidate_sha256, ref.candidate_sha256)
            self.assertEqual(Path(ref.path).read_bytes(), original)
            with self.assertRaises(CandidateStoreError):
                archive._write_exclusive(Path(ref.path), b"tamper")

            outcome = SimpleNamespace(
                fail_to_pass=("f2p",), pass_to_pass=("p2p",),
                passed_tests=("f2p", "p2p"), regressed_tests=(),
                expected_missing=(), expected_skipped=(), duplicate_expected=(),
                duplicate_output=(), infrastructure_valid=True, base_commit=BASE,
                patch_sha256=ref.candidate_sha256, resolved=1,
            )
            evaluation = SimpleNamespace(
                outcome=outcome, evaluator_image={"base_digest": "sha256:" + SHA},
                infrastructure_valid=True, infra_reason="",
            )
            archive.record_event(
                ref.candidate_sha256, "evaluator_started", status="evaluation_pending")
            archive.record_event(
                ref.candidate_sha256, "evaluator_result", status="evaluation_passed",
                outcome={"evaluation_status": "passed"},
            )
            evaluated = archive.get(ref.candidate_sha256)
            finalization = build_finalization_evidence(
                evaluated, qualification, delta, evaluation)
            self.assertTrue(finalization.admissible, finalization.__dict__)
            self.assertEqual(export_final_candidate(evaluated, finalization), original.decode())

    def test_incomplete_public_coverage_denies_evaluator_and_illegal_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, ref, qualification, delta, _plan, _metadata = self._candidate_fixture(
                tmp, partial=True)
            self.assertFalse(admit_independent_evaluation(ref, qualification, delta).admitted)
            self.assertEqual(ref.record.candidate_status, "public_failed")
            other = CandidateArchive(
                Path(tmp) / "other", SHA, BASE, None, None, {
                    "backend": "content_addressed", "object_root": "raw/candidates",
                    "on_write_failure": "block_before_apply",
                    "on_index_failure": "continue_with_object",
                    "preserve_objects": True, "deduplicate": True,
                })
            created = other.put(
                "patch", parent_sha256=None, delta_diff="patch",
                metadata={
                    "source_sha256": SHA, "base_commit": BASE,
                    "image_digest": "sha256:" + SHA,
                    "command_sha256": SHA, "environment_sha256": ENV,
                    "verification_scope": "scope", "expected_public_test_ids": ["f", "p"],
                },
            )
            with self.assertRaises(CandidateStoreError):
                other.record_event(created.candidate_sha256, "bad_transition", status="final_candidate")

    def test_archive_object_count_is_not_a_candidate_generation_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = {
                "backend": "content_addressed", "object_root": "raw/candidates",
                "on_write_failure": "block_before_apply",
                "on_index_failure": "continue_with_object",
                "preserve_objects": True, "deduplicate": True,
            }
            archive = CandidateArchive(Path(tmp), SHA, BASE, SHA, "parser:v1", policy)
            refs = []
            for attempt in range(25):
                patch = "candidate-{}".format(attempt)
                ref = archive.put(
                    patch, parent_sha256=None, delta_diff=patch,
                    metadata={
                        "source_sha256": SHA, "base_commit": BASE,
                        "image_digest": "sha256:" + SHA,
                        "command_sha256": SHA, "environment_sha256": ENV,
                        "verification_scope": "package:public",
                        "expected_public_test_ids": ["f2p", "p2p"],
                    },
                )
                refs.append(ref)
            self.assertEqual(len(archive.list_records()), 25)
            self.assertTrue(all(Path(ref.path).is_file() for ref in refs))

    def test_regression_guard_allows_zero_public_f2p_but_keeps_evaluator_gate(self):
        from experiments.runner.public_verification import (
            PublicBaseline, PublicSignalPolicy, TestResultSet,
            build_public_verification_plan, evaluate_public_signal,
        )
        archive_policy = {
            "backend": "content_addressed", "object_root": "raw/candidates",
            "on_write_failure": "block_before_apply",
            "on_index_failure": "continue_with_object",
            "preserve_objects": True, "deduplicate": True,
        }
        sink_sha = "b" * 64
        preflight_sha = "c" * 64
        signal = PublicSignalPolicy(
            "regression_guard", "structured_sink", "dedupe_identical_id", False,
            True, 4, 60, "d" * 64, sink_sha, (),
        )
        plan = build_public_verification_plan(
            {"public_command": ["python", "tests/runtests.py", "pkg"],
             "parser_ref": "sink_ndjson@" + sink_sha},
            {"environment_sha256": ENV, "source_sha256": SHA},
            {"expected_test_ids": ["tests.pkg.Case.test_one"], "scope": "public:pkg"},
            identity_source="structured_sink", result_sink_sha256=sink_sha,
            signal_mode="regression_guard", scope_preflight_sha256=preflight_sha,
            duplicate_policy="dedupe_identical_id")
        baseline = PublicBaseline(
            plan, TestResultSet({"tests.pkg.Case.test_one": "PASSED"}, identity_source="structured_sink"), (),
            ("tests.pkg.Case.test_one",), "regression_guard", preflight_sha, signal)
        delta = evaluate_public_signal(
            baseline, TestResultSet({"tests.pkg.Case.test_one": "PASSED"}, identity_source="structured_sink"), signal)
        with tempfile.TemporaryDirectory() as tmp:
            archive = CandidateArchive(Path(tmp), SHA, BASE,
                                       plan.verification_plan_sha256, plan.parser_ref,
                                       archive_policy)
            patch = "diff --git a/src/example.py b/src/example.py\n+value = 2\n"
            metadata = {
                "source_sha256": SHA, "base_commit": BASE,
                "image_digest": "sha256:" + SHA,
                "changed_paths": ["src/example.py"], "full_diff": patch,
                "delta_diff": patch, "verification_plan_sha256": plan.verification_plan_sha256,
                "command_sha256": plan.command_sha256, "environment_sha256": ENV,
                "parser_ref": plan.parser_ref, "verification_scope": plan.scope,
                "expected_public_test_ids": list(plan.expected_test_ids),
                "identity_source": plan.identity_source,
                "result_sink_sha256": plan.result_sink_sha256,
                "signal_mode": plan.signal_mode,
                "scope_preflight_sha256": preflight_sha,
            }
            ref = archive.put(patch, parent_sha256=None, delta_diff=patch, metadata=metadata)
            ref = archive.record_event(
                ref.candidate_sha256, "precheck_result", status="precheck_passed",
                outcome={"precheck_status": "passed", "metadata": {"behavioral_change": True}})
            ref = update_public_verification(
                archive, ref.candidate_sha256, plan, delta, "EV-public", "PASS",
                policy=signal)
            self.assertEqual(ref.record.candidate_status, "public_passed")
            public_event = [event for event in archive._events()
                            if event.get("event") == "public_verification"][-1]
            self.assertEqual(public_event["outcome"]["f2p_total"], 0)


class EvidenceIdentityTests(unittest.TestCase):
    def test_different_commands_do_not_conflict_and_stale_candidate_is_ignored(self):
        old = evidence("EV-20261025T000001Z-00001", "ASSERT_FAIL", "pytest old", patch=ENV)
        current_pass = evidence("EV-20261025T000001Z-00002", "PASS", "pytest current")
        current_fail_other_command = evidence("EV-20261025T000001Z-00003", "ASSERT_FAIL", "pytest isolated")
        store = EvidenceStore().extend([old, current_pass, current_fail_other_command])
        self.assertFalse(store.has_conflict())
        result = evaluate_predicate("validated", store.records, SHA, ENV, current_base_commit=BASE)
        self.assertEqual(result.value, "TRUE")
        same_command_fail = evidence("EV-20261025T000001Z-00004", "ASSERT_FAIL", "pytest current")
        conflict = evaluate_predicate("validated", [current_pass, same_command_fail], SHA, ENV, current_base_commit=BASE)
        self.assertEqual(conflict.value, CONFLICT)


class SourceWindowTests(unittest.TestCase):
    def test_oversized_class_uses_ranked_method_with_class_header(self):
        source = "class Widget:\n" + "".join(
            "    def padding_{}(self):\n        return 0\n".format(i)
            for i in range(80)
        ) + "    def resolve_value(self):\n        return requested_value\n"
        windows = extract_source_windows(
            "module.py", source, ["Widget", "requested_value"],
            max_chars=500, max_windows=1, expansion_step=1)
        self.assertEqual(windows[0].tier, "method")
        self.assertEqual(windows[0].symbol, "resolve_value")
        self.assertIn("class Widget:", windows[0].text)

    def test_unmatched_symbols_only_return_structure_overview(self):
        source = "class Widget:\n    def work(self):\n        return 1\n"
        windows = extract_source_windows(
            "module.py", source, ["UnrelatedThing"], max_chars=500)
        self.assertEqual(windows[0].tier, "overview_only")
        self.assertNotIn("return 1", windows[0].text)

    def test_window_has_source_hash_and_true_line_numbers(self):
        source = "\n".join(["padding = 1"] * 50 + ["def target():", "    return 1"] + ["padding = 2"] * 50)
        windows = extract_source_windows("module.py", source, ["target"], max_chars=2000)
        self.assertTrue(windows)
        self.assertIn("lines 47-", "lines {}-".format(windows[0].start_line))
        self.assertEqual(len(windows[0].source_sha256), 64)


class ProbeStatsTests(unittest.TestCase):
    def test_unmeasured_or_too_small_probe_does_not_get_a_probability(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "observations.json"
            doc = {"observations": [
                {"probe_id": "p", "split": "train", "task_key": "a", "qualified": True, "exposed": False, "avoided_llm_action": True},
                {"probe_id": "p", "split": "train", "task_key": "b", "qualified": True, "exposed": False, "avoided_llm_action": None},
            ]}
            payload = json.dumps(doc).encode()
            path.write_bytes(payload)
            refs = [{"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}]
            observations = load_probe_observations(refs, {"allowed_splits": ["train"]})
            derived = derive_probe_stats(observations, {"minimum_n": 2})
            self.assertEqual(derived["status"], "unmeasured")
            self.assertEqual(derived["probes"], [])
            validate_probe_stats_sources(derived, {}, [])


if __name__ == "__main__":
    unittest.main()
