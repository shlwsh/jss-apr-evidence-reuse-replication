"""T10 评测身份、基线入组资格与安全拒绝路径单元测试。"""
from __future__ import annotations

import json
import unittest

from experiments.runner.structured_tests import (
    StructuredRun,
    classify_test_execution,
    parse_structured_run,
    qualify_structured_baseline,
)


def _make_ndjson(
    tests: list[tuple[str, str]],
    *,
    reported_tests_run: int | None = None,
    include_inventory: bool = True,
    include_summary: bool = True,
    extra_duplicate: tuple[str, str] | None = None,
) -> str:
    rows: list[dict] = []
    if include_inventory:
        rows.append({
            "record_type": "inventory",
            "phase": "evaluation",
            "pid": 1,
            "sink_version": "2",
            "tests": [
                {"test_id": tid, "display_name": tid, "short_description": None}
                for tid, _ in tests
            ],
        })
    for tid, status in tests:
        rows.append({
            "record_type": "test",
            "phase": "evaluation",
            "pid": 1,
            "sink_version": "2",
            "duration_s": 0.01,
            "display_name": tid,
            "short_description": None,
            "test_id": tid,
            "status": status,
        })
    if extra_duplicate is not None:
        rows.append({
            "record_type": "test",
            "phase": "evaluation",
            "pid": 1,
            "sink_version": "2",
            "duration_s": 0.01,
            "display_name": extra_duplicate[0],
            "short_description": None,
            "test_id": extra_duplicate[0],
            "status": extra_duplicate[1],
        })
    if include_summary:
        rows.append({
            "record_type": "summary",
            "phase": "evaluation",
            "pid": 1,
            "sink_version": "2",
            "observed_events": len(tests) + (1 if extra_duplicate is not None else 0),
            "reported_tests_run": len(tests) if reported_tests_run is None else reported_tests_run,
        })
    return "\n".join(json.dumps(r) for r in rows) + "\n"


class StructuredEvalIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.f2p = ["app.tests.Case.test_bug"]
        self.p2p = ["app.tests.Case.test_ok"]
        self.baseline_ok = parse_structured_run(
            _make_ndjson([
                ("app.tests.Case.test_bug", "FAILED"),
                ("app.tests.Case.test_ok", "PASSED"),
            ]),
            exit_code=1,
        )

    def test_valid_baseline_and_resolved_candidate(self) -> None:
        q = qualify_structured_baseline(self.f2p, self.p2p, self.baseline_ok)
        self.assertTrue(q["qualified"])
        self.assertFalse(q["pre_suite_crash"])
        self.assertEqual(q["reason_codes"], [])

        cand = parse_structured_run(
            _make_ndjson([
                ("app.tests.Case.test_bug", "PASSED"),
                ("app.tests.Case.test_ok", "PASSED"),
            ]),
            exit_code=0,
        )
        verdict = classify_test_execution(self.f2p, self.p2p, cand, self.baseline_ok)
        self.assertEqual(verdict["resolved"], 1)
        self.assertEqual(verdict["repair_status"], "resolved")
        self.assertTrue(verdict["identity_valid"])
        self.assertTrue(verdict["baseline_qualified"])

    def test_expected_unresolved_candidate_keeps_identity_valid(self) -> None:
        cand = parse_structured_run(
            _make_ndjson([
                ("app.tests.Case.test_bug", "FAILED"),
                ("app.tests.Case.test_ok", "PASSED"),
            ]),
            exit_code=1,
        )
        verdict = classify_test_execution(self.f2p, self.p2p, cand, self.baseline_ok)
        self.assertEqual(verdict["resolved"], 0)
        self.assertEqual(verdict["repair_status"], "unresolved")
        self.assertTrue(verdict["identity_valid"])
        self.assertTrue(verdict["baseline_qualified"])
        self.assertIn("REQUIRED_TEST_FAILED", verdict["reason_codes"])

    def test_pre_suite_baseline_crash_not_misclassified_as_candidate_inventory_drift(self) -> None:
        # 复现 django__django-14672：基线在 run_checks 崩溃，未产出 inventory/summary
        crashed_baseline = parse_structured_run(
            "", exit_code=1, log="TypeError: unhashable type: 'list'"
        )
        q = qualify_structured_baseline(self.f2p, self.p2p, crashed_baseline)
        self.assertFalse(q["qualified"])
        self.assertTrue(q["pre_suite_crash"])
        self.assertIn("BASELINE_PRE_SUITE_CRASH", q["reason_codes"])
        self.assertIn("BASELINE_NOT_QUALIFIED", q["reason_codes"])

        cand = parse_structured_run(
            _make_ndjson([
                ("app.tests.Case.test_bug", "PASSED"),
                ("app.tests.Case.test_ok", "PASSED"),
            ]),
            exit_code=0,
        )
        verdict = classify_test_execution(self.f2p, self.p2p, cand, crashed_baseline)
        self.assertEqual(verdict["resolved"], 0)
        self.assertEqual(verdict["repair_status"], "undetermined")
        self.assertFalse(verdict["identity_valid"])
        self.assertFalse(verdict["baseline_qualified"])
        self.assertIn("BASELINE_PRE_SUITE_CRASH", verdict["reason_codes"])
        self.assertIn("BASELINE_NOT_QUALIFIED", verdict["reason_codes"])
        self.assertNotIn("INVENTORY_CHANGED_FROM_BASELINE", verdict["reason_codes"])

    def test_real_candidate_inventory_drift_is_rejected(self) -> None:
        drifted_cand = parse_structured_run(
            _make_ndjson([
                ("app.tests.Case.test_bug", "PASSED"),
                ("app.tests.Case.test_ok", "PASSED"),
                ("app.tests.Case.test_injected_extra", "PASSED"),
            ]),
            exit_code=0,
        )
        verdict = classify_test_execution(self.f2p, self.p2p, drifted_cand, self.baseline_ok)
        self.assertEqual(verdict["resolved"], 0)
        self.assertFalse(verdict["identity_valid"])
        self.assertIn("INVENTORY_CHANGED_FROM_BASELINE", verdict["reason_codes"])

    def test_missing_skipped_duplicate_and_regression_all_fail_closed(self) -> None:
        # 1. 必测跳过
        skipped_cand = parse_structured_run(
            _make_ndjson([
                ("app.tests.Case.test_bug", "SKIPPED"),
                ("app.tests.Case.test_ok", "PASSED"),
            ]),
            exit_code=0,
        )
        v_skip = classify_test_execution(self.f2p, self.p2p, skipped_cand, self.baseline_ok)
        self.assertEqual(v_skip["resolved"], 0)
        self.assertIn("REQUIRED_TEST_SKIPPED", v_skip["reason_codes"])

        # 2. 重复输出
        dup_cand = parse_structured_run(
            _make_ndjson(
                [("app.tests.Case.test_bug", "PASSED"), ("app.tests.Case.test_ok", "PASSED")],
                extra_duplicate=("app.tests.Case.test_bug", "PASSED"),
            ),
            exit_code=0,
        )
        v_dup = classify_test_execution(self.f2p, self.p2p, dup_cand, self.baseline_ok)
        self.assertEqual(v_dup["resolved"], 0)
        self.assertFalse(v_dup["identity_valid"])
        self.assertIn("DUPLICATE_OR_CONFLICTING_CANONICAL_ID", v_dup["reason_codes"])

        # 3. 遗漏测试（清单与结果不一致）
        missing_cand = parse_structured_run(
            _make_ndjson([("app.tests.Case.test_bug", "PASSED")], reported_tests_run=1),
            exit_code=0,
        )
        v_miss = classify_test_execution(self.f2p, self.p2p, missing_cand, self.baseline_ok)
        self.assertEqual(v_miss["resolved"], 0)
        self.assertFalse(v_miss["identity_valid"])
        self.assertIn("EXPECTED_ALIAS_UNRESOLVED", v_miss["reason_codes"])

        # 4. P2P 回归
        regressed_cand = parse_structured_run(
            _make_ndjson([
                ("app.tests.Case.test_bug", "PASSED"),
                ("app.tests.Case.test_ok", "FAILED"),
            ]),
            exit_code=1,
        )
        v_reg = classify_test_execution(self.f2p, self.p2p, regressed_cand, self.baseline_ok)
        self.assertEqual(v_reg["resolved"], 0)
        self.assertIn("app.tests.Case.test_ok", v_reg["failed"])

    def test_baseline_qualification_rejects_bad_p2p_or_passing_f2p(self) -> None:
        # F2P 未失败
        f2p_pass = parse_structured_run(
            _make_ndjson([
                ("app.tests.Case.test_bug", "PASSED"),
                ("app.tests.Case.test_ok", "PASSED"),
            ]),
            exit_code=0,
        )
        q1 = qualify_structured_baseline(self.f2p, self.p2p, f2p_pass)
        self.assertFalse(q1["qualified"])
        self.assertIn("BASELINE_F2P_NOT_FAILING", q1["reason_codes"])

        # P2P 在基线即失败
        p2p_fail = parse_structured_run(
            _make_ndjson([
                ("app.tests.Case.test_bug", "FAILED"),
                ("app.tests.Case.test_ok", "FAILED"),
            ]),
            exit_code=1,
        )
        q2 = qualify_structured_baseline(self.f2p, self.p2p, p2p_fail)
        self.assertFalse(q2["qualified"])
        self.assertIn("BASELINE_P2P_NOT_ALL_PASSED", q2["reason_codes"])


if __name__ == "__main__":
    unittest.main()
