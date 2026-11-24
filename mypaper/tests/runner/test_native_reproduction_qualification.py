import unittest

from experiments.runner.native_public_validation import (
    RepeatedObservationGuard,
    classify_public_baseline,
    reproduction_source_rejection_codes,
    validate_reproduction_source,
)


PRODUCT_ERROR_LOG = """
ERROR: test_query_executes (__main__.DefectTests)
The reported defect surfaces as a query error when executed.
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/testbed/django/db/backends/utils.py", line 84, in _execute
    self.cursor.execute(sql, params)
sqlite3.OperationalError: near "WHEN": syntax error

Ran 4 tests in 0.011s

FAILED (failures=1, errors=1)
"""

ENVIRONMENT_ERROR_LOG = """
ERROR: test_imports (__main__.DefectTests)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/p8_public_reproduction.py", line 10, in test_imports
    import missing_dependency
ModuleNotFoundError: No module named 'missing_dependency'

Ran 1 test in 0.001s

FAILED (errors=1)
"""


VALID_SCRIPT = '''
import os
import sys
import tempfile
import unittest

import django
from django.conf import settings


class BehaviourTests(unittest.TestCase):
    def test_reported_defect(self):
        self.assertEqual(1, 1)

    def test_existing_invariant(self):
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
'''


class ReproductionSourceRejectionCodeTests(unittest.TestCase):
    def test_valid_script_has_no_rejection_code(self):
        self.assertEqual([], reproduction_source_rejection_codes(VALID_SCRIPT))
        self.assertTrue(validate_reproduction_source(VALID_SCRIPT))

    def test_syntax_error_is_explicit(self):
        self.assertEqual(["syntax_error"], reproduction_source_rejection_codes("def ("))

    def test_write_mode_open_to_temp_path_is_allowed(self):
        source = VALID_SCRIPT.replace(
            "class BehaviourTests(unittest.TestCase):",
            "_tmpdir = tempfile.mkdtemp(prefix='p8_')\n"
            "with open(os.path.join(_tmpdir, '__init__.py'), 'w') as handle:\n"
            "    handle.write('')\n\n\n"
            "class BehaviourTests(unittest.TestCase):")
        self.assertEqual([], reproduction_source_rejection_codes(source))

    def test_read_mode_open_on_relative_path_is_rejected(self):
        source = VALID_SCRIPT.replace(
            "class BehaviourTests(unittest.TestCase):",
            "with open('django/db/models/query.py') as handle:\n    pass\n\n\n"
            "class BehaviourTests(unittest.TestCase):")
        self.assertIn("repo_source_read", reproduction_source_rejection_codes(source))

    def test_read_mode_open_on_absolute_temp_path_is_allowed(self):
        source = VALID_SCRIPT.replace(
            "class BehaviourTests(unittest.TestCase):",
            "with open('/tmp/p8_probe.txt') as handle:\n    pass\n\n\n"
            "class BehaviourTests(unittest.TestCase):")
        self.assertNotIn("repo_source_read", reproduction_source_rejection_codes(source))

    def test_source_text_introspection_is_rejected(self):
        source = VALID_SCRIPT.replace(
            "class BehaviourTests(unittest.TestCase):",
            "text = open('django/db/models/query.py').read_text()\n\n\n"
            "class BehaviourTests(unittest.TestCase):")
        codes = reproduction_source_rejection_codes(source)
        self.assertIn("forbidden_source_introspection", codes)

    def test_process_control_is_rejected(self):
        source = VALID_SCRIPT.replace(
            "class BehaviourTests(unittest.TestCase):",
            "import subprocess\n\n\nclass BehaviourTests(unittest.TestCase):")
        self.assertIn("forbidden_process_control", reproduction_source_rejection_codes(source))

    def test_missing_assertions_is_explicit(self):
        source = VALID_SCRIPT.replace("self.assertEqual(1, 1)", "pass")
        self.assertIn("insufficient_assertions", reproduction_source_rejection_codes(source))

    def test_missing_main_entry_is_explicit(self):
        source = VALID_SCRIPT.replace("    unittest.main()", "    pass")
        self.assertIn("missing_main_entry", reproduction_source_rejection_codes(source))

    def test_wrong_import_root_is_explicit(self):
        self.assertIn("wrong_import_root", reproduction_source_rejection_codes(VALID_SCRIPT, "not_installed"))


class PublicBaselineClassificationTests(unittest.TestCase):
    """公开复现基线的缺陷信号判定：异常型缺陷可被接受，环境错误必须拒绝。"""

    def _classify(self, results, log=PRODUCT_ERROR_LOG, reasons=(), exit_code=1,
                  source_unchanged=True, script_unchanged=True):
        return classify_public_baseline(results=results, log=log, reasons=reasons, exit_code=exit_code,
                                        source_unchanged=source_unchanged, script_unchanged=script_unchanged)

    def test_product_origin_error_counts_as_defect_signal(self):
        outcome = self._classify({"T.test_defect": "ERROR", "T.test_ok": "PASSED"})
        self.assertTrue(outcome["qualified"])
        self.assertEqual([], outcome["reason_codes"])
        self.assertEqual(1, outcome["defect_signal"])

    def test_environment_error_is_rejected(self):
        outcome = self._classify({"T.test_defect": "ERROR", "T.test_ok": "PASSED"},
                                 log=ENVIRONMENT_ERROR_LOG)
        self.assertFalse(outcome["qualified"])
        self.assertIn("baseline_error_not_product_origin", outcome["reason_codes"])

    def test_missing_passing_assertion_is_rejected(self):
        outcome = self._classify({"T.test_defect": "FAILED"})
        self.assertFalse(outcome["qualified"])
        self.assertIn("baseline_no_passing_assertion", outcome["reason_codes"])

    def test_no_defect_signal_is_rejected(self):
        outcome = self._classify({"T.test_ok": "PASSED"})
        self.assertFalse(outcome["qualified"])
        self.assertIn("baseline_no_defect_signal", outcome["reason_codes"])

    def test_invalid_execution_is_rejected(self):
        outcome = self._classify({"T.test_defect": "FAILED", "T.test_ok": "PASSED"},
                                 reasons=("PROCESS_RESULT_MISMATCH",), exit_code=0)
        self.assertFalse(outcome["qualified"])
        self.assertIn("baseline_execution_invalid", outcome["reason_codes"])
        self.assertIn("baseline_exit_code_not_failure", outcome["reason_codes"])

    def test_source_or_script_change_is_rejected(self):
        outcome = self._classify({"T.test_defect": "FAILED", "T.test_ok": "PASSED"},
                                 source_unchanged=False, script_unchanged=False)
        self.assertFalse(outcome["qualified"])
        self.assertIn("baseline_source_changed", outcome["reason_codes"])
        self.assertIn("baseline_script_changed", outcome["reason_codes"])

    def test_subtest_rows_are_not_counted_as_parent_status(self):
        outcome = self._classify({"T.test_defect#subtest:0": "PASSED", "T.test_defect": "FAILED",
                                  "T.test_ok": "PASSED"})
        self.assertTrue(outcome["qualified"])
        self.assertEqual({"FAILED": 1, "PASSED": 1}, outcome["status_counts"])


class RepeatedObservationGuardTests(unittest.TestCase):
    def test_consecutive_notices_track_repeat_streak(self):
        guard = RepeatedObservationGuard(2)
        self.assertIsNone(guard.observe("ls", {"output": "a", "returncode": 0}, "hash"))
        notice = guard.observe("ls", {"output": "a", "returncode": 0}, "hash")
        self.assertIsNotNone(notice)
        self.assertEqual(1, notice["consecutive_notices"])
        self.assertIsNone(guard.observe("ls", {"output": "a", "returncode": 0}, "hash"))
        notice = guard.observe("ls", {"output": "a", "returncode": 0}, "hash")
        self.assertIsNotNone(notice)
        self.assertEqual(2, notice["consecutive_notices"])

    def test_new_observation_resets_streak(self):
        guard = RepeatedObservationGuard(2)
        guard.observe("ls", {"output": "a", "returncode": 0}, "hash")
        guard.observe("ls", {"output": "a", "returncode": 0}, "hash")
        self.assertIsNone(guard.observe("pwd", {"output": "b", "returncode": 0}, "hash"))
        self.assertEqual(0, guard.consecutive_notices)


if __name__ == "__main__":
    unittest.main()
