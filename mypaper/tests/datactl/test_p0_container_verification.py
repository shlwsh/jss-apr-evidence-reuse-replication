"""P0 容器模式核验脚本的单元测试。

重点覆盖三处最容易出错、且出错会**直接翻转 infra_valid 判定**的逻辑：

1. ``parse_collected``：只读 stdout 会把健康实例误判为 undetermined。
2. ``parse_failures``：限定名拼接必须保留方法名，否则同名用例无法区分。
3. ``baseline_failures_match``：跨模块同名的用例不得误配到 PASS_TO_PASS。

一次性测试文件，跑完可随 P0 一并归档进 tests/datactl/。
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.scripts.p0_env_verification_container import (  # noqa: E402
    baseline_failures_match,
    parse_collected,
    parse_failures,
    runner_parallel_args,
    source_state_verdict,
)


class TestRunnerParallelArgs(unittest.TestCase):
    """并行度参数渲染（台账 G-7 的防线）。

    该 Django 版本的并行 runner 会崩溃并使收集数无法解析，
    因此默认必须是串行，且 ``auto`` 不能被误当成「不传参」。
    """

    def test_default_is_serial(self):
        self.assertEqual(runner_parallel_args("1"), "--parallel 1")

    def test_auto_omits_flag(self):
        """auto 交给 runner 自带的默认值，不能渲染成 ``--parallel auto``
        —— 该版本 runner 只接受数字，传 auto 会被 argparse 拒绝。"""
        self.assertEqual(runner_parallel_args("auto"), "")

    def test_explicit_n(self):
        self.assertEqual(runner_parallel_args("4"), "--parallel 4")


class TestParseCollected(unittest.TestCase):
    def test_reads_unittest_summary_from_stderr(self):
        """unittest 摘要行走 stderr。只读 stdout 必须判为无法判定。"""
        stdout = "test_x ... ok\nSystem check identified no issues.\n"
        stderr = "Ran 12873 tests in 414.5s\nFAILED (failures=6)\n"
        self.assertEqual(parse_collected(stdout, stderr), 12873)

    def test_reads_django_found_line(self):
        stdout = "Found 42 test(s).\n"
        self.assertEqual(parse_collected(stdout, ""), 42)

    def test_unparseable_returns_none_not_zero(self):
        """解析不到必须返回 None（无法判定），不能返回 0（确实没收集到）。"""
        self.assertIsNone(parse_collected("", ""))
        self.assertIsNone(parse_collected("nothing useful here", ""))

    def test_prefers_found_over_ran(self):
        blob_out = "Found 10 test(s).\n"
        blob_err = "Ran 20 tests in 1s\n"
        self.assertEqual(parse_collected(blob_out, blob_err), 10)

    def test_takes_last_occurrence(self):
        """多次摘要时取最后一次，避免读到启动阶段的旧计数。"""
        stdout = "Found 5 test(s).\n"
        stderr = "Ran 5 tests in 0.1s\nFound 12873 test(s).\n"
        self.assertEqual(parse_collected(stdout, stderr), 12873)


class TestParseFailures(unittest.TestCase):
    def test_keeps_method_and_qualified_path(self):
        stderr = (
            "FAIL: test_readonly_root (file_uploads.tests.DirectoryCreationTests)\n"
            "FAIL: test_aware_datetime_in_local_timezone "
            "(timezones.tests.SerializationTests)\n"
        )
        names = [f["qualified_name"] for f in parse_failures("", stderr)]
        self.assertIn(
            "file_uploads.tests.DirectoryCreationTests.test_readonly_root", names)
        self.assertIn(
            "timezones.tests.SerializationTests.test_aware_datetime_in_local_timezone",
            names)

    def test_distinguishes_same_method_in_different_modules(self):
        """跨模块同名方法必须产出不同的限定名，否则记录里无法区分。"""
        stderr = (
            "FAIL: test_custom_fields (inspectdb.tests.InspectDBTestCase)\n"
            "FAIL: test_custom_fields (admin_docs.test_views.TestFieldType)\n"
        )
        names = [f["qualified_name"] for f in parse_failures("", stderr)]
        self.assertEqual(len(names), 2)
        self.assertEqual(len(set(names)), 2)

    def test_distinguishes_same_class_different_methods(self):
        stderr = (
            "FAIL: test_aware_datetime_in_local_timezone "
            "(timezones.tests.SerializationTests)\n"
            "FAIL: test_aware_datetime_in_other_timezone "
            "(timezones.tests.SerializationTests)\n"
        )
        names = [f["qualified_name"] for f in parse_failures("", stderr)]
        self.assertEqual(len(set(names)), 2)

    def test_error_kind_recorded(self):
        stderr = "ERROR: test_x (a.b.C)\n"
        kinds = [f["kind"] for f in parse_failures("", stderr)]
        self.assertEqual(kinds, ["ERROR"])


class TestBaselineFailuresMatch(unittest.TestCase):
    def test_match_inside_pass_to_pass(self):
        rec = {"PASS_TO_PASS": ["test_foo (app.tests.MyTest)"]}
        failures = parse_failures("", "FAIL: test_foo (app.tests.MyTest)\n")
        self.assertEqual(
            baseline_failures_match(rec, failures),
            ["app.tests.MyTest.test_foo"])

    def test_no_false_positive_on_same_method_other_module(self):
        """实测踩过的坑：inspectdb 与 admin_docs 各有一个 test_custom_fields。

        官方 PASS_TO_PASS 含 admin_docs 的那个，实测失败的是 inspectdb 的，
        不得判成基线内失败。
        """
        rec = {"PASS_TO_PASS": ["test_custom_fields (admin_docs.test_views.TestFieldType)"]}
        failures = parse_failures("", "FAIL: test_custom_fields (inspectdb.tests.InspectDBTestCase)\n")
        self.assertEqual(baseline_failures_match(rec, failures), [])

    def test_no_baseline_record_means_no_hits(self):
        failures = parse_failures("", "FAIL: test_foo (app.tests.MyTest)\n")
        self.assertEqual(baseline_failures_match(None, failures), [])

    def test_pass_to_pass_given_as_json_string(self):
        rec = {"PASS_TO_PASS": json.dumps(["test_foo (app.tests.MyTest)"])}
        failures = parse_failures("", "FAIL: test_foo (app.tests.MyTest)\n")
        self.assertEqual(
            baseline_failures_match(rec, failures),
            ["app.tests.MyTest.test_foo"])

    def test_bare_method_entry_requires_bare_measured_name(self):
        rec = {"PASS_TO_PASS": ["test_foo"]}
        qualified = parse_failures("", "FAIL: test_foo (app.tests.MyTest)\n")
        self.assertEqual(baseline_failures_match(rec, qualified), [])
        bare = parse_failures("", "FAIL: test_foo\n")
        self.assertEqual(baseline_failures_match(rec, bare), ["test_foo"])


class TestSourceStateVerdict(unittest.TestCase):
    """源码状态探针的判据（实测踩过的坑：权限位差异被当成源码漂移）。

    django-10914 / 11179 的镜像 HEAD 比 base_commit 多出 6042 / 6060 个
    文件差异，但 shortstat 显示 0 insertions / 0 deletions —— 全部是 chmod。
    用 ``git diff --name-only`` 判会得到 container_source_not_at_base_commit，
    把健康环境误判成 infra_invalid。判据必须是**内容**是否变化。
    """

    def test_clean_instance_is_usable(self):
        """HEAD 就是 base_commit，无任何差异。"""
        self.assertIsNone(source_state_verdict("0", "yes"))

    def test_mode_only_diff_is_still_usable(self):
        """权限位差异（内容 0 个文件变）与 clean 等价。"""
        self.assertIsNone(source_state_verdict("0", "yes"))

    def test_content_change_is_rejected(self):
        self.assertEqual(
            source_state_verdict("1255", "yes"),
            "container_source_not_at_base_commit")

    def test_non_ancestor_is_rejected(self):
        self.assertEqual(
            source_state_verdict("0", "no"),
            "container_source_not_at_base_commit")

    def test_missing_marker_is_rejected(self):
        """探针没跑出结果 ≠ 验过了，一律判不可用。"""
        self.assertEqual(
            source_state_verdict(None, "yes"),
            "container_source_not_at_base_commit")
        self.assertEqual(
            source_state_verdict("0", None),
            "container_source_not_at_base_commit")


if __name__ == "__main__":
    unittest.main()