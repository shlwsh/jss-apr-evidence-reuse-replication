"""R01–R12 确定性规则的单测（方案 §4.4 逐条映射）。

方案 §4.4 为每条规则指定了门禁验证方式，本文件提供对应的测试入口：
``test_r01`` … ``test_r12``。这些用例**只验证规则层**：
规则在给定上下文下是否触发、动作是否与目录一致。规则层评价
不代替端到端修复成功率（方案 §7.2 明确这一区分）。

设计约束：

* 上下文里的每个键都对应一个具体的证据形态。测试不构造「万能上下文」，
  否则一条规则意外触发会被其他规则的触发掩盖。
* 每条规则除了「会触发」，还要验证「不该触发时不触发」：
  规则库的价值一半在命中率，另一半在不误报。
"""

from __future__ import annotations

import unittest
from typing import Any

from src.rule_engine import (
    RuleCatalogError,
    catalog_digest,
    evaluate_rules,
    fired_rules,
    load_rule_catalog,
    validate_conditions_covered,
)

PATCH_A = "a" * 64
PATCH_B = "b" * 64
ENV_A = "e" * 64
ENV_B = "f" * 64
CMD_SHA = "c" * 64


def base_ctx() -> dict[str, Any]:
    """一个「什么都不该发生」的干净上下文。

    每条规则的用例在此基础上**只**改动自己关心的键，
    这样一旦某条规则意外触发，原因一定来自用例本身。
    """
    return {
        "diff_check": {"failed": False},
        "syntax_check": {"failed": False},
        "current_patch_hash": PATCH_A,
        "current_env_hash": ENV_A,
        "evidences": [],
        "latest_evidence": {},
        "changed_files": [],
        "target_command_sha256": CMD_SHA,
        "profile_expects_tests": False,
        "has_discriminating_evidence": True,
        "profile_command": "",
        "has_conflict": False,
        "unrecognized_error": False,
    }


def outcome(ctx: dict[str, Any], rule_id: str):
    """求值全部规则并取出指定规则的结论。"""
    outcomes = evaluate_rules(ctx)
    matched = [o for o in outcomes if o.rule_id == rule_id]
    if len(matched) != 1:
        raise AssertionError(
            "规则 {} 的求值结论数应为 1，实际 {}（目录可能重复定义）".format(
                rule_id, len(matched)
            )
        )
    return matched[0]


class RuleCatalogIntegrityTests(unittest.TestCase):
    """目录自身的完整性：缺实现的条件会让规则永不触发，从而给出假绿。"""

    def test_catalog_contains_exactly_r01_to_r12(self) -> None:
        rules = load_rule_catalog()
        self.assertEqual(
            sorted(r.rule_id for r in rules),
            ["R{:02d}".format(i) for i in range(1, 13)],
        )

    def test_every_condition_is_implemented(self) -> None:
        validate_conditions_covered(load_rule_catalog())

    def test_catalog_is_ordered_by_priority(self) -> None:
        rules = load_rule_catalog()
        priorities = [r.priority for r in rules]
        self.assertEqual(priorities, sorted(priorities))

    def test_missing_condition_implementation_raises(self) -> None:
        """目录若引用未实现的 condition，必须报错而不是跳过。"""
        with self.assertRaises(RuleCatalogError):
            validate_conditions_covered(
                [type(load_rule_catalog()[0])(
                    rule_id="RX",
                    priority=999,
                    title="t",
                    description="d",
                    condition="no_such_condition",
                    action="BLOCK_OR_CALL_LLM",
                    on_unknown="BLOCK",
                    on_conflict="BLOCK",
                    mandatory=True,
                    needs_llm=False,
                    requires=(),
                    applicable_range={},
                    stress_scenarios=(),
                    gate_codes=(),
                )]
            )

    def test_catalog_digest_is_stable(self) -> None:
        self.assertEqual(catalog_digest(), catalog_digest())

    def test_catalog_digest_is_not_the_concat_of_rule_ids(self) -> None:
        """摘要必须覆盖文件内容，改内容则改摘要。"""
        digest = catalog_digest()
        self.assertEqual(len(digest), 64)
        self.assertNotEqual(digest, "R01R02R03R04R05R06R07R08R09R10R11R12")


class R01Tests(unittest.TestCase):
    """R01：git apply --check 非 0 → 输出冲突块。"""

    def test_r01(self) -> None:
        ctx = base_ctx()
        ctx["diff_check"] = {"failed": True, "exit_code": 1}
        result = outcome(ctx, "R01")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "REPORT_CONFLICT_BLOCKS")

    def test_r01_not_fired_on_clean_apply(self) -> None:
        ctx = base_ctx()
        ctx["diff_check"] = {"failed": False, "exit_code": 0}
        self.assertFalse(outcome(ctx, "R01").fired)

    def test_r01_requires_llm_for_regeneration(self) -> None:
        """R01 允许需要模型重新生成，但不得让模型直接改业务代码。"""
        rule = {r.rule_id: r for r in load_rule_catalog()}["R01"]
        self.assertTrue(rule.needs_llm)
        self.assertTrue(rule.mandatory)


class R02Tests(unittest.TestCase):
    """R02：compileall 非 0 → 位置化语法错误。"""

    def test_r02(self) -> None:
        ctx = base_ctx()
        ctx["syntax_check"] = {"failed": True, "exit_code": 1}
        result = outcome(ctx, "R02")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "REPORT_SYNTAX_ERROR")

    def test_r02_not_fired_on_clean_compile(self) -> None:
        ctx = base_ctx()
        ctx["syntax_check"] = {"failed": False, "exit_code": 0}
        self.assertFalse(outcome(ctx, "R02").fired)


class R03Tests(unittest.TestCase):
    """R03：证据 h_patch 与当前补丁指纹不一致 → 必须重跑验证。"""

    def test_r03(self) -> None:
        ctx = base_ctx()
        ctx["evidences"] = [
            {"h_patch": PATCH_B, "h_env": ENV_A, "status": "PASS", "scope": "module:tests.x"}
        ]
        result = outcome(ctx, "R03")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "RERUN_VALIDATION")

    def test_r03_not_fired_when_patch_matches(self) -> None:
        ctx = base_ctx()
        ctx["evidences"] = [
            {"h_patch": PATCH_A, "h_env": ENV_A, "status": "PASS", "scope": "module:tests.x"}
        ]
        self.assertFalse(outcome(ctx, "R03").fired)

    def test_r03_does_not_fire_without_current_patch(self) -> None:
        """没有当前补丁指纹时无从判断「失效」，不得凭空触发。"""
        ctx = base_ctx()
        ctx["current_patch_hash"] = None
        ctx["evidences"] = [{"h_patch": PATCH_B, "h_env": ENV_A, "status": "PASS"}]
        self.assertFalse(outcome(ctx, "R03").fired)


class R04Tests(unittest.TestCase):
    """R04：环境故障伪装成补丁失败 → 环境诊断，不得改业务代码。"""

    def test_r04(self) -> None:
        ctx = base_ctx()
        ctx["latest_evidence"] = {"status": "ENV_ERROR", "exit_code": 1}
        result = outcome(ctx, "R04")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "DIAGNOSE_ENVIRONMENT")

    def test_r04_does_not_need_llm(self) -> None:
        """环境诊断走确定性路径，不需要也不允许模型猜。"""
        rule = {r.rule_id: r for r in load_rule_catalog()}["R04"]
        self.assertFalse(rule.needs_llm)

    def test_r04_collect_fail_also_triggers(self) -> None:
        ctx = base_ctx()
        ctx["latest_evidence"] = {"status": "COLLECT_FAIL", "exit_code": 1}
        self.assertTrue(outcome(ctx, "R04").fired)


class R05Tests(unittest.TestCase):
    """R05：退出码 0 但 collected == 0 → 拒绝标记成功。"""

    def test_r05(self) -> None:
        ctx = base_ctx()
        ctx["profile_expects_tests"] = True
        ctx["latest_evidence"] = {
            "status": "PASS",
            "exit_code": 0,
            "tests_collected": 0,
        }
        result = outcome(ctx, "R05")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "INSPECT_COLLECTION")

    def test_r05_not_fired_when_profile_expects_no_tests(self) -> None:
        """画像声明该仓库本就没有测试时，collected == 0 不是异常。"""
        ctx = base_ctx()
        ctx["profile_expects_tests"] = False
        ctx["latest_evidence"] = {
            "status": "PASS",
            "exit_code": 0,
            "tests_collected": 0,
        }
        self.assertFalse(outcome(ctx, "R05").fired)

    def test_r05_not_fired_when_tests_were_collected(self) -> None:
        ctx = base_ctx()
        ctx["profile_expects_tests"] = True
        ctx["latest_evidence"] = {
            "status": "PASS",
            "exit_code": 0,
            "tests_collected": 12,
        }
        self.assertFalse(outcome(ctx, "R05").fired)


class R06Tests(unittest.TestCase):
    """R06：确定性超时 → 有界重试或缩小范围。"""

    def test_r06(self) -> None:
        ctx = base_ctx()
        ctx["latest_evidence"] = {"status": "TIMEOUT", "exit_code": 124}
        result = outcome(ctx, "R06")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "BOUNDED_RETRY")

    def test_r06_is_not_mandatory(self) -> None:
        """重试有次数上限，失败后转 R12 阻塞，不强制重试。"""
        rule = {r.rule_id: r for r in load_rule_catalog()}["R06"]
        self.assertFalse(rule.mandatory)


class R07Tests(unittest.TestCase):
    """R07：同命令 + 同补丁 + 同环境的有效证据可复用。"""

    def test_r07(self) -> None:
        ctx = base_ctx()
        ctx["latest_evidence"] = {
            "status": "PASS",
            "h_patch": PATCH_A,
            "h_env": ENV_A,
            "command_sha256": CMD_SHA,
        }
        result = outcome(ctx, "R07")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "REUSE_EVIDENCE")

    def test_r07_not_fired_when_patch_changed(self) -> None:
        """命令相同但补丁变了不得复用——这是 R03 要处理的场景。"""
        ctx = base_ctx()
        ctx["latest_evidence"] = {
            "status": "PASS",
            "h_patch": PATCH_B,
            "h_env": ENV_A,
            "command_sha256": CMD_SHA,
        }
        self.assertFalse(outcome(ctx, "R07").fired)

    def test_r07_not_fired_when_env_changed(self) -> None:
        ctx = base_ctx()
        ctx["latest_evidence"] = {
            "status": "PASS",
            "h_patch": PATCH_A,
            "h_env": ENV_B,
            "command_sha256": CMD_SHA,
        }
        self.assertFalse(outcome(ctx, "R07").fired)

    def test_r07_not_fired_when_command_differs(self) -> None:
        ctx = base_ctx()
        ctx["latest_evidence"] = {
            "status": "PASS",
            "h_patch": PATCH_A,
            "h_env": ENV_A,
            "command_sha256": "d" * 64,
        }
        self.assertFalse(outcome(ctx, "R07").fired)


class R08Tests(unittest.TestCase):
    """R08：补丁改动命中证据 scope → 清理证据并重验。"""

    def test_r08(self) -> None:
        ctx = base_ctx()
        ctx["changed_files"] = ["tests/test_foo.py"]
        ctx["evidences"] = [
            {"scope": "file:tests/test_foo.py", "h_patch": PATCH_A, "status": "PASS"}
        ]
        result = outcome(ctx, "R08")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "INVALIDATE_AND_REVERIFY")

    def test_r08_module_scope_matches_prefix(self) -> None:
        ctx = base_ctx()
        ctx["changed_files"] = ["tests/test_bar.py"]
        ctx["evidences"] = [
            {"scope": "module:tests", "h_patch": PATCH_A, "status": "PASS"}
        ]
        self.assertTrue(outcome(ctx, "R08").fired)

    def test_r08_module_scope_matches_module_file(self) -> None:
        """模块自身文件被改 → 模块级证据同样失效。

        ``module:tests.test_x`` 对应 ``tests/test_x.py``。只匹配目录前缀
        会漏判「测试模块文件被改」这一最常见的失效场景。
        """
        ctx = base_ctx()
        ctx["changed_files"] = ["tests/test_x.py"]
        ctx["evidences"] = [
            {"scope": "module:tests.test_x", "h_patch": PATCH_A, "status": "PASS"}
        ]
        self.assertTrue(outcome(ctx, "R08").fired)

    def test_r08_not_fired_on_unrelated_change(self) -> None:
        ctx = base_ctx()
        ctx["changed_files"] = ["src/other.py"]
        ctx["evidences"] = [
            {"scope": "file:tests/test_foo.py", "h_patch": PATCH_A, "status": "PASS"}
        ]
        self.assertFalse(outcome(ctx, "R08").fired)


class R09Tests(unittest.TestCase):
    """R09：断言失败且代码版本一致 → 提炼断言与上下文。"""

    def test_r09(self) -> None:
        ctx = base_ctx()
        ctx["latest_evidence"] = {
            "status": "ASSERT_FAIL",
            "h_patch": PATCH_A,
            "h_env": ENV_A,
        }
        result = outcome(ctx, "R09")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "EXTRACT_ASSERTION")

    def test_r09_not_fired_when_version_inconsistent(self) -> None:
        """版本不一致时先补证据，不允许走语义修复路径。"""
        ctx = base_ctx()
        ctx["latest_evidence"] = {
            "status": "ASSERT_FAIL",
            "h_patch": PATCH_B,
            "h_env": ENV_A,
        }
        self.assertFalse(outcome(ctx, "R09").fired)


class R10Tests(unittest.TestCase):
    """R10：构建/测试命令由画像唯一决定 → 直接执行，不问模型。"""

    def test_r10(self) -> None:
        ctx = base_ctx()
        ctx["profile_command"] = ["python", "-m", "pytest", "tests/"]
        result = outcome(ctx, "R10")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "RUN_PROFILE_COMMAND")

    def test_r10_not_fired_without_profile_command(self) -> None:
        ctx = base_ctx()
        ctx["profile_command"] = ""
        self.assertFalse(outcome(ctx, "R10").fired)

    def test_r10_does_not_need_llm(self) -> None:
        rule = {r.rule_id: r for r in load_rule_catalog()}["R10"]
        self.assertFalse(rule.needs_llm)


class R11Tests(unittest.TestCase):
    """R11：测试通过但缺少缺陷区分证据 → 只能声明已运行集合通过。"""

    def test_r11(self) -> None:
        ctx = base_ctx()
        ctx["has_discriminating_evidence"] = False
        ctx["latest_evidence"] = {"status": "PASS", "exit_code": 0}
        result = outcome(ctx, "R11")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "ANNOTATE_INSUFFICIENT_EVIDENCE")

    def test_r11_not_fired_with_discriminating_evidence(self) -> None:
        ctx = base_ctx()
        ctx["has_discriminating_evidence"] = True
        ctx["latest_evidence"] = {"status": "PASS", "exit_code": 0}
        self.assertFalse(outcome(ctx, "R11").fired)


class R12Tests(unittest.TestCase):
    """R12：未识别错误 / 规则冲突 → 阻塞或回退模型，绝不猜测通过。"""

    def test_r12_on_unrecognized_error(self) -> None:
        ctx = base_ctx()
        ctx["unrecognized_error"] = True
        result = outcome(ctx, "R12")
        self.assertTrue(result.fired)
        self.assertEqual(result.action, "BLOCK_OR_CALL_LLM")

    def test_r12_on_conflict(self) -> None:
        ctx = base_ctx()
        ctx["has_conflict"] = True
        self.assertTrue(outcome(ctx, "R12").fired)

    def test_r12_on_crash(self) -> None:
        ctx = base_ctx()
        ctx["latest_evidence"] = {"status": "CRASH", "exit_code": 139}
        self.assertTrue(outcome(ctx, "R12").fired)

    def test_r12_not_fired_on_ordinary_failure(self) -> None:
        """普通断言失败由 R09 处理，不该被 R12 吞掉。"""
        ctx = base_ctx()
        ctx["latest_evidence"] = {
            "status": "ASSERT_FAIL",
            "h_patch": PATCH_A,
            "h_env": ENV_A,
        }
        self.assertFalse(outcome(ctx, "R12").fired)


class RuleFiringSummaryTests(unittest.TestCase):
    """一次求值返回全部规则的结论，调用方据此核对「评估过」与「执行过」。"""

    def test_all_rules_are_evaluated(self) -> None:
        outcomes = evaluate_rules(base_ctx())
        self.assertEqual(len(outcomes), 12)

    def test_fired_rules_preserves_priority_order(self) -> None:
        ctx = base_ctx()
        ctx["diff_check"] = {"failed": True}
        ctx["syntax_check"] = {"failed": True}
        fired = fired_rules(evaluate_rules(ctx))
        self.assertEqual(fired, ["R01", "R02"])

    def test_unfired_rules_report_falsely_not_unknown(self) -> None:
        """条件不成立是 FALSE，不是 UNKNOWN——两者处置不同。"""
        result = outcome(base_ctx(), "R01")
        self.assertEqual(result.predicate_value, "FALSE")

    def test_no_rule_fires_on_clean_context(self) -> None:
        self.assertEqual(fired_rules(evaluate_rules(base_ctx())), [])


if __name__ == "__main__":
    unittest.main()
