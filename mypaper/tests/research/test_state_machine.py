"""ESM 状态机测试——状态转移与硬约束 I1/I3/I4/I5/I7。

设计原则：**每个「本应被拒绝」的路径都必须有一个用例断言它被拒绝**。
正向路径只证明「能走通」，不证明「走歪了会被拦住」；而硬约束的价值
全在后一半。

三类不可跨越的情形：

1. **守卫不满足**（I1 未预检查就进 VERIFY、I3 谓词非 TRUE 就出补丁、
   I5 零收集当作通过、I7 无区分性证据就声明成功）；
2. **转移非法**（跳状态、用当前状态不允许的动作、终态后继续走）；
3. **契约自身不合法**（出口指向不存在状态、死胡同状态、守卫缺 enforced_by）。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state_machine import (  # noqa: E402
    DELEGATED_GUARDS,
    GUARDS,
    STATE_ENTRY_GUARDS,
    GuardContext,
    IllegalTransition,
    MandatoryGuardViolation,
    StateMachine,
    WorkflowContract,
    WorkflowContractError,
    load_workflow,
    validate_guards_covered,
)

RUN_ID = "RUN-20261023T070425Z-66b032"
TASK_ID = "django__django-10554"


def _to_verify(sm: StateMachine) -> None:
    """把状态机推到 VERIFY，并带上已通过预检查的上下文。"""
    sm.transition("LOCALIZE", action="prepare_env")
    sm.transition("GENERATE", action="llm_locate")
    sm.transition("PRECHECK", action="llm_generate")
    sm.transition("VERIFY", action="diff_check", ctx=GuardContext(precheck_passed=True))


class ContractTests(unittest.TestCase):
    """工作流契约本身的校验。"""

    def setUp(self) -> None:
        self.contract = load_workflow()

    def test_real_contract_loads(self) -> None:
        self.assertEqual(self.contract.contract_id, "mypaper-workflow")
        self.assertIn("VERIFY", self.contract.states)
        self.assertIn("validated", self.contract.predicates)

    def test_every_declared_guard_has_an_execution_point(self) -> None:
        """契约声明的每条守卫都必须有实现或已登记委派。

        这条断言直接对应本轮修掉的缺陷：I2/I6 的判定落在
        ``evidence_store``，此前未被登记，导致构造函数直接抛错、
        整个 ESM 不可用。
        """
        declared = set(self.contract.mandatory)
        self.assertEqual(
            declared - set(GUARDS) - set(DELEGATED_GUARDS),
            set(),
            "存在既未实现也未委派的守卫",
        )

    def test_delegated_guards_point_at_real_attributes(self) -> None:
        """委派登记指向的属性必须真实存在。

        否则「委派」就退化成「放行」：属性被改名后 I6 会静默失去检查，
        而门禁只看行为，看不出检查函数不见了。
        """
        import importlib

        for gid, (module_name, attr_path) in DELEGATED_GUARDS.items():
            module = importlib.import_module(module_name)
            owner, _, attr = attr_path.partition(".")
            self.assertTrue(
                hasattr(module, owner) and hasattr(getattr(module, owner), attr),
                "守卫 {} 的执行点 {} 不存在".format(gid, attr_path),
            )

    def test_delegation_alone_cannot_satisfy_validation(self) -> None:
        """把委派登记清空后必须报错——证明登记不是可有可无的旁路。"""
        broken = WorkflowContract(
            contract_id=self.contract.contract_id,
            version=self.contract.version,
            applies_to_arms=self.contract.applies_to_arms,
            states=self.contract.states,
            predicates=self.contract.predicates,
            mandatory={"I9": {"statement": "s", "enforced_by": ["R01"]}},
            isolation=self.contract.isolation,
            event_log=self.contract.event_log,
        )
        with self.assertRaises(WorkflowContractError):
            validate_guards_covered(broken)

    def test_exit_to_unknown_state_is_rejected(self) -> None:
        import yaml

        doc = {
            "contract_id": "t",
            "states": [{"id": "A", "allowed_actions": [], "exit_to": ["NOWHERE"]}],
            "mandatory": {},
        }
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                         encoding="utf-8") as fh:
            yaml.safe_dump(doc, fh, allow_unicode=True)
            path = Path(fh.name)
        try:
            with self.assertRaises(WorkflowContractError):
                load_workflow(path)
        finally:
            path.unlink()

    def test_guard_without_enforced_by_is_rejected(self) -> None:
        """没有声明如何强制的守卫等于没有守卫，必须在加载期就拦。"""
        import tempfile

        import yaml

        doc = {
            "contract_id": "t",
            "states": [{"id": "A", "allowed_actions": [], "exit_to": []}],
            "mandatory": {"I1": {"statement": "无执行点"}},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                         encoding="utf-8") as fh:
            yaml.safe_dump(doc, fh, allow_unicode=True)
            path = Path(fh.name)
        try:
            with self.assertRaises(WorkflowContractError):
                load_workflow(path)
        finally:
            path.unlink()


class IllegalTransitionTests(unittest.TestCase):
    """转移与动作的合法性。"""

    def setUp(self) -> None:
        self.sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)

    def test_cannot_skip_to_verify_from_init(self) -> None:
        with self.assertRaises(IllegalTransition):
            self.sm.transition("VERIFY", action="run_tests")

    def test_cannot_use_action_outside_current_state(self) -> None:
        """INIT 只允许 prepare_env/load_profile/pin_commit。"""
        with self.assertRaises(IllegalTransition):
            self.sm.transition("LOCALIZE", action="llm_generate")

    def test_illegal_transition_reports_allowed_targets(self) -> None:
        """用**合法**动作触发，才能看到「出口不含目标」的报错。

        校验顺序是「先动作、后转移」，所以若动作本身越权，
        报的是动作错误而不是转移错误——这是刻意设计：
        动作越权是更表层的错误，先报它才能让调用方立刻看到问题所在。
        """
        try:
            self.sm.transition("FINALIZE", action="prepare_env")
        except IllegalTransition as exc:
            self.assertIn("INIT", str(exc))
            self.assertIn("LOCALIZE", str(exc))
        else:
            self.fail("非法转移应当抛异常")

    def test_illegal_action_is_reported_before_illegal_transition(self) -> None:
        """动作越权优先报错，即使目标状态也不可达。"""
        with self.assertRaises(IllegalTransition) as ctx:
            self.sm.transition("FINALIZE", action="emit_patch")
        self.assertIn("不允许动作", str(ctx.exception))

    def test_terminal_state_accepts_no_further_transition(self) -> None:
        self.sm.block("预算耗尽")
        self.assertTrue(self.sm.terminal)
        with self.assertRaises(IllegalTransition):
            self.sm.transition("LOCALIZE", action="prepare_env")

    def test_block_records_reason(self) -> None:
        self.sm.block("依赖安装失败，环境无效")
        self.assertEqual(self.sm.state, "BLOCKED")
        self.assertIn("环境无效", self.sm.blocked_reason or "")

    def test_block_is_reachable_from_init(self) -> None:
        """阻塞是合法结局，不是失败——必须有出口。"""
        self.assertIn("BLOCKED", self.sm.contract.state("INIT").exit_to)


class MandatoryGuardTests(unittest.TestCase):
    """硬约束 I1 / I3 / I4 / I5 / I7。"""

    def test_i1_blocks_verify_without_precheck(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        sm.transition("LOCALIZE", action="prepare_env")
        sm.transition("GENERATE", action="llm_locate")
        sm.transition("PRECHECK", action="llm_generate")
        with self.assertRaises(MandatoryGuardViolation) as ctx:
            sm.transition("VERIFY", action="diff_check")
        self.assertIn("I1", str(ctx.exception))

    def test_i1_passes_after_precheck_marked(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        sm.transition("LOCALIZE", action="prepare_env")
        sm.transition("GENERATE", action="llm_locate")
        sm.transition("PRECHECK", action="llm_generate")
        sm.mark_precheck_passed()
        sm.transition("VERIFY", action="diff_check")
        self.assertEqual(sm.state, "VERIFY")

    def test_i3_blocks_emit_patch_on_unknown(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        ok, reason = sm.can_emit_patch()
        self.assertFalse(ok)
        self.assertIn("UNKNOWN", reason)

    def test_i3_blocks_emit_patch_on_false(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        sm.set_predicate("FALSE")
        ok, _ = sm.can_emit_patch()
        self.assertFalse(ok)

    def test_i3_allows_emit_patch_only_on_true(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        sm.set_predicate("TRUE")
        ok, _ = sm.can_emit_patch()
        self.assertTrue(ok)

    def test_i4_conflict_is_never_treated_as_true(self) -> None:
        """CONFLICT 与 TRUE 在 I3 上的结果必须相反。"""
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        sm.set_predicate("CONFLICT")
        ok, reason = sm.can_emit_patch()
        self.assertFalse(ok)
        self.assertIn("I4", reason)

    def test_i5_zero_collected_forces_predicate_false(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        sm.set_predicate("TRUE")
        ctx = sm.record_evidence(0, True)
        self.assertEqual(ctx.predicate_value, "FALSE")
        ok, _ = sm.can_emit_patch()
        self.assertFalse(ok)

    def test_i5_zero_collected_overrides_claimed_pass(self) -> None:
        """调用方声称「测试都过了」也不能推翻零收集的事实。"""
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        ctx = sm.record_evidence(0, True, executed_tests_passed=True)
        self.assertFalse(ctx.executed_tests_passed)
        self.assertEqual(ctx.predicate_value, "FALSE")

    def test_i5_does_not_fire_when_profile_expects_no_tests(self) -> None:
        """画像声明无测试时零收集不算失效。"""
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        ctx = sm.record_evidence(0, False)
        self.assertNotEqual(ctx.predicate_value, "FALSE")

    def test_executed_tests_passed_defaults_to_false(self) -> None:
        """不声明就当作不知道；不知道就不能声明通过（I7 取向）。"""
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        ctx = sm.record_evidence(12, True)
        self.assertFalse(ctx.executed_tests_passed)

    def test_i7_blocks_finalize_without_discriminating_evidence(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.record_evidence(12, True, executed_tests_passed=True)
        sm.set_predicate("TRUE")
        with self.assertRaises(MandatoryGuardViolation) as ctx:
            sm.finalize(False)
        self.assertIn("I7", str(ctx.exception))

    def test_i7_blocks_finalize_when_tests_not_passed(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.record_evidence(12, True, executed_tests_passed=False)
        sm.set_predicate("TRUE")
        with self.assertRaises(MandatoryGuardViolation):
            sm.finalize(True)

    def test_finalize_needs_both_predicate_and_evidence(self) -> None:
        """谓词 TRUE 但缺区分性证据，仍不得声明完成。"""
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.record_evidence(12, True, executed_tests_passed=True)
        sm.set_predicate("CONFLICT")
        with self.assertRaises(MandatoryGuardViolation):
            sm.finalize(True)


class HappyPathTests(unittest.TestCase):
    """完整成功路径必须真的走得通。

    这些用例的存在理由是反直觉的：它们不测「拦得住什么」，而测
    「正常流程能跑完」。一个把所有路径都拦死的实现也能让上面所有
    守卫测试全绿，但那不是可用的系统——本轮 ``finalize`` 的动作越权
    问题正是这样逃逸的。
    """

    def test_full_path_reaches_finalize(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.record_evidence(12, True, executed_tests_passed=True)
        sm.set_predicate("TRUE")
        record = sm.finalize(True)
        self.assertEqual(record.to_state, "FINALIZE")
        self.assertEqual(sm.state, "FINALIZE")
        self.assertTrue(sm.terminal)

    def test_finalize_uses_action_legal_in_source_state(self) -> None:
        """转移动作必须属于离开状态的 allowed_actions。

        ``emit_patch`` 是 FINALIZE 内部动作，在 VERIFY 里不合法。
        """
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.record_evidence(12, True, executed_tests_passed=True)
        sm.set_predicate("TRUE")
        record = sm.finalize(True)
        self.assertIn(record.action, sm.contract.state("VERIFY").allowed_actions)

    def test_history_records_every_transition(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.record_evidence(12, True, executed_tests_passed=True)
        sm.set_predicate("TRUE")
        sm.finalize(True)
        states = [r.to_state for r in sm.history]
        self.assertEqual(
            states, ["LOCALIZE", "GENERATE", "PRECHECK", "VERIFY", "FINALIZE"]
        )
        self.assertEqual([r.seq for r in sm.history], [0, 1, 2, 3, 4])

    def test_verify_entry_records_which_guard_passed(self) -> None:
        """留痕里必须能看出是哪条守卫放行的。"""
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        record = [r for r in sm.history if r.to_state == "VERIFY"][0]
        self.assertEqual(record.guards_passed, STATE_ENTRY_GUARDS["VERIFY"])

    def test_finalize_entry_records_i3(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.record_evidence(12, True, executed_tests_passed=True)
        sm.set_predicate("TRUE")
        record = sm.finalize(True)
        self.assertIn("I3", record.guards_passed)


class RouteThroughStateTests(unittest.TestCase):
    """ROUTE 状态的多出口（方案 §4.1：ROUTE 可回退修复/生成）。

    注意动作的选择：按方案 §4.1，VERIFY 的 allowed_actions 只有
    select_tests / run_tests / record_evidence 三项，所以离开 VERIFY 触发
    路由的合法动作是 ``record_evidence``（验证得出可解释结果，需要决策）。
    用 ROUTE 专属的 ``eval_rules`` 去离开 VERIFY 会被正确拒绝——这是契约
    本身在起作用，不是缺陷。
    """

    def test_route_is_entered_with_record_evidence_action(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.transition("ROUTE", action="record_evidence")
        self.assertEqual(sm.state, "ROUTE")

    def test_route_owns_its_own_decision_actions(self) -> None:
        """eval_rules 属于 ROUTE，不允许在 VERIFY 使用。"""
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        with self.assertRaises(IllegalTransition):
            sm.transition("ROUTE", action="eval_rules")

    def test_route_can_go_back_to_generate(self) -> None:
        """ROUTE 决策为「需要修订」→ 回到 GENERATE。

        触发这次转移的动作是 ROUTE 自己的决策动作 ``cost_route``，
        不是 GENERATE 的 ``llm_generate``：动作归属于**离开**的那个状态。
        """
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.transition("ROUTE", action="record_evidence")
        sm.transition("GENERATE", action="cost_route")
        self.assertEqual(sm.state, "GENERATE")

    def test_target_state_action_cannot_be_used_as_exit_action(self) -> None:
        """用目标状态的动作去离开 ROUTE 会被拒绝（动作归属离开方）。"""
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.transition("ROUTE", action="record_evidence")
        with self.assertRaises(IllegalTransition):
            sm.transition("GENERATE", action="llm_generate")

    def test_route_can_block_on_conflict(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        _to_verify(sm)
        sm.transition("ROUTE", action="record_evidence")
        sm.block("同一 scope 出现 PASS 与 ASSERT_FAIL")
        self.assertEqual(sm.state, "BLOCKED")

    def test_unknown_predicate_value_is_rejected(self) -> None:
        sm = StateMachine(task_id=TASK_ID, run_id=RUN_ID)
        with self.assertRaises(ValueError):
            sm.set_predicate("MAYBE")


if __name__ == "__main__":
    unittest.main()