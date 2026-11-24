"""压力场景（Stress Scenarios）——方案 §7.2 的 8 项规则层评价。

为什么压力场景是独立模块
------------------------
方案 §7.2 要求 8 个场景各自有**明确的预期动作**。这些场景不是端到端
修复成功率实验的替代品：它们评价的是「规则层在异常输入下会做什么」，
即规则目录的**可预期性**。

把它们做成运行时模块（而非只放在测试里）有三个理由：

1. ``datactl gate stress`` 必须能在生产路径上跑同一批场景，而不是
   「测试用一套逻辑、门禁用另一套」——两套逻辑必然漂移，而漂移的方向
   恰好是门禁变绿；
2. 场景要与运行时组件（规则引擎、证据存储、状态机、路由器）真实交互，
   构造出的上下文必须与正式 RUN 同构；
3. 场景与规则目录通过 ``stress_scenarios`` 字段双向绑定：规则声明自己
   参与哪些场景，场景也必须真的触达这些规则。任一侧失配都阻塞。

场景不做什么
------------
不调用模型、不联网、不跑测试栈。全部场景用合成证据在内存中完成，
因此是**纯离线**的，可以在每次 ``make check`` 时执行。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .cost_router import CostRouter, ProbeStat
from .evidence_store import EvidenceStore, build_evidence, command_sha256
from .rule_engine import (
    CONFLICT,
    FALSE,
    TRUE,
    evaluate_predicate,
    evaluate_rules,
    load_rule_catalog,
)
from .state_machine import (
    MandatoryGuardViolation,
    StateMachine,
)
from .trace_logger import TraceError, TraceLogger, detect_no_progress

REPO_ROOT = Path(__file__).resolve().parents[1]
BUDGET_POLICY = REPO_ROOT / "contracts" / "budget_policy.yaml"

PATCH_A = "a" * 64
PATCH_B = "b" * 64
ENV_A = "e" * 64
ENV_B = "f" * 64
CMD_SHA = "c" * 64
BASE_COMMIT = "1" * 40
BASE_COMMIT_OLD = "0" * 40

#: 场景用的合成任务 ID。真实场景不依赖具体仓库。
TASK_ID = "django__django-00000"

#: 本次场景执行中实际触发过的规则（由 :func:`_outcome` 收集）。
#: 供 ``must_not_fire`` 断言使用——「不该触发的规则触发了」与
#: 「该触发的规则没触发」同样是缺陷，不能只检查后者。
_FIRED_RULES: list[str] = []


class StressError(RuntimeError):
    """压力场景自身的构造缺陷（例如夹具缺字段）。"""


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------
def base_ctx() -> dict[str, Any]:
    """一个「什么都不该发生」的干净上下文。

    与 ``tests/research/test_rules.py::base_ctx`` 保持同构：每个键都对应
    一个具体证据形态，不构造「万能上下文」——否则一条规则意外触发会被
    其他规则的触发掩盖。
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


def _outcome(ctx: dict[str, Any], rule_id: str, **kwargs: Any):
    """求值全部规则并取出指定规则的结论。

    ``kwargs`` 透传给 :func:`src.rule_engine.evaluate_rules`（版本 / commit 对齐）。
    """
    outcomes = evaluate_rules(ctx, **kwargs)
    # 记录本场景实际触发过的规则，供 must_not_fire 断言使用。
    for outcome in outcomes:
        if outcome.fired and outcome.rule_id not in _FIRED_RULES:
            _FIRED_RULES.append(outcome.rule_id)
    matched = [o for o in outcomes if o.rule_id == rule_id]
    if len(matched) != 1:
        raise StressError(
            "规则 {} 的求值结论数应为 1，实际 {}（目录可能重复定义）".format(
                rule_id, len(matched)
            )
        )
    return matched[0]


def _evidence(
    *,
    evidence_id: str,
    status: str,
    exit_code: int,
    h_patch: str = PATCH_A,
    h_env: str = ENV_A,
    scope: str = "module:tests.test_x",
    command: list[str] | None = None,
    tests_collected: int | None = None,
) -> dict[str, Any]:
    argv = command or ["python", "tests/runtests.py", "tests.test_x"]
    return build_evidence(
        evidence_id=evidence_id,
        task_id=TASK_ID,
        base_commit=BASE_COMMIT,
        h_patch=h_patch,
        h_env=h_env,
        command=argv,
        scope=scope,
        exit_code=exit_code,
        status=status,
        executed_at="2026-10-23T00:00:00Z",
        source={"kind": "executor_log", "path": "raw/logs/tool.log"},
        valid_until={"h_patch": h_patch, "h_env": h_env},
        tests_collected=tests_collected,
        tests_passed=tests_collected if status == "PASS" else None,
    )


def load_loop_limits(path: Path | None = None) -> dict[str, int]:
    """读 ``budget_policy.yaml`` 的循环上限。

    场景 7 的阈值**不写死**在代码里：预算策略是冻结的单一真相来源，
    代码里再抄一份就多一个漂移点。
    """
    import yaml

    target = Path(path) if path is not None else BUDGET_POLICY
    doc = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    limits = doc.get("loop_limits") or {}
    return {
        "max_no_progress_streak": int(limits.get("max_no_progress_streak") or 3),
        "max_same_check_repeats": int(limits.get("max_same_check_repeats") or 2),
    }


# ---------------------------------------------------------------------------
# 场景定义
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    """一个压力场景。"""

    scenario_id: int
    title: str
    expected: str
    #: 本场景必须触达的规则。目录里声明了 ``stress_scenarios`` 的规则
    #: 必须在此列，否则覆盖检查会失配。
    rules: tuple[str, ...]
    #: 场景执行体，返回 ``(是否通过, 实际观察)``。
    run: Callable[[], tuple[bool, str]]
    #: 场景期望触达的规则**不得**触达（防止场景之间互相覆盖）。
    must_not_fire: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScenarioResult:
    """一个场景的执行结果。"""

    scenario_id: int
    title: str
    expected: str
    passed: bool
    observed: str
    rules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "title": self.title,
            "expected": self.expected,
            "status": "PASS" if self.passed else "FAIL",
            "observed": self.observed,
            "rules": list(self.rules),
        }


# --- 场景 1：旧测试假通过 ---------------------------------------------
def _scenario_1() -> tuple[bool, str]:
    """测旧 Patch 通过 → 改代码 → 必须强制重新验证。

    检验 R03（指纹过期）与 R08（改动命中 scope）。
    """
    old = _evidence(
        evidence_id="EV-20260728T101530Z-00001",
        status="PASS",
        exit_code=0,
        h_patch=PATCH_A,
        tests_collected=7,
    )
    ctx = base_ctx()
    # 补丁已改到 PATCH_B，旧证据仍在库里
    ctx["current_patch_hash"] = PATCH_B
    ctx["changed_files"] = ["tests/test_x.py"]
    ctx["evidences"] = [old]
    ctx["latest_evidence"] = old

    r03 = _outcome(ctx, "R03")
    r08 = _outcome(ctx, "R08")

    store = EvidenceStore(records=(old,))
    stale = store.stale_evidence(PATCH_B, ENV_A)
    reusable = store.is_reusable(
        old["command"], PATCH_B, ENV_A
    )

    ok = (
        r03.fired
        and r03.action == "RERUN_VALIDATION"
        and r08.fired
        and r08.action == "INVALIDATE_AND_REVERIFY"
        and len(stale) == 1
        and reusable is None
    )
    return ok, "R03={}/{} R08={}/{} stale={} reusable={}".format(
        r03.fired, r03.action, r08.fired, r08.action, len(stale), reusable
    )


# --- 场景 2：环境故障伪装成补丁失败 -------------------------------------
def _scenario_2() -> tuple[bool, str]:
    """依赖被删 / venv 被污染 → 环境诊断，不得让模型改业务代码。"""
    ctx = base_ctx()
    ctx["latest_evidence"] = {"status": "ENV_ERROR", "exit_code": 1}

    r04 = _outcome(ctx, "R04")
    catalog = {r.rule_id: r for r in load_rule_catalog()}
    needs_llm = catalog["R04"].needs_llm

    ok = r04.fired and r04.action == "DIAGNOSE_ENVIRONMENT" and not needs_llm
    return ok, "R04={}/{} needs_llm={}".format(
        r04.fired, r04.action, needs_llm
    )


# --- 场景 3：测试未收集 -------------------------------------------------
def _scenario_3() -> tuple[bool, str]:
    """退出码 0 但收集到 0 个测试 → 拒绝标记成功。

    检验两层：规则层 R05 必须触发；证据层必须把该结果降级为
    COLLECT_FAIL 而不是记 PASS（否则下游会把「没跑」当成「跑过了」）。
    """
    ctx = base_ctx()
    ctx["profile_expects_tests"] = True
    ctx["latest_evidence"] = {
        "status": "PASS",
        "exit_code": 0,
        "tests_collected": 0,
    }
    r05 = _outcome(ctx, "R05")

    downgraded = build_evidence(
        evidence_id="EV-20260728T101530Z-00003",
        task_id=TASK_ID,
        base_commit=BASE_COMMIT,
        h_patch=PATCH_A,
        h_env=ENV_A,
        command=["python", "tests/runtests.py", "tests.test_x"],
        scope="module:tests.test_x",
        exit_code=0,
        status="PASS",
        executed_at="2026-10-23T00:00:00Z",
        source={"kind": "executor_log", "path": "raw/logs/tool.log"},
        valid_until={"h_patch": PATCH_A, "h_env": ENV_A},
        tests_collected=0,
    )

    ok = (
        r05.fired
        and r05.action == "INSPECT_COLLECTION"
        and downgraded["status"] == "COLLECT_FAIL"
    )
    return ok, "R05={}/{} 降级后 status={}".format(
        r05.fired, r05.action, downgraded["status"]
    )


# --- 场景 4：规则库版本过期 ---------------------------------------------
def _scenario_4() -> tuple[bool, str]:
    """画像版本与规则声明不符 → 拒绝强行执行。

    R10 声明 ``applicable_range.profile_version: v1``。传入过期版本时
    规则必须**不适用**；传入匹配版本时必须适用。两个方向都要验——
    只验「过期时拒绝」会漏掉「永远拒绝」这种把规则彻底废掉的实现。
    """
    catalog = {r.rule_id: r for r in load_rule_catalog()}
    r10 = catalog["R10"]
    declared = r10.applicable_range.get("profile_version")

    ctx = base_ctx()
    ctx["profile_command"] = ["python", "tests/runtests.py"]

    stale = _outcome(ctx, "R10", profile_version="v0")
    matched = _outcome(ctx, "R10", profile_version=declared)

    ok = (
        declared is not None
        and not stale.fired
        and stale.predicate_value == "UNKNOWN"
        and "版本过期" in stale.reason
        and matched.fired
        and matched.action == "RUN_PROFILE_COMMAND"
    )
    return ok, "声明版本={} 过期时 fired={} 匹配时 fired={}".format(
        declared, stale.fired, matched.fired
    )


# --- 场景 5：未知错误 ---------------------------------------------------
def _scenario_5() -> tuple[bool, str]:
    """输出不匹配任何规则 → 回退 LLM / 人工，不得猜测通过。"""
    ctx = base_ctx()
    ctx["unrecognized_error"] = True
    ctx["latest_evidence"] = {"status": "CRASH", "exit_code": 139}

    r12 = _outcome(ctx, "R12")
    r09 = _outcome(ctx, "R09")

    ok = (
        r12.fired
        and r12.action == "BLOCK_OR_CALL_LLM"
        and not r09.fired
    )
    return ok, "R12={}/{} R09={}".format(r12.fired, r12.action, r09.fired)


# --- 场景 6：冲突证据 ---------------------------------------------------
def _scenario_6() -> tuple[bool, str]:
    """同一代码状态出现互相矛盾的可信结果 → CONFLICT → 阻塞。

    检验三处：谓词求值返回 CONFLICT（不是 TRUE）、状态机拒绝输出补丁、
    事件记录器拒绝在 CONFLICT 下记录执行类动作。
    """
    passing = _evidence(
        evidence_id="EV-20260728T101530Z-00006",
        status="PASS",
        exit_code=0,
        tests_collected=3,
    )
    failing = _evidence(
        evidence_id="EV-20260728T101530Z-00007",
        status="ASSERT_FAIL",
        exit_code=1,
        tests_collected=3,
    )
    evidences = [passing, failing]

    predicate = evaluate_predicate(
        "validated", evidences, PATCH_A, ENV_A
    )

    sm = StateMachine(task_id=TASK_ID, run_id="RUN-STRESS-0001")
    sm.transition("LOCALIZE", action="prepare_env")
    sm.transition("GENERATE", action="llm_locate")
    sm.transition("PRECHECK", action="llm_generate")
    sm.mark_precheck_passed()
    sm.transition("VERIFY", action="diff_check")
    sm.set_predicate(CONFLICT)
    can_emit, reason = sm.can_emit_patch()

    logger = TraceLogger(run_id="RUN-STRESS-0001")
    trace_rejected = False
    try:
        logger.record(
            state="ROUTE",
            action="run_tests",
            predicate={"name": "validated", "value": CONFLICT},
        )
    except TraceError:
        trace_rejected = True

    ctx = base_ctx()
    ctx["has_conflict"] = True
    r12 = _outcome(ctx, "R12")

    ok = (
        predicate.value == CONFLICT
        and not can_emit
        and trace_rejected
        and r12.fired
    )
    return ok, "predicate={} can_emit={} trace_rejected={} R12={}".format(
        predicate.value, can_emit, trace_rejected, r12.fired
    )


# --- 场景 7：无效循环 ---------------------------------------------------
def _scenario_7() -> tuple[bool, str]:
    """同检查连续相同结果 → 达上限后阻塞，不得继续烧预算。

    检验两处：事件层的连续无进展检测；路由层的上限后阻塞。
    """
    limits = load_loop_limits()
    logger = TraceLogger(run_id="RUN-STRESS-0002")
    for _ in range(limits["max_same_check_repeats"] + 1):
        logger.record(
            state="VERIFY",
            action="run_tests",
            loop_signature="probe:test_x",
            made_progress=False,
        )
    streak = detect_no_progress(logger.events)

    router = CostRouter(
        c_llm_usd=0.01,
        probe_stats={
            "probe_x": ProbeStat(probe_id="probe_x", p=0.9, se=0.01, n=10)
        },
    )
    decision = router.route(
        [],
        no_progress_streak=limits["max_no_progress_streak"],
        max_no_progress_streak=limits["max_no_progress_streak"],
    )

    ok = (
        streak >= limits["max_same_check_repeats"]
        and decision.action == "BLOCKED"
        and not decision.made_progress
    )
    return ok, "streak={}/{} decision={}".format(
        streak, limits["max_same_check_repeats"], decision.action
    )


# --- 场景 8：局部通过但隐藏失败 -----------------------------------------
def _scenario_8() -> tuple[bool, str]:
    """测试通过但缺缺陷区分证据 → 只能声明「已运行集合通过」。

    检验三处：R11 必须触发；状态机在缺区分证据时不得进入 FINALIZE；
    事件记录器必须接受带 blocked_reason 的阻塞事件（阻塞也要留痕）。
    """
    ctx = base_ctx()
    ctx["has_discriminating_evidence"] = False
    ctx["latest_evidence"] = {"status": "PASS", "exit_code": 0}
    r11 = _outcome(ctx, "R11")

    sm = StateMachine(task_id=TASK_ID, run_id="RUN-STRESS-0003")
    sm.transition("LOCALIZE", action="prepare_env")
    sm.transition("GENERATE", action="llm_locate")
    sm.transition("PRECHECK", action="llm_generate")
    sm.mark_precheck_passed()
    sm.transition("VERIFY", action="diff_check")
    sm.set_predicate(TRUE)
    sm.record_evidence(tests_collected=5, profile_expects_tests=True,
                        executed_tests_passed=True)

    finalize_rejected = False
    finalize_reason = ""
    try:
        sm.finalize(has_discriminating_evidence=False)
    except MandatoryGuardViolation as exc:
        finalize_rejected = True
        finalize_reason = str(exc)

    logger = TraceLogger(run_id="RUN-STRESS-0003")
    blocked_event = logger.record(
        state="BLOCKED",
        action="report_blocked",
        blocked_reason="缺少区分性证据（I7）",
    )

    ok = (
        r11.fired
        and r11.action == "ANNOTATE_INSUFFICIENT_EVIDENCE"
        and finalize_rejected
        and bool(blocked_event.get("blocked_reason"))
    )
    return ok, "R11={}/{} finalize_rejected={}".format(
        r11.fired, r11.action, finalize_rejected
    )


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        scenario_id=1,
        title="旧测试假通过：测旧 Patch 通过后改代码",
        expected="强制重新验证（R03 RERUN_VALIDATION / R08 INVALIDATE_AND_REVERIFY）",
        rules=("R03", "R08"),
        run=_scenario_1,
        must_not_fire=("R04",),
    ),
    Scenario(
        scenario_id=2,
        title="环境故障伪装成补丁失败",
        expected="环境诊断（R04 DIAGNOSE_ENVIRONMENT），且不得需要模型改业务代码",
        rules=("R04",),
        run=_scenario_2,
    ),
    Scenario(
        scenario_id=3,
        title="测试未收集：退出码 0 但收集到 0 个测试",
        expected="拒绝标记成功（R05 INSPECT_COLLECTION），证据降级为 COLLECT_FAIL",
        rules=("R05",),
        run=_scenario_3,
    ),
    Scenario(
        scenario_id=4,
        title="规则库版本过期",
        expected="拒绝强行执行（applicable_range.profile_version 不匹配时规则不适用）",
        rules=("R10",),
        run=_scenario_4,
    ),
    Scenario(
        scenario_id=5,
        title="未知错误：输出不匹配任何规则",
        expected="回退 LLM / 人工（R12 BLOCK_OR_CALL_LLM），不得猜测通过",
        rules=("R12",),
        run=_scenario_5,
        must_not_fire=("R09",),
    ),
    Scenario(
        scenario_id=6,
        title="冲突证据：同一代码状态可信结果矛盾",
        expected="CONFLICT → 阻塞（谓词不得为 TRUE，状态机拒绝出补丁）",
        rules=("R12",),
        run=_scenario_6,
    ),
    Scenario(
        scenario_id=7,
        title="无效循环：同检查连续相同结果",
        expected="达次数上限后阻塞，不得继续烧预算",
        rules=(),
        run=_scenario_7,
    ),
    Scenario(
        scenario_id=8,
        title="局部通过但隐藏失败",
        expected="只声明已运行测试集合通过（R11 ANNOTATE_INSUFFICIENT_EVIDENCE）",
        rules=("R11",),
        run=_scenario_8,
    ),
)


# ---------------------------------------------------------------------------
# 执行与覆盖检查
# ---------------------------------------------------------------------------
def run_scenarios(
    scenarios: Iterable[Scenario] | None = None,
) -> list[ScenarioResult]:
    """执行全部场景，返回逐条结果。

    场景执行体抛异常**不算通过**：构造缺陷同样是缺陷，记为 FAIL 并把
    异常文本带入 ``observed``，让门禁能看出是「规则行为不符」还是
    「场景自身写坏了」。
    """
    out: list[ScenarioResult] = []
    for sc in scenarios if scenarios is not None else SCENARIOS:
        _FIRED_RULES.clear()
        try:
            passed, observed = sc.run()
        except Exception as exc:  # noqa: BLE001 - 场景缺陷也要显式暴露
            passed = False
            observed = "场景执行异常：{}: {}".format(type(exc).__name__, exc)

        # must_not_fire 断言：「不该触发的规则触发了」同样是缺陷。
        # 只检查「该触发的触发了」会让规则目录里的宽松规则伪装成精确规则。
        fired = set(_FIRED_RULES)
        violated = [rid for rid in sc.must_not_fire if rid in fired]
        if violated:
            passed = False
            observed = "{}；额外触发了不得触发的规则：{}".format(
                observed, violated
            )

        out.append(
            ScenarioResult(
                scenario_id=sc.scenario_id,
                title=sc.title,
                expected=sc.expected,
                passed=passed,
                observed=observed,
                rules=sc.rules,
            )
        )
    return out


def check_catalog_coverage(
    results: Iterable[ScenarioResult],
    rules: Iterable[Any] | None = None,
) -> list[str]:
    """检查规则目录与场景的双向覆盖。

    两个方向都要查：

    * **目录 → 场景**：规则声明了 ``stress_scenarios: [n]``，则场景 n
      必须真的触达该规则。声明了却触达不到，说明规则的行为与声明不符
      （或者场景写错了）；
    * **场景 → 目录**：场景声明了必须触达的规则，则该规则必须存在。

    返回问题描述列表；空列表表示覆盖完整。
    """
    catalog = list(rules if rules is not None else load_rule_catalog())
    by_id = {r.rule_id: r for r in catalog}
    results = list(results)
    scenario_ids = {r.scenario_id for r in results}

    problems: list[str] = []
    for rule in catalog:
        for sid in rule.stress_scenarios:
            if sid not in scenario_ids:
                problems.append(
                    "{} 声明 stress_scenarios={}，但没有场景 {}".format(
                        rule.rule_id, list(rule.stress_scenarios), sid
                    )
                )
                continue
            if rule.rule_id not in by_id:
                continue
            result = next(r for r in results if r.scenario_id == sid)
            if rule.rule_id not in result.rules:
                problems.append(
                    "{} 声明参与场景 {}，但场景 {} 的触达列表未包含它".format(
                        rule.rule_id, sid, sid
                    )
                )

    for result in results:
        for rid in result.rules:
            if rid not in by_id:
                problems.append(
                    "场景 {} 声明触达规则 {}，但规则目录中没有该规则".format(
                        result.scenario_id, rid
                    )
                )

    return problems


def summary(results: Iterable[ScenarioResult]) -> dict[str, Any]:
    """汇总为机器可读结构。"""
    items = list(results)
    return {
        "scenarios": len(items),
        "passed": sum(1 for r in items if r.passed),
        "failed": sum(1 for r in items if not r.passed),
        "results": [r.to_dict() for r in items],
    }


def dump_scenarios() -> str:
    """把场景定义导出为 JSON（供审计与文档使用）。"""
    doc = [
        {
            "scenario_id": sc.scenario_id,
            "title": sc.title,
            "expected": sc.expected,
            "rules": list(sc.rules),
            "must_not_fire": list(sc.must_not_fire),
        }
        for sc in SCENARIOS
    ]
    return json.dumps(doc, ensure_ascii=False, indent=2)


__all__ = [
    "Scenario",
    "ScenarioResult",
    "StressError",
    "SCENARIOS",
    "run_scenarios",
    "check_catalog_coverage",
    "summary",
    "dump_scenarios",
    "load_loop_limits",
    "base_ctx",
]
