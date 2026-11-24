"""证据状态机（ESM）——阶段、合法转移与不可跨越的硬约束。

本模块是 ``contracts/workflow.yaml`` 的运行时实现。状态、允许动作、
转移目标**全部从契约读入**，本模块不内嵌任何状态语义：契约改则行为改。
理由与 :mod:`src.rule_engine` 相同——散落两处口径必然漂移，而漂移的表现
是「某个转移悄悄允许了」，门禁从行为上根本看不出来。

硬约束 I1–I7 的落点
--------------------
===================== ========================================================
约束                  本模块中的执行点
===================== ========================================================
I1 预检查未过不进 VERIFY :meth:`StateMachine.transition` 的守卫检查
I3 未经 validated 不出补丁 :meth:`StateMachine.can_emit_patch`
I4 CONFLICT 不得当 TRUE   :meth:`StateMachine.transition` 直接拒绝
I5 零收集不得标记成功      :meth:`StateMachine.record_evidence`
I7 只能声明已运行集合通过  :meth:`StateMachine.finalize`
===================== ========================================================

I2 / I3 / I6 属于证据有效性维度，落在 :mod:`src.evidence_store` 与
:mod:`src.rule_engine`；本模块只在状态转移时**引用**它们的结论，
不重复实现判定口径。

一个刻意的设计选择
------------------
``transition`` 遇到非法转移时**抛异常**而不是返回错误码。状态机的
用途是「让不可能的路径不可表达」；如果非法转移只返回一个错误值，
调用方很可能把它当成一次普通的业务失败继续往下走，
于是「补丁未经预检查就进了 VERIFY」这条路径又活了。抛异常让这类
路径在第一次尝试时就中断，栈里还能看到是谁发起的。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

try:  # PyYAML 是方案允许的唯二第三方依赖之一
    import yaml
except ImportError as exc:  # pragma: no cover - 环境问题
    raise RuntimeError("state_machine 需要 PyYAML") from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "contracts" / "workflow.yaml"

#: 终态。到达终态后不接受任何进一步转移。
TERMINAL_STATES = frozenset({"FINALIZE", "BLOCKED"})


class WorkflowContractError(RuntimeError):
    """工作流契约本身不合法（缺状态、转移指向不存在状态等）。"""


class IllegalTransition(RuntimeError):
    """非法状态转移或非法动作。

    刻意与普通业务失败区分：前者是「实现或调用方违反了工作流契约」，
    属于工程缺陷；后者是「工作流正常地做出了拒绝决定」。
    """


class MandatoryGuardViolation(RuntimeError):
    """硬约束 I1–I7 被试图跨越。"""


@dataclass(frozen=True)
class StateSpec:
    """单个状态的规格，来自 ``contracts/workflow.yaml``。"""

    state_id: str
    entry_condition: str
    allowed_actions: tuple[str, ...]
    exit_to: tuple[str, ...]
    exit_condition: str


@dataclass(frozen=True)
class PredicateSpec:
    """四值谓词规格。"""

    name: str
    domain: str
    values: tuple[str, ...]
    true_requires: tuple[str, ...]
    false_requires: tuple[str, ...]
    unknown_triggers: tuple[str, ...]
    conflict_triggers: tuple[str, ...]


@dataclass(frozen=True)
class WorkflowContract:
    """工作流契约的运行时视图。"""

    contract_id: str
    version: str
    applies_to_arms: tuple[str, ...]
    states: dict[str, StateSpec]
    predicates: dict[str, PredicateSpec]
    mandatory: dict[str, dict[str, Any]]
    isolation: dict[str, Any]
    event_log: dict[str, Any]

    def state(self, state_id: str) -> StateSpec:
        try:
            return self.states[state_id]
        except KeyError as exc:
            raise WorkflowContractError("未知状态：{}".format(state_id)) from exc

    def guard(self, guard_id: str) -> dict[str, Any]:
        try:
            return self.mandatory[guard_id]
        except KeyError as exc:
            raise WorkflowContractError(
                "未知强制守卫：{}（契约声明了 {}）".format(
                    guard_id, sorted(self.mandatory)
                )
            ) from exc


def load_workflow(path: Path | None = None) -> WorkflowContract:
    """加载并校验工作流契约。

    校验点：

    * ``states`` 非空，且每个 ``exit_to`` 都指向已声明状态；
    * 每个状态至少有一个合法出口（否则会走进死胡同）；
    * ``mandatory`` 的守卫 ID 形如 ``I\\d+``；
    * 每个守卫都声明了 ``statement`` 与 ``enforced_by``——
      没有声明如何强制的守卫等于没有守卫。
    """
    target = Path(path) if path is not None else CONTRACT_PATH
    if not target.is_file():
        raise WorkflowContractError("工作流契约不存在：{}".format(target))

    doc = yaml.safe_load(target.read_text(encoding="utf-8")) or {}

    states: dict[str, StateSpec] = {}
    for raw in doc.get("states") or []:
        sid = str(raw.get("id") or "")
        if not sid:
            raise WorkflowContractError("状态缺少 id")
        if sid in states:
            raise WorkflowContractError("状态重复：{}".format(sid))
        states[sid] = StateSpec(
            state_id=sid,
            entry_condition=str(raw.get("entry_condition") or ""),
            allowed_actions=tuple(raw.get("allowed_actions") or ()),
            exit_to=tuple(raw.get("exit_to") or ()),
            exit_condition=str(raw.get("exit_condition") or ""),
        )

    if not states:
        raise WorkflowContractError("契约未声明任何状态")

    for spec in states.values():
        for target_state in spec.exit_to:
            if target_state not in states:
                raise WorkflowContractError(
                    "状态 {} 的出口 {} 未在契约中声明".format(spec.state_id, target_state)
                )
        if not spec.exit_to and spec.state_id not in TERMINAL_STATES:
            raise WorkflowContractError(
                "状态 {} 不是终态却没有出口，会走进死胡同".format(spec.state_id)
            )

    predicates: dict[str, PredicateSpec] = {}
    for raw in doc.get("predicates") or []:
        name = str(raw.get("name") or "")
        if not name:
            raise WorkflowContractError("谓词缺少 name")
        predicates[name] = PredicateSpec(
            name=name,
            domain=str(raw.get("domain") or ""),
            values=tuple(raw.get("values") or ()),
            true_requires=tuple(raw.get("true_requires") or ()),
            false_requires=tuple(raw.get("false_requires") or ()),
            unknown_triggers=tuple(raw.get("unknown_triggers") or ()),
            conflict_triggers=tuple(raw.get("conflict_triggers") or ()),
        )

    mandatory: dict[str, dict[str, Any]] = {}
    for gid, body in (doc.get("mandatory") or {}).items():
        if not gid.startswith("I") or not gid[1:].isdigit():
            raise WorkflowContractError("非法守卫 ID：{}".format(gid))
        if not isinstance(body, dict):
            raise WorkflowContractError("守卫 {} 的定义必须是映射".format(gid))
        for required in ("statement", "enforced_by"):
            if not body.get(required):
                raise WorkflowContractError(
                    "守卫 {} 缺少 {}：没有声明如何强制的守卫等于没有守卫".format(
                        gid, required
                    )
                )
        mandatory[gid] = dict(body)

    return WorkflowContract(
        contract_id=str(doc.get("contract_id") or ""),
        version=str(doc.get("version") or ""),
        applies_to_arms=tuple(doc.get("applies_to_arms") or ()),
        states=states,
        predicates=predicates,
        mandatory=mandatory,
        isolation=dict(doc.get("isolation") or {}),
        event_log=dict(doc.get("event_log") or {}),
    )


# ---------------------------------------------------------------------------
# 守卫上下文
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardContext:
    """一次转移判定所需的全部事实。

    刻意做成「显式传入」而不是让状态机去全局查证：
    守卫判定依赖哪些事实必须一眼可见，否则「这条路径为什么被放行」
    无法回答，审计也就无从下手。
    """

    #: 补丁是否已通过 diff_check 与 syntax_check（I1）。
    precheck_passed: bool = False
    #: 四值谓词 ``validated`` 的取值（I3 / I4）。
    predicate_value: str = "UNKNOWN"
    #: 最近一次证据的收集测试数；None 表示无证据（I5）。
    tests_collected: int | None = None
    #: 画像是否声明「应有测试」（I5 的前提）。
    profile_expects_tests: bool = False
    #: 已运行测试集合是否全通过（I7）。
    executed_tests_passed: bool = False
    #: 是否具备区分「真修复」与「恰好绕过断言」的证据（I7）。
    has_discriminating_evidence: bool = False
    #: 区分性证据的执行器记录 ID；模型文本不能写入。
    discriminating_evidence_ids: tuple[str, ...] = ()


#: 守卫 → 判定函数。返回 ``(是否放行, 理由)``。
#: 放行条件全部为「证据齐备」，任何缺失都判不放行——
#: 这与「不写清楚时阻塞比放行安全」是同一条原则。
GuardFn = Callable[[GuardContext], tuple[bool, str]]


def _guard_i1(ctx: GuardContext) -> tuple[bool, str]:
    if ctx.precheck_passed:
        return True, "预检查已通过（diff_check + syntax_check）"
    return False, "I1：补丁尚未通过 diff_check 与 syntax_check，不得进入 VERIFY"


def _guard_i3(ctx: GuardContext) -> tuple[bool, str]:
    if ctx.predicate_value == "TRUE":
        return True, "validated(candidate) == TRUE"
    if ctx.predicate_value == "CONFLICT":
        return False, "I4：谓词为 CONFLICT，判定不可信，不得当作 TRUE"
    if ctx.predicate_value == "FALSE":
        return False, "I3：validated(candidate) == FALSE，不得输出补丁"
    return False, "I3：validated(candidate) == UNKNOWN，事实不足，不得输出补丁"


def _guard_i4(ctx: GuardContext) -> tuple[bool, str]:
    if ctx.predicate_value == "CONFLICT":
        return False, "I4：CONFLICT 不得被当作 TRUE 执行动作"
    return True, "谓词非 CONFLICT"


def _guard_i5(ctx: GuardContext) -> tuple[bool, str]:
    if ctx.tests_collected == 0 and ctx.profile_expects_tests:
        return False, "I5：收集测试数为 0 且画像声明应有测试，不得标记成功"
    return True, "无零收集问题"


def _guard_i7(ctx: GuardContext) -> tuple[bool, str]:
    if not ctx.executed_tests_passed:
        return False, "I7：已运行测试集合未全部通过，不得声明通过"
    if not ctx.has_discriminating_evidence:
        return (
            False,
            "I7：缺少区分「真修复」与「恰好绕过断言」的证据，"
            "只能声明已运行测试集合通过",
        )
    return True, "已运行测试集合通过且具备区分性证据"


GUARDS: dict[str, GuardFn] = {
    "I1": _guard_i1,
    "I3": _guard_i3,
    "I4": _guard_i4,
    "I5": _guard_i5,
    "I7": _guard_i7,
}

#: 目标状态 → 进入该状态前必须全部通过的守卫。
#:
#: 只列**进入时**需要检查的守卫。I5 / I7 作用于「标记成功」而非「进入某状态」，
#: 由 :meth:`StateMachine.record_evidence` 与 :meth:`StateMachine.finalize` 单独把关。
#: 把它们塞进转移表会让每一次转移都去问「测试收集数是多少」，
#: 而在 PRECHECK 阶段这个问题根本无意义。
STATE_ENTRY_GUARDS: dict[str, tuple[str, ...]] = {
    "VERIFY": ("I1",),
    "FINALIZE": ("I3",),
}


#: 委派守卫：契约声明、但判定口径落在别处的硬约束。
#:
#: I2（证据的 h_patch 不得跨补丁）与 I6（复用须三相等）是**证据有效性维度**
#: 的约束，输入是证据元组而非状态机上下文。把它们塞进 :data:`GUARDS` 就得
#: 给 :class:`GuardContext` 再加一串证据字段，而那些字段在 PRECHECK /
#: GENERATE 阶段根本没有意义——那时证据还不存在。
#:
#: 因此这里登记委派关系而不是复制判定。登记必须指向真实存在的实现：
#: :func:`validate_guards_covered` 会导入模块并核对属性，属性被改名或删除
#: 时立刻报错。这样「委派」不等于「放行」——它只是把「在哪判定」这件事
#: 写明，并让写错的位置照样红。
DELEGATED_GUARDS: dict[str, tuple[str, str]] = {
    # guard_id -> (模块路径, 该模块中承载判定的属性名)
    "I2": ("src.evidence_store", "EvidenceStore.stale_evidence"),
    "I6": ("src.evidence_store", "EvidenceStore.is_reusable"),
}


def validate_guards_covered(contract: WorkflowContract) -> None:
    """确保契约声明的每条守卫都有**真实的**执行点。

    与 :func:`src.rule_engine.validate_conditions_covered` 同一原则：
    缺实现时必须报错而不是跳过。守卫缺实现意味着这条硬约束在运行时根本
    没有被检查，而门禁只看行为，看不出「检查函数不存在」。

    三种失配都算缺实现：

    1. 既不在 :data:`GUARDS`（本模块内判定）也不在 :data:`DELEGATED_GUARDS`
       （委派判定）；
    2. 委派登记指向的模块无法导入；
    3. 委派登记指向的属性在目标模块上不存在——例如有人把
       ``EvidenceStore.is_reusable`` 改名后忘了回来更新本表。
       此时若静默放过，I6 就从「有检查」变成「无检查」，而门禁看不出来。
    """
    import importlib

    declared = set(contract.mandatory)
    missing = sorted(declared - set(GUARDS) - set(DELEGATED_GUARDS))
    if missing:
        raise WorkflowContractError(
            "契约声明了既未实现也未委派的守卫：{}；"
            "请在 src/state_machine.py 的 GUARDS 或 DELEGATED_GUARDS 中登记".format(
                ", ".join(missing)
            )
        )

    for gid in sorted(declared & set(DELEGATED_GUARDS)):
        module_name, attr_path = DELEGATED_GUARDS[gid]
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise WorkflowContractError(
                "守卫 {} 委派给 {}，但该模块无法导入：{}".format(gid, module_name, exc)
            ) from exc
        owner, _, attr = attr_path.partition(".")
        if not hasattr(module, owner) or not hasattr(getattr(module, owner), attr):
            raise WorkflowContractError(
                "守卫 {} 的执行点 {} 不存在：{} 的判定已丢失，"
                "必须同步更新 DELEGATED_GUARDS".format(gid, attr_path, module_name)
            )


# ---------------------------------------------------------------------------
# 状态机
# ---------------------------------------------------------------------------


@dataclass
class TransitionRecord:
    """一次状态转移的留痕。"""

    seq: int
    from_state: str
    to_state: str
    action: str
    at: str
    guards_passed: tuple[str, ...] = ()


@dataclass
class StateMachine:
    """ESM 运行时。

    典型用法::

        sm = StateMachine(task_id="django__django-10554", run_id="RUN-...")
        sm.prepare_env()                     # INIT -> LOCALIZE
        sm.transition("GENERATE", action="llm_generate")
    """

    task_id: str
    run_id: str
    arm: str | None = None
    contract: WorkflowContract = field(default_factory=load_workflow)
    state: str = "INIT"
    context: GuardContext = field(default_factory=GuardContext)
    history: list[TransitionRecord] = field(default_factory=list)
    #: 进入 BLOCKED 的原因。终态必须给出原因——
    #: 门禁 ``DQ-GATE-CONFLICT-001`` 靠它判断阻塞是不是有据可依。
    blocked_reason: str | None = None
    _seq: int = 0
    _clock: Callable[[], str] | None = None

    def __post_init__(self) -> None:
        validate_guards_covered(self.contract)
        if self.state not in self.contract.states:
            raise WorkflowContractError("初始状态未在契约中声明：{}".format(self.state))

    # -- 时间 ---------------------------------------------------------------

    def _now(self) -> str:
        if self._clock is not None:
            return self._clock()
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # -- 查询 ---------------------------------------------------------------

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    def allowed_actions(self) -> tuple[str, ...]:
        return self.contract.state(self.state).allowed_actions

    def can(self, action: str) -> bool:
        """该动作在当前状态下是否合法。"""
        return action in self.allowed_actions()

    def can_exit_to(self, target: str) -> bool:
        return target in self.contract.state(self.state).exit_to

    # -- 守卫 ---------------------------------------------------------------

    def _check_guards(
        self, target: str, ctx: GuardContext | None = None
    ) -> tuple[str, ...]:
        """检查进入目标状态所需的全部守卫。

        返回通过的守卫 ID；任一守卫不通过即抛
        :class:`MandatoryGuardViolation`。
        """
        context = ctx if ctx is not None else self.context
        passed: list[str] = []
        for gid in STATE_ENTRY_GUARDS.get(target, ()):
            fn = GUARDS.get(gid)
            if fn is None:  # pragma: no cover - validate_guards_covered 已拦
                raise WorkflowContractError("守卫未实现：{}".format(gid))
            ok, reason = fn(context)
            if not ok:
                raise MandatoryGuardViolation(
                    "{}（守卫 {}：{}）".format(reason, gid, self.contract.guard(gid)["statement"])
                )
            passed.append(gid)
        return tuple(passed)

    # -- 转移 ---------------------------------------------------------------

    def transition(
        self,
        target: str,
        action: str = "",
        ctx: GuardContext | None = None,
    ) -> TransitionRecord:
        """执行一次状态转移。

        顺序刻意是「先查动作合法 → 再查转移合法 → 最后查守卫」：
        动作非法是最表层的错误，先报它能让调用方立刻看到问题所在；
        守卫放最后，是因为守卫是最后一道防线，只有在前两层都通过后
        才有资格评估。
        """
        if self.terminal:
            raise IllegalTransition(
                "已处于终态 {}，不接受任何转移".format(self.state)
            )

        if action and not self.can(action):
            raise IllegalTransition(
                "状态 {} 不允许动作 {}（允许：{}）".format(
                    self.state, action, list(self.allowed_actions())
                )
            )

        if not self.can_exit_to(target):
            raise IllegalTransition(
                "状态 {} 的出口不含 {}（允许：{}）".format(
                    self.state, target, list(self.contract.state(self.state).exit_to)
                )
            )

        passed = self._check_guards(target, ctx)

        record = TransitionRecord(
            seq=self._seq,
            from_state=self.state,
            to_state=target,
            action=action,
            at=self._now(),
            guards_passed=passed,
        )
        self._seq += 1
        self.history.append(record)
        self.state = target
        if ctx is not None:
            self.context = ctx
        return record

    def block(self, reason: str) -> TransitionRecord:
        """进入 BLOCKED 并记录原因。

        BLOCKED 是终态，且**不需要**通过守卫——阻塞是合法结局，
        不是失败。若把它也纳入守卫链，就会出现「因为不满足条件所以
        阻塞，而阻塞本身又不满足条件」的死锁。
        """
        if self.terminal:
            raise IllegalTransition("已处于终态 {}，无法再阻塞".format(self.state))
        if not self.can_exit_to("BLOCKED"):
            raise IllegalTransition(
                "状态 {} 的出口不含 BLOCKED".format(self.state)
            )
        record = TransitionRecord(
            seq=self._seq,
            from_state=self.state,
            to_state="BLOCKED",
            action="report_blocked",
            at=self._now(),
            guards_passed=(),
        )
        self._seq += 1
        self.history.append(record)
        self.state = "BLOCKED"
        self.blocked_reason = reason
        return record

    # -- 证据与结论 ---------------------------------------------------------

    def record_evidence(
        self,
        tests_collected: int | None,
        profile_expects_tests: bool,
        executed_tests_passed: bool = False,
    ) -> GuardContext:
        """登记一条验证证据并更新守卫上下文。

        I5 在此把关：收集数为 0 且画像声明应有测试时，把
        ``predicate_value`` 压到 FALSE——「测试根本没跑」不能算
        「验证通过」。这比在别处零散地检查更可靠，因为无论调用方
        从哪个路径记录证据，都会经过这里。

        ``executed_tests_passed`` 必须由调用方**显式**给出，默认为假。
        「收集到 N 个测试」与「这 N 个测试都通过」是两个事实：收集数非零
        完全可能同时存在失败用例。若此处由 ``tests_collected`` 反推，
        I7 就退化成「只要跑到了测试就允许声明成功」——那正是 I7 要禁止的。
        所以默认值取假：调用方不声明，就是「不知道有没有通过」，
        而不知道就不能声明通过（与硬约束 I4 的取向一致）。
        """
        ctx = GuardContext(
            precheck_passed=self.context.precheck_passed,
            predicate_value=self.context.predicate_value,
            tests_collected=tests_collected,
            profile_expects_tests=profile_expects_tests,
            executed_tests_passed=bool(executed_tests_passed),
            has_discriminating_evidence=self.context.has_discriminating_evidence,
            discriminating_evidence_ids=self.context.discriminating_evidence_ids,
        )
        if tests_collected == 0 and profile_expects_tests:
            # 零收集时，无论调用方声称通过了什么，一律压成未通过。
            ctx = GuardContext(
                precheck_passed=ctx.precheck_passed,
                predicate_value="FALSE",
                tests_collected=tests_collected,
                profile_expects_tests=profile_expects_tests,
                executed_tests_passed=False,
                has_discriminating_evidence=ctx.has_discriminating_evidence,
                discriminating_evidence_ids=ctx.discriminating_evidence_ids,
            )
        self.context = ctx
        return ctx

    def set_predicate(self, value: str) -> GuardContext:
        """更新四值谓词取值。"""
        allowed = ("TRUE", "FALSE", "UNKNOWN", "CONFLICT")
        if value not in allowed:
            raise ValueError("非法谓词取值：{!r}".format(value))
        ctx = self.context
        self.context = GuardContext(
            precheck_passed=ctx.precheck_passed,
            predicate_value=value,
            tests_collected=ctx.tests_collected,
            profile_expects_tests=ctx.profile_expects_tests,
            executed_tests_passed=ctx.executed_tests_passed,
            has_discriminating_evidence=ctx.has_discriminating_evidence,
            discriminating_evidence_ids=ctx.discriminating_evidence_ids,
        )
        return self.context

    def mark_precheck_passed(self) -> GuardContext:
        ctx = self.context
        self.context = GuardContext(
            precheck_passed=True,
            predicate_value=ctx.predicate_value,
            tests_collected=ctx.tests_collected,
            profile_expects_tests=ctx.profile_expects_tests,
            executed_tests_passed=ctx.executed_tests_passed,
            has_discriminating_evidence=ctx.has_discriminating_evidence,
            discriminating_evidence_ids=ctx.discriminating_evidence_ids,
        )
        return self.context

    def set_discriminating_evidence(
        self, valid: bool, evidence_ids: tuple[str, ...] = ()
    ) -> GuardContext:
        """仅由公开基线差分调用方更新 I7 事实及其证据引用。"""
        if valid and not evidence_ids:
            raise ValueError("区分性证据为真时必须提供执行器 evidence ID")
        ctx = self.context
        self.context = GuardContext(
            precheck_passed=ctx.precheck_passed,
            predicate_value=ctx.predicate_value,
            tests_collected=ctx.tests_collected,
            profile_expects_tests=ctx.profile_expects_tests,
            executed_tests_passed=ctx.executed_tests_passed,
            has_discriminating_evidence=bool(valid),
            discriminating_evidence_ids=tuple(evidence_ids) if valid else (),
        )
        return self.context

    def can_emit_patch(self) -> tuple[bool, str]:
        """是否可以输出补丁（I3 的对外接口）。"""
        return _guard_i3(self.context)

    def finalize(self, has_discriminating_evidence: bool) -> TransitionRecord:
        """进入 FINALIZE。

        I7 在此把关：只能声明「已运行测试集合通过」。若缺少区分性证据，
        直接抛异常而不是悄悄放行——论文里写「已修复」与写
        「已运行测试集合通过」是两个不同强度的断言，后者不需要
        区分性证据，前者需要。

        转移动作用 ``record_evidence`` 而非 ``emit_patch``：
        ``emit_patch`` 是 FINALIZE **内部**的动作，按契约不能在 VERIFY /
        ROUTE 里执行（那些状态只负责产出事实）。用离开当前状态的动作
        驱动转移，才符合 ``allowed_actions`` 的语义；补丁由 FINALIZE
        内的 ``emit_patch`` 动作输出。
        """
        ctx = self.context
        updated = GuardContext(
            precheck_passed=ctx.precheck_passed,
            predicate_value=ctx.predicate_value,
            tests_collected=ctx.tests_collected,
            profile_expects_tests=ctx.profile_expects_tests,
            executed_tests_passed=ctx.executed_tests_passed,
            has_discriminating_evidence=has_discriminating_evidence,
            discriminating_evidence_ids=(
                ctx.discriminating_evidence_ids if has_discriminating_evidence else ()
            ),
        )
        ok, reason = _guard_i7(updated)
        if not ok:
            raise MandatoryGuardViolation(reason)
        return self.transition("FINALIZE", action="record_evidence", ctx=updated)


__all__ = [
    "StateMachine",
    "WorkflowContract",
    "StateSpec",
    "PredicateSpec",
    "GuardContext",
    "TransitionRecord",
    "IllegalTransition",
    "MandatoryGuardViolation",
    "WorkflowContractError",
    "load_workflow",
    "validate_guards_covered",
    "GUARDS",
    "DELEGATED_GUARDS",
    "STATE_ENTRY_GUARDS",
    "TERMINAL_STATES",
]
