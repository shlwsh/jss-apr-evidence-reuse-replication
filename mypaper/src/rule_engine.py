"""规则引擎（Rule Engine）——四值谓词 + R01–R12 确定性求值。

本模块是 ``rules/*.yaml`` 的运行时实现。规则目录（``rules/patch_rules.yaml``、
``rules/test_rules.yaml``、``rules/environment_rules.yaml``）是唯一权威，
本模块**不得**内嵌任何规则语义：所有 condition / action / on_unknown /
on_conflict / mandatory 均从目录读入，目录改则行为改。

为什么是四值而不是布尔
----------------------
「证据是否有效」不能用 True/False 表达，因为存在两种「答不出来」：

* ``UNKNOWN``：证据缺失、环境快照不可用 —— 无从判断；
* ``CONFLICT``：同一代码状态出现互相矛盾的可信结果 —— 判断本身不可信。

把这两者压成 False 会让系统「保守地不做事」，但把它们压成 True 会让系统
「自信地做错事」。硬约束 I4 规定二者一律不得当作 TRUE。本模块的
:func:`evaluate_predicate` 是这一约束的唯一实现点。

与门禁的关系
------------
本模块的判定结果会被 ``datactl`` 的 ``DQ-GATE-CONFLICT-001`` /
``DQ-GATE-EVID-001`` 交叉验证：若本模块把 CONFLICT 判成 TRUE，
门禁会从 ``raw/events.jsonl`` 侧发现并阻塞。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

try:  # PyYAML 是方案允许的唯二第三方依赖之一（另一为 jsonschema）
    import yaml
except ImportError as exc:  # pragma: no cover - 环境问题
    raise RuntimeError("rule_engine 需要 PyYAML") from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
RULES_DIR = REPO_ROOT / "rules"

#: 四值谓词的取值域。与 routing_event.schema.json 的 predicate.value 同枚举。
TRUE = "TRUE"
FALSE = "FALSE"
UNKNOWN = "UNKNOWN"
CONFLICT = "CONFLICT"

PREDICATE_VALUES = (TRUE, FALSE, UNKNOWN, CONFLICT)

#: 规则 action 的合法取值域。目录若写入未登记的 action，本模块直接拒绝加载。
ALLOWED_ACTIONS = frozenset({
    "REPORT_CONFLICT_BLOCKS",
    "REPORT_SYNTAX_ERROR",
    "RERUN_VALIDATION",
    "INSPECT_COLLECTION",
    "BOUNDED_RETRY",
    "REUSE_EVIDENCE",
    "INVALIDATE_AND_REVERIFY",
    "EXTRACT_ASSERTION",
    "ANNOTATE_INSUFFICIENT_EVIDENCE",
    "DIAGNOSE_ENVIRONMENT",
    "RUN_PROFILE_COMMAND",
    "BLOCK_OR_CALL_LLM",
})

#: on_unknown / on_conflict 的合法处置。
ALLOWED_DISPOSITIONS = frozenset({"ABSTAIN", "CALL_LLM", "BLOCK"})


class RuleCatalogError(RuntimeError):
    """规则目录本身不合法（重复 rule_id、非法枚举值等）。

    与「规则被触发」严格区分：目录错误是工程缺陷，必须让流程停下来；
    规则未命中只是普通的运行时事实。
    """


@dataclass(frozen=True)
class Rule:
    """单条规则，字段与 ``rule_catalog.schema.json`` 一一对应。"""

    rule_id: str
    priority: int
    title: str
    description: str
    condition: str
    action: str
    on_unknown: str
    on_conflict: str
    mandatory: bool
    needs_llm: bool
    requires: tuple[str, ...]
    applicable_range: dict[str, str]
    stress_scenarios: tuple[int, ...]
    gate_codes: tuple[str, ...]
    source: dict[str, Any] = field(default_factory=dict)

    def applicability_reason(
        self,
        repo: str | None,
        profile_version: str | None = None,
        base_commit: str | None = None,
    ) -> str | None:
        """返回「不适用」的原因；返回 None 表示适用。

        三类不适用：

        * ``repo`` 不在 ``applicable_range.repo`` 内 —— 规则不该在无画像的
          仓库上乱触发；
        * ``profile_version`` 与规则声明的画像版本不符 —— 规则库版本过期，
          此时**拒绝强行执行**（压力场景 4 / DQ-GATE-PROFILE-001）；
        * 规则声明了 commit 区间而当前 ``base_commit`` 落在区间外。

        关于「未知」的处置
        ------------------
        ``profile_version`` / ``base_commit`` 传 ``None`` 表示**调用方没有
        提供该事实**，此时不做该项校验（返回 None 即适用）。理由是：本方法
        是纯判定函数，不知道版本不等于版本不符；而「当前画像版本到底是什么」
        由 :mod:`src.fact_probes` 负责提供。

        因此**运行时必须显式传入画像版本**：只有知道版本，才能拒绝版本过期
        的规则。压力场景 4（规则库版本过期）正是靠这一点构造的 ——
        传入一个与规则声明不符的版本，规则必须被拒绝。
        """
        allowed = self.applicable_range.get("repo", "*")
        if allowed not in ("*", ""):
            if repo is None:
                return "applicable_range.repo={} 但当前仓库未知".format(allowed)
            if allowed != repo:
                return "applicable_range.repo={} 与当前仓库 {} 不符".format(
                    allowed, repo
                )

        want_profile = self.applicable_range.get("profile_version")
        if want_profile and profile_version is not None:
            if want_profile != profile_version:
                return (
                    "applicable_range.profile_version={} 与当前画像版本 {} 不符，"
                    "规则库版本过期，拒绝强行执行".format(want_profile, profile_version)
                )

        commit_from = self.applicable_range.get("commit_from")
        commit_to = self.applicable_range.get("commit_to")
        if (commit_from or commit_to) and base_commit is not None:
            if commit_from and base_commit < commit_from:
                return "base_commit {} 早于 applicable_range.commit_from {}".format(
                    base_commit, commit_from
                )
            if commit_to and base_commit > commit_to:
                return "base_commit {} 晚于 applicable_range.commit_to {}".format(
                    base_commit, commit_to
                )

        return None

    def applies_to(
        self,
        repo: str | None,
        profile_version: str | None = None,
        base_commit: str | None = None,
    ) -> bool:
        """applicable_range 命中判定。

        目录里写 ``*`` 表示全仓库适用；否则按 ``owner/repo`` 精确匹配。
        画像未覆盖的仓库返回 False —— 规则不该在无画像的仓库上乱触发。
        """
        return self.applicability_reason(repo, profile_version, base_commit) is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "priority": self.priority,
            "title": self.title,
            "action": self.action,
            "condition": self.condition,
            "mandatory": self.mandatory,
            "needs_llm": self.needs_llm,
            "on_unknown": self.on_unknown,
            "on_conflict": self.on_conflict,
        }


@dataclass(frozen=True)
class RuleOutcome:
    """一次规则求值的结果。"""

    rule_id: str
    fired: bool
    action: str | None
    reason: str
    mandatory: bool
    predicate_value: str
    disposition: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "fired": self.fired,
            "action": self.action,
            "reason": self.reason,
            "mandatory": self.mandatory,
            "predicate_value": self.predicate_value,
            "disposition": self.disposition,
        }


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_rule_catalog(rules_dir: Path | None = None) -> list[Rule]:
    """加载并校验规则目录，按 priority 升序返回。

    校验分两类：

    * **目录完整性**（``RuleCatalogError``）：重复 rule_id、非法 action、
      非法 on_unknown/on_conflict —— 这些是工程缺陷，必须停下来。
    * **逐条规范化**：字段缺失用保守默认值补齐（``on_unknown=BLOCK``、
      ``on_conflict=BLOCK``），因为「不写清楚」时阻塞比放行安全。
    """
    base = Path(rules_dir) if rules_dir is not None else RULES_DIR
    if not base.is_dir():
        raise RuleCatalogError("规则目录不存在：{}".format(base))

    rules: list[Rule] = []
    seen: set[str] = set()
    for path in sorted(base.glob("*.yaml")):
        doc = _load_yaml(path)
        for raw in doc.get("rules") or []:
            rule = _parse_rule(raw, path)
            if rule.rule_id in seen:
                raise RuleCatalogError(
                    "rule_id 重复：{}（来自 {}）".format(rule.rule_id, path.name)
                )
            seen.add(rule.rule_id)
            rules.append(rule)

    if not rules:
        raise RuleCatalogError("规则目录为空：{}".format(base))

    rules.sort(key=lambda r: (r.priority, r.rule_id))
    return rules


def _parse_rule(raw: dict[str, Any], path: Path) -> Rule:
    rule_id = str(raw.get("rule_id") or "")
    if not re.fullmatch(r"R(0[1-9]|1[0-2])", rule_id):
        raise RuleCatalogError(
            "非法 rule_id：{!r}（来自 {}）".format(rule_id, path.name)
        )

    action = str(raw.get("action") or "")
    if action not in ALLOWED_ACTIONS:
        raise RuleCatalogError(
            "未登记的 action：{!r}（rule {}，来自 {}）".format(action, rule_id, path.name)
        )

    on_unknown = str(raw.get("on_unknown") or "BLOCK").upper()
    on_conflict = str(raw.get("on_conflict") or "BLOCK").upper()
    for name, value in (("on_unknown", on_unknown), ("on_conflict", on_conflict)):
        if value not in ALLOWED_DISPOSITIONS:
            raise RuleCatalogError(
                "非法 {}：{!r}（rule {}，来自 {}）".format(name, value, rule_id, path.name)
            )

    return Rule(
        rule_id=rule_id,
        priority=int(raw.get("priority") or 0),
        title=str(raw.get("title") or ""),
        description=str(raw.get("description") or "").strip(),
        condition=str(raw.get("condition") or ""),
        action=action,
        on_unknown=on_unknown,
        on_conflict=on_conflict,
        mandatory=bool(raw.get("mandatory", False)),
        needs_llm=bool(raw.get("needs_llm", False)),
        requires=tuple(raw.get("requires") or ()),
        applicable_range=dict(raw.get("applicable_range") or {}),
        stress_scenarios=tuple(raw.get("stress_scenarios") or ()),
        gate_codes=tuple(raw.get("gate_codes") or ()),
        source=dict(raw.get("source") or {}),
    )


# ---------------------------------------------------------------------------
# 四值谓词
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PredicateResult:
    """``validated(candidate)`` 的求值结果。"""

    name: str
    value: str
    reason: str
    evidence_ids: tuple[str, ...] = ()

    @property
    def is_true(self) -> bool:
        return self.value == TRUE

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "reason": self.reason,
            "evidence_ids": list(self.evidence_ids),
        }


def evaluate_predicate(
    name: str,
    evidences: Iterable[dict[str, Any]],
    current_patch_hash: str | None,
    current_env_hash: str | None,
    *,
    current_base_commit: str | None = None,
    command_sha256: str | None = None,
    scope: str | None = None,
    verification_plan_sha256: str | None = None,
) -> PredicateResult:
    """求值四值谓词（当前仅实现 ``validated``）。

    ``validated(candidate) == TRUE`` 需**同时**满足（SKILL.md §4）：

    1. 至少一条 ``status == PASS`` 的证据；
    2. 该证据 ``h_patch == current_patch_hash``；
    3. 该证据 ``h_env == current_env_hash``；
    4. 不存在同 scope 的 CONFLICT 证据；
    5. 该证据未超过 ``valid_until``。

    判定顺序刻意如此：先查 CONFLICT 再查 PASS。理由是 CONFLICT 是
    「判断本身不可信」，若先看 PASS 就会在矛盾证据中挑一个当真的用，
    正是硬约束 I4 要禁止的行为。
    """
    all_items = list(evidences)
    # 旧候选或旧环境的记录保留作历史，但不能污染当前冲突判断。
    items = [ev for ev in all_items
             if ev.get("evidence_kind") != "probe_fact"
             if (current_patch_hash is None or ev.get("h_patch") == current_patch_hash)
             and (current_env_hash is None or ev.get("h_env") == current_env_hash)
             and (current_base_commit is None or ev.get("base_commit") == current_base_commit)
             and (command_sha256 is None or ev.get("command_sha256") == command_sha256)
             and (scope is None or ev.get("scope") == scope)
             and (verification_plan_sha256 is None or ev.get("verification_plan_sha256") == verification_plan_sha256)
             and (not ev.get("valid_until")
                  or (ev["valid_until"].get("h_patch") == current_patch_hash
                      and ev["valid_until"].get("h_env") == current_env_hash))]
    if not items:
        return PredicateResult(
            name=name,
            value=UNKNOWN if not all_items else FALSE,
            reason="无当前身份的有效证据；历史证据保留但不参与当前判定",
        )
    # 1) CONFLICT 优先：同 scope 下出现矛盾的可信结果。
    by_identity: dict[tuple[Any, ...], set[str]] = {}
    for ev in items:
        status = str(ev.get("status") or "")
        if status in ("PASS", "ASSERT_FAIL"):
            identity = tuple(ev.get(field) for field in (
                "base_commit", "h_patch", "h_env", "command_sha256", "scope",
                "verification_plan_sha256"))
            by_identity.setdefault(identity, set()).add(status)
    for identity, statuses in sorted(by_identity.items(), key=lambda pair: str(pair[0])):
        if len(statuses) > 1:
            conflict_scope = str(identity[4] or "")
            return PredicateResult(
                name=name,
                value=CONFLICT,
                reason="同一补丁/环境/命令/计划身份的 scope {} 同时存在 PASS 与 ASSERT_FAIL：判定不可信（I4）".format(conflict_scope),
                evidence_ids=tuple(
                    str(ev.get("evidence_id"))
                    for ev in items
                    if tuple(ev.get(field) for field in (
                        "base_commit", "h_patch", "h_env", "command_sha256", "scope",
                        "verification_plan_sha256")) == identity
                ),
            )

    # 2) 逐条检查 PASS 证据是否满足 5 个条件。
    passing = [ev for ev in items if str(ev.get("status")) == "PASS"]
    if not passing:
        return PredicateResult(
            name=name,
            value=FALSE,
            reason="无 PASS 证据（存在 {} 条非 PASS 证据）".format(len(items)),
            evidence_ids=tuple(str(ev.get("evidence_id")) for ev in items),
        )

    rejected: list[str] = []
    for ev in passing:
        ok, why = _evidence_supports(
            ev, current_patch_hash, current_env_hash
        )
        if ok:
            return PredicateResult(
                name=name,
                value=TRUE,
                reason=why,
                evidence_ids=(str(ev.get("evidence_id")),),
            )
        rejected.append(why)

    # 3) 有 PASS 证据但全部不满足有效性条件 → 证据过期，应重跑。
    return PredicateResult(
        name=name,
        value=FALSE,
        reason="PASS 证据均不满足有效性条件：{}".format("；".join(rejected)),
        evidence_ids=tuple(str(ev.get("evidence_id")) for ev in passing),
    )


def _evidence_supports(
    ev: dict[str, Any],
    current_patch_hash: str | None,
    current_env_hash: str | None,
) -> tuple[bool, str]:
    """检查单条证据是否支持当前候选。返回 ``(是否支持, 理由)``。"""
    ev_id = str(ev.get("evidence_id") or "?")

    if current_patch_hash is None:
        return False, "{}: 当前补丁指纹不可用（UNKNOWN 前提）".format(ev_id)
    if ev.get("h_patch") != current_patch_hash:
        return False, "{}: h_patch 过期（I2）".format(ev_id)

    if current_env_hash is None:
        return False, "{}: 当前环境指纹不可用".format(ev_id)
    if ev.get("h_env") != current_env_hash:
        return False, "{}: h_env 过期（I3）".format(ev_id)

    valid_until = ev.get("valid_until") or {}
    if valid_until:
        vu_patch = valid_until.get("h_patch")
        vu_env = valid_until.get("h_env")
        if vu_patch and vu_patch != current_patch_hash:
            return False, "{}: 已超过 valid_until.h_patch".format(ev_id)
        if vu_env and vu_env != current_env_hash:
            return False, "{}: 已超过 valid_until.h_env".format(ev_id)

    source_kind = str((ev.get("source") or {}).get("kind") or "")
    if source_kind == "model_narration":  # schema 已拒，此处兜底
        return False, "{}: 证据来源为模型自述，不得采信".format(ev_id)

    return True, "{}: 满足全部有效性条件".format(ev_id)


# ---------------------------------------------------------------------------
# 条件求值
# ---------------------------------------------------------------------------

#: 条件名 -> 判定函数。判定函数返回 True 表示「条件成立，规则触发」。
#:
#: 这里只实现目录里出现过的 condition。目录新增 condition 而本表未跟进时，
#: 加载期就会报错（见 :func:`validate_conditions_covered`），
#: 而不是等到运行时静默不触发 —— 静默不触发会让门禁「看起来通过」，
#: 实际规则根本没生效，那是最危险的失败模式。
ConditionFn = Callable[[dict[str, Any]], bool]

CONDITIONS: dict[str, ConditionFn] = {}


def condition(name: str) -> Callable[[ConditionFn], ConditionFn]:
    """注册条件判定函数。"""

    def deco(fn: ConditionFn) -> ConditionFn:
        CONDITIONS[name] = fn
        return fn

    return deco


@condition("patch_does_not_apply")
def _c_patch_does_not_apply(ctx: dict[str, Any]) -> bool:
    result = ctx.get("diff_check") or {}
    return bool(result.get("failed"))


@condition("syntax_error_in_changed_files")
def _c_syntax_error(ctx: dict[str, Any]) -> bool:
    result = ctx.get("syntax_check") or {}
    return bool(result.get("failed"))


@condition("evidence_stale_for_current_patch")
def _c_evidence_stale(ctx: dict[str, Any]) -> bool:
    current = ctx.get("current_patch_hash")
    if not current:
        return False
    for ev in ctx.get("evidences") or []:
        if ev.get("h_patch") != current:
            return True
    return False


@condition("zero_collected_with_expected_tests")
def _c_zero_collected(ctx: dict[str, Any]) -> bool:
    ev = ctx.get("latest_evidence") or {}
    if not ev:
        return False
    if ev.get("status") != "PASS":
        return False
    if ev.get("exit_code") != 0:
        return False
    if ev.get("tests_collected") != 0:
        return False
    # 画像声明应有测试时才成立（R05）
    return bool(ctx.get("profile_expects_tests"))


@condition("deterministic_timeout")
def _c_deterministic_timeout(ctx: dict[str, Any]) -> bool:
    ev = ctx.get("latest_evidence") or {}
    return ev.get("status") == "TIMEOUT"


@condition("valid_evidence_cache_hit")
def _c_cache_hit(ctx: dict[str, Any]) -> bool:
    ev = ctx.get("latest_evidence") or {}
    if not ev or ev.get("status") != "PASS":
        return False
    current_patch = ctx.get("current_patch_hash")
    current_env = ctx.get("current_env_hash")
    if not current_patch or not current_env:
        return False
    return (
        ev.get("h_patch") == current_patch
        and ev.get("h_env") == current_env
        and ev.get("command_sha256") == ctx.get("target_command_sha256")
    )


@condition("patch_invalidates_scope")
def _c_patch_invalidates_scope(ctx: dict[str, Any]) -> bool:
    touched = set(ctx.get("changed_files") or [])
    if not touched:
        return False
    for ev in ctx.get("evidences") or []:
        scope = str(ev.get("scope") or "")
        if not scope.startswith(("file:", "module:", "test:", "package:")):
            continue
        target = scope.split(":", 1)[1]
        if target in touched:
            return True
        # module:x.y 命中 x/y/ 下的任一文件
        if scope.startswith("module:"):
            prefix = target.replace(".", "/")
            for path in touched:
                if path.startswith(prefix + "/"):
                    return True
                # 模块自身文件（tests.test_x → tests/test_x.py）也是该模块的
                # 一部分：改了它，模块级证据同样失效。只匹配目录前缀会漏判
                # 「测试模块文件被改」这一最常见的失效场景。
                if path == prefix + ".py":
                    return True
    return False


@condition("assertion_failed_with_consistent_version")
def _c_assertion_failed(ctx: dict[str, Any]) -> bool:
    ev = ctx.get("latest_evidence") or {}
    if ev.get("status") != "ASSERT_FAIL":
        return False
    current_patch = ctx.get("current_patch_hash")
    current_env = ctx.get("current_env_hash")
    if not current_patch or not current_env:
        return False
    return (
        ev.get("h_patch") == current_patch
        and ev.get("h_env") == current_env
    )


@condition("pass_without_discriminating_evidence")
def _c_pass_without_discriminating(ctx: dict[str, Any]) -> bool:
    ev = ctx.get("latest_evidence") or {}
    if ev.get("status") != "PASS":
        return False
    # 缺少 FAIL_TO_PASS 区分性证据
    return not ctx.get("has_discriminating_evidence")


@condition("environment_broken_not_patch_broken")
def _c_environment_failure(ctx: dict[str, Any]) -> bool:
    ev = ctx.get("latest_evidence") or {}
    if ev.get("evidence_kind") == "public_test":
        return (ev.get("status") in ("ENV_ERROR", "COLLECT_FAIL")
                and ev.get("failure_domain") == "environment_import_failure")
    return ev.get("status") in ("ENV_ERROR", "COLLECT_FAIL")


@condition("profile_determines_command")
def _c_command_uniquely_determined(ctx: dict[str, Any]) -> bool:
    return bool(ctx.get("profile_command"))


@condition("unrecognized_or_conflicting")
def _c_unrecognized(ctx: dict[str, Any]) -> bool:
    ev = ctx.get("latest_evidence") or {}
    if ev.get("status") == "CRASH":
        return True
    if ctx.get("has_conflict"):
        return True
    # 未识别错误：退出码非 0 且不匹配任何已知 status
    return bool(ctx.get("unrecognized_error"))


def validate_conditions_covered(rules: Iterable[Rule]) -> None:
    """确保目录里每条规则的 condition 都有实现。

    缺实现时**必须**报错而不是跳过：跳过会让规则永远不触发，
    而门禁只看到「没有违规」，从而给出假绿。
    """
    missing = sorted({
        r.condition for r in rules if r.condition and r.condition not in CONDITIONS
    })
    if missing:
        raise RuleCatalogError(
            "规则目录使用了未实现的 condition：{}；"
            "请在 src/rule_engine.py 补齐，否则这些规则永不触发".format(
                ", ".join(missing)
            )
        )


# ---------------------------------------------------------------------------
# 规则求值
# ---------------------------------------------------------------------------


def evaluate_rules(
    ctx: dict[str, Any],
    rules: list[Rule] | None = None,
    repo: str | None = None,
    profile_version: str | None = None,
    base_commit: str | None = None,
) -> list[RuleOutcome]:
    """对给定上下文求值全部规则，返回全部结果（含未触发）。

    未触发的规则也返回：调用方需要知道「哪些规则被评估过」，
    才能把 ``rules_fired`` 与实际执行对齐。``made_progress`` 的判定依赖于此。

    ``profile_version`` 与 ``base_commit`` 用于 ``applicable_range`` 的版本对齐
    （压力场景 4）。传入 ``None`` 表示调用方没有该事实，对应维度不校验。
    """
    catalog = rules if rules is not None else load_rule_catalog()
    validate_conditions_covered(catalog)

    outcomes: list[RuleOutcome] = []
    for rule in catalog:
        inapplicable = rule.applicability_reason(
            repo, profile_version, base_commit
        )
        if inapplicable is not None:
            outcomes.append(
                RuleOutcome(
                    rule_id=rule.rule_id,
                    fired=False,
                    action=None,
                    reason=inapplicable,
                    mandatory=rule.mandatory,
                    predicate_value=UNKNOWN,
                )
            )
            continue

        fn = CONDITIONS.get(rule.condition)
        if fn is None:  # pragma: no cover - validate_conditions_covered 已拦
            raise RuleCatalogError("condition 未实现：{}".format(rule.condition))

        try:
            fired = bool(fn(ctx))
        except Exception as exc:  # noqa: BLE001 - 规则异常不得让流程静默继续
            outcomes.append(
                RuleOutcome(
                    rule_id=rule.rule_id,
                    fired=False,
                    action=None,
                    reason="条件求值异常，按 on_unknown 处置：{}".format(exc),
                    mandatory=rule.mandatory,
                    predicate_value=UNKNOWN,
                    disposition=rule.on_unknown,
                )
            )
            continue

        if fired:
            outcomes.append(
                RuleOutcome(
                    rule_id=rule.rule_id,
                    fired=True,
                    action=rule.action,
                    reason="条件成立：{}".format(rule.condition),
                    mandatory=rule.mandatory,
                    predicate_value=TRUE,
                )
            )
        else:
            outcomes.append(
                RuleOutcome(
                    rule_id=rule.rule_id,
                    fired=False,
                    action=None,
                    reason="条件不成立：{}".format(rule.condition),
                    mandatory=rule.mandatory,
                    predicate_value=FALSE,
                )
            )
    return outcomes


def fired_rules(outcomes: Iterable[RuleOutcome]) -> list[str]:
    """返回已触发规则的 rule_id 列表（按求值顺序，保持目录优先级）。"""
    return [o.rule_id for o in outcomes if o.fired]


def catalog_digest(rules_dir: Path | None = None) -> str:
    """规则目录的聚合 SHA-256。

    与 ``datactl`` 的 ``rule_catalog_sha256`` 算法一致：按文件名排序，
    逐个把 ``<文件名>:<文件哈希>\\n`` 累加进摘要。这样「合同声明的哈希」
    与「目录实际内容」在两处独立实现下必须一致。
    """
    base = Path(rules_dir) if rules_dir is not None else RULES_DIR
    digest = hashlib.sha256()
    for path in sorted(base.glob("*.yaml")):
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update("{}:{}\n".format(path.name, file_hash).encode("utf-8"))
    return digest.hexdigest()


def dump_catalog(rules_dir: Path | None = None) -> str:
    """把规则目录导出为 JSON（供审计与测试夹具使用）。"""
    catalog = load_rule_catalog(rules_dir)
    return json.dumps([r.to_dict() for r in catalog], ensure_ascii=False, indent=2)
