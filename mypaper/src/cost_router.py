"""成本感知路由（CAR）——在确定性探针与模型调用之间做成本—收益决策。

判定规则（``contracts/router_policy.yaml``，评测前冻结）
---------------------------------------------------------
::

    对每个合法候选探针 a：
        若 cost(a) < p_a^L * c_LLM ：      # 单步充分条件
            按 cost(a) / p_a^L 升序取首个
        否则：
            标记 NOT_WORTH_COST
    若全部 NOT_WORTH_COST 且无可确定规则 → CALL_LLM_OR_BLOCK

其中 ``p_a^L = max(0, p_a - z * se_a)`` 是探针成功概率的保守下界，
``c_LLM`` 是一次模型调用的期望成本。

三条不可违反的实现约束
----------------------
1. **概率来源受限**（INV-1 / 硬约束 I6）：``p_a`` 只能来自
   ``experiments/derived/probe_stats.json``，且该文件的 ``derived_from``
   只能引用 train / dev 划分的 RUN。引用 final 划分的统计量时，
   本模块**直接拒绝计算**，而不是算出一个数让门禁去发现。
2. **禁用未标定的置信度**（INV-2）：模型自报置信度不是成功概率，
   任何形式的模型置信度输入都被拒绝。
3. **不猜测成功**（INV-3）：无进展、规则冲突、循环上限一律回退模型或阻塞。

为什么是「保守下界」而不是点估计
--------------------------------
点估计 ``p_a`` 会把「这个探针通常能成功」当成「这次也能成功」。
探针失败一次的成本不是零：可能已经烧掉了时间预算，也可能让模型在
更差的信息状态下继续。保守下界把「运气好」的那部分收益排除在决策之外，
于是路由器只在**有把握省钱**时才绕开模型。这正是消融 A4 要度量的差异：
点估计版本看起来更省钱，但错误路由率上升——而错误路由率恰恰是本研究
要报告的核心指标之一。

确定性
------
给定同一份 ``probe_stats.json``、同一份画像与同一组上下文，
本模块的输出必须逐字节一致：排序键是 ``(cost / p_lower, probe_id)``，
不使用任何随机性或字典遍历顺序。INV-4 要求「同输入同输出」，
因为路由决策本身要能被第三方复算。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("cost_router 需要 PyYAML") from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = REPO_ROOT / "experiments" / "derived"
CATALOG_DIR = REPO_ROOT / "experiments" / "catalog"

#: 决策取值。
CHOSEN = "CHOSEN"
NOT_WORTH_COST = "NOT_WORTH_COST"
SKIPPED = "SKIPPED"
BLOCKED = "BLOCKED"
CALL_LLM_OR_BLOCK = "CALL_LLM_OR_BLOCK"

#: 探针统计量允许引用的划分（与 dataset_policy.yaml 的
#: ``probe_stats_rule.allowed_source_splits`` 一致）。
ALLOWED_SOURCE_SPLITS = ("train", "dev")

#: 保守下界的 z 值。取 1.28 对应单侧 90% 置信下界。
#:
#: 为什么不是 1.96：1.96 是双侧 95%，在「宁可不省钱也不做错决定」的
#: 取向下过于保守，会让大量本该值得做的探针被判 NOT_WORTH_COST，
#: 反而让 B5 的成本优势被抹平。z 值是**研究参数**，一旦冻结就不得
#: 随 RUN 改动；改动等于重新冻结策略，须新建合同。
Z_CONSERVATIVE = 1.28


class RouterError(RuntimeError):
    """路由输入本身不合法（统计量缺失、来源划分越界、置信度注入等）。"""


class RouterPolicyError(RouterError):
    """路由策略文件不合法。"""


@dataclass(frozen=True)
class ProbeStat:
    """单个探针的实测成功概率统计。"""

    probe_id: str
    p: float
    se: float
    n: int
    source_splits: tuple[str, ...] = ()
    measured_lower_bound: float | None = None

    @property
    def p_lower(self) -> float:
        """保守下界 ``max(0, p - z * se)``。"""
        return self.measured_lower_bound if self.measured_lower_bound is not None else max(0.0, self.p - Z_CONSERVATIVE * self.se)

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "p": self.p,
            "se": self.se,
            "n": self.n,
            "p_lower_bound": self.p_lower,
            "source_splits": list(self.source_splits),
        }


@dataclass(frozen=True)
class Candidate:
    """一次路由决策里的一个候选探针。"""

    probe_id: str
    cost_usd: float
    p_point: float | None
    p_lower_bound: float | None
    sufficient_condition: bool
    decision: str
    family: str = ""
    kind: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "cost_usd": self.cost_usd,
            "p_point": self.p_point,
            "p_lower_bound": self.p_lower_bound,
            "sufficient_condition": self.sufficient_condition,
            "decision": self.decision,
        }


@dataclass(frozen=True)
class RoutingDecision:
    """一次路由决策的完整结果。"""

    action: str
    chosen_probe: str | None
    candidates: tuple[Candidate, ...] = ()
    reason: str = ""
    abstained: bool = False
    made_progress: bool = True
    #: 消融开关。默认全关（正式算法）。
    ablation: str = "none"
    budget_remaining_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "chosen_probe": self.chosen_probe,
            "candidates": [c.to_dict() for c in self.candidates],
            "reason": self.reason,
            "abstained": self.abstained,
            "made_progress": self.made_progress,
            "ablation": self.ablation,
            "budget_remaining_usd": self.budget_remaining_usd,
        }


# ---------------------------------------------------------------------------
# 统计量载入
# ---------------------------------------------------------------------------


def _validated_p(probe_id: str, raw: Any) -> float:
    """校验概率取值。

    文档载入路径（重放、测试）与文件载入路径必须执行**同一套**校验：
    若只有文件路径校验，重放时就能塞进越界概率，得到与正式 RUN
    不同的路由决策——那等于让实验结果依赖代码路径而非数据。
    """
    p = float(raw or 0.0)
    if not 0.0 <= p <= 1.0:
        raise RouterError("探针 {} 的 p 越界：{}".format(probe_id, p))
    return p


def _validated_se(probe_id: str, raw: Any) -> float:
    se = float(raw or 0.0)
    if se < 0.0:
        raise RouterError("探针 {} 的 se 为负：{}".format(probe_id, se))
    return se


def _validated_n(probe_id: str, raw: Any) -> int:
    n = int(raw or 0)
    if n <= 0:
        raise RouterError(
            "探针 {} 的样本量 n={}：没有样本就没有概率，不得用先验值代替".format(
                probe_id, n
            )
        )
    return n


def _document_lower_bound(doc: Mapping[str, Any], entry: Mapping[str, Any]) -> float | None:
    if doc.get("schema_version") != "2.0":
        return None
    from statistics import NormalDist
    if entry.get("estimator") != "task_cluster_wilson_v1":
        raise RouterError("unknown probability lower-bound estimator")
    n = int(entry.get("n_tasks", 0))
    successes = int(entry.get("successful_tasks", -1))
    confidence = float(entry.get("confidence_level", 0))
    if n <= 0 or not 0 <= successes <= n or not .5 < confidence < 1:
        raise RouterError("invalid task-cluster probability sample")
    p = successes / n
    z = NormalDist().inv_cdf(confidence)
    expected = (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
    bound = float(entry.get("p_lower_bound", -1))
    if not math.isfinite(bound) or not math.isclose(bound, expected, abs_tol=1e-12):
        raise RouterError("probability lower bound cannot be reproduced")
    return bound


def load_probe_stats(
    path: Path | None = None,
    allowed_splits: Iterable[str] = ALLOWED_SOURCE_SPLITS,
) -> dict[str, ProbeStat]:
    """载入 ``derived/probe_stats.json``。

    **来源划分越界时直接抛异常**（INV-1 / DQ-GATE-LEAK-001）。
    不做「记下来但不阻断」：路由器若在泄漏统计量上算出了决策，
    那个决策已经影响了实验结果，事后由门禁发现并不能把它变回合法。

    文件不存在时返回空字典——调用方据此判断「无统计量可用」，
    此时任何探针都因缺少 ``p_a^L`` 而无法满足单步充分条件，
    路由会退化为调用模型或阻塞。这是保守且正确的行为。
    """
    target = Path(path) if path is not None else DERIVED_DIR / "probe_stats.json"
    if not target.is_file():
        return {}

    import json

    doc = json.loads(target.read_text(encoding="utf-8"))
    allowed = set(allowed_splits)

    out: dict[str, ProbeStat] = {}
    for entry in doc.get("probes") or []:
        pid = str(entry.get("probe_id") or "")
        if not pid:
            raise RouterError("probe_stats 条目缺 probe_id")
        splits = tuple(
            str(s.get("split") or "") for s in (entry.get("derived_from") or [])
        )
        bad = sorted({s for s in splits if s not in allowed})
        if bad:
            raise RouterError(
                "探针 {} 的统计量引用了非法划分 {}；"
                "探针概率只能来自 {} 划分（硬约束 I6 / DQ-GATE-LEAK-001）".format(
                    pid, ", ".join(bad), "/".join(sorted(allowed))
                )
            )
        out[pid] = ProbeStat(
            probe_id=pid,
            p=_validated_p(pid, entry.get("p")),
            se=_validated_se(pid, entry.get("se")),
            n=_validated_n(pid, entry.get("n")),
            source_splits=splits,
            measured_lower_bound=_document_lower_bound(doc, entry),
        )
    return out


def load_probe_stats_from_document(
    doc: Mapping[str, Any],
    allowed_splits: Iterable[str] = ALLOWED_SOURCE_SPLITS,
) -> dict[str, ProbeStat]:
    """从已解析的文档载入统计量（供测试与重放使用）。"""
    allowed = set(allowed_splits)
    out: dict[str, ProbeStat] = {}
    for entry in doc.get("probes") or []:
        pid = str(entry.get("probe_id") or "")
        splits = tuple(
            str(s.get("split") or "") for s in (entry.get("derived_from") or [])
        )
        bad = sorted({s for s in splits if s not in allowed})
        if bad:
            raise RouterError(
                "探针 {} 的统计量引用了非法划分 {}".format(pid, ", ".join(bad))
            )
        out[pid] = ProbeStat(
            probe_id=pid,
            p=_validated_p(pid, entry.get("p")),
            se=_validated_se(pid, entry.get("se")),
            n=_validated_n(pid, entry.get("n")),
            source_splits=splits,
            measured_lower_bound=_document_lower_bound(doc, entry),
        )
    return out


# ---------------------------------------------------------------------------
# 模型调用成本
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PricingEntry:
    """一个模型档位的 peak 单价（USD / 百万 token）。"""

    model_id: str
    input_per_mtok_usd: float
    output_per_mtok_usd: float
    cached_input_per_mtok_usd: float

    def call_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> float:
        """一次调用的成本（USD）。

        缓存 token 的口径与 ``model_pricing.yaml`` 的
        ``pricing_rules.token_accounting`` 一致：cached 已在 input 之内，
        因此 input 侧只对非缓存部分按 input 单价计费。
        """
        cached = max(0, min(int(cached_tokens), int(input_tokens)))
        fresh = max(0, int(input_tokens) - cached)
        cost = (
            fresh * self.input_per_mtok_usd
            + cached * self.cached_input_per_mtok_usd
            + int(output_tokens) * self.output_per_mtok_usd
        ) / 1_000_000.0
        return cost


def load_pricing(
    model_id: str, path: Path | None = None
) -> PricingEntry:
    """从 ``model_pricing.yaml`` 取某个模型的 peak 单价。

    只取 peak 档：论文成本结论必须可复现、可上界化，off-peak 折扣价
    会让同一实验在不同时段跑出不同成本。
    """
    target = Path(path) if path is not None else CATALOG_DIR / "model_pricing.yaml"
    doc = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    for entry in doc.get("models") or []:
        if str(entry.get("model_id")) == model_id:
            pricing = entry.get("pricing") or {}
            return PricingEntry(
                model_id=model_id,
                input_per_mtok_usd=float(pricing.get("input_per_mtok_usd") or 0.0),
                output_per_mtok_usd=float(pricing.get("output_per_mtok_usd") or 0.0),
                cached_input_per_mtok_usd=float(
                    pricing.get("cached_input_per_mtok_usd") or 0.0
                ),
            )
    raise RouterError(
        "模型 {} 未登记于 model_pricing.yaml；不得使用未登记端点计价".format(model_id)
    )


def expected_call_cost(
    pricing: PricingEntry,
    expected_input_tokens: int,
    expected_output_tokens: int,
) -> float:
    """单次模型调用的期望成本 ``c_LLM``。

    路由器比较的是「跑一次探针」与「跑一次模型」。若 ``c_LLM`` 取得
    过小，任何探针看起来都值得跑；若取得过大，则永远直接调模型。
    因此它必须由**同一个口径**算出：相同模型、相同期望 token 量。
    """
    return pricing.call_cost(expected_input_tokens, expected_output_tokens)


# ---------------------------------------------------------------------------
# 路由器
# ---------------------------------------------------------------------------

#: 消融模式。
ABLATION_NONE = "none"
#: A3：关闭「按 cost/p^L 排序取首个」，改用画像静态序。
ABLATION_FIXED_PRIORITY = "A3_fixed_priority"
#: A4：把保守下界换成点估计。
ABLATION_POINT_ESTIMATE = "A4_point_estimate"
#: A5：关闭无进展/循环检测。
ABLATION_NO_LOOP_DETECTION = "A5_no_loop_detection"

ABLATIONS = (
    ABLATION_NONE,
    ABLATION_FIXED_PRIORITY,
    ABLATION_POINT_ESTIMATE,
    ABLATION_NO_LOOP_DETECTION,
)


class CostRouter:
    """成本感知路由器。"""

    def __init__(
        self,
        *,
        c_llm_usd: float,
        probe_stats: Mapping[str, ProbeStat] | None = None,
        ablation: str = ABLATION_NONE,
        static_priority: tuple[str, ...] = (),
        z: float = Z_CONSERVATIVE,
    ) -> None:
        try:
            c_llm = float(c_llm_usd)
            z_value = float(z)
        except (TypeError, ValueError) as exc:
            raise RouterError("c_LLM 与 z 必须是有限数值") from exc
        if not math.isfinite(c_llm) or c_llm <= 0:
            raise RouterError(
                "c_LLM 必须为正：{}".format(c_llm_usd)
            )
        if not math.isfinite(z_value) or z_value < 0:
            raise RouterError("z 必须是有限非负数：{}".format(z))
        if ablation not in ABLATIONS:
            raise RouterError("未登记的消融模式：{!r}".format(ablation))
        self.c_llm_usd = c_llm
        self.probe_stats = dict(probe_stats or {})
        self.ablation = ablation
        self.static_priority = tuple(static_priority)
        self.z = z_value

    # -- 概率 ---------------------------------------------------------------

    def _p_lower(self, probe_id: str) -> float | None:
        stat = self.probe_stats.get(probe_id)
        if stat is None:
            return None
        if self.ablation == ABLATION_POINT_ESTIMATE:
            return stat.p
        if stat.measured_lower_bound is not None:
            return stat.measured_lower_bound
        return max(0.0, stat.p - self.z * stat.se)

    def _p_point(self, probe_id: str) -> float | None:
        stat = self.probe_stats.get(probe_id)
        return None if stat is None else stat.p

    # -- 决策 ---------------------------------------------------------------

    def route(
        self,
        candidates: Iterable[Any],
        *,
        budget_remaining_usd: float | None = None,
        has_conflict: bool = False,
        no_progress_streak: int = 0,
        max_no_progress_streak: int = 3,
        rule_available: bool = False,
    ) -> RoutingDecision:
        """做一次路由决策。

        参数中的 ``candidates`` 是 :class:`src.fact_probes.Probe` 列表
        （本模块只依赖它们的 ``probe_id`` / ``estimated_cost_usd`` /
        ``kind`` / ``family`` 属性，以便测试用轻量替身）。

        弃权条件优先于收益判断：只要出现冲突、无进展达上限，
        或探针成本超过当前剩余美元预算，一律不执行该探针。若剩余预算
        连一次期望模型调用也覆盖不了，则返回 ``BLOCKED``，调用方必须停止。
        """
        if budget_remaining_usd is not None:
            try:
                budget_remaining_usd = float(budget_remaining_usd)
            except (TypeError, ValueError) as exc:
                raise RouterError("budget_remaining_usd 必须是有限非负数") from exc
            if not math.isfinite(budget_remaining_usd) or budget_remaining_usd < 0:
                raise RouterError(
                    "budget_remaining_usd 必须是有限非负数：{}".format(
                        budget_remaining_usd))

        probes = list(candidates)

        # -- 弃权检查（先于收益判断） ---------------------------------
        if has_conflict:
            return RoutingDecision(
                action=BLOCKED,
                chosen_probe=None,
                reason="同一 scope 出现 CONFLICT 证据：判定不可信，禁止执行探针",
                abstained=True,
                made_progress=False,
                ablation=self.ablation,
                budget_remaining_usd=budget_remaining_usd,
            )

        loop_check = (
            self.ablation != ABLATION_NO_LOOP_DETECTION
            and no_progress_streak >= max_no_progress_streak
        )
        if loop_check:
            return RoutingDecision(
                action=BLOCKED,
                chosen_probe=None,
                reason="连续 {} 轮无进展，达上限，拒绝继续烧预算".format(
                    no_progress_streak
                ),
                abstained=True,
                made_progress=False,
                ablation=self.ablation,
                budget_remaining_usd=budget_remaining_usd,
            )

        # -- 逐候选求值 --------------------------------------------------
        evaluated: list[Candidate] = []
        for probe in probes:
            pid = str(getattr(probe, "probe_id"))
            cost = getattr(probe, "estimated_cost_usd", None)
            p_point = self._p_point(pid)
            p_lower = self._p_lower(pid)

            if cost is None:
                # 成本未知：不满足单步充分条件，但不得静默丢弃。
                evaluated.append(
                    Candidate(
                        probe_id=pid,
                        cost_usd=0.0,
                        p_point=p_point,
                        p_lower_bound=p_lower,
                        sufficient_condition=False,
                        decision=NOT_WORTH_COST,
                        family=str(getattr(probe, "family", "")),
                        kind=str(getattr(probe, "kind", "")),
                    )
                )
                continue

            try:
                cost = float(cost)
            except (TypeError, ValueError) as exc:
                raise RouterError(
                    "探针 {} 的估算成本不是数值：{}".format(pid, cost)) from exc
            if not math.isfinite(cost) or cost < 0:
                raise RouterError(
                    "探针 {} 的估算成本必须是有限非负数：{}".format(pid, cost))
            sufficient = (
                p_lower is not None and p_lower > 0.0 and cost < p_lower * self.c_llm_usd
            )
            affordable = (
                budget_remaining_usd is None or cost <= budget_remaining_usd
            )
            evaluated.append(
                Candidate(
                    probe_id=pid,
                    cost_usd=cost,
                    p_point=p_point,
                    p_lower_bound=p_lower,
                    sufficient_condition=sufficient,
                    decision=(
                        CHOSEN if sufficient and affordable else
                        BLOCKED if sufficient else NOT_WORTH_COST
                    ),
                    family=str(getattr(probe, "family", "")),
                    kind=str(getattr(probe, "kind", "")),
                )
            )

        worthy = [
            c for c in evaluated
            if c.sufficient_condition and c.decision != BLOCKED
        ]
        if not worthy:
            cannot_fallback = (
                budget_remaining_usd is not None
                and budget_remaining_usd < self.c_llm_usd
            )
            if cannot_fallback:
                return RoutingDecision(
                    action=BLOCKED,
                    chosen_probe=None,
                    candidates=tuple(evaluated),
                    reason=(
                        "剩余预算 {:.8f} USD 既不足以执行任何符合条件的探针，"
                        "也不足以覆盖一次期望模型调用 {:.8f} USD；停止执行"
                    ).format(budget_remaining_usd, self.c_llm_usd),
                    abstained=True,
                    made_progress=False,
                    ablation=self.ablation,
                    budget_remaining_usd=budget_remaining_usd,
                )
            action = CALL_LLM_OR_BLOCK
            reason = (
                "无探针满足单步充分条件 cost(a) < p_a^L * c_LLM："
                + (
                    "规则库可提供确定性结论"
                    if rule_available
                    else "且无可确定规则，回退模型或阻塞"
                )
            )
            return RoutingDecision(
                action=action,
                chosen_probe=None,
                candidates=tuple(evaluated),
                reason=reason,
                abstained=True,
                made_progress=False,
                ablation=self.ablation,
                budget_remaining_usd=budget_remaining_usd,
            )

        # -- 排序取首个（确定性） ---------------------------------------
        if self.ablation == ABLATION_FIXED_PRIORITY:
            order = list(self.static_priority)
            worthy.sort(key=lambda c: (order.index(c.probe_id) if c.probe_id in order else len(order), c.probe_id))
        else:
            worthy.sort(key=lambda c: (c.cost_usd / (c.p_lower_bound or 0.0), c.probe_id))

        winner = worthy[0]
        evaluated = [
            Candidate(
                probe_id=c.probe_id,
                cost_usd=c.cost_usd,
                p_point=c.p_point,
                p_lower_bound=c.p_lower_bound,
                sufficient_condition=c.sufficient_condition,
                # 合格的候选里只有一个是 CHOSEN，其余降级为 SKIPPED。
                # 保留 sufficient_condition=True 是因为它记录的是「该探针
                # 是否满足单步充分条件」这一事实，与本次是否选中无关；
                # 两者混为一谈会让审计无法判断「选中的到底凭什么」。
                decision=(
                    CHOSEN if c.probe_id == winner.probe_id else
                    SKIPPED if c.decision == CHOSEN else c.decision
                ),
                family=c.family,
                kind=c.kind,
            )
            for c in evaluated
        ]

        return RoutingDecision(
            action="RUN_PROBE",
            chosen_probe=winner.probe_id,
            candidates=tuple(evaluated),
            reason="选中 {}：cost={:.8f} < p^L={:.4f} * c_LLM={:.8f}".format(
                winner.probe_id,
                winner.cost_usd,
                winner.p_lower_bound or 0.0,
                self.c_llm_usd,
            ),
            abstained=False,
            made_progress=True,
            ablation=self.ablation,
            budget_remaining_usd=budget_remaining_usd,
        )


def route_from_document(
    probe_stats_doc: Mapping[str, Any],
    c_llm_usd: float,
    candidates: Iterable[Any],
    **kwargs: Any,
) -> RoutingDecision:
    """便捷入口：直接用 ``probe_stats.json`` 的文档做一次路由。"""
    router = CostRouter(
        c_llm_usd=c_llm_usd,
        probe_stats=load_probe_stats_from_document(probe_stats_doc),
    )
    return router.route(candidates, **kwargs)


__all__ = [
    "CostRouter",
    "Candidate",
    "ProbeStat",
    "PricingEntry",
    "RoutingDecision",
    "RouterError",
    "RouterPolicyError",
    "ALLOWED_SOURCE_SPLITS",
    "Z_CONSERVATIVE",
    "ABLATIONS",
    "ABLATION_NONE",
    "ABLATION_FIXED_PRIORITY",
    "ABLATION_POINT_ESTIMATE",
    "ABLATION_NO_LOOP_DETECTION",
    "load_probe_stats",
    "load_probe_stats_from_document",
    "load_pricing",
    "expected_call_cost",
    "route_from_document",
]
