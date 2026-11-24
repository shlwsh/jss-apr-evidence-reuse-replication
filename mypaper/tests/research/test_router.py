"""CAR（成本感知路由器）的单测。

对应方案 §4.3 与 ``contracts/router_policy.yaml``。核心不等式：

.. code-block:: text

    cost(a) < p_a^L * c_LLM

其中 ``p_a^L = max(0, p_a - z * se_a)`` 是保守下界。三条不可违反的
实现约束在测试里逐条落地：

* **INV-1**：探针统计量只能来自 train/dev 划分（越界直接拒绝计算）；
* **INV-2**：不得使用未经验证的模型置信度（无该输入口）；
* **INV-3**：冲突、无进展、循环上限一律回退或阻塞，绝不猜测成功；
* **INV-4**：同输入同输出（决策可被第三方复算）。
"""

from __future__ import annotations

import unittest
from typing import Any

from src.cost_router import (
    ABLATION_FIXED_PRIORITY,
    ABLATION_NO_LOOP_DETECTION,
    ABLATION_POINT_ESTIMATE,
    BLOCKED,
    CALL_LLM_OR_BLOCK,
    CHOSEN,
    NOT_WORTH_COST,
    SKIPPED,
    CostRouter,
    ProbeStat,
    RouterError,
    expected_call_cost,
    load_pricing,
    load_probe_stats_from_document,
    route_from_document,
)
from src.fact_probes import Probe

C_LLM = 0.01


def probe(
    probe_id: str,
    cost_usd: float | None,
    *,
    family: str = "CHECK",
    kind: str = "static",
) -> Probe:
    return Probe(
        probe_id=probe_id,
        family=family,
        kind=kind,
        description="test probe",
        expects="exit_code == 0",
        command_template="echo {module}",
        estimated_cost_usd=cost_usd,
    )


def stat(probe_id: str, p: float, se: float, n: int = 20) -> ProbeStat:
    return ProbeStat(probe_id=probe_id, p=p, se=se, n=n, source_splits=("train",))


def stats_doc(entries: list[dict[str, Any]], split: str = "train") -> dict[str, Any]:
    return {
        "probes": [
            {
                "probe_id": e["probe_id"],
                "p": e["p"],
                "se": e["se"],
                "n": e.get("n", 20),
                "derived_from": [{"split": split, "run_id": "RUN-20260101T000000Z-000000"}],
            }
            for e in entries
        ]
    }


class SingleStepSufficiencyTests(unittest.TestCase):
    """单步充分条件：cost(a) < p_a^L * c_LLM。"""

    def test_cheap_probe_with_high_probability_is_chosen(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM, probe_stats={"P1": stat("P1", p=0.9, se=0.05)}
        )
        decision = router.route([probe("P1", 0.001)])
        self.assertEqual(decision.action, "RUN_PROBE")
        self.assertEqual(decision.chosen_probe, "P1")
        self.assertFalse(decision.abstained)

    def test_expensive_probe_is_not_worth_cost(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM, probe_stats={"P1": stat("P1", p=0.9, se=0.05)}
        )
        decision = router.route([probe("P1", 0.05)])
        self.assertEqual(decision.action, CALL_LLM_OR_BLOCK)
        self.assertIsNone(decision.chosen_probe)
        self.assertTrue(decision.abstained)
        self.assertEqual(decision.candidates[0].decision, NOT_WORTH_COST)

    def test_missing_probability_means_not_worth_cost(self) -> None:
        """没有统计量就没有 p_a^L，探针不得被「试试看」。"""
        router = CostRouter(c_llm_usd=C_LLM, probe_stats={})
        decision = router.route([probe("P1", 0.0001)])
        self.assertEqual(decision.action, CALL_LLM_OR_BLOCK)
        self.assertFalse(decision.candidates[0].sufficient_condition)

    def test_unknown_cost_is_not_silently_dropped(self) -> None:
        """成本未知的探针不能悄悄消失，必须显式记为 NOT_WORTH_COST。"""
        router = CostRouter(
            c_llm_usd=C_LLM, probe_stats={"P1": stat("P1", p=0.9, se=0.05)}
        )
        decision = router.route([probe("P1", None)])
        self.assertEqual(len(decision.candidates), 1)
        self.assertEqual(decision.candidates[0].decision, NOT_WORTH_COST)

    def test_conservative_bound_is_used_not_point_estimate(self) -> None:
        """点估计够高但保守下界不够高时，判为不值得做。"""
        # p=0.95, se=0.2 -> p_lower = 0.95 - 1.28*0.2 = 0.694
        # cost=0.008 > 0.694*0.01=0.00694 -> NOT_WORTH_COST
        router = CostRouter(
            c_llm_usd=C_LLM, probe_stats={"P1": stat("P1", p=0.95, se=0.2)}
        )
        decision = router.route([probe("P1", 0.008)])
        self.assertEqual(decision.action, CALL_LLM_OR_BLOCK)
        self.assertAlmostEqual(decision.candidates[0].p_point, 0.95)
        self.assertAlmostEqual(decision.candidates[0].p_lower_bound, 0.694, places=6)

    def test_probe_cost_must_fit_remaining_budget(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM,
            probe_stats={"P1": stat("P1", p=0.9, se=0.01)},
        )
        decision = router.route(
            [probe("P1", 0.005)], budget_remaining_usd=0.003)
        self.assertEqual(decision.action, BLOCKED)
        self.assertEqual(decision.candidates[0].decision, BLOCKED)
        self.assertTrue(decision.candidates[0].sufficient_condition)

    def test_affordable_probe_can_run_even_if_model_fallback_would_not_fit(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM,
            probe_stats={"P1": stat("P1", p=0.9, se=0.01)},
        )
        decision = router.route(
            [probe("P1", 0.001)], budget_remaining_usd=0.005)
        self.assertEqual(decision.action, "RUN_PROBE")

    def test_uneconomic_probe_calls_model_only_with_sufficient_budget(self) -> None:
        router = CostRouter(c_llm_usd=C_LLM)
        decision = router.route(
            [probe("P1", 0.001)], budget_remaining_usd=0.02)
        self.assertEqual(decision.action, CALL_LLM_OR_BLOCK)

    def test_uneconomic_probe_blocks_when_model_budget_is_exhausted(self) -> None:
        router = CostRouter(c_llm_usd=C_LLM)
        decision = router.route(
            [probe("P1", 0.001)], budget_remaining_usd=0.005)
        self.assertEqual(decision.action, BLOCKED)

    def test_negative_or_nonfinite_probe_cost_is_rejected(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM,
            probe_stats={"P1": stat("P1", p=0.9, se=0.01)},
        )
        for invalid_cost in (-0.001, float("nan"), float("inf")):
            with self.subTest(cost=invalid_cost):
                with self.assertRaises(RouterError):
                    router.route([probe("P1", invalid_cost)])

    def test_invalid_z_and_budget_are_rejected(self) -> None:
        for invalid_z in (-0.1, float("nan"), float("inf")):
            with self.subTest(z=invalid_z):
                with self.assertRaises(RouterError):
                    CostRouter(c_llm_usd=C_LLM, z=invalid_z)
        router = CostRouter(c_llm_usd=C_LLM)
        for invalid_budget in (-0.1, float("nan"), float("inf")):
            with self.subTest(budget=invalid_budget):
                with self.assertRaises(RouterError):
                    router.route([], budget_remaining_usd=invalid_budget)


class OrderingTests(unittest.TestCase):
    """排序键是 ``(cost / p^L, probe_id)``，保证确定性可复算。"""

    def test_cheaper_per_unit_probability_wins(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM,
            probe_stats={
                "PA": stat("PA", p=0.9, se=0.01),  # p_lower≈0.887
                "PB": stat("PB", p=0.9, se=0.01),
            },
        )
        decision = router.route([probe("PA", 0.001), probe("PB", 0.002)])
        self.assertEqual(decision.chosen_probe, "PA")

    def test_tie_is_broken_by_probe_id(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM,
            probe_stats={
                "PB": stat("PB", p=0.9, se=0.01),
                "PA": stat("PA", p=0.9, se=0.01),
            },
        )
        decision = router.route([probe("PB", 0.001), probe("PA", 0.001)])
        self.assertEqual(decision.chosen_probe, "PA")

    def test_only_one_candidate_is_chosen_others_are_skipped(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM,
            probe_stats={
                "PA": stat("PA", p=0.9, se=0.01),
                "PB": stat("PB", p=0.9, se=0.01),
            },
        )
        decision = router.route([probe("PA", 0.001), probe("PB", 0.002)])
        decisions = {c.probe_id: c.decision for c in decision.candidates}
        self.assertEqual(decisions["PA"], CHOSEN)
        self.assertEqual(decisions["PB"], SKIPPED)

    def test_same_input_same_output(self) -> None:
        """INV-4：同输入同输出，决策可被第三方复算。"""
        router = CostRouter(
            c_llm_usd=C_LLM,
            probe_stats={
                "PA": stat("PA", p=0.9, se=0.01),
                "PB": stat("PB", p=0.7, se=0.05),
            },
        )
        probes = [probe("PA", 0.001), probe("PB", 0.002)]
        first = router.route(probes).to_dict()
        second = router.route(probes).to_dict()
        self.assertEqual(first, second)


class AbstainTests(unittest.TestCase):
    """INV-3：冲突、无进展、循环上限一律不选探针。"""

    def test_conflict_blocks_route(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM, probe_stats={"P1": stat("P1", p=0.9, se=0.05)}
        )
        decision = router.route([probe("P1", 0.001)], has_conflict=True)
        self.assertEqual(decision.action, BLOCKED)
        self.assertTrue(decision.abstained)
        self.assertFalse(decision.made_progress)

    def test_no_progress_streak_blocks_route(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM, probe_stats={"P1": stat("P1", p=0.9, se=0.05)}
        )
        decision = router.route(
            [probe("P1", 0.001)], no_progress_streak=3, max_no_progress_streak=3
        )
        self.assertEqual(decision.action, BLOCKED)

    def test_streak_below_limit_still_routes(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM, probe_stats={"P1": stat("P1", p=0.9, se=0.05)}
        )
        decision = router.route(
            [probe("P1", 0.001)], no_progress_streak=2, max_no_progress_streak=3
        )
        self.assertEqual(decision.action, "RUN_PROBE")

    def test_rule_available_changes_reason_not_outcome(self) -> None:
        """有确定性规则可用时，理由必须说清楚，而不是含糊的兜底。"""
        router = CostRouter(
            c_llm_usd=C_LLM, probe_stats={"P1": stat("P1", p=0.9, se=0.05)}
        )
        decision = router.route([probe("P1", 0.5)], rule_available=True)
        self.assertEqual(decision.action, CALL_LLM_OR_BLOCK)
        self.assertIn("规则库", decision.reason)


class LeakageGuardTests(unittest.TestCase):
    """INV-1 / DQ-GATE-LEAK-001：统计量来源划分越界直接拒绝计算。"""

    def test_final_split_is_rejected(self) -> None:
        doc = stats_doc([{"probe_id": "P1", "p": 0.9, "se": 0.05}], split="final")
        with self.assertRaises(RouterError):
            load_probe_stats_from_document(doc)

    def test_train_split_is_accepted(self) -> None:
        doc = stats_doc([{"probe_id": "P1", "p": 0.9, "se": 0.05}], split="train")
        loaded = load_probe_stats_from_document(doc)
        self.assertIn("P1", loaded)

    def test_dev_split_is_accepted(self) -> None:
        doc = stats_doc([{"probe_id": "P1", "p": 0.9, "se": 0.05}], split="dev")
        self.assertIn("P1", load_probe_stats_from_document(doc))

    def test_zero_sample_size_is_rejected(self) -> None:
        """没有样本就没有概率，不得用先验值代替。"""
        doc = stats_doc([{"probe_id": "P1", "p": 0.9, "se": 0.05, "n": 0}])
        with self.assertRaises(RouterError):
            load_probe_stats_from_document(doc)

    def test_out_of_range_probability_is_rejected(self) -> None:
        doc = stats_doc([{"probe_id": "P1", "p": 1.4, "se": 0.05}])
        with self.assertRaises(RouterError):
            load_probe_stats_from_document(doc)


class AblationTests(unittest.TestCase):
    """消融开关：A3 / A4 / A5 各关闭一个环节。"""

    def test_a3_uses_static_priority_instead_of_cost_ratio(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM,
            probe_stats={
                "PA": stat("PA", p=0.9, se=0.01),
                "PB": stat("PB", p=0.9, se=0.01),
            },
            ablation=ABLATION_FIXED_PRIORITY,
            static_priority=("PB", "PA"),
        )
        decision = router.route([probe("PA", 0.001), probe("PB", 0.002)])
        self.assertEqual(decision.chosen_probe, "PB")

    def test_a4_point_estimate_widens_the_worthy_set(self) -> None:
        """A4 用点估计代替保守下界：本来不值得的探针变得「值得」。"""
        p, se = 0.95, 0.2
        cost = 0.008
        stats = {"P1": stat("P1", p=p, se=se)}
        conservative = CostRouter(c_llm_usd=C_LLM, probe_stats=stats).route(
            [probe("P1", cost)]
        )
        point = CostRouter(
            c_llm_usd=C_LLM, probe_stats=stats, ablation=ABLATION_POINT_ESTIMATE
        ).route([probe("P1", cost)])
        self.assertEqual(conservative.action, CALL_LLM_OR_BLOCK)
        self.assertEqual(point.action, "RUN_PROBE")

    def test_a5_disables_loop_detection(self) -> None:
        router = CostRouter(
            c_llm_usd=C_LLM,
            probe_stats={"P1": stat("P1", p=0.9, se=0.05)},
            ablation=ABLATION_NO_LOOP_DETECTION,
        )
        decision = router.route(
            [probe("P1", 0.001)], no_progress_streak=99, max_no_progress_streak=3
        )
        self.assertEqual(decision.action, "RUN_PROBE")

    def test_unknown_ablation_is_rejected(self) -> None:
        with self.assertRaises(RouterError):
            CostRouter(c_llm_usd=C_LLM, ablation="A9_unknown")

    def test_non_positive_c_llm_is_rejected(self) -> None:
        with self.assertRaises(RouterError):
            CostRouter(c_llm_usd=0.0)


class PricingTests(unittest.TestCase):
    """计价口径：peak 单价，cached 已在 input 之内。"""

    def test_load_registered_model(self) -> None:
        pricing = load_pricing("deepseek-flash")
        self.assertEqual(pricing.model_id, "deepseek-flash")
        self.assertAlmostEqual(pricing.input_per_mtok_usd, 0.30)
        self.assertAlmostEqual(pricing.output_per_mtok_usd, 1.20)
        self.assertAlmostEqual(pricing.cached_input_per_mtok_usd, 0.006)

    def test_unregistered_model_is_rejected(self) -> None:
        """未登记端点没有 token 单价，不得凭空计价。"""
        with self.assertRaises(RouterError):
            load_pricing("litellm-deepseek-coding")

    def test_call_cost_accounts_cached_tokens_separately(self) -> None:
        pricing = load_pricing("deepseek-flash")
        cost = pricing.call_cost(
            input_tokens=1_000_000, output_tokens=0, cached_tokens=1_000_000
        )
        self.assertAlmostEqual(cost, 0.006)

    def test_fresh_input_uses_input_price(self) -> None:
        pricing = load_pricing("deepseek-flash")
        cost = pricing.call_cost(input_tokens=1_000_000, output_tokens=0)
        self.assertAlmostEqual(cost, 0.30)

    def test_output_tokens_use_output_price(self) -> None:
        pricing = load_pricing("deepseek-flash")
        cost = pricing.call_cost(input_tokens=0, output_tokens=1_000_000)
        self.assertAlmostEqual(cost, 1.20)

    def test_cached_tokens_cannot_exceed_input(self) -> None:
        """cached 被夹到 input 之内：1000 个 input 全部按缓存价计费。"""
        pricing = load_pricing("deepseek-flash")
        cost = pricing.call_cost(
            input_tokens=1000, output_tokens=0, cached_tokens=999_999
        )
        self.assertAlmostEqual(cost, 1000 * 0.006 / 1_000_000)

    def test_expected_call_cost_matches_manual_computation(self) -> None:
        pricing = load_pricing("deepseek-flash")
        cost = expected_call_cost(pricing, 10_000, 2_000)
        self.assertAlmostEqual(cost, (10_000 * 0.30 + 2_000 * 1.20) / 1_000_000)


class RouteFromDocumentTests(unittest.TestCase):
    """便捷入口：直接用 probe_stats 文档做一次路由。"""

    def test_route_from_document(self) -> None:
        doc = stats_doc([{"probe_id": "P1", "p": 0.9, "se": 0.05}])
        decision = route_from_document(doc, C_LLM, [probe("P1", 0.001)])
        self.assertEqual(decision.chosen_probe, "P1")

    def test_route_from_document_rejects_leaky_split(self) -> None:
        doc = stats_doc([{"probe_id": "P1", "p": 0.9, "se": 0.05}], split="final")
        with self.assertRaises(RouterError):
            route_from_document(doc, C_LLM, [probe("P1", 0.001)])


if __name__ == "__main__":
    unittest.main()
