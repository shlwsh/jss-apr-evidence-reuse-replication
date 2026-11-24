"""事件回放（replay）与轨迹完整性的单测。

方案 §11 的核心复现原则：

    实验必须能显示「B5 用了什么证据、为什么选择这个检查而不是 LLM、
    该动作花费多少、最终是否真正修复」。任一环节无法从
    ``events.jsonl`` + ``evidence.jsonl`` 回溯，该 RUN 不得进入注册表。

本文件验证的是**回溯能力本身**：

* 事件能写盘、能原样读回（逐字节可复算）；
* 每个动作都留下决策理由与成本，能回答「为什么选这个检查」；
* 无进展循环可被检测（消融 A5 的检测点）；
* CONFLICT 状态下不得记录执行类动作（硬约束 I4）。

另外用 ``routing_event.schema.json`` 校验事件形状，确保写出的事件
能通过 ``datactl schema validate``。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from src.trace_logger import (
    CONFLICT_SAFE_ACTIONS,
    TraceError,
    TraceLogger,
    detect_no_progress,
)

RUN_ID = "RUN-20260728T101530Z-00071a"


def make_logger() -> TraceLogger:
    return TraceLogger(run_id=RUN_ID, arm="B5")


class TraceBasicsTests(unittest.TestCase):
    """事件的基本性质。"""

    def test_seq_is_monotonic(self) -> None:
        log = make_logger()
        log.record(state="INIT", action="prepare_env")
        log.record(state="LOCALIZE", action="llm_locate")
        self.assertEqual([e["seq"] for e in log.events], [0, 1])

    def test_event_id_is_unique(self) -> None:
        log = make_logger()
        log.record(state="INIT", action="prepare_env")
        log.record(state="LOCALIZE", action="llm_locate")
        ids = [e["event_id"] for e in log.events]
        self.assertEqual(len(set(ids)), 2)

    def test_unknown_actor_is_rejected(self) -> None:
        log = make_logger()
        with self.assertRaises(TraceError):
            log.record(state="INIT", action="prepare_env", actor="robot")

    def test_illegal_predicate_value_is_rejected(self) -> None:
        log = make_logger()
        with self.assertRaises(TraceError):
            log.record(state="ROUTE", action="eval_rules", predicate={"value": "MAYBE"})

    def test_blocked_event_requires_reason(self) -> None:
        log = make_logger()
        with self.assertRaises(TraceError):
            log.record(state="BLOCKED", action="report_blocked")

    def test_blocked_event_with_reason_is_accepted(self) -> None:
        log = make_logger()
        event = log.record(
            state="BLOCKED", action="report_blocked", blocked_reason="环境指纹缺失"
        )
        self.assertEqual(event["blocked_reason"], "环境指纹缺失")


class ConflictConstraintTests(unittest.TestCase):
    """I4：CONFLICT 时不得记录执行类动作。"""

    def test_conflict_blocks_execution_actions(self) -> None:
        log = make_logger()
        with self.assertRaises(TraceError):
            log.record(
                state="ROUTE",
                action="run_tests",
                predicate={"name": "validated", "value": "CONFLICT"},
            )

    def test_conflict_allows_rule_evaluation(self) -> None:
        log = make_logger()
        event = log.record(
            state="ROUTE",
            action="eval_rules",
            predicate={"name": "validated", "value": "CONFLICT"},
        )
        self.assertEqual(event["predicate"]["value"], "CONFLICT")

    def test_every_conflict_safe_action_is_allowed(self) -> None:
        log = make_logger()
        for action in sorted(CONFLICT_SAFE_ACTIONS):
            log.record(
                state="ROUTE",
                action=action,
                predicate={"name": "validated", "value": "CONFLICT"},
                blocked_reason="x" if action == "report_blocked" else None,
            )
        self.assertEqual(len(log.events), len(CONFLICT_SAFE_ACTIONS))


class DecisionTraceabilityTests(unittest.TestCase):
    """「B5 为什么选这个检查而不是 LLM」必须可回溯。"""

    def test_decision_records_candidates_and_reason(self) -> None:
        log = make_logger()
        event = log.record(
            state="ROUTE",
            action="cost_route",
            actor="cost_router",
            decision={
                "chosen": "P1",
                "candidates": [
                    {"probe_id": "P1", "cost_usd": 0.001, "decision": "CHOSEN"},
                    {"probe_id": "P2", "cost_usd": 0.02, "decision": "NOT_WORTH_COST"},
                ],
                "reason": "cost=0.001 < p^L=0.836 * c_LLM=0.01",
            },
            cost={"c_llm_usd": 0.0, "c_tool_usd": 0.001, "c_runtime_usd": 0.0},
        )
        self.assertEqual(event["decision"]["chosen"], "P1")
        self.assertEqual(len(event["decision"]["candidates"]), 2)

    def test_total_cost_sums_end_to_end_components(self) -> None:
        """C_task = C_LLM + C_tool + C_runtime，缺分量不补零。"""
        log = make_logger()
        log.record(state="LOCALIZE", action="llm_locate", cost={"c_llm_usd": 0.01})
        log.record(
            state="VERIFY",
            action="run_tests",
            cost={"c_tool_usd": 0.002, "c_runtime_usd": 0.5},
        )
        totals = log.total_cost()
        self.assertAlmostEqual(totals["c_llm_usd"], 0.01)
        self.assertAlmostEqual(totals["c_tool_usd"], 0.002)
        self.assertAlmostEqual(totals["c_runtime_usd"], 0.5)

    def test_rules_fired_are_recorded(self) -> None:
        log = make_logger()
        event = log.record(
            state="ROUTE", action="eval_rules", actor="rule_engine", rules_fired=["R03", "R07"]
        )
        self.assertEqual(event["rules_fired"], ["R03", "R07"])

    def test_evidence_ids_are_recorded(self) -> None:
        log = make_logger()
        event = log.record(
            state="VERIFY",
            action="record_evidence",
            evidence_ids=["EV-20260728T101530Z-00071"],
        )
        self.assertEqual(event["evidence_ids"], ["EV-20260728T101530Z-00071"])


class NoProgressDetectionTests(unittest.TestCase):
    """A5 的检测点：连续无进展的 streak。"""

    def test_streak_counts_consecutive_no_progress(self) -> None:
        log = make_logger()
        for _ in range(3):
            log.record(state="ROUTE", action="eval_rules", made_progress=False)
        self.assertEqual(detect_no_progress(log.events), 3)

    def test_progress_resets_the_current_streak(self) -> None:
        """有进展会重置**当前** streak；本函数报告的是历史最长 streak。"""
        log = make_logger()
        log.record(state="ROUTE", action="eval_rules", made_progress=False)
        log.record(state="ROUTE", action="eval_rules", made_progress=False)
        log.record(state="GENERATE", action="llm_generate", made_progress=True)
        log.record(state="ROUTE", action="eval_rules", made_progress=False)
        # 最长连续无进展为 2（第 1、2 条），第 3 条有进展把当前 streak 归零。
        self.assertEqual(detect_no_progress(log.events), 2)

    def test_repeated_loop_signature_counts_as_no_progress(self) -> None:
        """相同 loop_signature 连续出现 = 原地打转。

        首次出现不算「重复」，因此 N 次相同签名给出 N-1 的 streak。
        """
        log = make_logger()
        for _ in range(3):
            log.record(
                state="ROUTE",
                action="eval_rules",
                made_progress=True,
                loop_signature="same-check",
            )
        self.assertEqual(detect_no_progress(log.events), 2)

    def test_no_progress_absent_returns_zero(self) -> None:
        log = make_logger()
        log.record(state="INIT", action="prepare_env", made_progress=True)
        self.assertEqual(detect_no_progress(log.events), 0)

    def test_loop_signatures_are_exposed(self) -> None:
        log = make_logger()
        log.record(state="ROUTE", action="eval_rules", loop_signature="sig-1")
        self.assertEqual(log.loop_signatures(), ["sig-1"])


class ReplayTests(unittest.TestCase):
    """写盘—读回—复算。"""

    def _build_run(self) -> TraceLogger:
        log = make_logger()
        log.record(state="INIT", action="prepare_env", actor="system")
        log.record(
            state="LOCALIZE",
            action="llm_locate",
            cost={"c_llm_usd": 0.01, "input_tokens": 1000, "output_tokens": 200},
        )
        log.record(
            state="GENERATE",
            action="llm_generate",
            cost={"c_llm_usd": 0.02, "input_tokens": 2000, "output_tokens": 500},
        )
        log.record(
            state="ROUTE",
            action="cost_route",
            actor="cost_router",
            decision={"chosen": "P1", "reason": "cost < p^L * c_LLM"},
            rules_fired=["R10"],
        )
        return log

    def test_roundtrip_preserves_events(self) -> None:
        log = self._build_run()
        with tempfile.TemporaryDirectory() as tmp:
            path = log.write(Path(tmp) / "events.jsonl")
            reloaded = TraceLogger.load(path)
        self.assertEqual(len(reloaded.events), len(log.events))
        self.assertEqual(reloaded.actions(), log.actions())
        self.assertEqual(reloaded.states(), log.states())

    def test_roundtrip_preserves_total_cost(self) -> None:
        log = self._build_run()
        with tempfile.TemporaryDirectory() as tmp:
            path = log.write(Path(tmp) / "events.jsonl")
            reloaded = TraceLogger.load(path)
        self.assertEqual(reloaded.total_cost(), log.total_cost())

    def test_events_are_valid_jsonl(self) -> None:
        log = self._build_run()
        text = log.to_jsonl()
        lines = [line for line in text.splitlines() if line.strip()]
        self.assertEqual(len(lines), len(log.events))
        for line in lines:
            self.assertIsInstance(json.loads(line), dict)

    def test_events_conform_to_routing_event_schema(self) -> None:
        """写出的事件必须能通过 schema 校验，否则 RUN 无法进入注册表。"""
        import jsonschema

        schema_path = (
            Path(__file__).resolve().parents[2]
            / "experiments"
            / "schemas"
            / "routing_event.schema.json"
        )
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        log = self._build_run()
        for event in log.events:
            jsonschema.validate(instance=event, schema=schema)

    def test_replay_of_a_blocked_run_keeps_the_reason(self) -> None:
        log = make_logger()
        log.record(
            state="BLOCKED",
            action="report_blocked",
            blocked_reason="同一 scope 出现 PASS 与 ASSERT_FAIL",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = log.write(Path(tmp) / "events.jsonl")
            reloaded = TraceLogger.load(path)
        self.assertEqual(
            reloaded.events[0]["blocked_reason"], "同一 scope 出现 PASS 与 ASSERT_FAIL"
        )


if __name__ == "__main__":
    unittest.main()
