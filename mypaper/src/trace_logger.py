"""逐动作事件记录（Trace Logger）——``raw/events.jsonl`` 的写入端。

为什么每个动作都必须落一条事件
------------------------------
论文的核心主张是「B5 用了什么证据、为什么选这个检查而不是模型、该动作
花了多少」。这三件事只有在**逐动作**记录时才可能回溯：

* 聚合统计（每个任务花了多少钱）无法回答「为什么是这个检查」；
* 只有终态记录无法回答「中途是否走过无效循环」；
* 只有成功路径记录无法回答「放弃时是因为冲突还是因为预算」。

因此 ``workflow.yaml`` 的 ``event_log`` 段规定：每一个动作决策都必须落
一条事件，否则该 RUN 不得进入注册表。这条规则由 ``datactl`` 的
``runs verify`` 与 ``DQ-GATE-CONFLICT-001`` 交叉验证。

与 schema 的关系
----------------
本模块只保证**结构正确**（字段齐备、枚举合法、CONFLICT 场景的动作受限）。
完整 JSON Schema 校验在 ``datactl schema validate``，本模块不重复实现
schema 语义，避免两处口径漂移。

但有两件事本模块**必须**自己管，因为它们是「写错了也没人会发现」的那类：

1. **CONFLICT 时不得记录执行类动作**（硬约束 I4）。schema 里写了这条
   allOf 约束，但若调用方在生成事件前就已经把 CONFLICT 当成 TRUE 执行了
   动作，事后校验只能发现「记录不合规」，不能发现「动作已经发生」。
   因此本模块在写入前就拒绝这类事件。
2. **BLOCKED 必须带原因**。缺原因时下游无法区分「有据可依的阻塞」与
   「不明原因的终止」。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

#: 与 ``routing_event.schema.json`` 一致的动作白名单由状态机负责；
#: 本模块只拦「CONFLICT 场景下不得记录执行类动作」这一条硬约束。
#:
#: 白名单取自 schema 的 allOf：``eval_rules`` / ``acquire_fact`` /
#: ``report_blocked``。注意 ``cost_route`` 不在其中——成本路由本身也是
#: 一次动作决策，在 CONFLICT 未解除前执行它等于在没有可信事实的情况下
#: 挑检查。
CONFLICT_SAFE_ACTIONS = frozenset({"eval_rules", "acquire_fact", "report_blocked"})

#: 事件主体。
ACTORS = frozenset({"agent", "rule_engine", "cost_router", "human", "system"})

#: 谓词取值。
PREDICATE_VALUES = frozenset({"TRUE", "FALSE", "UNKNOWN", "CONFLICT"})


class TraceError(RuntimeError):
    """事件内容违反硬约束。"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class TraceLogger:
    """事件记录器。

    内存里保留全部事件，写盘时一次性落 JSONL。这样调用方能先在内存里
    检查「这一轮有没有漏记动作」，再决定是否写盘。
    """

    run_id: str
    arm: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    _seq: int = 0

    # -- 写入 ---------------------------------------------------------------

    def record(
        self,
        *,
        state: str,
        action: str,
        at: str | None = None,
        actor: str = "agent",
        cost: dict[str, Any] | None = None,
        decision: dict[str, Any] | None = None,
        evidence_ids: Iterable[str] = (),
        rules_fired: Iterable[str] = (),
        predicate: dict[str, Any] | None = None,
        made_progress: bool | None = None,
        loop_signature: str | None = None,
        abstained: bool | None = None,
        blocked_reason: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        """记录一条事件并返回它。

        顺序检查刻意是「先查冲突、再查阻塞原因、最后查字段齐备」：
        前两者是硬约束（错了会让 RUN 不可用），后者只是形状问题。
        """
        if actor not in ACTORS:
            raise TraceError("未登记的 actor：{!r}".format(actor))

        if predicate is not None:
            value = str(predicate.get("value") or "")
            if value not in PREDICATE_VALUES:
                raise TraceError("非法谓词取值：{!r}".format(value))
            if value == "CONFLICT" and action not in CONFLICT_SAFE_ACTIONS:
                raise TraceError(
                    "谓词为 CONFLICT 时不得记录执行类动作 {}（硬约束 I4）："
                    "允许的动作为 {}".format(
                        action, ", ".join(sorted(CONFLICT_SAFE_ACTIONS))
                    )
                )

        if state == "BLOCKED" and not blocked_reason:
            raise TraceError("BLOCKED 事件必须给出 blocked_reason")

        event: dict[str, Any] = {
            "schema_version": "2.0",
            "event_id": event_id or self._next_event_id(),
            "run_id": self.run_id,
            "seq": self._seq,
            "state": state,
            "action": action,
            "at": at or utc_now(),
            "actor": actor,
        }
        if self.arm:
            event["arm"] = self.arm
        if cost:
            event["cost"] = dict(cost)
        if decision:
            event["decision"] = dict(decision)
        ev_ids = list(evidence_ids)
        if ev_ids:
            event["evidence_ids"] = ev_ids
        rf = list(rules_fired)
        if rf:
            event["rules_fired"] = rf
        if predicate is not None:
            event["predicate"] = dict(predicate)
        if made_progress is not None:
            event["made_progress"] = bool(made_progress)
        if loop_signature is not None:
            event["loop_signature"] = loop_signature
        if abstained is not None:
            event["abstained"] = bool(abstained)
        if blocked_reason is not None:
            event["blocked_reason"] = blocked_reason

        self._seq += 1
        self.events.append(event)
        return event

    def _next_event_id(self) -> str:
        return "{}-E{:04d}".format(self.run_id, self._seq)

    # -- 读取 ---------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.events)

    def actions(self) -> list[str]:
        return [str(e.get("action")) for e in self.events]

    def states(self) -> list[str]:
        return [str(e.get("state")) for e in self.events]

    def total_cost(self) -> dict[str, float]:
        """把各条事件的成本累加成端到端口径。

        与 ``model_pricing.yaml`` 的 ``cost_composition`` 对齐：
        ``C_task = C_LLM + C_tool + C_runtime``。只累加实际出现的分量，
        缺分量不等于 0 成本，因此不补零。
        """
        totals = {"c_llm_usd": 0.0, "c_tool_usd": 0.0, "c_runtime_usd": 0.0}
        for event in self.events:
            cost = event.get("cost") or {}
            for key in totals:
                value = cost.get(key)
                if isinstance(value, (int, float)):
                    totals[key] += float(value)
        return totals

    def loop_signatures(self) -> list[str]:
        return [
            str(e.get("loop_signature"))
            for e in self.events
            if e.get("loop_signature")
        ]

    # -- 写盘 ---------------------------------------------------------------

    def to_jsonl(self) -> str:
        return "".join(
            json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n"
            for e in self.events
        )

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_jsonl(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "TraceLogger":
        logger = cls(run_id="")
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    logger.events.append(json.loads(line))
        logger._seq = len(logger.events)
        return logger


def detect_no_progress(events: Iterable[dict[str, Any]]) -> int:
    """统计连续无进展的最长streak（A5 的检测点）。

    「无进展」定义为该事件的 ``made_progress`` 为 False。连续相同
    ``loop_signature`` 的重复检查也算无进展——那说明系统在原地打转。
    """
    streak = 0
    best = 0
    last_signature: str | None = None
    for event in events:
        signature = event.get("loop_signature")
        progressed = event.get("made_progress")
        if progressed is False or (signature and signature == last_signature):
            streak += 1
        else:
            streak = 0
        last_signature = signature if signature else None
        best = max(best, streak)
    return best


__all__ = [
    "TraceLogger",
    "TraceError",
    "CONFLICT_SAFE_ACTIONS",
    "ACTORS",
    "PREDICATE_VALUES",
    "utc_now",
    "detect_no_progress",
]
