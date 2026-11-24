"""模型调用适配层（LLM Adapter）——调用接口与成本记账。

职责边界
--------
本模块只做两件事：

1. **按冻结口径记账**：把每次调用的 token 用量折算成 USD，
   口径严格取自 ``experiments/catalog/model_pricing.yaml``；
2. **写 ``raw/llm_usage.jsonl``**：每次调用一行，字段与
   ``raw_result.schema.json`` 的 ``llm_usage`` 段对齐。

它**不负责**实际发起 HTTP 请求。原因是成本可比性：请求怎么发、重试几次、
超时怎么算，全部属于实验编排（runner 层）的事；一旦发起请求的逻辑混进
本模块，retry 次数与真实调用次数的关系就说不清了，而 ``C_LLM`` 是本研究
最主要的结果变量之一。

计价口径的三条硬规矩
--------------------
1. **只取 peak 单价**。论文成本结论必须可复现、可上界化；
   按运行时段取价会让同一实验在不同时段跑出不同成本。
2. **端到端口径**。``C_LLM`` 只记模型费；工具执行与容器开销分别记入
   ``C_tool`` / ``C_runtime``（见 ``tool_usage``），不得混算。
   只报 ``C_LLM`` 而隐去其余两项是本项目的明确禁止项（K-6 成本转移）。
3. **不换算回 raw**。USD 折算在派生层做，raw 里只留 token 数与单价引用。
   这样即使单价日后调整，历史 RUN 的 raw 记录仍是事实而非结论。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .cost_router import PricingEntry

#: ``model_pricing.yaml`` 的 ``pricing_rules.token_accounting`` 规定的字段名。
USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cached_tokens",
)


class LLMAdapterError(RuntimeError):
    """调用记录不合法。"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class LLMCall:
    """一次模型调用的用量记录。"""

    call_id: str
    task_id: str
    run_id: str
    model_id: str
    model_version: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    at: str
    endpoint_ref: str = ""
    purpose: str = ""
    attempt: int = 1
    status: str = "ok"
    notes: str = ""

    def validate(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0 or self.cached_tokens < 0:
            raise LLMAdapterError(
                "token 用量不得为负：{}".format(self.call_id)
            )
        if self.cached_tokens > self.input_tokens:
            raise LLMAdapterError(
                "cached_tokens 超过 input_tokens：{}（口径规定 cached 已在 input 之内）".format(
                    self.call_id
                )
            )
        if not self.model_version:
            raise LLMAdapterError(
                "缺 model_version：浮动别名会让成本不可比（{}）".format(self.call_id)
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "2.0",
            "call_id": self.call_id,
            "task_id": self.task_id,
            "run_id": self.run_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "at": self.at,
            "endpoint_ref": self.endpoint_ref,
            "purpose": self.purpose,
            "attempt": self.attempt,
            "status": self.status,
            "notes": self.notes,
        }


@dataclass
class LLMUsageRecorder:
    """调用记录器 + 成本记账。

    ``total_usd`` 是派生量：每次调用按冻结单价折算后累加。它是**参考值**，
    论文里的正式成本由派生层从 raw 重算，避免 raw 里出现换算后的数字。
    """

    pricing: PricingEntry
    calls: list[LLMCall] = field(default_factory=list)
    _seq: int = 0

    def record(
        self,
        *,
        task_id: str,
        run_id: str,
        model_version: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        at: str | None = None,
        endpoint_ref: str = "",
        purpose: str = "",
        attempt: int = 1,
        status: str = "ok",
        notes: str = "",
        call_id: str | None = None,
    ) -> LLMCall:
        """登记一次调用。"""
        call = LLMCall(
            call_id=call_id or self._next_call_id(run_id),
            task_id=task_id,
            run_id=run_id,
            model_id=self.pricing.model_id,
            model_version=model_version,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cached_tokens=int(cached_tokens),
            at=at or utc_now(),
            endpoint_ref=endpoint_ref,
            purpose=purpose,
            attempt=int(attempt),
            status=status,
            notes=notes,
        )
        call.validate()
        self.calls.append(call)
        self._seq += 1
        return call

    def _next_call_id(self, run_id: str) -> str:
        return "{}-L{:04d}".format(run_id, self._seq)

    # -- 成本 ---------------------------------------------------------------

    def call_cost(self, call: LLMCall) -> float:
        return self.pricing.call_cost(
            call.input_tokens, call.output_tokens, call.cached_tokens
        )

    def total_usd(self) -> float:
        return sum(self.call_cost(c) for c in self.calls)

    def total_tokens(self) -> dict[str, int]:
        return {
            "input_tokens": sum(c.input_tokens for c in self.calls),
            "output_tokens": sum(c.output_tokens for c in self.calls),
            "cached_tokens": sum(c.cached_tokens for c in self.calls),
        }

    def by_task(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for call in self.calls:
            out[call.task_id] = out.get(call.task_id, 0.0) + self.call_cost(call)
        return out

    # -- 写盘 ---------------------------------------------------------------

    def to_jsonl(self) -> str:
        return "".join(
            json.dumps(c.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
            for c in self.calls
        )

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_jsonl(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path, pricing: PricingEntry) -> "LLMUsageRecorder":
        rec = cls(pricing=pricing)
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                doc = json.loads(line)
                rec.calls.append(
                    LLMCall(
                        call_id=str(doc.get("call_id") or ""),
                        task_id=str(doc.get("task_id") or ""),
                        run_id=str(doc.get("run_id") or ""),
                        model_id=str(doc.get("model_id") or pricing.model_id),
                        model_version=str(doc.get("model_version") or ""),
                        input_tokens=int(doc.get("input_tokens") or 0),
                        output_tokens=int(doc.get("output_tokens") or 0),
                        cached_tokens=int(doc.get("cached_tokens") or 0),
                        at=str(doc.get("at") or ""),
                        endpoint_ref=str(doc.get("endpoint_ref") or ""),
                        purpose=str(doc.get("purpose") or ""),
                        attempt=int(doc.get("attempt") or 1),
                        status=str(doc.get("status") or "ok"),
                        notes=str(doc.get("notes") or ""),
                    )
                )
        rec._seq = len(rec.calls)
        return rec


@dataclass(frozen=True)
class ToolUsage:
    """一次工具执行 / 容器运行的开销。

    与 ``C_LLM`` 分开记录的原因见模块文档第 2 条：只报模型费会让
    「成本节省」看起来成立，而实际成本转移到了容器与工具侧。
    """

    task_id: str
    run_id: str
    kind: str
    wall_seconds: float
    cost_usd: float
    at: str
    command: tuple[str, ...] = ()
    exit_code: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "2.0",
            "task_id": self.task_id,
            "run_id": self.run_id,
            "kind": self.kind,
            "wall_seconds": self.wall_seconds,
            "cost_usd": self.cost_usd,
            "at": self.at,
            "command": list(self.command),
            "exit_code": self.exit_code,
        }


def write_tool_usage(records: Iterable[ToolUsage], path: Path) -> Path:
    """写 ``raw/tool_usage.jsonl``。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(r.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
            for r in records
        ),
        encoding="utf-8",
    )
    return path


__all__ = [
    "LLMAdapterError",
    "LLMCall",
    "LLMUsageRecorder",
    "ToolUsage",
    "write_tool_usage",
    "utc_now",
    "USAGE_FIELDS",
]
