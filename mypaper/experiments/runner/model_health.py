"""模型端点健康门禁：正式 RUN 前判定推理端点是否退化。

为什么需要这道门禁
------------------
本项目的核心结果变量 ``C_LLM``（模型成本）与修复率都建立在「模型输出
可信」这一前提上。一旦推理端点退化（返回语义连贯但内容乱码的响应），
实验**不会报错**：HTTP 200、``usage`` 齐全、``finish_reason=stop``，
一切都「正常」，只有文本是垃圾。若不设门禁，P1 的 120 个正式 RUN
会全部跑完、成本照算、结论全废 —— 而且因为没有异常，
失败原因还要等人工翻日志才能发现。

这正是论文主题「证据感知」的工程对应物：**端点健康本身就是一条
必须前置采集的证据**，而不是出问题时才回溯的日志。

检测方法：针取检索（needle-in-context retrieval）
-------------------------------------------------
判据选「能否从上下文中原样取回一个指定串」，而不是「回答是否流畅」：

* **可判定**：期望答案唯一且精确，不依赖任何评分模型或人工判读，
  HIT/MISS 是二值事实，可以写进自动化门禁；
* **对准故障模式**：退化发生在**注意力取回**环节（长上下文被稀疏
  选块取错），而模型的「语言流畅度」仍然正常 —— 用流畅度打分反而
  会把垃圾判成健康；针取检索直接测「注意力取回是否正确」；
* **对照真实工作负载**：P1 的任务就是「读仓库上下文 → 产出补丁」，
  能否取回上下文中的一枚标记，是该能力的最小充分代理。

探针集覆盖多个上下文长度
-------------------------
实测（2026-10-24）该退化**不是长度的单调函数**：同一端点上
pt≈84 正常、pt≈157 崩坏、pt≈222 正常、pt≈1591 正常、pt≈1997 崩坏。
因此「测一个长度」不足以判定健康，探针集必须横跨长度区间。
本模块默认取 5 档（pt≈57/107/157/281/531），覆盖已知崩坏区。

失败即确认（再探一次）
----------------------
单次 MISS 可能是偶发（如网关抖动）。任一档 MISS 后，用**全新针串**
复测该档；两次都 MISS 才判 degraded。这样既保住了检出率
（退化是稳定的，两次都 MISS 的概率极低），又不会被单次偶发误挡。

状态与处置
----------
``healthy``     全部 HIT —— 允许正式 RUN；
``degraded``    有档位复测后仍 MISS —— **阻断**正式 RUN；
``unreachable`` 端点不可达 —— **阻断**，但诊断方向是网络/网关而非模型。

本模块不记录任何密钥；``endpoint_ref`` 只保留 URL 与模型标识。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from experiments.runner.llm_client import LLMClient, LLMClientError

#: 健康判定结果。
VERDICT_HEALTHY = "healthy"
VERDICT_DEGRADED = "degraded"
VERDICT_UNREACHABLE = "unreachable"

#: 阻断性判定：只有 ``healthy`` 放行。
PASSING_VERDICT = VERDICT_HEALTHY

#: 填充文本。必须是**自然散文**而不是随机字符串：随机串会诱发
#: 「你给的文本看起来像随机字母」这类**正确**回答，把它误判成退化。
#: 自然填充同时保证探针测的是「取回」，不是「对乱码的反应」。
FILLER_SENTENCE = (
    "The maintenance log records each nightly backup with its checksum, "
    "operator name and elapsed duration so that the archive can be restored. "
)

#: 提问与期望答案。答案必须是**唯一且可精确匹配**的串。
PROBE_QUESTION = "What is the access code? Reply with only the code."

#: 探针档位：``(档位名, 填充重复次数)``。
#: 重复次数 → 近似 prompt token 数（按本机实测）：
#: 1→57、3→107、5→157、10→281、20→531。
#: 该档位表是**经验标定值**，不是承诺值；真实 token 数由网关返回，
#: 报告里如实记录。
DEFAULT_PROBE_TIERS: tuple[tuple[str, int], ...] = (
    ("short", 1),
    ("medium", 3),
    ("long", 5),
    ("longer", 10),
    ("longest", 20),
)

#: 探针输出上限。只需回一个短码，多余的 token 是纯浪费。
PROBE_MAX_TOKENS = 24

#: 针串形态：固定前缀 + 8 位十六进制。
#: 十六进制避免模型把它当成自然语言词而「顺手改写」。
NEEDLE_RE = re.compile(r"CODE-[0-9A-F]{8}")

#: 证据记录里保留的响应片段长度。够看出乱码形态，又不让证据文件膨胀。
EVIDENCE_RESPONSE_CHARS = 240

#: 约束输出结构，仍由模型从上下文读取随机 32-bit 标记；JSON Schema 不
#: 指定正确答案，命中依旧依赖模型真实取回，而非把答案写进 grammar。
MODEL_HEALTH_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "retrieved_access_code",
        "schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "pattern": "^CODE-[0-9A-F]{8}$",
                }
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}


class ModelHealthError(RuntimeError):
    """模型端点健康门禁未通过。"""


@dataclass(frozen=True)
class ProbeTier:
    """一档探针的构造参数。"""

    name: str
    filler_repeats: int
    #: 复测用的针串序号，保证复测用的是**不同**的针。
    needle_index: int = 0

    def needle(self) -> str:
        """本档使用的针串。

        针串由 ``(档位名, 序号)`` 派生，同一档复测时序号不同，
        因此复测不会命中前缀缓存里的旧结果，也不会「重复上次的运气」。
        """
        seed = "{}:{}:{}".format(self.name, self.filler_repeats, self.needle_index)
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8].upper()
        return "CODE-{}".format(digest)


@dataclass
class ProbeOutcome:
    """一档探针一次调用的观测结果。"""

    tier: str
    filler_repeats: int
    needle: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0
    response: str = ""
    format_valid: bool = False
    returned_code: str = ""
    hit: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "filler_repeats": self.filler_repeats,
            "needle": self.needle,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_seconds": self.latency_seconds,
            "format_valid": self.format_valid,
            "returned_code": self.returned_code,
            "hit": self.hit,
            "error": self.error,
            "response_excerpt": self.response[:EVIDENCE_RESPONSE_CHARS],
        }


@dataclass
class HealthReport:
    """健康探测的完整结论。"""

    verdict: str
    checked_at: str
    endpoint_ref: str
    model_id: str
    model_version: str
    alias: str
    outcomes: list[ProbeOutcome] = field(default_factory=list)
    confirmed_failures: list[str] = field(default_factory=list)
    notes: str = ""

    @property
    def passed(self) -> bool:
        return self.verdict == PASSING_VERDICT

    @property
    def blocked_reason(self) -> str:
        """阻断时给 owner 看的一句话（不含密钥）。"""
        if self.passed:
            return ""
        if self.verdict == VERDICT_UNREACHABLE:
            return "推理端点不可达（{}）：{}".format(self.endpoint_ref, self.notes)
        return (
            "推理端点退化（{}）：档位 {} 在复测中仍未取回上下文标记，"
            "判定为长上下文取回损坏（{}）".format(
                self.endpoint_ref,
                ",".join(self.confirmed_failures) or "-",
                self.notes,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "2.0",
            "kind": "model_health_report",
            "verdict": self.verdict,
            "passed": self.passed,
            "checked_at": self.checked_at,
            "endpoint_ref": self.endpoint_ref,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "alias": self.alias,
            "response_format": "json_schema",
            "marker_entropy_bits": 32,
            "confirmed_failures": list(self.confirmed_failures),
            "notes": self.notes,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_probe_prompt(tier: ProbeTier) -> str:
    """构造一档探针的提示。

    针串埋在**填充文本中段**：放在中段而不是首尾，才能同时测到
    「前缀注意力」与「远距离取回」两条路径。
    """
    filler = FILLER_SENTENCE * tier.filler_repeats
    needle = tier.needle()
    split = len(filler) // 2
    prompt = (
        filler[:split]
        + " The access code is {}.".format(needle)
        + filler[split:]
        + "\n\n"
        + PROBE_QUESTION
    )
    return prompt


def _run_one_probe(
    client: LLMClient, tier: ProbeTier
) -> ProbeOutcome:
    """跑一档探针，返回观测结果（不抛异常）。"""
    outcome = ProbeOutcome(
        tier=tier.name,
        filler_repeats=tier.filler_repeats,
        needle=tier.needle(),
    )
    try:
        response = client.chat(
            [{"role": "user", "content": build_probe_prompt(tier)}],
            purpose="model_health_probe",
            max_tokens=PROBE_MAX_TOKENS,
            response_format=MODEL_HEALTH_RESPONSE_FORMAT,
        )
    except LLMClientError as exc:
        outcome.error = "{}: {}".format(type(exc).__name__, exc)
        return outcome
    outcome.prompt_tokens = response.input_tokens
    outcome.completion_tokens = response.output_tokens
    outcome.latency_seconds = response.latency_seconds
    outcome.response = response.content
    try:
        payload = json.loads(response.content)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        outcome.format_valid = True
        value = payload.get("code")
        outcome.returned_code = value if isinstance(value, str) else ""
    outcome.hit = outcome.returned_code == tier.needle()
    return outcome


def probe_model_health(
    client: LLMClient,
    *,
    tiers: Sequence[ProbeTier] | None = None,
    confirm_failures: bool = True,
) -> HealthReport:
    """对推理端点做一次健康探测。

    参数
    ----
    client
        已配置好端点与密钥的 :class:`LLMClient`。
    tiers
        探针档位；缺省用 :data:`DEFAULT_PROBE_TIERS` 跨长度覆盖。
    confirm_failures
        任一档 MISS 后是否用新针复测确认。复测仍 MISS 才判 degraded。

    返回
    ----
    :class:`HealthReport`
        判定、逐档观测与证据。调用方据 ``passed`` 决定是否放行。
    """
    if tiers is None:
        tiers = [ProbeTier(name, repeats) for name, repeats in DEFAULT_PROBE_TIERS]

    outcomes: list[ProbeOutcome] = []
    confirmed: list[str] = []
    transport_errors = 0
    transport_total = 0

    for tier in tiers:
        first = _run_one_probe(client, tier)
        outcomes.append(first)
        transport_total += 1
        if first.error:
            transport_errors += 1
            continue
        if first.hit:
            continue

        # 首次 MISS：用全新针复测同一档，排除偶发。
        if not confirm_failures:
            confirmed.append(tier.name)
            continue
        retest = ProbeTier(
            name=tier.name,
            filler_repeats=tier.filler_repeats,
            needle_index=tier.needle_index + 1,
        )
        second = _run_one_probe(client, retest)
        outcomes.append(second)
        transport_total += 1
        if second.error:
            transport_errors += 1
        elif not second.hit:
            confirmed.append(tier.name)

    if transport_errors and transport_errors == transport_total:
        verdict = VERDICT_UNREACHABLE
        notes = "全部 {} 次调用均传输失败".format(transport_total)
    elif confirmed:
        verdict = VERDICT_DEGRADED
        notes = (
            "{} 档复测后仍未取回标记；退化在长度上非单调，"
            "已跨 {} 档判定".format(
                ",".join(confirmed), len(tiers)
            )
        )
    else:
        verdict = VERDICT_HEALTHY
        notes = "{} 档探针全部取回成功".format(len(tiers))

    return HealthReport(
        verdict=verdict,
        checked_at=utc_now(),
        endpoint_ref=client.config.resolved_endpoint(),
        model_id=client.config.model_id,
        model_version=client.config.model_version,
        alias=client.config.alias,
        outcomes=outcomes,
        confirmed_failures=confirmed,
        notes=notes,
    )


class ModelHealthGate:
    """可复用的健康门禁：带进程内缓存，避免每个任务都重探。

    缓存是**按端点 + 模型版本**的：换了端点或换模型版本必须重探，
    否则「换了个模型却沿用旧结论」会直接放行坏端点。
    """

    def __init__(
        self,
        client: LLMClient,
        *,
        tiers: Sequence[ProbeTier] | None = None,
        ttl_seconds: float = 900.0,
        confirm_failures: bool = True,
    ) -> None:
        self.client = client
        self.tiers = list(tiers) if tiers is not None else None
        self.ttl_seconds = ttl_seconds
        self.confirm_failures = confirm_failures
        self._report: HealthReport | None = None
        self._checked_monotonic: float = 0.0
        self._cache_key = ""

    def _key(self) -> str:
        return "{}|{}".format(
            self.client.config.resolved_endpoint(),
            self.client.config.model_version,
        )

    def report(self, *, force: bool = False) -> HealthReport:
        """取健康报告，必要时重新探测。"""
        now = time.monotonic()
        key = self._key()
        fresh = (
            self._report is not None
            and self._cache_key == key
            and (now - self._checked_monotonic) < self.ttl_seconds
        )
        if fresh and not force:
            assert self._report is not None
            return self._report
        report = probe_model_health(
            self.client,
            tiers=self.tiers,
            confirm_failures=self.confirm_failures,
        )
        self._report = report
        self._cache_key = key
        self._checked_monotonic = now
        return report

    def ensure_healthy(self, *, force: bool = False) -> HealthReport:
        """健康则放行；否则抛 :class:`ModelHealthError`（阻断正式 RUN）。"""
        report = self.report(force=force)
        if not report.passed:
            raise ModelHealthError(report.blocked_reason)
        return report


__all__ = [
    "DEFAULT_PROBE_TIERS",
    "FILLER_SENTENCE",
    "HealthReport",
    "ModelHealthError",
    "ModelHealthGate",
    "PASSING_VERDICT",
    "PROBE_MAX_TOKENS",
    "PROBE_QUESTION",
    "ProbeOutcome",
    "ProbeTier",
    "VERDICT_DEGRADED",
    "VERDICT_HEALTHY",
    "VERDICT_UNREACHABLE",
    "build_probe_prompt",
    "probe_model_health",
    "utc_now",
]
