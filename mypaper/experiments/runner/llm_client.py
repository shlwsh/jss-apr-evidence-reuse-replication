"""独立网关健康诊断客户端与 token 记账；不参与修复生成。

修复生成仅使用 native_execution 中上游 LitellmModel 的原生工具调用。

为什么客户端要单独成文件
------------------------
``src/llm_adapter.py`` 负责**记账**（token → USD），本模块负责**发请求**。
两者分开是因为成本可比性：请求怎么发、重试几次、超时怎么算，全部属于
实验编排；若把 HTTP 逻辑塞进记账模块，retry 次数与真实调用次数的关系
就说不清了，而 ``C_LLM`` 是本研究最主要的结果变量之一。

三条硬纪律
----------
1. **不硬编码密钥**。API Key 只从会话环境变量读取
   （``CACTUS_LITELLM_API_KEY`` → ``LITELLM_API_KEY``）。缺失时抛错并
   指明如何注入，**不**回退到任何内置默认值 —— 把密钥写进仓库等于把
   密钥公开，``runs verify`` 的敏感信息扫描也会因此失败。
2. **别名不是版本**。请求用网关别名（``deepseek-local``），
   但记账与合同写的是 ``model_id=deepseek-v4-flash-local`` /
   ``model_version=deepseek-v4-flash-0731``。网关上四个别名指向同一
   后端，别名只是路由入口；用别名当版本会让成本结论失去冻结依据
   （见 ``model_pricing.yaml`` 的 ``alias_note``）。
3. **不计账就不算成功**。响应缺少 ``usage`` 时直接失败，不做「估算」。
   ``model_pricing.yaml`` 的 ``unaccounted_tokens: forbid`` 是硬约束：
   估出来的 token 会让成本结论变成猜测。

重试语义
--------
失败尝试**也要记账**（``status=error``），因为网关侧可能已经计费。
重试次数由合同冻结，本模块只实现机制，不自行决定重试策略。

不走代理
--------
网关在局域网（``172.19.50.70``），按项目网络规则局域网必须直连。
``urllib`` 默认读取 ``http_proxy`` 环境变量，Windows 下 ``NO_PROXY``
的匹配并不可靠，因此本模块显式安装一个**空的** ``ProxyHandler``，
彻底切断代理链。
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.llm_adapter import LLMUsageRecorder

#: 本地自托管网关（双机 vLLM，LiteLLM 前端）。与 ``model_pricing.yaml``
#: 中 ``deepseek-v4-flash-local`` 条目的 ``endpoint`` 一致。
DEFAULT_ENDPOINT = "http://172.19.50.70:4000/v1"

#: 网关别名（路由入口，非版本判别式）。
DEFAULT_ALIAS = "deepseek-local"

#: 计价目录登记的 model_id / model_version。
DEFAULT_MODEL_ID = "deepseek-v4-flash-local"
DEFAULT_MODEL_VERSION = "deepseek-v4-flash-0731"

#: 密钥的环境变量查找顺序（与运维手册 §3.2 的 fallback 链一致）。
API_KEY_ENV_CANDIDATES = ("CACTUS_LITELLM_API_KEY", "LITELLM_API_KEY")

#: 采样参数默认值，取自 ``model_pricing.yaml`` 的 ``sampling_defaults``。
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 1.0
DEFAULT_MAX_TOKENS = 16384


class LLMClientError(RuntimeError):
    """推理请求失败。"""


class LLMConfigError(LLMClientError):
    """配置不合法（缺密钥、端点非法等）。"""


class LLMHTTPError(LLMClientError):
    """网关返回了非 2xx 响应。"""

    def __init__(self, status: int, body: str, attempts: int) -> None:
        super().__init__(
            "网关返回 HTTP {}（尝试 {} 次）：{}".format(
                status, attempts, body[:400]))
        self.status = status
        self.body = body
        self.attempts = attempts


@dataclass(frozen=True)
class LLMConfig:
    """推理客户端配置。

    字段默认值与 ``experiments/catalog/model_pricing.yaml`` 的
    ``deepseek-v4-flash-local`` 条目严格对应。改了这里就必须同步改
    计价目录，否则 ``DQ-GATE-PRICING-003`` 会拦下合同。
    """

    endpoint: str = DEFAULT_ENDPOINT
    alias: str = DEFAULT_ALIAS
    model_id: str = DEFAULT_MODEL_ID
    model_version: str = DEFAULT_MODEL_VERSION
    api_key_env: str = "CACTUS_LITELLM_API_KEY"
    api_key_env_fallback: str = "LITELLM_API_KEY"
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    max_tokens: int = DEFAULT_MAX_TOKENS
    seed: int | None = None
    #: 是否把 ``thinking`` 字段发给网关。默认不发：网关对未知字段的
    #: 容忍度未在官方文档中承诺，冒烟失败会浪费整轮实验预算。
    #: 需要思考模式时由合同显式打开。
    send_thinking: bool = False
    thinking: bool = False
    timeout: int = 600
    max_retries: int = 2
    backoff_seconds: float = 3.0

    def resolved_endpoint(self) -> str:
        return self.endpoint.rstrip("/")

    def chat_url(self) -> str:
        return self.resolved_endpoint() + "/chat/completions"

    def models_url(self) -> str:
        return self.resolved_endpoint() + "/models"


@dataclass
class LLMResponse:
    """一次成功推理的结果与用量。"""

    content: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    attempts: int
    latency_seconds: float
    finish_reason: str = ""
    model_reported: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "attempts": self.attempts,
            "latency_seconds": self.latency_seconds,
            "finish_reason": self.finish_reason,
            "model_reported": self.model_reported,
        }


@dataclass
class LLMClient:
    """本地网关的 OpenAI 兼容客户端。"""

    config: LLMConfig = field(default_factory=LLMConfig)
    recorder: LLMUsageRecorder | None = None
    task_id: str = ""
    run_id: str = ""
    _opener: urllib.request.OpenerDirector | None = None

    # -- 密钥 ---------------------------------------------------------------

    def api_key(self) -> str:
        """从会话环境变量取密钥。

        找不到就报错并指明注入方式。**不**提供任何内置默认值。
        """
        for name in (self.config.api_key_env, self.config.api_key_env_fallback):
            value = os.environ.get(name)
            if value and value.strip():
                return value.strip()
        raise LLMConfigError(
            "缺少推理密钥：请在当前 PowerShell 会话注入 {primary}（或 {fallback}）。"
            "注入方式见运维手册 §3.4（进程级注入，禁止 setx、禁止写入仓库）。".format(
                primary=self.config.api_key_env,
                fallback=self.config.api_key_env_fallback,
            )
        )

    # -- HTTP ---------------------------------------------------------------

    def _opener_instance(self) -> urllib.request.OpenerDirector:
        """构造不带代理的 opener。

        空 ``ProxyHandler`` 会覆盖默认的代理处理器，使请求直连局域网
        网关。项目网络规则要求局域网 / 生产服务器直连，不走本地代理。
        """
        if self._opener is None:
            self._opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}))
        return self._opener

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer {}".format(self.api_key()),
            },
        )
        try:
            with self._opener_instance().open(
                    request, timeout=self.config.timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:  # pragma: no cover - 读错误体失败时忽略
                detail = ""
            raise LLMHTTPError(exc.code, detail, attempts=1) from exc
        except urllib.error.URLError as exc:
            raise LLMClientError("连接网关失败：{}".format(exc.reason)) from exc
        except TimeoutError as exc:
            raise LLMClientError(
                "网关响应超时（{}s）".format(self.config.timeout)) from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMClientError(
                "网关返回的不是 JSON：{}".format(raw[:200])) from exc

    def _get(self, url: str) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            method="GET",
            headers={"Authorization": "Bearer {}".format(self.api_key())},
        )
        try:
            with self._opener_instance().open(
                    request, timeout=self.config.timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:  # pragma: no cover
                detail = ""
            raise LLMHTTPError(exc.code, detail, attempts=1) from exc
        except urllib.error.URLError as exc:
            raise LLMClientError("连接网关失败：{}".format(exc.reason)) from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMClientError(
                "网关返回的不是 JSON：{}".format(raw[:200])) from exc

    # -- 连通性 -------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        """检查网关可达性并回报可用别名。

        用于 RUN 启动前的预检：网关不可达时应当直接失败，而不是让
        第一个任务在容器里空转十分钟。
        """
        doc = self._get(self.config.models_url())
        ids = [str(item.get("id"))
               for item in (doc.get("data") or []) if item.get("id")]
        return {
            "endpoint": self.config.resolved_endpoint(),
            "model_ids": ids,
            "alias_present": self.config.alias in ids,
            "model_version": self.config.model_version,
            "model_id": self.config.model_id,
        }

    # -- 推理 ---------------------------------------------------------------

    def build_payload(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """构造请求体。采样参数缺省取冻结合同口径。"""
        payload: dict[str, Any] = {
            "model": self.config.alias,
            "messages": list(messages),
            "temperature": (
                self.config.temperature if temperature is None else temperature),
            "top_p": self.config.top_p if top_p is None else top_p,
            "max_tokens": (
                self.config.max_tokens if max_tokens is None else max_tokens),
        }
        effective_seed = self.config.seed if seed is None else seed
        if effective_seed is not None:
            payload["seed"] = int(effective_seed)
        if response_format is not None:
            payload["response_format"] = dict(response_format)
        if self.config.send_thinking:
            payload["thinking"] = bool(self.config.thinking)
        return payload

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        purpose: str = "",
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """发起一次对话补全，失败自动重试，并记账。

        重试只针对**瞬时故障**：HTTP 429 / 5xx、连接错误、超时。
        4xx（除 429）视为确定性错误，直接失败 —— 重试它只会浪费预算，
        并在 ``raw/llm_usage.jsonl`` 里留下无意义的失败记录。
        """
        payload = self.build_payload(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            response_format=response_format,
        )
        attempts = 0
        last_error: Exception | None = None
        started = time.time()

        while attempts <= self.config.max_retries:
            attempts += 1
            try:
                doc = self._post(self.config.chat_url(), payload)
            except LLMHTTPError as exc:
                last_error = exc
                retryable = exc.status == 429 or exc.status >= 500
                self._record_error(
                    purpose=purpose, attempt=attempts,
                    notes="http_{}".format(exc.status))
                if not retryable or attempts > self.config.max_retries:
                    exc.attempts = attempts
                    raise
                time.sleep(self.config.backoff_seconds * (2 ** (attempts - 1)))
                continue
            except LLMClientError as exc:
                last_error = exc
                self._record_error(
                    purpose=purpose, attempt=attempts, notes=type(exc).__name__)
                if attempts > self.config.max_retries:
                    raise
                time.sleep(self.config.backoff_seconds * (2 ** (attempts - 1)))
                continue

            response = self._parse(doc, attempts=attempts)
            response.latency_seconds = round(time.time() - started, 3)
            self._record_ok(response, purpose=purpose, attempt=attempts)
            return response

        # 理论不可达：循环必然以 return 或 raise 结束。
        raise LLMClientError("推理失败：{}".format(last_error))

    # -- 解析 ---------------------------------------------------------------

    def _parse(self, doc: dict[str, Any], *, attempts: int) -> LLMResponse:
        choices = doc.get("choices") or []
        if not choices:
            raise LLMClientError("网关响应没有 choices")
        choice = choices[0] or {}
        message = choice.get("message") or {}
        content = message.get("content")
        if content is None:
            raise LLMClientError("网关响应没有 message.content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        usage = doc.get("usage")
        if not isinstance(usage, dict) or not usage:
            raise LLMClientError(
                "网关响应缺少 usage；未记账的 token 不得进入成本统计"
                "（model_pricing.yaml: unaccounted_tokens=forbid）")
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")
        if input_tokens is None or output_tokens is None:
            raise LLMClientError(
                "网关 usage 缺 prompt_tokens / completion_tokens：{}".format(usage))
        cached_tokens = 0
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            raw_cached = details.get("cached_tokens")
            if isinstance(raw_cached, int):
                cached_tokens = raw_cached
        cached_tokens = max(0, min(int(cached_tokens), int(input_tokens)))

        return LLMResponse(
            content=content,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cached_tokens=cached_tokens,
            attempts=attempts,
            latency_seconds=0.0,
            finish_reason=str(choice.get("finish_reason") or ""),
            model_reported=str(doc.get("model") or ""),
        )

    # -- 记账 ---------------------------------------------------------------

    def _record_ok(
        self, response: LLMResponse, *, purpose: str, attempt: int
    ) -> None:
        if self.recorder is None:
            return
        self.recorder.record(
            task_id=self.task_id,
            run_id=self.run_id,
            model_version=self.config.model_version,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cached_tokens=response.cached_tokens,
            endpoint_ref=self.config.resolved_endpoint(),
            purpose=purpose,
            attempt=attempt,
            status="ok",
            notes="alias={}".format(self.config.alias),
        )

    def _record_error(self, *, purpose: str, attempt: int, notes: str) -> None:
        """记录失败尝试。

        失败尝试的 token 数记 0：网关未返回 usage 时无从得知计费情况，
        但**尝试次数必须留痕**，否则 ``llm_calls_per_task`` 会被低估，
        重试带来的成本转移（K-6）就看不见了。
        """
        if self.recorder is None:
            return
        self.recorder.record(
            task_id=self.task_id,
            run_id=self.run_id,
            model_version=self.config.model_version,
            input_tokens=0,
            output_tokens=0,
            cached_tokens=0,
            endpoint_ref=self.config.resolved_endpoint(),
            purpose=purpose,
            attempt=attempt,
            status="error",
            notes=notes,
        )


__all__ = [
    "API_KEY_ENV_CANDIDATES",
    "DEFAULT_ALIAS",
    "DEFAULT_ENDPOINT",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MODEL_ID",
    "DEFAULT_MODEL_VERSION",
    "LLMClient",
    "LLMClientError",
    "LLMConfig",
    "LLMConfigError",
    "LLMHTTPError",
    "LLMResponse",
]
