"""``llm_client`` 单测：密钥解析、请求构造、用量解析、重试与记账。

这些用例不联网：HTTP 层被替身接管，只验证**决策**（重试几次、记几笔账、
缺 usage 时是否失败），不验证网关行为。
"""

from __future__ import annotations

import os
import unittest
from typing import Any

from experiments.runner.llm_client import (
    LLMClient,
    LLMClientError,
    LLMConfig,
    LLMConfigError,
    LLMHTTPError,
)
from src.cost_router import load_pricing
from src.llm_adapter import LLMUsageRecorder


class _FakeGateway:
    """按脚本回放网关响应，并记录收到的请求。"""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(payload)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok_doc(content: str = "hello", **usage_extra: Any) -> dict[str, Any]:
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 30},
    }
    usage.update(usage_extra)
    return {
        "model": "deepseek-local",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": usage,
    }


class ApiKeyTests(unittest.TestCase):
    def test_missing_key_raises_with_guidance(self) -> None:
        client = LLMClient(config=LLMConfig())
        saved = {
            name: os.environ.pop(name, None)
            for name in ("CACTUS_LITELLM_API_KEY", "LITELLM_API_KEY")
        }
        try:
            with self.assertRaises(LLMConfigError) as ctx:
                client.api_key()
            self.assertIn("CACTUS_LITELLM_API_KEY", str(ctx.exception))
        finally:
            for name, value in saved.items():
                if value is not None:
                    os.environ[name] = value

    def test_primary_env_wins(self) -> None:
        saved = {
            name: os.environ.get(name)
            for name in ("CACTUS_LITELLM_API_KEY", "LITELLM_API_KEY")
        }
        os.environ["CACTUS_LITELLM_API_KEY"] = "primary-key"
        os.environ["LITELLM_API_KEY"] = "fallback-key"
        try:
            self.assertEqual(LLMClient(config=LLMConfig()).api_key(), "primary-key")
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_fallback_env_used(self) -> None:
        saved = {
            name: os.environ.get(name)
            for name in ("CACTUS_LITELLM_API_KEY", "LITELLM_API_KEY")
        }
        os.environ.pop("CACTUS_LITELLM_API_KEY", None)
        os.environ["LITELLM_API_KEY"] = "fallback-key"
        try:
            self.assertEqual(LLMClient(config=LLMConfig()).api_key(), "fallback-key")
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


class PayloadTests(unittest.TestCase):
    def test_defaults_follow_frozen_catalog(self) -> None:
        client = LLMClient(config=LLMConfig())
        payload = client.build_payload([{"role": "user", "content": "x"}])
        self.assertEqual(payload["model"], "deepseek-local")
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["top_p"], 1.0)
        self.assertEqual(payload["max_tokens"], 16384)
        self.assertNotIn("seed", payload)

    def test_seed_included_when_set(self) -> None:
        client = LLMClient(config=LLMConfig(seed=1234))
        payload = client.build_payload([{"role": "user", "content": "x"}])
        self.assertEqual(payload["seed"], 1234)

    def test_thinking_flag_opt_in(self) -> None:
        plain = LLMClient(config=LLMConfig()).build_payload(
            [{"role": "user", "content": "x"}])
        self.assertNotIn("thinking", plain)
        thinking = LLMClient(config=LLMConfig(
            send_thinking=True, thinking=True)).build_payload(
                [{"role": "user", "content": "x"}])
        self.assertIs(thinking["thinking"], True)
        fast = LLMClient(config=LLMConfig(
            send_thinking=True, thinking=False)).build_payload(
                [{"role": "user", "content": "x"}])
        self.assertIs(fast["thinking"], False)

    def test_response_format_is_opt_in_and_forwarded(self) -> None:
        response_format = {"type": "json_object"}
        client = LLMClient(config=LLMConfig())
        plain = client.build_payload([{"role": "user", "content": "x"}])
        self.assertNotIn("response_format", plain)

        gateway = _FakeGateway([_ok_doc()])
        client._post = gateway  # type: ignore[method-assign]
        client.chat(
            [{"role": "user", "content": "x"}],
            response_format=response_format,
        )
        self.assertEqual(gateway.requests[0]["response_format"], response_format)


class UsageParsingTests(unittest.TestCase):
    def _client(self, doc: Any) -> LLMClient:
        client = LLMClient(config=LLMConfig())
        client._post = _FakeGateway([doc])  # type: ignore[method-assign]
        return client

    def test_usage_parsed_with_cached_tokens(self) -> None:
        client = self._client(_ok_doc(content="patch"))
        resp = client.chat([{"role": "user", "content": "x"}])
        self.assertEqual(resp.content, "patch")
        self.assertEqual(resp.input_tokens, 100)
        self.assertEqual(resp.output_tokens, 20)
        self.assertEqual(resp.cached_tokens, 30)
        self.assertEqual(resp.attempts, 1)

    def test_cached_tokens_clamped_to_input(self) -> None:
        doc = _ok_doc()
        doc["usage"]["prompt_tokens_details"] = {"cached_tokens": 999}
        client = self._client(doc)
        resp = client.chat([{"role": "user", "content": "x"}])
        self.assertEqual(resp.cached_tokens, 100)

    def test_missing_usage_is_fatal(self) -> None:
        doc = _ok_doc()
        doc.pop("usage")
        client = self._client(doc)
        with self.assertRaises(LLMClientError) as ctx:
            client.chat([{"role": "user", "content": "x"}])
        self.assertIn("usage", str(ctx.exception))

    def test_missing_content_is_fatal(self) -> None:
        doc = _ok_doc()
        doc["choices"][0]["message"]["content"] = None
        client = self._client(doc)
        with self.assertRaises(LLMClientError):
            client.chat([{"role": "user", "content": "x"}])


class RetryTests(unittest.TestCase):
    def _client(self, responses: list[Any], recorder: Any = None) -> LLMClient:
        client = LLMClient(config=LLMConfig(backoff_seconds=0.0), recorder=recorder)
        gateway = _FakeGateway(responses)
        client._post = gateway  # type: ignore[method-assign]
        client.gateway = gateway  # type: ignore[attr-defined]
        return client

    def test_retries_on_5xx_then_succeeds(self) -> None:
        recorder = LLMUsageRecorder(
            pricing=load_pricing("deepseek-v4-flash-local"))
        client = self._client(
            [LLMHTTPError(503, "busy", 1), _ok_doc()], recorder)
        resp = client.chat([{"role": "user", "content": "x"}], purpose="locate")
        self.assertEqual(resp.attempts, 2)
        statuses = [c.status for c in recorder.calls]
        self.assertEqual(statuses, ["error", "ok"])

    def test_does_not_retry_on_400(self) -> None:
        recorder = LLMUsageRecorder(
            pricing=load_pricing("deepseek-v4-flash-local"))
        client = self._client([LLMHTTPError(400, "bad request", 1)], recorder)
        with self.assertRaises(LLMHTTPError):
            client.chat([{"role": "user", "content": "x"}], purpose="locate")
        self.assertEqual(len(recorder.calls), 1)
        self.assertEqual(recorder.calls[0].status, "error")

    def test_gives_up_after_max_retries(self) -> None:
        recorder = LLMUsageRecorder(
            pricing=load_pricing("deepseek-v4-flash-local"))
        client = self._client(
            [LLMHTTPError(500, "boom", 1)] * 3, recorder)
        with self.assertRaises(LLMHTTPError):
            client.chat([{"role": "user", "content": "x"}], purpose="locate")
        self.assertEqual(len(recorder.calls), 3)
        self.assertEqual([c.attempt for c in recorder.calls], [1, 2, 3])


class RecordingTests(unittest.TestCase):
    def test_successful_call_recorded_with_frozen_model_version(self) -> None:
        recorder = LLMUsageRecorder(
            pricing=load_pricing("deepseek-v4-flash-local"))
        client = LLMClient(config=LLMConfig(), recorder=recorder)
        client._post = _FakeGateway([_ok_doc()])  # type: ignore[method-assign]
        client.task_id = "django__django-12345"
        client.run_id = "RUN-TEST"
        client.chat([{"role": "user", "content": "x"}], purpose="generate")
        call = recorder.calls[0]
        self.assertEqual(call.model_id, "deepseek-v4-flash-local")
        self.assertEqual(call.model_version, "deepseek-v4-flash-0731")
        self.assertEqual(call.input_tokens, 100)
        self.assertEqual(call.output_tokens, 20)
        self.assertEqual(call.cached_tokens, 30)
        self.assertEqual(call.task_id, "django__django-12345")
        self.assertEqual(call.status, "ok")

    def test_cost_is_computed_from_catalog_pricing(self) -> None:
        recorder = LLMUsageRecorder(
            pricing=load_pricing("deepseek-v4-flash-local"))
        client = LLMClient(config=LLMConfig(), recorder=recorder)
        client._post = _FakeGateway([_ok_doc()])  # type: ignore[method-assign]
        client.chat([{"role": "user", "content": "x"}])
        expected = (
            (100 - 30) * 0.22 + 30 * 0.22 + 20 * 0.66
        ) / 1_000_000.0
        self.assertAlmostEqual(recorder.total_usd(), expected, places=12)


if __name__ == "__main__":
    unittest.main()
