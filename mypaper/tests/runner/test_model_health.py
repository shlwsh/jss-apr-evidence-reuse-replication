"""Offline tests for structured, exact-response model health probing."""

from __future__ import annotations

import json
import unittest
from typing import Any

from experiments.runner.llm_client import LLMConfig, LLMResponse
from experiments.runner.model_health import (
    MODEL_HEALTH_RESPONSE_FORMAT,
    ProbeTier,
    _run_one_probe,
)


class _StubClient:
    def __init__(self, content: str) -> None:
        self.config = LLMConfig()
        self.content = content
        self.kwargs: dict[str, Any] = {}

    def chat(self, messages: Any, **kwargs: Any) -> LLMResponse:
        self.kwargs = kwargs
        return LLMResponse(
            content=self.content,
            input_tokens=10,
            output_tokens=5,
            cached_tokens=0,
            attempts=1,
            latency_seconds=0.1,
            finish_reason="stop",
        )


class StructuredHealthProbeTests(unittest.TestCase):
    def test_exact_json_code_passes_and_uses_schema(self) -> None:
        tier = ProbeTier("long", 5)
        client = _StubClient(json.dumps({"code": tier.needle()}))

        outcome = _run_one_probe(client, tier)  # type: ignore[arg-type]

        self.assertTrue(outcome.format_valid)
        self.assertEqual(outcome.returned_code, tier.needle())
        self.assertTrue(outcome.hit)
        self.assertEqual(client.kwargs["response_format"], MODEL_HEALTH_RESPONSE_FORMAT)
        self.assertEqual(client.kwargs["max_tokens"], 24)

    def test_valid_json_with_wrong_code_fails(self) -> None:
        tier = ProbeTier("long", 5)
        client = _StubClient(json.dumps({"code": "CODE-00000000"}))

        outcome = _run_one_probe(client, tier)  # type: ignore[arg-type]

        self.assertTrue(outcome.format_valid)
        self.assertFalse(outcome.hit)

    def test_malformed_json_fails_closed(self) -> None:
        tier = ProbeTier("long", 5)
        client = _StubClient("{not-json}")

        outcome = _run_one_probe(client, tier)  # type: ignore[arg-type]

        self.assertFalse(outcome.format_valid)
        self.assertFalse(outcome.hit)


if __name__ == "__main__":
    unittest.main()
