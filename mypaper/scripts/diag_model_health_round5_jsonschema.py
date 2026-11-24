"""Validate JSON-schema-constrained needle retrieval across all health tiers.

Exploratory only: this diagnostic is not an experiment RUN or paper evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.runner.llm_client import LLMClient, LLMConfig, LLMClientError
from experiments.runner.model_health import (
    DEFAULT_PROBE_TIERS,
    ProbeTier,
    build_probe_prompt,
)


class JsonSchemaLLMClient(LLMClient):
    def build_payload(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        payload = super().build_payload(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        payload["response_format"] = {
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
        return payload


def run_sweep(*, alias: str, replicates: int) -> dict[str, Any]:
    client = JsonSchemaLLMClient(
        config=LLMConfig(alias=alias, timeout=120, max_retries=0)
    )
    planned = [
        (name, repeats, replicate)
        for name, repeats in DEFAULT_PROBE_TIERS
        for replicate in range(replicates)
    ]
    random.Random(20261025).shuffle(planned)
    cases: list[dict[str, Any]] = []
    for order, (name, repeats, replicate) in enumerate(planned, start=1):
        tier = ProbeTier(name=name, filler_repeats=repeats, needle_index=replicate)
        prompt = build_probe_prompt(tier)
        row: dict[str, Any] = {
            "order": order,
            "tier": name,
            "filler_repeats": repeats,
            "replicate": replicate + 1,
            "needle": tier.needle(),
            "prompt_chars": len(prompt),
        }
        try:
            response = client.chat(
                [{"role": "user", "content": prompt}],
                purpose="model_health_iteration_r5_jsonschema",
                max_tokens=24,
            )
        except LLMClientError as exc:
            row.update(
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:400],
                    "valid_json": False,
                    "exact_hit": False,
                }
            )
        else:
            try:
                parsed = json.loads(response.content)
            except json.JSONDecodeError:
                parsed = None
            row.update(
                {
                    "prompt_tokens": response.input_tokens,
                    "completion_tokens": response.output_tokens,
                    "finish_reason": response.finish_reason,
                    "latency_seconds": response.latency_seconds,
                    "valid_json": isinstance(parsed, dict),
                    "returned_code": parsed.get("code") if isinstance(parsed, dict) else None,
                    "exact_hit": isinstance(parsed, dict)
                    and parsed.get("code") == tier.needle(),
                    "response_excerpt": response.content[:240],
                }
            )
        cases.append(row)

    summary: dict[str, dict[str, int]] = {}
    for name, _ in DEFAULT_PROBE_TIERS:
        rows = [row for row in cases if row["tier"] == name]
        summary[name] = {
            "calls": len(rows),
            "valid_json": sum(row["valid_json"] for row in rows),
            "exact_hits": sum(row["exact_hit"] for row in rows),
        }
    return {
        "schema_version": "1.0",
        "kind": "model_health_jsonschema_iteration",
        "stage": "MODEL_RETRIEVAL_DIAG",
        "tier": "exploratory",
        "paper_evidence": False,
        "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endpoint_ref": client.config.resolved_endpoint(),
        "alias": client.config.alias,
        "model_id": client.config.model_id,
        "model_version": client.config.model_version,
        "response_format": "json_schema",
        "marker_entropy_bits": 32,
        "max_output_tokens": 24,
        "replicates_per_tier": replicates,
        "order_seed": 20261025,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "token_totals": {
            "prompt": sum(row.get("prompt_tokens", 0) for row in cases),
            "completion": sum(row.get("completion_tokens", 0) for row in cases),
        },
        "summary": summary,
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alias", default="deepseek-local")
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.replicates < 1:
        parser.error("--replicates 必须为正整数")
    output = Path(args.out)
    if output.exists():
        parser.error("拒绝覆盖已有证据文件: {}".format(output))
    try:
        result = run_sweep(alias=args.alias, replicates=args.replicates)
    except LLMClientError as exc:
        print("模型诊断失败: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    hits = sum(row["exact_hit"] for row in result["cases"])
    calls = len(result["cases"])
    print("诊断证据已写入 {}; exact_hits={}/{}".format(output, hits, calls))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
