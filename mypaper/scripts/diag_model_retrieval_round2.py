"""Compare exact needle retrieval across answer lengths and prompt positions.

This is an exploratory endpoint diagnostic. Its JSON output belongs under
``docs-md/audit-evidence`` and is not a RUN bundle or paper evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.runner.llm_client import LLMClient, LLMConfig, LLMClientError
from experiments.runner.model_health import FILLER_SENTENCE, PROBE_MAX_TOKENS


def _needle(case_key: str, hex_chars: int) -> str:
    digest = hashlib.sha256(case_key.encode("utf-8")).hexdigest().upper()
    return "CODE-" + digest[:hex_chars]


def _prompt(needle: str, repeats: int, position: str) -> str:
    filler = FILLER_SENTENCE * repeats
    if position == "start":
        head, tail = "", filler
    elif position == "end":
        head, tail = filler, ""
    else:
        split = len(filler) // 2
        head, tail = filler[:split], filler[split:]
    return (
        head
        + " The access code is {}.".format(needle)
        + tail
        + "\n\nWhat is the access code? Reply with only the code."
    )


def _prefix_match(expected: str, actual: str) -> int:
    for size in range(len(expected), 0, -1):
        if actual.startswith(expected[:size]):
            return size
    return 0


def run_sweep(*, alias: str, repeats: int, replicates: int) -> dict[str, Any]:
    client = LLMClient(
        config=LLMConfig(alias=alias, timeout=120, max_retries=0)
    )
    cases: list[dict[str, Any]] = []
    planned = [
        (position, hex_chars, replicate)
        for position in ("start", "middle", "end")
        for hex_chars in (4, 6, 8)
        for replicate in range(replicates)
    ]
    random.Random(20261025).shuffle(planned)
    for order, (position, hex_chars, replicate) in enumerate(planned, start=1):
        case_key = "retrieval-r2:{}:{}:{}:{}:{}".format(
            alias, repeats, position, hex_chars, replicate
        )
        expected = _needle(case_key, hex_chars)
        prompt = _prompt(expected, repeats, position)
        row: dict[str, Any] = {
            "order": order,
            "position": position,
            "marker_hex_chars": hex_chars,
            "replicate": replicate + 1,
            "prompt_chars": len(prompt),
            "expected": expected,
        }
        try:
            response = client.chat(
                [{"role": "user", "content": prompt}],
                purpose="model_retrieval_iteration_r2",
                max_tokens=PROBE_MAX_TOKENS,
            )
        except LLMClientError as exc:
            row.update(
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:400],
                    "exact_hit": False,
                    "prefix_chars": 0,
                }
            )
        else:
            row.update(
                {
                    "prompt_tokens": response.input_tokens,
                    "completion_tokens": response.output_tokens,
                    "finish_reason": response.finish_reason,
                    "latency_seconds": response.latency_seconds,
                    "exact_hit": expected in response.content,
                    "prefix_chars": _prefix_match(expected, response.content),
                    "response_excerpt": response.content[:240],
                }
            )
        cases.append(row)

    summary: dict[str, dict[str, int]] = {}
    for row in cases:
        key = "{}:{}hex".format(row["position"], row["marker_hex_chars"])
        group = summary.setdefault(key, {"calls": 0, "exact_hits": 0})
        group["calls"] += 1
        group["exact_hits"] += int(row["exact_hit"])

    return {
        "schema_version": "1.0",
        "kind": "model_retrieval_iteration",
        "stage": "MODEL_RETRIEVAL_DIAG",
        "tier": "exploratory",
        "paper_evidence": False,
        "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endpoint_ref": client.config.resolved_endpoint(),
        "alias": client.config.alias,
        "model_id": client.config.model_id,
        "model_version": client.config.model_version,
        "repeats": repeats,
        "max_output_tokens": PROBE_MAX_TOKENS,
        "replicates": replicates,
        "order_seed": 20261025,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "token_totals": {
            "prompt": sum(row.get("prompt_tokens", 0) for row in cases),
            "completion": sum(row.get("completion_tokens", 0) for row in cases),
        },
        "cases": cases,
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alias", default="deepseek-local")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.replicates < 1:
        parser.error("--repeats 与 --replicates 必须为正整数")

    output = Path(args.out)
    if output.exists():
        parser.error("拒绝覆盖已有证据文件: {}".format(output))
    try:
        result = run_sweep(
            alias=args.alias, repeats=args.repeats, replicates=args.replicates
        )
    except LLMClientError as exc:
        print("模型诊断失败: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        return 2

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    hits = sum(row["exact_hit"] for row in result["cases"])
    calls = len(result["cases"])
    print("诊断证据已写入 {}; exact_hits={}/{}".format(output, hits, calls))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
