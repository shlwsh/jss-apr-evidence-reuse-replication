"""Compare one-shot and split extraction of a full 8-hex retrieval marker.

The split strategy is exploratory. A stitched success requires both four-hex
halves to match exactly; it does not lower the marker's total entropy.
Output belongs under ``docs-md/audit-evidence`` and is not a RUN bundle.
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


def _needle(case_key: str) -> str:
    return "CODE-" + hashlib.sha256(case_key.encode("utf-8")).hexdigest()[:8].upper()


def _context(needle: str, repeats: int, position: str, question: str) -> str:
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
        + "\n\n"
        + question
    )


def _call(client: LLMClient, prompt: str, expect: str, mode: str) -> dict[str, Any]:
    row: dict[str, Any] = {"mode": mode, "expected": expect}
    try:
        response = client.chat(
            [{"role": "user", "content": prompt}],
            purpose="model_retrieval_iteration_r3",
            max_tokens=PROBE_MAX_TOKENS,
        )
    except LLMClientError as exc:
        row.update(
            {
                "error_type": type(exc).__name__,
                "error": str(exc)[:400],
                "exact_output": False,
            }
        )
        return row
    answer = response.content.strip().upper()
    row.update(
        {
            "prompt_tokens": response.input_tokens,
            "completion_tokens": response.output_tokens,
            "finish_reason": response.finish_reason,
            "latency_seconds": response.latency_seconds,
            "exact_output": answer == expect,
            "expected_substring": expect in answer,
            "response_excerpt": response.content[:240],
        }
    )
    return row


def run_sweep(*, alias: str, repeats: int, replicates: int) -> dict[str, Any]:
    client = LLMClient(config=LLMConfig(alias=alias, timeout=120, max_retries=0))
    cases: list[dict[str, Any]] = []
    scenarios = [
        (position, replicate)
        for position in ("start", "middle", "end")
        for replicate in range(replicates)
    ]
    random.Random(20261025).shuffle(scenarios)
    for order, (position, replicate) in enumerate(scenarios, start=1):
        needle = _needle(
            "retrieval-r3:{}:{}:{}:{}".format(
                alias, repeats, position, replicate
            )
        )
        shared: dict[str, Any] = {
            "order": order,
            "position": position,
            "replicate": replicate + 1,
            "needle": needle,
        }
        one_shot_prompt = _context(
            needle,
            repeats,
            position,
            "What is the access code? Reply with only the code.",
        )
        one_shot = _call(client, one_shot_prompt, needle, "one_shot")
        prefix = _call(
            client,
            _context(
                needle,
                repeats,
                position,
                "What are the first four hex digits after CODE-? "
                "Reply with exactly four digits and nothing else.",
            ),
            needle[5:9],
            "first_half",
        )
        suffix = _call(
            client,
            _context(
                needle,
                repeats,
                position,
                "What are the last four hex digits after CODE-? "
                "Reply with exactly four digits and nothing else.",
            ),
            needle[9:13],
            "second_half",
        )
        prefix_found = bool(
            prefix.get("expected_substring")
            or prefix.get("exact_output")
        )
        suffix_found = bool(
            suffix.get("expected_substring")
            or suffix.get("exact_output")
        )
        stitched = (
            "CODE-"
            + (needle[5:9] if prefix_found else "")
            + (needle[9:13] if suffix_found else "")
        )
        cases.append(
            {
                **shared,
                "one_shot": one_shot,
                "first_half": prefix,
                "second_half": suffix,
                "stitched_marker": stitched[:80],
                "split_success": prefix_found and suffix_found and stitched == needle,
                "one_shot_success": bool(one_shot.get("expected_substring")),
            }
        )

    by_position: dict[str, dict[str, int]] = {}
    for position in ("start", "middle", "end"):
        rows = [row for row in cases if row["position"] == position]
        by_position[position] = {
            "trials": len(rows),
            "one_shot_success": sum(row["one_shot_success"] for row in rows),
            "split_success": sum(row["split_success"] for row in rows),
        }
    prompt_tokens = sum(
        part.get("prompt_tokens", 0)
        for row in cases
        for part in (row["one_shot"], row["first_half"], row["second_half"])
    )
    completion_tokens = sum(
        part.get("completion_tokens", 0)
        for row in cases
        for part in (row["one_shot"], row["first_half"], row["second_half"])
    )
    return {
        "schema_version": "1.0",
        "kind": "model_retrieval_split_iteration",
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
        "token_totals": {"prompt": prompt_tokens, "completion": completion_tokens},
        "summary": by_position,
        "cases": cases,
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
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    successes = sum(row["split_success"] for row in result["cases"])
    print(
        "诊断证据已写入 {}; split_success={}/{}".format(
            output, successes, len(result["cases"])
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
