"""只读诊断：纯「逐字复制」任务下，模型保真度随上下文长度的退化曲线。

复刻历史直连探针 `direct_b5_minimal_skill_context` 的任务形态：
文件里放若干填充行 + 一行目标行，要求模型**原样**返回目标行作为 REPLACE 载荷。
唯一变量是填充行数（上下文长度）。这隔离了「语义推理难度」，只测「复制保真度」。

对应待检验假设 H-copy：
  若 B5 的主因是「模型无法在长上下文中逐字复现源码行」，
  则 exact_match 应随 input_tokens 上升而单调下降。

不写任何实验材料，不改生产代码，不调用评测容器。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.runner.llm_client import LLMClient, LLMConfig  # noqa: E402

TARGET_LINE = "    return base + (base * rate_percent / 100)"

FILLER_LINES = [
    "# helper {i}: internal bookkeeping for the rate calculation pipeline".format(i=i)
    for i in range(1, 81)
]

REPLACE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "generate_action",
        "schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["PATCH", "REPLACE", "EDIT"]},
                "replacement": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "start_line": {"type": "integer", "minimum": 1},
                        "delete_count": {"type": "integer", "minimum": 1,
                                         "maximum": 8},
                        "new_lines": {
                            "type": "array", "minItems": 1, "maxItems": 8,
                            "items": {"type": "string", "maxLength": 300},
                        },
                    },
                    "required": ["path", "start_line", "delete_count", "new_lines"],
                    "additionalProperties": False,
                },
            },
            "required": ["action", "replacement"],
            "additionalProperties": False,
        },
    },
}


def build_prompt(n_filler: int) -> tuple[str, int]:
    """构造提示并返回 (提示, 目标行在文件中的 1-based 行号)。"""
    filler = FILLER_LINES[:n_filler]
    lines = ["def apply_rate(base, rate_percent):"] + filler + [TARGET_LINE]
    body = "\n".join(lines)
    target_line_no = len(filler) + 2
    prompt = (
        "You repair a Python source file.\n\n"
        "Source file math_utils.py (current content):\n"
        "```python\n" + body + "\n```\n\n"
        "The helper comment lines above are context only. Return exactly one JSON "
        'object with two top-level keys: "action":"REPLACE" and "replacement". The '
        'replacement object must contain exactly "path", "start_line", '
        '"delete_count", and "new_lines". Copy the return statement line '
        "character for character, unmodified, as the single entry of new_lines; "
        "set start_line={}, delete_count=1. Copy the line exactly, do not "
        "paraphrase, abbreviate, or summarize it.".format(target_line_no)
    )
    return prompt, target_line_no


def main() -> None:
    tiers = [int(x) for x in (sys.argv[1:] or ["0", "8", "20", "40", "80"])]
    client = LLMClient(config=LLMConfig())
    results = []
    for n_filler in tiers:
        prompt, target_line_no = build_prompt(n_filler)
        response = client.chat(
            [{"role": "user", "content": prompt}],
            purpose="copy_fidelity_probe",
            max_tokens=512,
            temperature=0.0,
            response_format=REPLACE_SCHEMA,
        )
        content = response.content or ""
        parsed_line = None
        parsed_start = None
        try:
            payload = json.loads(content)
            parsed_line = payload["replacement"]["new_lines"][0]
            parsed_start = payload["replacement"]["start_line"]
        except Exception:
            pass
        exact = parsed_line == TARGET_LINE
        results.append({
            "filler_lines": n_filler,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "finish_reason": response.finish_reason,
            "expected_start_line": target_line_no,
            "parsed_start_line": parsed_start,
            "start_line_correct": parsed_start == target_line_no,
            "exact_match": exact,
            "parsed_line": parsed_line,
            "raw_excerpt": content[:300],
        })
        print("filler={:<3} in_tok={:<5} out_tok={:<4} line_ok={:<5} exact={:<5} "
              "line={!r}".format(
                  n_filler, response.input_tokens, response.output_tokens,
                  parsed_start == target_line_no, exact, parsed_line))

    print("\n=== SUMMARY (exact copy fidelity vs context length) ===")
    for r in results:
        print("filler={:<3} input_tokens={:<6} start_line_ok={:<5} exact_copy={}".format(
            r["filler_lines"], r["input_tokens"], r["start_line_correct"],
            r["exact_match"]))

    out = Path(__file__).resolve().parents[2] / "docs-md" / "audit-evidence" / \
        "b5-copy-fidelity-scan-20261025.json"
    out.write_text(json.dumps({
        "kind": "b5_copy_fidelity_scan",
        "stage": "EXPLORATORY_MODEL_ENGINEERING",
        "tier": "exploratory",
        "paper_evidence": False,
        "run_bundle": False,
        "model_id": "deepseek-v4-flash-local",
        "model_version": "deepseek-v4-flash-0731",
        "target_line": TARGET_LINE,
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nWROTE", out)


if __name__ == "__main__":
    main()
