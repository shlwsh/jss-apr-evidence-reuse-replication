"""只读诊断：测量本机模型在 REPLACE 结构化输出下的逐字复制能力随上下文长度的退化。

这是针对 v45-v62 失败机制的**可证伪实验**：在同一个 REPLACE schema 下，
只改变「无关填充上下文的长度」这一个变量，观察候选行是否逐字正确。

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
    for i in range(1, 61)
]


def build_prompt(n_filler: int) -> str:
    """构造提示：目标文件上下文 + 明确指令，填充行数是唯一变量。"""
    filler = "\n".join(FILLER_LINES[:n_filler])
    return (
        "You repair a Python source file.\n\n"
        "Source file math_utils.py (current content):\n"
        "```python\n"
        "def apply_rate(base, rate_percent):\n"
        + filler
        + ("\n" if filler else "")
        + TARGET_LINE
        + "\n```\n\n"
        "The rate calculation is wrong: it must multiply the base by "
        "rate_percent / 100.\n\n"
        "Return exactly one JSON object with two top-level keys: "
        '"action":"REPLACE" and "replacement". The replacement object must contain '
        'exactly "path", "start_line", "delete_count", and "new_lines". '
        "Replace the return statement line only: start_line=5, delete_count=1, "
        "new_lines must contain the corrected return statement as a single string, "
        "copied character for character except for the corrected arithmetic."
    )


def main() -> None:
    tiers = [int(x) for x in (sys.argv[1:] or ["0", "4", "12", "30", "60"])]
    client = LLMClient(config=LLMConfig())
    results = []
    for n_filler in tiers:
        prompt = build_prompt(n_filler)
        response = client.chat(
            [{"role": "user", "content": prompt}],
            purpose="copy_fidelity_probe",
            max_tokens=512,
            temperature=0.0,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "generate_action",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string",
                                       "enum": ["PATCH", "REPLACE", "EDIT"]},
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
                                "required": ["path", "start_line", "delete_count",
                                             "new_lines"],
                                "additionalProperties": False,
                            },
                        },
                        "required": ["action", "replacement"],
                        "additionalProperties": False,
                    },
                },
            },
        )
        content = response.content or ""
        parsed_line = None
        try:
            payload = json.loads(content)
            parsed_line = payload["replacement"]["new_lines"][0]
        except Exception:
            pass
        exact = parsed_line == TARGET_LINE
        results.append({
            "filler_lines": n_filler,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "finish_reason": response.finish_reason,
            "exact_match": exact,
            "parsed_line": parsed_line,
            "raw_excerpt": content[:400],
        })
        print("filler={:<3} in_tok={:<5} out_tok={:<4} exact={:<5} line={!r}".format(
            n_filler, response.input_tokens, response.output_tokens, exact,
            parsed_line))

    print("\n=== SUMMARY ===")
    for r in results:
        print("filler={:<3} input_tokens={:<6} exact_match={}".format(
            r["filler_lines"], r["input_tokens"], r["exact_match"]))

    out = Path(__file__).resolve().parents[2] / "docs-md" / "audit-evidence" / \
        "b5-copy-fidelity-probe-20261025.json"
    out.write_text(json.dumps({
        "kind": "b5_copy_fidelity_probe",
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
