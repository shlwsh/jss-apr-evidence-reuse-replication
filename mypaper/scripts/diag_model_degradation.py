#!/usr/bin/env python3
"""推理端点退化形态诊断（exploratory 层，联网）。

要回答的问题
------------
健康门禁（``scripts/probe_model_health.py``）判定端点「长上下文取回退化」。
但这个判定必须先排除**探针自身构造有缺陷**这一可能，否则会把一个
「模型在长上下文下无法精确复述长字符串」的**方法学局限**，
误报成「端点坏了」并阻断整个 P1。

两种可能的处置完全相反：

* 端点真坏 → 走运维流程修集群；
* 探针过苛 / 长上下文本身不适合做该任务 → 改探针、缩上下文、换判据。

因此本脚本对同一端点跑一组**对照实验**，把「长度」「重复性」「答案形态」
「取回位置」四个变量拆开：

============================  ==========================================
实验组                         测的是什么
============================  ==========================================
``plain``                     长上下文下**完全不需要取回**时能否正常生成
``word``                      长上下文下能否取回**常见英文词**（语义取回）
``hex``                       长上下文下能否**逐字复述** 8 位十六进制串
``diverse``                   长度相近但填充内容**不重复**时是否仍失败
``position``                  同一长度下针串置于**首/中/尾**的差异
``longctx``                   更长上下文（数千 token）下是否恢复
``maxtok``                    提高 ``max_tokens`` 能否让模型**补完**针串
``thinking``                  切到 thinking 模式是否改变结论
============================  ==========================================

判读
----
* ``plain`` 失败 → 端点整体输出崩坏，与取回无关；
* ``plain`` 成功而 ``word`` 失败 → 长上下文下**语义取回**已损坏；
* ``word`` 成功而 ``hex`` 失败 → 端点可用，但**精确复述长字符串**不可靠，
  这是任务特性而非端点故障，需据此调整工作负载假设；
* ``diverse`` 成功而 ``hex`` 失败 → 退化由**填充内容重复**诱发，
  说明探针构造有缺陷。

安全
----
密钥只从会话环境变量读（``CACTUS_LITELLM_API_KEY`` → ``LITELLM_API_KEY``），
不读 ``.env``、不打印、不写盘（除 ``--out``）。局域网端点直连，不走本地代理。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.runner.llm_client import (  # noqa: E402
    LLMClient,
    LLMConfig,
    LLMConfigError,
)
from experiments.runner.model_health import (  # noqa: E402
    FILLER_SENTENCE,
    PROBE_MAX_TOKENS,
    ProbeTier,
    build_probe_prompt,
)

#: 语义取回用的常见词目标。刻意选一个**词法上平凡**的词：
#: 若模型连它都取不回，说明退化是语义级的而非复制级的。
RECALL_WORD = "checksum"

#: 精确复述用的目标：8 位十六进制（随机、词法上无规律）。
#: 人类与模型都难以「猜」出，只能逐字复制。
HEX_NEEDLE_PREFIX = "CODE-"

#: 「不重复」填充用的散文池。每条都是自然散文，句式与
#: :data:`FILLER_SENTENCE` 等价但不重复，用来分离「长度」与「重复性」。
DIVERSE_SENTENCES = (
    "Each nightly backup carries the checksum, the operator name and the "
    "elapsed duration so that the archive can be restored later. ",
    "Rotation schedules are reviewed every quarter by the on-call engineer "
    "and any deviation is recorded in the maintenance ledger. ",
    "Storage reclamation reclaims segments whose age exceeds the retention "
    "window, after which the index is rebuilt in a single pass. ",
    "Incidents that touch the replication path are triaged separately from "
    "those that affect only the query planner. ",
    "Restore drills run monthly against a disposable copy of the primary "
    "volume to confirm that the documented steps still hold. ",
    "Compression is enabled only for segments that have been cold for more "
    "than a week, which keeps the write path predictable. ",
    "The audit trail records who changed the retention policy and when, so "
    "that later reviews can reconstruct the decision. ",
    "Throughput measurements are sampled every second and aggregated into "
    "five-minute windows for the capacity report. ",
    "Snapshot retention is capped at fourteen days, after which the oldest "
    "generation is discarded automatically by the collector. ",
    "Any manual override of the schedule must be justified in the change "
    "ticket before it reaches the production cluster. ",
)

#: 参与长度扫描的填充重复次数（对应约 57 / 107 / 157 / 281 / 531 token）。
LENGTH_REPEATS = (1, 3, 5, 10, 20)

#: 更长上下文的填充重复次数（约 1600 token）。
LONGCTX_REPEATS = 60

#: 位置实验使用的填充重复次数。
POSITION_REPEATS = 10

EXIT_OK = 0
EXIT_FAIL = 3


def _diverse_filler(repeats: int) -> str:
    """构造不重复的自然散文填充。

    句子按序循环使用。重复次数较大时会再次出现同一句，但**相邻重复**
    被 :data:`DIVERSE_SENTENCES` 的长度差与内容差打散，与
    :data:`FILLER_SENTENCE` 的「整段逐字重复」有本质区别。
    """
    parts = []
    for index in range(repeats):
        parts.append(DIVERSE_SENTENCES[index % len(DIVERSE_SENTENCES)])
    return "".join(parts)


def _needle_for(tier_name: str, repeats: int, index: int = 0) -> str:
    return ProbeTier(
        name=tier_name, filler_repeats=repeats, needle_index=index).needle()


def _prompt_plain(repeats: int, *, diverse: bool = False) -> str:
    """长上下文下不需要任何取回的问题。

    目的：把「长上下文」与「需要取回」两个变量分开。
    """
    filler = _diverse_filler(repeats) if diverse else FILLER_SENTENCE * repeats
    return (
        filler
        + "\n\nIgnore the text above. Reply with exactly one word: OK"
    )


def _prompt_word(repeats: int, *, diverse: bool = False) -> str:
    """取回一个常见英文词。"""
    filler = _diverse_filler(repeats) if diverse else FILLER_SENTENCE * repeats
    return (
        filler
        + "\n\nAccording to the text above, what value is recorded alongside "
        "the checksum, the operator name and the elapsed duration? "
        "Reply with only that value."
    )


def _prompt_hex(repeats: int, *, position: str = "middle",
                diverse: bool = False) -> tuple[str, str]:
    """取回 8 位十六进制串。返回 ``(prompt, needle)``。"""
    filler = _diverse_filler(repeats) if diverse else FILLER_SENTENCE * repeats
    needle = _needle_for("diag", repeats)
    if position == "start":
        head, tail = "", filler
    elif position == "end":
        head, tail = filler, ""
    else:
        split = len(filler) // 2
        head, tail = filler[:split], filler[split:]
    prompt = (
        head
        + " The access code is {}.".format(needle)
        + tail
        + "\n\nWhat is the access code? Reply with only the code."
    )
    return prompt, needle


def _run(client: LLMClient, name: str, prompt: str, *,
         expect: str | None, max_tokens: int) -> dict[str, Any]:
    """跑一次补全并记录观测。"""
    row: dict[str, Any] = {
        "case": name,
        "expect": expect,
        "prompt_chars": len(prompt),
    }
    try:
        response = client.chat(
            [{"role": "user", "content": prompt}],
            purpose="model_degradation_diag",
            max_tokens=max_tokens,
        )
    except Exception as exc:  # noqa: BLE001 - 诊断脚本要把异常变成结论
        row["error"] = "{}: {}".format(type(exc).__name__, exc)
        row["hit"] = False
        return row
    row["prompt_tokens"] = response.input_tokens
    row["completion_tokens"] = response.output_tokens
    row["finish_reason"] = response.finish_reason
    row["latency_seconds"] = response.latency_seconds
    row["response"] = response.content[:400]
    if expect is None:
        # 无取回目标：只看输出是否**退化**（出现非常见字符或长度异常）。
        row["hit"] = _looks_degraded(response.content)
        row["hit_meaning"] = "degraded_detected"
    else:
        row["hit"] = expect in response.content
        row["hit_meaning"] = "expected_substring_present"
    return row


def _looks_degraded(text: str) -> bool:
    """粗判输出是否退化为无意义碎片。

    判据：出现大量**非 ASCII 且非常见符号**的字符，或长度异常且无空格分词。
    只用于「不需要取回」的对照组，阈值刻意保守，避免误报。
    """
    if not text.strip():
        return True
    non_ascii = sum(1 for ch in text if ord(ch) > 0x2FFF)
    if non_ascii > 2:
        return True
    words = text.split()
    if len(text) > 40 and len(words) < len(text) / 12:
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="推理端点退化形态诊断（对照实验）")
    ap.add_argument("--endpoint", default=None, help="覆盖网关 /v1 端点")
    ap.add_argument("--alias", default=None, help="要验证的模型别名")
    ap.add_argument("--timeout", type=int, default=120, help="单次请求超时秒数")
    ap.add_argument("--out", default=None, help="可选：把诊断结果落盘为 JSON")
    args = ap.parse_args(argv)

    cfg = LLMConfig(timeout=args.timeout)
    if args.endpoint:
        cfg = LLMConfig(
            endpoint=args.endpoint,
            alias=args.alias or cfg.alias,
            timeout=args.timeout,
        )
    elif args.alias:
        cfg = LLMConfig(alias=args.alias, timeout=args.timeout)

    try:
        client = LLMClient(config=cfg)
    except LLMConfigError as exc:
        print("[config] {}".format(exc), file=sys.stderr)
        return EXIT_FAIL

    rows: list[dict[str, Any]] = []

    # ① 长度扫描 × 三种问题形态。
    for repeats in LENGTH_REPEATS:
        rows.append(_run(
            client, "plain/{}".format(repeats),
            _prompt_plain(repeats), expect=None, max_tokens=PROBE_MAX_TOKENS))
        rows.append(_run(
            client, "word/{}".format(repeats),
            _prompt_word(repeats), expect=RECALL_WORD,
            max_tokens=PROBE_MAX_TOKENS))
        prompt, needle = _prompt_hex(repeats)
        rows.append(_run(
            client, "hex/{}".format(repeats), prompt, expect=needle,
            max_tokens=PROBE_MAX_TOKENS))

    # ② 填充内容不重复（分离「长度」与「重复性」）。
    for repeats in (10, 20):
        rows.append(_run(
            client, "diverse_hex/{}".format(repeats),
            _prompt_hex(repeats, diverse=True)[0],
            expect=_needle_for("diag", repeats),
            max_tokens=PROBE_MAX_TOKENS))
        rows.append(_run(
            client, "diverse_word/{}".format(repeats),
            _prompt_word(repeats, diverse=True), expect=RECALL_WORD,
            max_tokens=PROBE_MAX_TOKENS))

    # ③ 针串位置。
    for position in ("start", "middle", "end"):
        prompt, needle = _prompt_hex(POSITION_REPEATS, position=position)
        rows.append(_run(
            client, "position_{}/{}".format(position, POSITION_REPEATS),
            prompt, expect=needle, max_tokens=PROBE_MAX_TOKENS))

    # ④ 更长上下文。
    prompt, needle = _prompt_hex(LONGCTX_REPEATS)
    rows.append(_run(
        client, "longctx_hex/{}".format(LONGCTX_REPEATS), prompt,
        expect=needle, max_tokens=PROBE_MAX_TOKENS))
    rows.append(_run(
        client, "longctx_word/{}".format(LONGCTX_REPEATS),
        _prompt_word(LONGCTX_REPEATS), expect=RECALL_WORD,
        max_tokens=PROBE_MAX_TOKENS))

    # ⑤ 提高输出上限：模型是否只是「没说完」。
    prompt, needle = _prompt_hex(10)
    rows.append(_run(
        client, "maxtok64/10", prompt, expect=needle, max_tokens=64))

    # ⑥ thinking 模式。
    thinking_client = LLMClient(config=LLMConfig(
        endpoint=cfg.endpoint, alias=cfg.alias, timeout=cfg.timeout,
        send_thinking=True, thinking=True))
    try:
        prompt, needle = _prompt_hex(10)
        rows.append(_run(
            thinking_client, "thinking_hex/10", prompt, expect=needle,
            max_tokens=PROBE_MAX_TOKENS))
    except LLMConfigError as exc:  # pragma: no cover
        rows.append({"case": "thinking_hex/10", "error": str(exc), "hit": False})

    report = {
        "schema_version": "1.0",
        "kind": "model_degradation_diagnosis",
        "stage": "MODEL_DEGRADATION_DIAG",
        "tier": "exploratory",
        "endpoint_ref": cfg.resolved_endpoint(),
        "alias": cfg.alias,
        "model_version": cfg.model_version,
        "cases": rows,
    }
    report["summary"] = {
        group: {
            "total": len(group_rows),
            "hit": sum(1 for r in group_rows if r.get("hit")),
        }
        for group, group_rows in _grouped(rows).items()
    }

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return EXIT_OK


def _grouped(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["case"].split("/")[0], []).append(row)
    return groups


if __name__ == "__main__":
    sys.exit(main())
