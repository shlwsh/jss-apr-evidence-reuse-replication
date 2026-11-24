#!/usr/bin/env python3
"""解码崩溃 vs 上下文取回损坏的判别实验（exploratory 层，联网）。

要判别的问题
------------
``scripts/diag_model_degradation.py`` 的读数显示：失败响应**先正确复述
针串前缀**再崩成乱码（如 ``CODE-AED370`` → 乱码），而对照组
「长上下文下无需取回」全部正常。这留下了两种互斥假说：

============================  ==========================================
假说                          若为真，应当观察到
============================  ==========================================
H1 **解码崩溃**                崩溃与**上下文长度无关**，只与**输出长度**
                              有关：短上下文 + 长输出同样会崩。
H2 **取回损坏**                崩溃与**输出长度无关**：短输出下
                              崩溃只出现在特定上下文长度。
============================  ==========================================

两者的处置完全不同：

* H1 成立 → 该端点无法承担任何**长文本生成**的负载。
  P1 的产物是补丁（数百 token），端点在此前提下不可用，
  必须先修集群或换模型。
* H2 成立 → 端点生成能力正常，只是**从中段精确取回**不可靠。
  处置是改工作负载假设（缩短上下文、改变证据形态），
  端点本身不必修。

两组实验
--------
``A`` 短上下文 + 长输出：固定 pt≈60，要求生成 ~200 token 的连贯文本。
    若崩 → H1 成立。
``B`` 同一上下文长度下扫输出上限：pt≈277，max_tokens 取
    24/48/96/192/384。若每次都崩在同一**输出位置**附近 → H1；
    若崩点随输出上限漂移 → 更接近「输出越长越易崩」的 H1 变体。
``C`` 短上下文 + 中等输出：pt≈60，max_tokens=192，生成连贯散文。
    作为 A 的对照，确认短上下文下的长输出是否稳定。
``D`` 重复性：同一请求连发 3 次，统计崩溃率。
    若同一请求时好时坏 → 端点处于**随机**退化态，而非确定性长度阈值。

安全
----
密钥只从会话环境变量读（``CACTUS_LITELLM_API_KEY`` → ``LITELLM_API_KEY``），
不读 ``.env``、不打印、不写盘（除 ``--out``）。局域网端点直连，不走本地代理。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.runner.llm_client import (  # noqa: E402
    LLMClient,
    LLMConfig,
    LLMConfigError,
)
from experiments.runner.model_health import FILLER_SENTENCE  # noqa: E402

#: 连贯文本的生成指令：要求模型写一段可读散文，便于判断输出是否崩溃。
LONG_OUTPUT_INSTRUCTION = (
    "Write a detailed technical explanation of how database indexes speed up "
    "query execution. Use complete sentences and cover at least four distinct "
    "aspects, such as B-tree structure, page cache, index selectivity and "
    "write amplification."
)

#: 短上下文（约 60 token）。
SHORT_FILLER_REPEATS = 1

#: 中上下文（约 277 token）。
MID_FILLER_REPEATS = 10

#: 判定「崩溃」的形态：出现大量非 ASCII 碎片字符，或中文/西里尔字符
#: 混入英文散文。这些是实测崩溃样本的共同特征。
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
#: 实测崩溃样本里成片出现的无意义标点/符号簇。
_SYMBOL_CLUSTER_RE = re.compile(r"[^\w\s.,;:!?'\"()\-]{6,}")


def _looks_degraded(text: str) -> bool:
    """判定输出是否崩溃。

    判据刻意保守：只抓**实测崩溃样本的共同特征**（CJK/西里尔字符混入、
    成片无意义符号），不抓「句子不完整」——后者在正常的长输出截断里
    也会出现，用它会把截断误判成崩溃。
    """
    if not text.strip():
        return True
    if _CJK_RE.search(text) or _CYRILLIC_RE.search(text):
        return True
    if _SYMBOL_CLUSTER_RE.search(text):
        return True
    words = text.split()
    if len(text) > 60 and len(words) < len(text) / 14:
        return True
    return False


def _collapse_position(text: str) -> int:
    """返回输出中**首次出现崩溃特征**的字符下标；未崩溃返回 -1。

    用于回答「崩在输出流的哪个位置」——这正是 H1 与 H2 的分水岭：
    H1 下崩溃位置由**已生成 token 数**决定，与上下文长度无关。
    """
    for index, char in enumerate(text):
        if _CJK_RE.match(char) or _CYRILLIC_RE.match(char):
            return index
    match = _SYMBOL_CLUSTER_RE.search(text)
    if match:
        return match.start()
    words = text.split()
    if len(text) > 60 and len(words) < len(text) / 14:
        return len(text)
    return -1


def _run(client: LLMClient, name: str, prompt: str, max_tokens: int,
         repeat: int = 1) -> dict[str, Any]:
    """跑一次补全并记录观测（含崩溃位置）。"""
    row: dict[str, Any] = {
        "case": name,
        "repeat": repeat,
        "max_tokens": max_tokens,
        "prompt_chars": len(prompt),
    }
    try:
        response = client.chat(
            [{"role": "user", "content": prompt}],
            purpose="model_decode_collapse_diag",
            max_tokens=max_tokens,
        )
    except Exception as exc:  # noqa: BLE001 - 诊断脚本要把异常变成结论
        row["error"] = "{}: {}".format(type(exc).__name__, exc)
        row["degraded"] = True
        row["collapse_at"] = -1
        return row
    row["prompt_tokens"] = response.input_tokens
    row["completion_tokens"] = response.output_tokens
    row["finish_reason"] = response.finish_reason
    row["latency_seconds"] = response.latency_seconds
    row["response"] = response.content[:600]
    row["degraded"] = _looks_degraded(response.content)
    row["collapse_at"] = _collapse_position(response.content)
    return row


def _short_prompt() -> str:
    filler = FILLER_SENTENCE * SHORT_FILLER_REPEATS
    return filler + "\n\n" + LONG_OUTPUT_INSTRUCTION


def _mid_prompt() -> str:
    filler = FILLER_SENTENCE * MID_FILLER_REPEATS
    return filler + "\n\n" + LONG_OUTPUT_INSTRUCTION


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="解码崩溃 vs 上下文取回损坏：判别实验")
    ap.add_argument("--endpoint", default=None, help="覆盖网关 /v1 端点")
    ap.add_argument("--alias", default=None, help="要验证的模型别名")
    ap.add_argument("--timeout", type=int, default=180, help="单次请求超时秒数")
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
        return 3

    rows: list[dict[str, Any]] = []

    # A / C：短上下文，长输出 —— H1 的判定实验。
    for repeat in (1, 2, 3):
        rows.append(_run(client, "A_short_ctx_long_out", _short_prompt(),
                         max_tokens=384, repeat=repeat))

    # B：固定中上下文，扫输出上限，看崩溃位置是否随上限漂移。
    for limit in (24, 48, 96, 192, 384):
        rows.append(_run(client, "B_mid_ctx_sweep", _mid_prompt(),
                         max_tokens=limit))

    # D：同一请求重复 3 次，测随机性。
    for repeat in (1, 2, 3):
        rows.append(_run(client, "D_mid_ctx_repeat", _mid_prompt(),
                         max_tokens=192, repeat=repeat))

    report = {
        "schema_version": "1.0",
        "kind": "model_decode_collapse_diagnosis",
        "stage": "MODEL_DECODE_COLLAPSE_DIAG",
        "tier": "exploratory",
        "endpoint_ref": cfg.resolved_endpoint(),
        "alias": cfg.alias,
        "model_version": cfg.model_version,
        "cases": rows,
    }

    def _agg(prefix: str) -> dict[str, Any]:
        group = [r for r in rows if r["case"] == prefix]
        if not group:
            return {}
        return {
            "total": len(group),
            "degraded": sum(1 for r in group if r.get("degraded")),
            "collapse_positions": [r.get("collapse_at") for r in group],
            "completion_tokens": [r.get("completion_tokens") for r in group],
        }

    report["summary"] = {
        "A_short_ctx_long_out": _agg("A_short_ctx_long_out"),
        "B_mid_ctx_sweep": _agg("B_mid_ctx_sweep"),
        "D_mid_ctx_repeat": _agg("D_mid_ctx_repeat"),
    }
    report["reading"] = (
        "A 组若出现崩溃 → 崩溃与上下文长度无关（H1：解码崩溃）；"
        "A 组全正常而 B 组崩溃 → 崩溃与上下文长度相关（H2：取回损坏）。"
        "D 组同请求时好时坏 → 端点为随机退化态。"
    )

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
