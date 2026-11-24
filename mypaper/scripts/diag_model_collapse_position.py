#!/usr/bin/env python3
"""崩塌位置的定性实验：失败点跟随「输出长度」还是「总序列长度」？

在做什么
--------
``scripts/diag_model_collapse_logprobs.py`` 已确认端点存在**数值级**失败：
带 ``logprobs`` 的请求在输出第 ~58–60 个 token 处被网关以
``Out of range float values are not JSON compliant: nan`` 拒绝 400，
而不带 logprobs 的同一提示在第 ~75–90 个 token 处输出转为乱码。
两处症状都指向「模型内部 logits 出现 NaN」。

本脚本回答一个决定处置方式的问题：

============================  ==========================
崩塌位置跟随什么              指向的根因
============================  ==========================
**输出 token 数**（固定）      解码侧问题（投机解码 /
                              采样后端），与上下文无关
**总序列长度**（prompt+输出）  位置编码 / KV cache 层面的
                              累积退化（RoPE 缩放、KV 量化等）
============================  ==========================

实验设计
--------
* **A 组（对齐）**：同一提示先取「不带 logprobs」的完整输出，
  再二分定位带 logprobs 请求的首个 NaN 下标 ``j``，最后取
  ``max_tokens=j+1`` 的无 logprobs 输出，与 A 组首轮输出做
  **最长公共前缀比对**。若两条流的 token 在下标 ``j`` 处同时分叉，
  则「NaN logprob」与「乱码文本」是**同一次失败**，
  而非两个独立故障。
* **B 组（prompt 长度扫描）**：固定输出上限，扫描 filler 长度
  （0 / 60 / 277 / 1000 / 2000 token），用固定栅格 + 重复投票
  估计每个 prompt 下的失败起点。失败起点若随 prompt 变长而
  **前移**（输出 token 数变少），即指向总序列长度假设。

为什么用「栅格 + 重复投票」而不是二分
--------------------------------------
失败边界存在**竞态**：同一 ``max_tokens`` 有时成功、有时 400。
单次二分会把竞态误读成边界抖动。栅格 + 多数投票给出的是
「该长度下是否大概率失败」，对跨 prompt 的**趋势比较**足够，
而趋势比较才是本实验要回答的问题。

安全
----
密钥只从会话环境变量读（``CACTUS_LITELLM_API_KEY`` → ``LITELLM_API_KEY``），
不读 ``.env``、不打印、不写盘（除 ``--out``）。局域网端点直连，不走本地代理。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.runner.llm_client import (  # noqa: E402
    LLMClient,
    LLMConfig,
    LLMConfigError,
)
from experiments.runner.model_health import FILLER_SENTENCE  # noqa: E402
from scripts.diag_model_decode_collapse import (  # noqa: E402
    LONG_OUTPUT_INSTRUCTION,
    _collapse_position,
    _looks_degraded,
)

#: B 组扫描的 filler 重复次数（对应约 60 / 277 / 1000+ token 上下文）。
FILLER_GRID = (0, 1, 10, 30, 60)

#: B 组用于估计失败起点的栅格长度。
ONSET_GRID = (32, 48, 64, 80, 96, 128)

#: 每个栅格点的重复次数（多数投票）。
ONSET_VOTES = 3


class _NaNResponse(Exception):
    """响应因 logprobs 中含 NaN 而被 LiteLLM 拒绝（HTTP 400）。"""


def _request(
    client: LLMClient, prompt: str, max_tokens: int, with_logprobs: bool
) -> tuple[dict[str, Any] | None, str]:
    """发一次请求。返回 ``(doc, status)``；``status`` ∈ ok / nan / error。"""
    payload: dict[str, Any] = {
        "model": client.config.alias,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": client.config.temperature,
        "top_p": client.config.top_p,
        "max_tokens": max_tokens,
    }
    if with_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 5
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        client.config.chat_url(),
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer {}".format(client.api_key()),
        },
    )
    opener = client._opener_instance()
    try:
        with opener.open(request, timeout=client.config.timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:  # pragma: no cover
            detail = ""
        low = detail.lower()
        if "nan" in low and "json compliant" in low:
            return None, "nan"
        return None, "http{}: {}".format(exc.code, detail[:160])
    except Exception as exc:  # noqa: BLE001
        return None, "{}: {}".format(type(exc).__name__, exc)
    return json.loads(raw), "ok"


def _tokens_of(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """取出逐 token 的 logprob 记录（``logprobs.content`` 标准形状）。"""
    choices = doc.get("choices") or []
    if not choices:
        return []
    logprobs = choices[0].get("logprobs") or {}
    content = logprobs.get("content")
    if not isinstance(content, list):
        return []
    out: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        top = item.get("top_logprobs") or []
        out.append({
            "token": str(item.get("token", "")),
            "logprob": item.get("logprob"),
            "top": [
                {"token": str(e.get("token", "")), "logprob": e.get("logprob")}
                for e in top if isinstance(e, dict)
            ],
        })
    return out


def _content_of(doc: dict[str, Any]) -> str:
    choices = doc.get("choices") or []
    if not choices:
        return ""
    return ((choices[0].get("message") or {}).get("content") or "")


def _common_prefix_len(a: str, b: str) -> int:
    """两条字符串的最长公共前缀长度（按字符）。"""
    limit = min(len(a), len(b))
    index = 0
    while index < limit and a[index] == b[index]:
        index += 1
    return index


def _find_nan_index(
    client: LLMClient, prompt: str, max_tokens: int
) -> dict[str, Any]:
    """二分定位首个 NaN 下标（单次探测，结果可能受竞态影响）。"""
    probes: list[dict[str, Any]] = []

    def probe(k: int) -> bool:
        doc, status = _request(client, prompt, k, True)
        hit = status == "nan"
        probes.append({"max_tokens": k, "status": status})
        return hit

    if not probe(max_tokens):
        return {
            "nan_detected": False,
            "first_nan_index": None,
            "probes": probes,
        }
    lo, hi = 0, max_tokens
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if probe(mid):
            hi = mid
        else:
            lo = mid
    return {
        "nan_detected": True,
        "first_nan_index": hi - 1,
        "probes": probes,
    }


def _estimate_onset(
    client: LLMClient, prompt: str, grid: tuple[int, ...], votes: int
) -> dict[str, Any]:
    """用栅格 + 多数投票估计失败起点。返回首个「大概率失败」的长度。"""
    detail: list[dict[str, Any]] = []
    onset = None
    for k in grid:
        hits = 0
        statuses: list[str] = []
        for _ in range(votes):
            doc, status = _request(client, prompt, k, True)
            statuses.append(status)
            if status == "nan":
                hits += 1
        detail.append({
            "max_tokens": k,
            "nan_hits": hits,
            "votes": votes,
            "statuses": statuses,
        })
        if hits * 2 > votes and onset is None:
            onset = k
    return {"onset_max_tokens": onset, "grid": detail}


def group_a(client: LLMClient, prompt: str, max_tokens: int) -> dict[str, Any]:
    """A 组：确认「NaN logprob」与「乱码文本」是否同一次失败。"""
    out: dict[str, Any] = {}

    plain_full, status = _request(client, prompt, max_tokens, False)
    if plain_full is None:
        return {"error": "plain request failed: {}".format(status)}
    content_full = _content_of(plain_full)
    out["plain_full"] = {
        "chars": len(content_full),
        "degraded": _looks_degraded(content_full),
        "collapse_at_char": _collapse_position(content_full),
        "usage": plain_full.get("usage"),
        "system_fingerprint": plain_full.get("system_fingerprint"),
    }

    nan_info = _find_nan_index(client, prompt, max_tokens)
    out["nan_search"] = nan_info
    j = nan_info.get("first_nan_index")
    if j is None:
        out["alignment"] = {"note": "本轮未触发 NaN，无法对齐"}
        return out

    # 取 max_tokens = j+1 的无 logprobs 输出：第 j 个 token 应是「坏 token」。
    plain_short, status = _request(client, prompt, j + 1, False)
    if plain_short is None:
        out["alignment"] = {"error": "short plain request failed: {}".format(status)}
        return out
    content_short = _content_of(plain_short)

    # 与首轮完整输出比对最长公共前缀。
    prefix = _common_prefix_len(content_full, content_short)
    out["alignment"] = {
        "first_nan_index": j,
        "short_chars": len(content_short),
        "common_prefix_chars": prefix,
        "short_tail": content_short[-160:],
        "full_at_prefix": content_full[max(0, prefix - 60):prefix + 160],
    }

    # 带 logprobs 的前 j 个 token（安全区间）读数：崩塌前分布是否健康。
    doc, status = _request(client, prompt, j, True)
    if doc is not None:
        tokens = _tokens_of(doc)
        values = [
            float(t["logprob"]) for t in tokens
            if isinstance(t.get("logprob"), (int, float))
        ]
        matches = 0
        comparable = 0
        for t in tokens:
            top = t.get("top") or []
            if top:
                comparable += 1
                if top[0].get("token") == t.get("token"):
                    matches += 1
        out["pre_nan_readout"] = {
            "token_count": len(tokens),
            "mean_logprob": (sum(values) / len(values)) if values else None,
            "min_logprob": min(values) if values else None,
            "max_logprob": max(values) if values else None,
            "top1_match_ratio": (matches / comparable) if comparable else None,
            "last_tokens": [
                {"token": t.get("token"), "logprob": t.get("logprob")}
                for t in tokens[-8:]
            ],
        }
    else:
        out["pre_nan_readout"] = {"error": status}
    return out


def group_b(client: LLMClient, grid: tuple[int, ...], votes: int) -> list[dict[str, Any]]:
    """B 组：扫描 prompt 长度，看失败起点是否随总序列长度前移。"""
    results: list[dict[str, Any]] = []
    for repeats in grid:
        prompt = ""
        if repeats:
            prompt = FILLER_SENTENCE * repeats + "\n\n"
        prompt += LONG_OUTPUT_INSTRUCTION
        onset = _estimate_onset(client, prompt, ONSET_GRID, votes)
        results.append({
            "filler_repeats": repeats,
            "prompt_chars": len(prompt),
            **onset,
        })
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="崩塌位置定性：跟随输出长度还是总序列长度")
    ap.add_argument("--endpoint", default=None, help="覆盖网关 /v1 端点")
    ap.add_argument("--alias", default=None, help="要验证的模型别名")
    ap.add_argument("--timeout", type=int, default=240, help="单次请求超时秒数")
    ap.add_argument("--max-tokens", type=int, default=192, help="输出上限")
    ap.add_argument("--votes", type=int, default=ONSET_VOTES, help="栅格重复次数")
    ap.add_argument("--skip-b", action="store_true", help="只跑 A 组")
    ap.add_argument("--out", default=None, help="可选：把结果落盘为 JSON")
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

    prompt = FILLER_SENTENCE * 1 + "\n\n" + LONG_OUTPUT_INSTRUCTION

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "model_collapse_position_attribution",
        "stage": "MODEL_COLLAPSE_POSITION_ATTRIBUTION",
        "tier": "exploratory",
        "endpoint_ref": cfg.resolved_endpoint(),
        "alias": cfg.alias,
        "model_version": cfg.model_version,
        "max_tokens": args.max_tokens,
    }

    report["group_a_alignment"] = group_a(client, prompt, args.max_tokens)

    if not args.skip_b:
        report["group_b_prompt_length_scan"] = group_b(
            client, FILLER_GRID, args.votes)

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
