#!/usr/bin/env python3
"""崩塌点处的 token 分布取证（exploratory 层，联网）。

在做什么
--------
``scripts/diag_model_decode_collapse.py`` 已确认：本端点在生成若干 token
后，输出会从连贯散文**确定性**地崩塌为乱码，且与上下文长度无关。
本脚本进一步取崩塌点处的 **logprobs**，回答一个运维层面的问题：

=========================================  ====================================
崩塌在哪一层                                logprobs 读数
=========================================  ====================================
**模型自身**的下一 token 分布已崩坏          崩塌 token 的 top-1 logprob 极低
                                             （远低于正常 token），且 top-1
                                             本身是乱码
**采样 / 投机解码 / 传输**层污染了输出       崩塌 token 的 top-1 logprob 正常
                                             （甚至很高），但被选中的却不是
                                             top-1 —— 说明选择过程被污染
=========================================  ====================================

这个区分决定处置方式：

* 模型层崩坏 → 权重 / 量化 / 注意力后端问题，须重启或换权重；
* 采样层污染 → 投机解码（``speculative_config.method=dspark``）或
  量化 KV cache 问题，可通过关闭投机解码或重配参数修复。

取证方法
--------
关键难点：一旦生成到 NaN 位置，**整个响应会 400**（LiteLLM 序列化
``logprobs`` 时报 ``Out of range float values are not JSON compliant: nan``），
因此「直接请求带 logprobs 的完整输出」拿不到数据。

本脚本用**二分搜索**逼近 NaN 的首个出现位置：

1. 请求 ``max_tokens = k``，若 400 → 首个 NaN 下标 ``≤ k-1``；
2. 缩小 ``k`` 直至区间收敛到单个下标 ``k*``；
3. 再请求 ``max_tokens = k* - 1``，这一路必然成功，拿到的就是
   **NaN 出现前一刻**的完整 logprob 序列。

据此给出三层判定：

* ``MODEL_NUMERIC_BREAKDOWN``：NaN 之前 logprob 健康（选中即 top-1、
  logprob 正常），NaN 突然出现 → 模型内部数值崩溃（logits 出现
  inf/NaN，log_softmax 被污染），与采样层无关。
* ``DISTRIBUTION_DEGRADED_BEFORE_NAN``：NaN 之前 logprob 已明显劣化
  → 模型分布先坏，NaN 是坏掉后的次生现象。
* ``SELECTION_LAYER_SUSPECT``：无 NaN，但崩塌处选中 token 不是 top-1
  → 选择层被污染。

崩溃判定沿用 :mod:`scripts.diag_model_decode_collapse` 的保守判据
（CJK/西里尔字符混入、成片无意义符号），只抓实测样本的共同特征。

安全
----
密钥只从会话环境变量读（``CACTUS_LITELLM_API_KEY`` → ``LITELLM_API_KEY``），
不读 ``.env``、不打印、不写盘（除 ``--out``）。局域网端点直连，不走本地代理。
"""

from __future__ import annotations

import argparse
import json
import math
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

#: 取 logprobs 的最大候选数。
TOP_LOGPROBS = 5

#: 「logprob 明显异常」的判定阈值（相对量纲）。
#:
#: 这里**不能**用「单个 token 的 logprob 低于某个绝对值」来判劣化：
#: 模型在某一个位置短暂不确定（logprob = -1.1）完全正常，
#: 拿它当劣化信号会把**健康**分布误判成坏的。
#: 真正的劣化信号是分布**整体**塌陷 —— 平均 logprob 远离 0，
#: 或者尾部 token 的 logprob 相对均值低出一个数量级。
HEALTHY_MEAN_LOGPROB_FLOOR = -1.5

#: 尾部 logprob 相对均值的最大允许落差（自然对数单位）。
#: 正常序列里最差的一个 token 通常也只比均值低 1–3 nats；
#: 若某个 token 比均值低 5 nats 以上，说明该位置分布确实异常。
HEALTHY_TAIL_SPREAD = 5.0


class _NaNResponse(Exception):
    """响应因 logprobs 中含 NaN 而被 LiteLLM 拒绝（HTTP 400）。"""


def _post_with_logprobs(
    client: LLMClient, prompt: str, max_tokens: int
) -> dict[str, Any]:
    """发一次带 ``logprobs`` 的请求。

    ``LLMClient.build_payload`` 不带 ``logprobs``（正式实验的请求体不应
    携带调试字段），因此本脚本自己构造负载，但**仍然**复用客户端的
    不带代理的 opener 与密钥解析，保证与正式请求走同一条网络路径。
    """
    payload = {
        "model": client.config.alias,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": client.config.temperature,
        "top_p": client.config.top_p,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
    }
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
        except Exception:  # pragma: no cover - 读错误体失败时忽略
            detail = ""
        if "nan" in detail.lower() and "json compliant" in detail.lower():
            raise _NaNResponse(detail[:200]) from exc
        raise
    return json.loads(raw)


def _post_plain(
    client: LLMClient, prompt: str, max_tokens: int
) -> dict[str, Any]:
    """发一次**不带** ``logprobs`` 的请求（正式实验的请求形状）。"""
    payload = {
        "model": client.config.alias,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": client.config.temperature,
        "top_p": client.config.top_p,
        "max_tokens": max_tokens,
    }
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
    with opener.open(request, timeout=client.config.timeout) as response:
        raw = response.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _extract_tokens(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """从响应里抽出逐 token 的 logprob 记录。

    兼容两种形状：

    * ``choices[0].logprobs.content`` —— 标准 OpenAI 形状；
    * ``choices[0].logprobs.token_logprobs`` —— 某些代理的形状。

    认不出结构时返回空 list，由调用方如实记录「结构不可解析」。
    """
    choices = doc.get("choices") or []
    if not choices:
        return []
    logprobs = choices[0].get("logprobs") or {}
    content = logprobs.get("content")
    if isinstance(content, list):
        out: list[dict[str, Any]] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            top = item.get("top_logprobs") or []
            out.append({
                "token": str(item.get("token", "")),
                "logprob": item.get("logprob"),
                "top": [
                    {
                        "token": str(entry.get("token", "")),
                        "logprob": entry.get("logprob"),
                    }
                    for entry in top
                    if isinstance(entry, dict)
                ],
            })
        return out
    token_logprobs = logprobs.get("token_logprobs")
    if isinstance(token_logprobs, list):
        return [
            {"token": "", "logprob": value, "top": []}
            for value in token_logprobs
        ]
    return []


def _is_garbage(token: str) -> bool:
    """判断单个 token 是否为乱码。

    判据：含 CJK / 西里尔字符，或由成片非常见符号构成。
    与输出级判据同源，但作用在**单个 token** 上，因而能定位到
    「第一个坏 token 出现在第几个」。
    """
    if not token:
        return False
    for ch in token:
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF or 0x0400 <= code <= 0x04FF:
            return True
    stripped = [
        ch for ch in token
        if not (ch.isalnum() or ch.isspace() or ch in ".,;:!?'\"()[]{}<>-_/\\|@#$%^&*+=`~")
    ]
    return len(stripped) >= 3


def _find_nan_index(
    client: LLMClient, prompt: str, max_tokens: int
) -> dict[str, Any]:
    """二分搜索 NaN logprob 首次出现的 token 下标。

    返回 ``{"nan_detected": bool, "first_nan_index": int | None,
    "clean_max_tokens": int | None, "probes": [...]}``。

    ``clean_max_tokens`` 是「已知不带 NaN 的最大 ``max_tokens``」，
    可直接用于请求到崩塌前的完整 logprob 序列。
    """
    probes: list[dict[str, Any]] = []

    def probe(k: int) -> bool:
        """请求 ``max_tokens=k``；返回 True 表示触发了 NaN 400。"""
        try:
            _post_with_logprobs(client, prompt, k)
            hit = False
        except _NaNResponse:
            hit = True
        probes.append({"max_tokens": k, "nan": hit})
        return hit

    # 首次探测：先看全长是否触发 NaN。
    if not probe(max_tokens):
        return {
            "nan_detected": False,
            "first_nan_index": None,
            "clean_max_tokens": max_tokens,
            "probes": probes,
        }

    # 已确认会触发，二分逼近边界：lo = 已知不触发，hi = 已知触发。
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
        "clean_max_tokens": lo,
        "probes": probes,
    }


def _health_of(tokens: list[dict[str, Any]]) -> dict[str, Any]:
    """统计一段 logprob 序列的健康度。

    ``top1_match_ratio`` —— 选中的 token 恰为 top-1 的比例。接近 1.0
    说明选择层忠实于模型分布；明显小于 1.0 说明选择过程被污染。
    ``mean_logprob`` / ``min_logprob`` —— 分布集中度。logprob 越接近 0
    越确信。
    """
    if not tokens:
        return {
            "n": 0, "top1_match_ratio": None, "mean_logprob": None,
            "min_logprob": None, "non_finite": 0,
        }
    values: list[float] = []
    matches = 0
    comparable = 0
    non_finite = 0
    for item in tokens:
        lp = item.get("logprob")
        if isinstance(lp, (int, float)):
            if math.isfinite(lp):
                values.append(float(lp))
            else:
                non_finite += 1
        top = item.get("top") or []
        if top and isinstance(top[0], dict):
            comparable += 1
            if top[0].get("token") == item.get("token"):
                matches += 1
    return {
        "n": len(tokens),
        "top1_match_ratio": (matches / comparable) if comparable else None,
        "mean_logprob": (sum(values) / len(values)) if values else None,
        "min_logprob": min(values) if values else None,
        "non_finite": non_finite,
    }


def _is_healthy(health: dict[str, Any]) -> bool:
    """判断一段 logprob 序列是否健康。

    三个条件都基于**相对量纲**，避免用「单个 token 的绝对 logprob」
    误判：

    1. ``top1_match_ratio`` 高：采样层忠实于模型分布（选中即 top-1）；
    2. ``mean_logprob`` 不远离 0：模型整体自信；
    3. 尾部落差可控：最差 token 不比均值低出一个数量级。
    """
    ratio = health.get("top1_match_ratio")
    mean_lp = health.get("mean_logprob")
    min_lp = health.get("min_logprob")
    if ratio is None or mean_lp is None or min_lp is None:
        return False
    if ratio < 0.9:
        return False
    if mean_lp < HEALTHY_MEAN_LOGPROB_FLOOR:
        return False
    if (mean_lp - min_lp) > HEALTHY_TAIL_SPREAD:
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="崩塌点处的 token 分布取证（logprobs）")
    ap.add_argument("--endpoint", default=None, help="覆盖网关 /v1 端点")
    ap.add_argument("--alias", default=None, help="要验证的模型别名")
    ap.add_argument("--timeout", type=int, default=240, help="单次请求超时秒数")
    ap.add_argument("--max-tokens", type=int, default=192, help="输出上限")
    ap.add_argument("--runs", type=int, default=3, help="重复轮数")
    ap.add_argument("--out", default=None, help="可选：把取证结果落盘为 JSON")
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
        "kind": "model_collapse_logprob_forensics",
        "stage": "MODEL_COLLAPSE_LOGPROB_FORENSICS",
        "tier": "exploratory",
        "endpoint_ref": cfg.resolved_endpoint(),
        "alias": cfg.alias,
        "model_version": cfg.model_version,
        "max_tokens": args.max_tokens,
        "runs": [],
    }

    verdict = "INDETERMINATE"
    note = ""
    for run_index in range(args.runs):
        entry: dict[str, Any] = {"run": run_index}

        # -- 组 1：正式请求形状（不带 logprobs），记录可见崩塌位置 ------
        try:
            plain = _post_plain(client, prompt, args.max_tokens)
            choices = plain.get("choices") or []
            content = (
                ((choices[0].get("message") or {}).get("content") or "")
                if choices else ""
            )
            entry["plain"] = {
                "content_chars": len(content),
                "degraded": _looks_degraded(content),
                "collapse_at_char": _collapse_position(content),
                "finish_reason": choices[0].get("finish_reason") if choices else None,
                "usage": plain.get("usage"),
                "content_head": content[:200],
                "content_tail": content[-200:],
            }
        except Exception as exc:  # noqa: BLE001
            entry["plain"] = {"error": "{}: {}".format(type(exc).__name__, exc)}

        # -- 组 2：二分定位首个 NaN 下标 -------------------------------
        try:
            nan_info = _find_nan_index(client, prompt, args.max_tokens)
        except Exception as exc:  # noqa: BLE001
            entry["nan_search"] = {
                "error": "{}: {}".format(type(exc).__name__, exc)}
            report["runs"].append(entry)
            continue
        entry["nan_search"] = nan_info

        # -- 组 3：取 NaN 之前的 logprob 序列，做健康度判定 ---------------
        # NaN 边界存在竞态：二分找到的 clean_max 这次可能又触发 NaN。
        # 因此这里**递减重试**，直到拿到一段干净读数为止。
        clean_max = nan_info.get("clean_max_tokens")
        window: list[dict[str, Any]] = []
        health: dict[str, Any] = {}
        pre_nan_error = ""
        attempt_max = clean_max
        while attempt_max:
            try:
                doc = _post_with_logprobs(client, prompt, attempt_max)
            except _NaNResponse:
                attempt_max -= 1
                continue
            except Exception as exc:  # noqa: BLE001
                pre_nan_error = "{}: {}".format(type(exc).__name__, exc)
                break
            tokens = _extract_tokens(doc)
            if not tokens:
                pre_nan_error = "响应未包含可解析的 logprobs"
                attempt_max -= 1
                continue
            health = _health_of(tokens)
            first_bad = next(
                (i for i, t in enumerate(tokens)
                 if _is_garbage(t.get("token", ""))), None)
            centre = first_bad if first_bad is not None else len(tokens)
            lo = max(0, centre - 6)
            hi = min(len(tokens), centre + 6)
            for index in range(lo, hi):
                item = tokens[index]
                top = item.get("top") or []
                best = None
                for entry_top in top:
                    value = entry_top.get("logprob")
                    if isinstance(value, (int, float)) and (
                            best is None or value > best):
                        best = value
                window.append({
                    "index": index,
                    "token": item.get("token"),
                    "logprob": item.get("logprob"),
                    "top1_logprob": best,
                    "is_garbage": _is_garbage(item.get("token", "")),
                    "top_candidates": top,
                })
            entry["pre_nan"] = {
                "clean_max_tokens": clean_max,
                "sampled_max_tokens": attempt_max,
                "token_count": len(tokens),
                "first_garbage_token_index": first_bad,
                "health": health,
            }
            break
        if not entry.get("pre_nan"):
            entry["pre_nan"] = {
                "error": pre_nan_error or "未能在递减重试内取得干净 logprobs 读数",
            }

        entry["window"] = window

        # -- 组 4：本轮判定 ---------------------------------------------
        run_verdict, run_note = _judge(entry)
        entry["verdict"] = run_verdict
        entry["note"] = run_note
        report["runs"].append(entry)

        if run_verdict != "INDETERMINATE" and verdict == "INDETERMINATE":
            verdict = run_verdict
            note = run_note

    report["verdict"] = verdict
    report["note"] = note

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _judge(entry: dict[str, Any]) -> tuple[str, str]:
    """对单轮证据做判定。返回 ``(verdict, note)``。"""
    pre = entry.get("pre_nan") or {}
    health = pre.get("health") or {}
    nan_info = entry.get("nan_search") or {}
    plain = entry.get("plain") or {}

    if nan_info.get("error") or pre.get("error"):
        return "INDETERMINATE", "取证请求失败，无法判定"

    if not nan_info.get("nan_detected"):
        # 无 NaN：看可见输出是否崩塌，以及崩塌处选中是否等于 top-1。
        if plain.get("degraded"):
            ratio = health.get("top1_match_ratio")
            if ratio is not None and ratio < 0.9:
                return (
                    "SELECTION_LAYER_SUSPECT",
                    "输出崩塌但 logprobs 无 NaN，且选中 token 与 top-1 "
                    "一致率仅 {:.2f}：选择层可能被污染".format(ratio))
            return (
                "MODEL_DISTRIBUTION_BROKEN",
                "输出崩塌且 logprobs 无 NaN：模型分布自身产出乱码，"
                "但未取到崩塌点的 logprob 明细")
        return "NO_COLLAPSE", "本轮未观测到崩塌"

    first_nan = nan_info.get("first_nan_index")
    ratio = health.get("top1_match_ratio")
    mean_lp = health.get("mean_logprob")
    min_lp = health.get("min_logprob")

    if _is_healthy(health):
        return (
            "MODEL_NUMERIC_BREAKDOWN",
            "NaN 出现于第 {} 个 token；在此之前 logprob 健康"
            "（选中即 top-1 率 {:.2f}、均值 {:.3f}、最小 {:.3f}），"
            "说明模型内部数值在生成中途突然崩溃（logits 出现 inf/NaN，"
            "log_softmax 被污染），与采样/传输层无关".format(
                first_nan, ratio, mean_lp, min_lp))
    return (
        "DISTRIBUTION_DEGRADED_BEFORE_NAN",
        "NaN 出现于第 {} 个 token，但此前 logprob 已劣化"
        "（选中即 top-1 率 {}、均值 {}、最小 {}）：模型分布先坏，"
        "NaN 是次生现象".format(first_nan, ratio, mean_lp, min_lp))


if __name__ == "__main__":
    sys.exit(main())
