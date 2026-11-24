#!/usr/bin/env python3
"""推理端点稳定性判定（exploratory 层，联网）。

要回答的问题
------------
第一轮诊断（``scripts/diag_model_degradation.py``）已定位到一个反常现象：

* 语义取回（回答「记录了哪些项」）在所有长度上都**正确**；
* 逐字复述 8 位十六进制串在 155 / 277 / 530 token 上**失败**，
  但在 1528 token 上**成功**。

「越长越差」与「长到某个程度又好」不能同时成立，因此失败原因尚不能
归为「长度导致取回退化」。可能的情形至少三种，处置完全不同：

===========================  ==========================================
候选解释                      处置
===========================  ==========================================
A. 随机性（连续批处理导致）    不可复现，需按「不稳定端点」处置
B. 确定性阈值（特定长度坏）    可用长度白名单规避
C. 前缀缓存污染（复用旧块）    绕过缓存即可，配置可修
===========================  ==========================================

本脚本用**重复同一 prompt** 的方式判定 A / B / C：
* 同一 prompt 重复 N 次，失败率 0 → 确定性（B）；
* 失败率介于 0 与 1 之间 → 随机性（A）；
* 加盐（每次 prompt 前缀唯一）后失败率归零 → 前缀缓存污染（C）。

另设**真实代码上下文**对照组：用本仓库的真实 Python 源码作填充，
测 P1 真实工作负载（读仓库代码 → 产出补丁）是否会踩到同一故障。
这是决策依据 —— 合成散文再退化，也得看真实代码是否退化。

安全
----
密钥只从会话环境变量读，不读 ``.env``、不打印、不写盘（除 ``--out``）。
局域网端点直连，不走本地代理。
"""

from __future__ import annotations

import argparse
import json
import statistics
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
)

#: 每个配置的重复次数。8 次足够把「0/8 失败」与「0~8/8 失败」区分开，
#: 又不至于把网关打满（每轮约 1.5 秒）。
REPEATS = 8

#: 参与扫描的填充重复次数（对应约 57 / 107 / 157 / 281 / 531 token）。
FILLER_REPEATS = (1, 3, 5, 10, 20)

#: 真实代码对照组的填充规模。
CODE_SCALES = (5, 20, 60)

#: 本仓库真实 Python 源码候选（按「是否为真实仓库代码」选取）。
REAL_CODE_SOURCES = (
    "experiments/runner/native_execution.py",
    "experiments/runner/llm_client.py",
    "experiments/runner/docker_env.py",
)

EXIT_OK = 0
EXIT_FAIL = 3


def _needle(name: str, repeats: int) -> str:
    return ProbeTier(name=name, filler_repeats=repeats).needle()


def _synthetic_prompt(repeats: int, *, salt: str = "") -> tuple[str, str]:
    """构造合成散文探针。``salt`` 置于最前，用于打破前缀缓存。"""
    filler = FILLER_SENTENCE * repeats
    needle = _needle("stab", repeats)
    split = len(filler) // 2
    prompt = (
        salt
        + filler[:split]
        + " The access code is {}.".format(needle)
        + filler[split:]
        + "\n\nWhat is the access code? Reply with only the code."
    )
    return prompt, needle


def _real_code_prompt(scale: int, *, salt: str = "") -> tuple[str, str]:
    """用真实仓库源码作上下文的探针。

    填充内容是**真实的 Python 源码**，因此上下文形态与 P1 真实工作负载
    （读仓库代码）一致，而非合成散文。
    """
    root = Path(__file__).resolve().parents[1]
    chunks: list[str] = []
    for rel in REAL_CODE_SOURCES:
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        chunks.append("### file: {}\n{}".format(rel, text))
    body = "\n".join(chunks)
    needle = _needle("code", scale)
    # 按行切分，凑出约 scale × 4 行的上下文。
    lines = body.splitlines()
    window = min(len(lines), max(40, scale * 4))
    start = (scale * 37) % max(1, len(lines) - window)
    context = "\n".join(lines[start:start + window])
    prompt = (
        salt
        + context
        + "\n\n# note\nThe access code is {}.".format(needle)
        + "\n\nWhat is the access code? Reply with only the code."
    )
    return prompt, needle


def _probe(client: LLMClient, prompt: str, needle: str) -> dict[str, Any]:
    try:
        response = client.chat(
            [{"role": "user", "content": prompt}],
            purpose="model_stability_probe",
            max_tokens=PROBE_MAX_TOKENS,
        )
    except Exception as exc:  # noqa: BLE001
        return {"hit": False, "error": "{}: {}".format(type(exc).__name__, exc)}
    return {
        "hit": needle in response.content,
        "prompt_tokens": response.input_tokens,
        "completion_tokens": response.output_tokens,
        "finish_reason": response.finish_reason,
        "response": response.content[:120],
    }


def _series(
    client: LLMClient, label: str, build, *, salt_each: bool
) -> dict[str, Any]:
    """对同一配置重复 N 次，统计失败率。"""
    rows: list[dict[str, Any]] = []
    for attempt in range(REPEATS):
        salt = ""
        if salt_each:
            salt = "# session {}\n".format(attempt)
        prompt, needle = build(salt)
        row = _probe(client, prompt, needle)
        row["attempt"] = attempt
        rows.append(row)
    hits = sum(1 for r in rows if r.get("hit"))
    errors = sum(1 for r in rows if r.get("error"))
    return {
        "label": label,
        "salted": salt_each,
        "repeats": REPEATS,
        "hits": hits,
        "failures": REPEATS - hits - errors,
        "errors": errors,
        "failure_rate": round((REPEATS - hits - errors) / REPEATS, 3),
        "prompt_tokens": rows[0].get("prompt_tokens") if rows else 0,
        "samples": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="推理端点稳定性判定（重复同一 prompt）")
    ap.add_argument("--endpoint", default=None, help="覆盖网关 /v1 端点")
    ap.add_argument("--alias", default=None, help="要验证的模型别名")
    ap.add_argument("--timeout", type=int, default=120, help="单次请求超时秒数")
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
        return EXIT_FAIL

    series: list[dict[str, Any]] = []

    # ① 合成散文：不加盐（固定前缀），测确定性。
    for repeats in FILLER_REPEATS:
        series.append(_series(
            client,
            "synthetic_fixed/{}".format(repeats),
            lambda salt, r=repeats: _synthetic_prompt(r),
            salt_each=False,
        ))

    # ② 合成散文：每次加盐（唯一前缀），测前缀缓存污染。
    for repeats in (5, 10, 20):
        series.append(_series(
            client,
            "synthetic_salted/{}".format(repeats),
            lambda salt, r=repeats: _synthetic_prompt(r, salt=salt),
            salt_each=True,
        ))

    # ③ 真实代码上下文：P1 真实工作负载形态。
    for scale in CODE_SCALES:
        series.append(_series(
            client,
            "realcode_fixed/{}".format(scale),
            lambda salt, s=scale: _real_code_prompt(s),
            salt_each=False,
        ))

    # ④ 真实代码上下文 + 加盐。
    for scale in (5, 20):
        series.append(_series(
            client,
            "realcode_salted/{}".format(scale),
            lambda salt, s=scale: _real_code_prompt(s, salt=salt),
            salt_each=True,
        ))

    rates = [s["failure_rate"] for s in series]
    report = {
        "schema_version": "1.0",
        "kind": "model_stability_report",
        "stage": "MODEL_STABILITY_PROBE",
        "tier": "exploratory",
        "endpoint_ref": cfg.resolved_endpoint(),
        "alias": cfg.alias,
        "model_version": cfg.model_version,
        "repeats_per_series": REPEATS,
        "series": series,
        "verdict_hint": {
            "deterministic": all(r == 0.0 or r == 1.0 for r in rates),
            "failure_rate_mean": round(statistics.fmean(rates), 3) if rates else 0.0,
            "failure_rate_max": max(rates) if rates else 0.0,
        },
    }

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
