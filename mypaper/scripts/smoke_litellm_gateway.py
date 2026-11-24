#!/usr/bin/env python3
"""LiteLLM 本地网关连通性冒烟（exploratory 层）。

用途
----
在正式 RUN 启动**之前**确认三件事，避免把整轮实验预算烧在环境问题上：

1. 网关可达（``GET /v1/models`` 返回 200）；
2. 目标别名确实存在；
3. 一次真实补全能返回 ``usage``（``model_pricing.yaml``:
   ``unaccounted_tokens=forbid`` —— 缺 usage 的请求不得进入成本统计）。

同时核对「别名 ≠ 版本」这条硬纪律：把 ``/v1/models`` 与 ``/model/info``
的返回一起比对，确认各别名的后端 ``model_name`` 是否一致。
若不一致，说明网关侧发生过改动，本脚本判 FAIL 并要求人工复核
``model_pricing.yaml`` 的 ``model_version`` 冻结值。

安全
----
密钥只从会话环境变量读（``CACTUS_LITELLM_API_KEY`` → ``LITELLM_API_KEY``），
**不**读 ``.env``、**不**写文件、**不**打印。局域网端点直连，不走本地代理
（项目网络规则：RFC1918 必须命中 NO_PROXY）。

退出码
------
``0`` 冒烟通过；``3`` 冒烟失败（连通性 / 别名 / usage 任一不达标）。
"""

from __future__ import annotations

import argparse
import json
import os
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

EXIT_OK = 0
EXIT_FAIL = 3


def _get_json(url: str, api_key: str, timeout: int) -> dict[str, Any]:
    """不带代理的 GET（局域网直连）。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        url, method="GET", headers={"Authorization": "Bearer {}".format(api_key)})
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:  # pragma: no cover
            detail = ""
        raise RuntimeError("HTTP {}：{}".format(exc.code, detail[:200])) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("连接失败：{}".format(exc.reason)) from exc
    return json.loads(raw)


def _model_info_backend(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """从 ``/model/info`` 抽出 ``别名 -> 后端信息`` 映射。

    LiteLLM 的返回结构是 ``{"data": [{"model_name": <别名>,
    "litellm_params": {...}, "model_info": {...}}]}``：
    别名在**条目顶层**的 ``model_name``，后端模型名在
    ``litellm_params.model``（形如 ``openai/deepseek-v4-flash-0731``），
    单价在 ``model_info``。

    认不出结构时返回空 dict（由调用方判 FAIL）——
    **静默跳过**会让「别名是否全部指向同一后端」这条判据永远无法判负。
    """
    out: dict[str, dict[str, Any]] = {}
    entries = doc.get("data")
    if not isinstance(entries, list):
        entries = doc if isinstance(doc, list) else []
    for item in entries:
        if not isinstance(item, dict):
            continue
        alias = item.get("model_name")
        params = item.get("litellm_params")
        params = params if isinstance(params, dict) else {}
        backend = params.get("model")
        if not alias or not backend:
            continue
        info = item.get("model_info")
        info = info if isinstance(info, dict) else {}
        out[str(alias)] = {
            "backend": str(backend),
            "api_base": params.get("api_base"),
            "input_cost_per_token": info.get("input_cost_per_token"),
            "output_cost_per_token": info.get("output_cost_per_token"),
            "cache_read_input_token_cost": info.get("cache_read_input_token_cost"),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LiteLLM 本地网关连通性冒烟")
    ap.add_argument("--endpoint", default=None, help="覆盖网关 /v1 端点")
    ap.add_argument("--alias", default=None, help="要验证的模型别名")
    ap.add_argument("--max-tokens", type=int, default=64, help="冒烟补全的输出上限")
    ap.add_argument("--timeout", type=int, default=120, help="单次请求超时秒数")
    ap.add_argument("--out", default=None, help="可选：把冒烟结果落盘为 JSON")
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

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "stage": "LLM_GATEWAY_SMOKE",
        "tier": "exploratory",
        "endpoint": cfg.resolved_endpoint(),
        "alias": cfg.alias,
        "model_id": cfg.model_id,
        "model_version": cfg.model_version,
    }

    try:
        client = LLMClient(config=cfg)
        health = client.health()
    except LLMConfigError as exc:
        report["verdict"] = "FAIL"
        report["failures"] = ["api_key_missing"]
        report["detail"] = str(exc)
        _emit(report, args.out)
        return EXIT_FAIL
    except Exception as exc:  # noqa: BLE001 - 冒烟脚本要把任何异常变成结论
        report["verdict"] = "FAIL"
        report["failures"] = ["gateway_unreachable"]
        report["detail"] = "{}: {}".format(type(exc).__name__, exc)
        _emit(report, args.out)
        return EXIT_FAIL

    report["model_ids"] = health["model_ids"]
    failures: list[str] = []

    if not health["alias_present"]:
        failures.append("alias_not_served")

    # 别名 → 后端一致性（别名不是版本判别式）。
    backend_map: dict[str, dict[str, Any]] = {}
    try:
        info_doc = _get_json(
            cfg.resolved_endpoint().rsplit("/v1", 1)[0] + "/model/info",
            client.api_key(), args.timeout)
        backend_map = _model_info_backend(info_doc)
    except Exception as exc:  # noqa: BLE001
        report["model_info_error"] = "{}: {}".format(type(exc).__name__, exc)
    report["alias_backends"] = backend_map
    if backend_map:
        distinct = sorted({v["backend"] for v in backend_map.values()})
        report["distinct_backends"] = distinct
        report["served_alias_count"] = len(backend_map)
        if len(distinct) > 1:
            failures.append("aliases_point_to_multiple_backends")
        if cfg.alias not in backend_map:
            failures.append("alias_missing_from_model_info")
    else:
        failures.append("model_info_unparseable")

    # 一次真实补全：必须带 usage，否则成本不可记账。
    try:
        response = client.chat(
            [{"role": "user", "content": "回复一个词：ok"}],
            purpose="gateway_smoke",
            max_tokens=args.max_tokens,
        )
        report["completion"] = {
            "content_preview": response.content[:120],
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "cached_tokens": response.cached_tokens,
            "attempts": response.attempts,
            "latency_seconds": response.latency_seconds,
            "finish_reason": response.finish_reason,
            "model_reported": response.model_reported,
        }
        if response.input_tokens <= 0 or response.output_tokens <= 0:
            failures.append("usage_missing_or_zero")
    except Exception as exc:  # noqa: BLE001
        report["completion"] = {"error": "{}: {}".format(type(exc).__name__, exc)}
        failures.append("completion_failed")

    report["failures"] = failures
    report["verdict"] = "PASS" if not failures else "FAIL"
    _emit(report, args.out)
    return EXIT_OK if not failures else EXIT_FAIL


def _emit(report: dict[str, Any], out: str | None) -> None:
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
