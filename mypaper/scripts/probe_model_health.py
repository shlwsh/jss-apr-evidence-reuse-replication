#!/usr/bin/env python3
"""模型端点健康门禁 CLI（exploratory 层，联网）。

用途
----
在正式 RUN 启动**之前**判定推理端点的输出是否可信。

``scripts/smoke_litellm_gateway.py`` 查的是「端点通不通、别名在不在、
``usage`` 全不全」；本脚本查的是**更靠后、也更危险**的一层：
**HTTP 200 + usage 齐全，但返回的文本是垃圾**。

2026-10-24 实测：本地 DeepSeek-V4-Flash 部署在长上下文取回环节退化，
响应形态为「开头几个 token 正确，随后变成语义无关的碎片」。
这类故障对上层完全不可见 —— 状态码正常、计费正常、``finish_reason=stop``，
只有文本是坏的。若不前置拦截，P1 的正式 RUN 会跑完、成本照算、
结论全废。

本脚本用「针取检索」判定：把一枚唯一标记埋进自然散文上下文，
要求模型原样取回。取不回即为退化。判据是二值事实，不依赖评分模型
或人工判读，可直接作为门禁。

与正式实验的关系
----------------
本脚本属于 ``exploratory`` 层：**不**产出论文结论，**不**写 registry，
只输出一份可归档的证据 JSON（``--out``）。论文里若要引用端点健康，
应引用正式 RUN bundle 内封存的健康报告，而不是本脚本的输出。

退出码
------
``0`` 健康，可放行正式 RUN；``2`` 退化或不可达，**阻断**正式 RUN；
``3`` 工具错误（缺密钥、参数非法等）。

安全
----
密钥只从会话环境变量读（``CACTUS_LITELLM_API_KEY`` → ``LITELLM_API_KEY``），
不读 ``.env``、不写文件、不打印。局域网端点直连，不走本地代理
（项目网络规则：RFC1918 必须命中 NO_PROXY）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.runner.llm_client import (  # noqa: E402
    LLMClient,
    LLMConfig,
    LLMConfigError,
)
from experiments.runner.model_health import (  # noqa: E402
    VERDICT_DEGRADED,
    VERDICT_UNREACHABLE,
    HealthReport,
    ProbeTier,
    probe_model_health,
)

EXIT_OK = 0
EXIT_BLOCKED = 2
EXIT_TOOL_ERROR = 3


def _emit(report: dict, out: str | None) -> None:
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)


def _parse_tiers(raw: str) -> list[ProbeTier]:
    """解析 ``name:repeats,name:repeats`` 形式的档位表。

    档位名可省略（写作 ``:20``），此时按序号命名。
    """
    tiers: list[ProbeTier] = []
    for index, item in enumerate(raw.split(",")):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError("档位格式应为 name:repeats，收到 {!r}".format(item))
        name, repeats = item.split(":", 1)
        name = name.strip() or "tier{}".format(index)
        repeats = int(repeats.strip())
        if repeats < 1:
            raise ValueError("填充重复次数必须 ≥ 1，收到 {!r}".format(item))
        tiers.append(ProbeTier(name=name, filler_repeats=repeats))
    if not tiers:
        raise ValueError("档位表为空")
    return tiers


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="推理端点健康门禁（检测长上下文取回退化）")
    ap.add_argument("--endpoint", default=None, help="覆盖网关 /v1 端点")
    ap.add_argument("--alias", default=None, help="要验证的模型别名")
    ap.add_argument(
        "--tiers",
        default="short:1,medium:3,long:5,longer:10,longest:20",
        help="档位表 name:填充重复次数，逗号分隔（跨长度覆盖，默认 5 档）")
    ap.add_argument(
        "--no-confirm",
        action="store_true",
        help="首次未取回即判退化（默认复测一次再判，避免偶发误挡）")
    ap.add_argument("--timeout", type=int, default=120, help="单次请求超时秒数")
    ap.add_argument("--out", default=None, help="可选：把健康报告落盘为 JSON")
    args = ap.parse_args(argv)

    try:
        tiers = _parse_tiers(args.tiers)
    except ValueError as exc:
        print("[usage] {}".format(exc), file=sys.stderr)
        return EXIT_TOOL_ERROR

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
        return EXIT_TOOL_ERROR

    try:
        report: HealthReport = probe_model_health(
            client,
            tiers=tiers,
            confirm_failures=not args.no_confirm,
        )
    except Exception as exc:  # noqa: BLE001 - 门禁脚本要把异常变成结论
        _emit({
            "schema_version": "2.0",
            "kind": "model_health_report",
            "verdict": VERDICT_UNREACHABLE,
            "passed": False,
            "endpoint_ref": cfg.resolved_endpoint(),
            "notes": "{}: {}".format(type(exc).__name__, exc),
            "outcomes": [],
        }, args.out)
        return EXIT_BLOCKED

    payload = report.to_dict()
    payload["stage"] = "MODEL_HEALTH_GATE"
    payload["tier"] = "exploratory"
    _emit(payload, args.out)

    if report.verdict == VERDICT_DEGRADED:
        print("[blocked] {}".format(report.blocked_reason), file=sys.stderr)
        return EXIT_BLOCKED
    if report.verdict == VERDICT_UNREACHABLE:
        print("[blocked] {}".format(report.blocked_reason), file=sys.stderr)
        return EXIT_BLOCKED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
