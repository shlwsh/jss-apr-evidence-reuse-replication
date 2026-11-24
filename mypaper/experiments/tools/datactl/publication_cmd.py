"""``datactl publication status`` —— 论文可发表性总览（W16）。

回答一个问题：**当前注册表里的证据，够不够支撑一篇可投稿的论文。**

判定口径来自 ``configs/policies/publication_policy.json``，本模块**不重新
发明**策略，只把策略要求的东西显式列出来：

* ``required_report_metrics``（修复率、平均单任务成本、每修复成功成本、
  尾延迟、错误路由率）——缺一项即报 ERROR，因为缺一项的指标表在审稿时
  会被直接质疑；
* ``claim_status`` 分布——论文主张只能来自 primary / supporting；
* ``publication.inconclusive`` 记录——非劣效检验证据不足时必须写
  inconclusive，禁止把「不显著」写成「等效」。

本命令**只读**，不修改注册表，也不生成任何数字。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .config import Config, load
from .exitcodes import ToolError
from .report import Report

CLAIM_ORDER = ("primary", "supporting", "context_only", "blocked")

_WRONG_ROUTE_PROXY_TOKENS = (
    "unresolved",
    "n_tasks",
    "routed_and_unresolved",
    "terminal_route_decision_with_unresolved_outcome",
)


def _check_wrong_route_rate_records(
    report: Report,
    cfg: Config,
    records: list[dict[str, Any]],
) -> None:
    """强校验 wrong_route_rate：拒绝尝试级未解题代理、缺真值置零与未测量升格。"""
    for rec in records:
        if str(rec.get("metric_id", "")) != "wrong_route_rate":
            continue
        rid = str(rec.get("result_id", "<unknown>"))
        status = str(rec.get("claim_status", "context_only"))
        val = rec.get("value")
        stats = rec.get("stats") or {}
        n_obs = stats.get("n")
        formula = str(rec.get("formula", "") or "").lower()
        usable = bool((rec.get("publication") or {}).get("usable_in_paper", False))

        # 1) 尝试级未解题代理检测：公式包含未解题/任务级分母且未被阻塞
        if any(tok in formula for tok in _WRONG_ROUTE_PROXY_TOKENS):
            if status != "blocked" or usable:
                report.block(
                    "DQ-PUB-WRONG-ROUTE-PROXY-001",
                    f"{rid} 使用尝试级未解题代理公式填充 wrong_route_rate：{rec.get('formula')}",
                    cfg.rel(cfg.registry_path),
                    "wrong_route_rate 必须是决策级指标；缺决策真值时记 null/context_only，严禁用未解题比例代理",
                )
            continue

        # 2) 缺失决策真值（n == 0）却填非 null 数值（例如错置为 0）
        if n_obs == 0 and val is not None:
            report.block(
                "DQ-PUB-WRONG-ROUTE-TRUTH-001",
                f"{rid} 决策真值分母 n=0，但 value={val!r} 非 null（禁止将缺证据计为零错误）",
                cfg.rel(cfg.registry_path),
                "decisions_with_truth==0 时 value 必须为 null 且 claim_status=context_only",
            )
            continue

        # 3) 未测量（value is None）不得进入 primary/supporting 或 usable_in_paper=true
        if val is None:
            if status in ("primary", "supporting") or usable:
                report.block(
                    "DQ-PUB-WRONG-ROUTE-UNMEASURED-001",
                    f"{rid} 未测量（value=null），不得标为 {status} 或 usable_in_paper=true",
                    cfg.rel(cfg.registry_path),
                    "未测量指标必须保持 claim_status=context_only 且 usable_in_paper=false",
                )
            else:
                report.note(f"条件指标 wrong_route_rate ({rid})：未测量（null, context_only），符合口径")
            continue

        # 4) 有效决策级数值必须具备正的决策分母（n > 0）
        if n_obs is not None and isinstance(n_obs, int) and n_obs <= 0:
            report.block(
                "DQ-PUB-WRONG-ROUTE-TRUTH-001",
                f"{rid} 缺乏正决策真值分母（n={n_obs}），不得报告数值 {val!r}",
                cfg.rel(cfg.registry_path),
            )


def _load_policy(cfg: Config, path: Path | None = None) -> dict[str, Any]:
    path = path or cfg.publication_policy_json
    if not path.is_file():
        raise ToolError("DQ-PUB-001", f"发布策略不存在：{cfg.rel(path)}")
    return json.loads(path.read_text(encoding="utf-8"))


def run(
    cfg: Config | None = None,
    policy_path: Path | None = None,
    registry_path: Path | None = None,
) -> Report:
    """汇总可发表性状态。

    ``policy_path`` / ``registry_path`` 可覆盖默认值，供测试注入临时目录；
    生产路径不传这两个参数。
    """
    cfg = cfg or load()
    report = Report("publication status")

    policy_path = policy_path or cfg.publication_policy_json
    registry_path = registry_path or cfg.registry_path

    policy = _load_policy(cfg, policy_path)
    records: list[dict[str, Any]] = []
    if registry_path.is_file():
        for line in registry_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))

    by_metric: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_metric.setdefault(str(rec.get("metric_id", "")), []).append(rec)

    required = list(policy.get("required_report_metrics") or [])
    for metric in required:
        hits = by_metric.get(metric, [])
        if not hits:
            report.block(
                "DQ-PUB-REQ-001",
                f"必需报告指标缺失：{metric}",
                cfg.rel(cfg.registry_path),
                "五项必须同时报告；缺一项即视为不可发表",
            )
            continue
        best = min(hits, key=lambda r: CLAIM_ORDER.index(str(r.get("claim_status", "context_only"))))
        status = str(best.get("claim_status"))
        if status in ("primary", "supporting"):
            report.note(f"必需指标 {metric}：{status}（{len(hits)} 条记录）")
        else:
            report.advise(
                "DQ-PUB-REQ-002",
                f"必需指标 {metric} 仅有 {status} 级证据，不得支撑论文主张",
                "需升级为 primary（verified + observed + REPRODUCED）",
            )

    _check_wrong_route_rate_records(report, cfg, records)

    dist = Counter(str(r.get("claim_status", "unknown")) for r in records)
    report.stats.update({
        "records": len(records),
        "claim_status_distribution": {k: dist.get(k, 0) for k in CLAIM_ORDER},
        "required_metrics": required,
        "required_metrics_missing": [
            m for m in required if not by_metric.get(m)
        ],
    })

    inconclusive = [
        str(r.get("result_id"))
        for r in records
        if (r.get("publication") or {}).get("inconclusive")
    ]
    if inconclusive:
        report.advise(
            "DQ-PUB-INCONCLUSIVE-001",
            "以下结果的非劣效检验结论为 inconclusive：" + ", ".join(inconclusive),
            "必须原样报告 inconclusive，禁止写成「无差异」",
        )

    blocked = [r for r in records if r.get("claim_status") == "blocked"]
    if blocked:
        report.advise(
            "DQ-PUB-BLOCKED-001",
            f"{len(blocked)} 条结果处于 blocked，需人工裁决后才能进入论文",
            "裁决入口：experiments/migration/manual_decisions.yaml",
        )

    return report


__all__ = ["run", "CLAIM_ORDER"]
