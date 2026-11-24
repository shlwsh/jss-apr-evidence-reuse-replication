"""``datactl governance ledger-stats`` —— 根因台账趋势统计（W8）。

台账是**只读**统计：Agent 永不写入 ``regression_ledger.yaml``，
人工裁决只在 ``experiments/migration/manual_decisions.yaml`` 里落笔。

统计口径与 ``scripts/regression_ledger_stats.py`` 完全一致——本模块只做
包装，保证「命令行入口」与「生产 CLI」读的是同一套实现，不会出现两套
统计口径。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

from .config import Config, load
from .exitcodes import ToolError
from .report import Report

SCRIPT_RELPATH = Path("scripts") / "regression_ledger_stats.py"


def _load_stats_module(cfg: Config) -> ModuleType:
    path = cfg.project_root / SCRIPT_RELPATH
    if not path.is_file():
        raise ToolError(
            "DQ-LEDGER-001", f"根因台账统计脚本不存在：{cfg.rel(path)}"
        )
    spec = importlib.util.spec_from_file_location("regression_ledger_stats", path)
    if spec is None or spec.loader is None:  # pragma: no cover - 理论上不可达
        raise ToolError("DQ-LEDGER-002", f"无法加载统计脚本：{cfg.rel(path)}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(cfg: Config | None = None) -> Report:
    cfg = cfg or load()
    report = Report("governance ledger-stats")

    module = _load_stats_module(cfg)
    stats = module.collect(cfg)

    report.note(f"根因台账：{stats['ledger']}（第 {stats['review_cycle']} 轮）")

    if stats.get("recurring_at_threshold"):
        report.advise(
            "DQ-LEDGER-ESCALATE-001",
            "以下根因已达复发阈值，必须升级为根因专项会议："
            + ", ".join(stats["recurring_at_threshold"]),
            "三轮复发不修，长期防御没有落地",
        )

    if stats.get("open_decisions"):
        report.advise(
            "DQ-LEDGER-DECISION-001",
            "待人工裁决项：" + ", ".join(stats["open_decisions"]),
            "裁决只能由项目负责人签字，Agent 不得代填",
        )

    if stats.get("first_time_right_rate") is None:
        report.advise(
            "DQ-LEDGER-FTR-001",
            "first_time_right_rate=null（无历史样本，非 0 亦非 100%）",
            "null 是事实，0 与 100% 都是编造",
        )

    report.stats.update(stats)
    return report


__all__ = ["run"]
