# 根因统计脚本（只读）
#
# 只读取 regression_ledger.yaml，输出趋势统计。**从不写入**。
#
# 月度运行：python scripts/regression_ledger_stats.py
#
# 统计口径（data-governance §4 阶段 7）：
#   - 根因 ID 数量下降趋势
#   - 新增根因 ID 趋势
#   - defense_status 分布
#   - 同类跨轮次 >= 3 的数量（达到即升级为根因专项会议）
#   - first-time-right 比率
#
# 无历史样本时 first_time_right_rate 为 null —— 不是 0，也不是 100%。
# 0 会误导为「全部返工」，100% 会误导为「一次做对」，两者都是编造。

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.tools.datactl.config import load
from experiments.tools.datactl.exitcodes import EXIT_OK, EXIT_TOOL_ERROR, ToolError

RECURRENCE_ESCALATION_THRESHOLD = 3


def collect(cfg) -> dict:
    path = cfg.regression_ledger
    if not path.is_file():
        raise ToolError("DQ-LEDGER-001", f"根因台账不存在：{cfg.rel(path)}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    entries = data.get("entries", []) or []
    candidates = data.get("candidate_entries", []) or []

    by_status: dict[str, int] = {}
    by_layer: dict[str, int] = {}
    escalated: list[str] = []

    for e in entries:
        status = e.get("defense_status", "pending")
        by_status[status] = by_status.get(status, 0) + 1
        layer = e.get("layer", "X")
        by_layer[layer] = by_layer.get(layer, 0) + 1
        if len(e.get("occurrences", []) or []) >= RECURRENCE_ESCALATION_THRESHOLD:
            escalated.append(e.get("id", "<no-id>"))

    for c in candidates:
        layer = c.get("layer", "X")
        by_layer[layer] = by_layer.get(layer, 0) + 1

    review_cycle = data.get("review_cycle", 0) or 0
    first_time_right = None
    if review_cycle > 0 and entries:
        closed_first_pass = sum(
            1 for e in entries
            if e.get("defense_status") == "closed" and e.get("first_time_right") is True
        )
        first_time_right = round(closed_first_pass / len(entries), 4)

    return {
        "ledger": cfg.rel(path),
        "review_cycle": review_cycle,
        "total_entries": len(entries),
        "candidate_entries": len(candidates),
        "defense_status_distribution": dict(sorted(by_status.items())),
        "layer_distribution": dict(sorted(by_layer.items())),
        "recurring_at_threshold": sorted(escalated),
        "escalation_threshold": RECURRENCE_ESCALATION_THRESHOLD,
        "first_time_right_rate": first_time_right,
        "open_decisions": [
            d.get("id")
            for d in (data.get("open_decisions") or [])
            if d.get("status") == "pending"
        ],
    }


def main() -> int:
    try:
        cfg = load()
        stats = collect(cfg)
    except ToolError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return EXIT_TOOL_ERROR

    print(json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True))

    if stats["recurring_at_threshold"]:
        print(
            f"警告：以下根因已出现 {stats['escalation_threshold']} 轮，"
            f"必须升级为根因专项会议：{', '.join(stats['recurring_at_threshold'])}",
            file=sys.stderr,
        )
    if stats["open_decisions"]:
        print(f"待裁决项：{', '.join(stats['open_decisions'])}", file=sys.stderr)
    if stats["first_time_right_rate"] is None:
        print("first_time_right_rate: null（无历史样本，非 0 亦非 100%）", file=sys.stderr)

    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())