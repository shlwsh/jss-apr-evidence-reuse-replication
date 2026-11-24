"""``datactl gate stress`` —— 方案 §7.2 的 8 项压力场景门禁。

压力场景评价的是**规则层的可预期性**：在异常输入下，规则目录声明的
「预期动作」是否真的发生。它不代替端到端修复成功率实验，报告里必须
保持这一区分。

与 ``tests/research`` 共享同一份实现（:mod:`src.stress_scenarios`）。
理由很直接：若门禁另写一套场景逻辑，两套逻辑必然漂移，而漂移的方向
恰好是「门禁变绿」——因为测试里的场景和门禁里的场景会慢慢变成两件事。

退出码：任一场景未达预期，或规则目录与场景的双向覆盖不完整 → 2（阻塞）。
"""

from __future__ import annotations

import sys

from .config import Config, load
from .report import Report

#: 场景序号 → 错误码。方案附录 C 登记了 ``DQ-STRESS-01..08``。
STRESS_CODES: dict[int, str] = {i: f"DQ-STRESS-{i:02d}" for i in range(1, 9)}

#: 覆盖不完整属于目录级问题，单独一个码，便于与场景失败区分。
COVERAGE_CODE = "DQ-STRESS-COV-001"


def _ensure_importable(cfg: Config) -> None:
    """把工程根放进 ``sys.path``，使 ``src.*`` 可导入。

    ``datactl`` 作为包被加载时 ``sys.path`` 里只有 cwd，而 ``src`` 是
    工程根下的顶层包。若调用方从别处调用（测试里就是这样），
    必须显式补上，否则会出现「模块不存在」这种与门禁语义无关的失败。
    """
    root = str(cfg.project_root)
    if root not in sys.path:
        sys.path.insert(0, root)


def run(cfg: Config | None = None) -> Report:
    cfg = cfg or load()
    _ensure_importable(cfg)

    from src.stress_scenarios import check_catalog_coverage, run_scenarios

    report = Report("gate stress")

    results = run_scenarios()
    for res in results:
        if res.passed:
            report.note(f"场景 {res.scenario_id} 通过：{res.title}")
            continue
        report.block(
            STRESS_CODES.get(res.scenario_id, "DQ-STRESS-000"),
            f"场景 {res.scenario_id}（{res.title}）未达预期动作。"
            f"预期：{res.expected}；实测：{res.observed}",
            None,
            "规则层行为必须与目录声明一致；修正规则实现或场景构造，"
            "不得下调预期动作让门禁转绿",
        )

    problems = check_catalog_coverage(results)
    for problem in problems:
        report.block(
            COVERAGE_CODE,
            problem,
            "rules/",
            "规则声明的 stress_scenarios 与场景触达列表必须双向一致",
        )

    report.stats.update({
        "scenarios": len(results),
        "passed": sum(1 for r in results if r.passed),
        "failed": sum(1 for r in results if not r.passed),
        "coverage_problems": len(problems),
    })
    return report


__all__ = ["run", "STRESS_CODES", "COVERAGE_CODE"]
