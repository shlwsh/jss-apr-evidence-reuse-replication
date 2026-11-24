"""新增门禁子命令的测试（含负例）。

覆盖方案 §3.2.1 中此前未落地的四个子命令：

* ``gate stress`` —— 8 项压力场景 + 目录双向覆盖；
* ``audit value-matrix`` —— 五消费者对账；
* ``governance ledger-stats`` —— 根因台账统计；
* ``publication status`` —— 可发表性总览。

设计要点与 ``test_tamper.py`` 一致：**每个用例断言退出码与错误码**，
不只断言「报告里出现了某个字符串」。一个只会打印「已检查」的假门禁
比没有门禁更危险。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.tools.datactl import audit_cmd, publication_cmd, stress_cmd
from experiments.tools.datactl.config import load
from experiments.tools.datactl.exitcodes import EXIT_BLOCKED, EXIT_OK

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class StressGateTests(unittest.TestCase):
    """``datactl gate stress``。"""

    def setUp(self) -> None:
        self.cfg = load(refresh=True)

    def test_all_scenarios_pass(self) -> None:
        report = stress_cmd.run(self.cfg)
        self.assertEqual(report.exit_code, EXIT_OK)
        self.assertEqual(report.stats["scenarios"], 8)
        self.assertEqual(report.stats["failed"], 0)

    def test_rule_catalog_coverage_is_complete(self) -> None:
        report = stress_cmd.run(self.cfg)
        self.assertEqual(report.stats["coverage_problems"], 0)

    def test_must_not_fire_violation_is_detected(self) -> None:
        """「不得触发的规则触发了」必须判 FAIL。

        只检查「该触发的触发了」，会让目录里的宽松规则伪装成精确规则。
        """
        from src.stress_scenarios import Scenario, _outcome, base_ctx, run_scenarios

        def _fires_r04() -> tuple[bool, str]:
            ctx = base_ctx()
            ctx["latest_evidence"] = {"status": "ENV_ERROR", "exit_code": 1}
            _outcome(ctx, "R04")
            return True, "R04 被触发"

        scenario = Scenario(
            scenario_id=901,
            title="自检：越界触发",
            expected="不得触发 R04",
            rules=("R04",),
            run=_fires_r04,
            must_not_fire=("R04",),
        )
        results = run_scenarios([scenario])
        self.assertFalse(results[0].passed)
        self.assertIn("R04", results[0].observed)


class ValueMatrixTests(unittest.TestCase):
    """``datactl audit value-matrix``。"""

    def setUp(self) -> None:
        self.cfg = load(refresh=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.paper = Path(self.tmp.name) / "paper"
        (self.paper / "sections").mkdir(parents=True)
        self.registry = Path(self.tmp.name) / "registry.jsonl"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_registry(self, records: list[dict]) -> None:
        self.registry.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
            encoding="utf-8",
        )

    def test_unknown_result_id_is_blocked(self) -> None:
        (self.paper / "sections" / "results.tex").write_text(
            "修复率为 \\ResultRval{RQ2_RESOLVED_RATE_B5}。\n", encoding="utf-8"
        )
        self._write_registry([{"result_id": "RQ1_OTHER", "claim_status": "primary"}])
        report = audit_cmd.run(self.cfg, paper_root=self.paper, registry_path=self.registry)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)
        self.assertIn("DQ-VM-UNKNOWN-001", {f.code for f in report.findings})

    def test_blocked_result_must_not_enter_paper(self) -> None:
        (self.paper / "sections" / "results.tex").write_text(
            "见 \\ResultRval{RQ2_RESOLVED_RATE_B5}。\n", encoding="utf-8"
        )
        self._write_registry([
            {"result_id": "RQ2_RESOLVED_RATE_B5", "claim_status": "blocked"}
        ])
        report = audit_cmd.run(self.cfg, paper_root=self.paper, registry_path=self.registry)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)
        self.assertIn("DQ-VM-BLOCKED-001", {f.code for f in report.findings})

    def test_abstract_must_appear_in_results(self) -> None:
        (self.paper / "sections" / "abstract.tex").write_text(
            "我们达到 \\ResultRval{RQ2_RESOLVED_RATE_B5}。\n", encoding="utf-8"
        )
        (self.paper / "sections" / "results.tex").write_text(
            "我们达到 \\ResultRval{RQ3_COST_PER_RESOLVED_B5}。\n", encoding="utf-8"
        )
        self._write_registry([
            {"result_id": "RQ2_RESOLVED_RATE_B5", "claim_status": "primary"},
            {"result_id": "RQ3_COST_PER_RESOLVED_B5", "claim_status": "primary"},
        ])
        report = audit_cmd.run(self.cfg, paper_root=self.paper, registry_path=self.registry)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)
        self.assertIn("DQ-VM-ABSTRACT-001", {f.code for f in report.findings})

    def test_consistent_consumers_pass(self) -> None:
        (self.paper / "sections" / "abstract.tex").write_text(
            "我们达到 \\ResultRval{RQ2_RESOLVED_RATE_B5}。\n", encoding="utf-8"
        )
        (self.paper / "sections" / "results.tex").write_text(
            "我们达到 \\ResultRval{RQ2_RESOLVED_RATE_B5}。\n", encoding="utf-8"
        )
        (self.paper / "sections" / "conclusion.tex").write_text(
            "我们达到 \\ResultRval{RQ2_RESOLVED_RATE_B5}。\n", encoding="utf-8"
        )
        self._write_registry([
            {"result_id": "RQ2_RESOLVED_RATE_B5", "claim_status": "primary"}
        ])
        report = audit_cmd.run(self.cfg, paper_root=self.paper, registry_path=self.registry)
        self.assertEqual(report.exit_code, EXIT_OK)

    def test_empty_paper_is_undecided_not_silently_passed(self) -> None:
        report = audit_cmd.run(self.cfg, paper_root=self.paper, registry_path=self.registry)
        self.assertEqual(report.exit_code, EXIT_OK)
        self.assertIn("DQ-VM-EMPTY-001", {a.code for a in report.advisories})


class PublicationStatusTests(unittest.TestCase):
    """``datactl publication status``。"""

    def setUp(self) -> None:
        self.cfg = load(refresh=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.registry = Path(self.tmp.name) / "registry.jsonl"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_registry(self, records: list[dict]) -> None:
        self.registry.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
            encoding="utf-8",
        )

    def test_missing_required_metric_is_blocked(self) -> None:
        self._write_registry([
            {"result_id": "RQ2_RESOLVED_RATE_B5", "metric_id": "resolved_rate",
             "claim_status": "primary"}
        ])
        report = publication_cmd.run(self.cfg, registry_path=self.registry)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)
        codes = {f.code for f in report.findings}
        self.assertIn("DQ-PUB-REQ-001", codes)
        self.assertIn("cost_per_resolved", report.stats["required_metrics_missing"])

    def test_all_required_metrics_present_passes(self) -> None:
        metrics = [
            "resolved_rate", "mean_cost_per_task", "cost_per_resolved",
            "wall_time_p95",
        ]
        self._write_registry([
            {
                "result_id": f"RQ2_{m.upper()}_B5",
                "metric_id": m,
                "claim_status": "primary",
            }
            for m in metrics
        ])
        report = publication_cmd.run(self.cfg, registry_path=self.registry)
        self.assertEqual(report.exit_code, EXIT_OK)
        self.assertEqual(report.stats["required_metrics_missing"], [])

    def test_wrong_route_rate_rejects_attempt_unresolved_proxy(self) -> None:
        """T59-05 反例：尝试级未解题代理错标为 wrong_route_rate 必须被门禁拦截。"""
        base = [
            {"result_id": f"RQ1_{m.upper()}_B5", "metric_id": m, "claim_status": "primary"}
            for m in ("resolved_rate", "mean_cost_per_task", "cost_per_resolved", "wall_time_p95")
        ]
        base.append({
            "result_id": "RQ1_WRONG_ROUTE_RATE_PROXY_B5",
            "metric_id": "wrong_route_rate",
            "claim_status": "primary",
            "value": 0.148,
            "stats": {"n": 27},
            "formula": "count(routed_and_unresolved) / n_tasks",
            "publication": {"usable_in_paper": True},
        })
        self._write_registry(base)
        report = publication_cmd.run(self.cfg, registry_path=self.registry)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)
        self.assertIn("DQ-PUB-WRONG-ROUTE-PROXY-001", {f.code for f in report.findings})

    def test_wrong_route_rate_rejects_zero_substitution_when_truth_missing(self) -> None:
        """T59-05 反例：决策真值缺失(n=0)却计为 0.0 必须被门禁拦截。"""
        base = [
            {"result_id": f"RQ1_{m.upper()}_B5", "metric_id": m, "claim_status": "primary"}
            for m in ("resolved_rate", "mean_cost_per_task", "cost_per_resolved", "wall_time_p95")
        ]
        base.append({
            "result_id": "RQ1_WRONG_ROUTE_RATE_ZERO_SUB_B5",
            "metric_id": "wrong_route_rate",
            "claim_status": "primary",
            "value": 0.0,
            "stats": {"n": 0},
            "formula": "count(decisions_violated) / count(decisions_with_truth)",
            "publication": {"usable_in_paper": True},
        })
        self._write_registry(base)
        report = publication_cmd.run(self.cfg, registry_path=self.registry)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)
        self.assertIn("DQ-PUB-WRONG-ROUTE-TRUTH-001", {f.code for f in report.findings})

    def test_wrong_route_rate_allows_true_zero_with_positive_decision_truth(self) -> None:
        """T59-05 正例：真实决策真值 n>0 且 0 错误允许通过；未测量 null+context_only 也允许通过。"""
        base = [
            {"result_id": f"RQ1_{m.upper()}_B5", "metric_id": m, "claim_status": "primary"}
            for m in ("resolved_rate", "mean_cost_per_task", "cost_per_resolved", "wall_time_p95")
        ]
        base.append({
            "result_id": "RQ1_WRONG_ROUTE_RATE_TRUE_ZERO_B5",
            "metric_id": "wrong_route_rate",
            "claim_status": "primary",
            "value": 0.0,
            "stats": {"n": 50},
            "formula": "count(decisions_violated) / count(decisions_with_truth)",
            "publication": {"usable_in_paper": True},
        })
        base.append({
            "result_id": "RQ1_WRONG_ROUTE_RATE_UNMEASURED_B5",
            "metric_id": "wrong_route_rate",
            "claim_status": "context_only",
            "value": None,
            "stats": {"n": 0},
            "formula": "count(decisions_violated) / count(decisions_with_truth) [unmeasured: decisions_with_truth=0]",
            "publication": {"usable_in_paper": False},
        })
        self._write_registry(base)
        report = publication_cmd.run(self.cfg, registry_path=self.registry)
        self.assertEqual(report.exit_code, EXIT_OK)

    def test_inconclusive_is_reported(self) -> None:
        self._write_registry([
            {
                "result_id": "RQ2_RESOLVED_RATE_B5",
                "metric_id": "resolved_rate",
                "claim_status": "primary",
                "publication": {"inconclusive": True},
            }
        ])
        report = publication_cmd.run(self.cfg, registry_path=self.registry)
        self.assertIn("DQ-PUB-INCONCLUSIVE-001", {a.code for a in report.advisories})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
