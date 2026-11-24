"""T19 单元测试：跨仓库探针语义角色映射（SY-P02 -> DJ-P02）验证。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import unittest

from experiments.runner.native_router import NativeRouter

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class _DummyProbe:
    probe_id: str
    family: str
    kind: str
    expects: str
    estimated_cost_usd: float


@dataclass
class _DummyExec:
    probe_id: str
    probe: _DummyProbe
    argv: list[str]


class TestT19CrossRepoRouting(unittest.TestCase):
    def test_sympy_probe_maps_to_django_measured_stats(self) -> None:
        stats = ROOT / "configs/execution/references/b5_probe_stats_measured_v2.json"
        router = NativeRouter(stats_path=stats, c_llm_usd=0.0005, routing_policy="dynamic_cost")
        sy_p02 = _DummyProbe("SY-P02", "CHECK", "static", "syntax_ok", 0.0)
        item = _DummyExec("SY-P02", sy_p02, ["python", "-m", "compileall", "-q", "sympy/foo.py"])
        out = router.decide([item], budget_remaining_usd=2.0)
        self.assertEqual(out["decision"]["action"], "RUN_PROBE")
        self.assertEqual(out["decision"]["chosen_probe"], "SY-P02")
        self.assertEqual(out["chosen_argv"], ["python", "-m", "compileall", "-q", "sympy/foo.py"])


if __name__ == "__main__":
    unittest.main()
