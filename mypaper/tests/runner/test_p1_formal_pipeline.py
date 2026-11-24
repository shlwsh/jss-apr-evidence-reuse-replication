"""T15 正式 P1 执行链路、compose、确定性派生与草稿/授权拒绝路径单元测试。"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import yaml

from experiments.scripts.derive_p1_results import (
    derive_arm_required_metrics,
    derive_p1_from_pair_jsonl,
)
from experiments.scripts.run_p1_formal import build_execution_schedule, run_formal_p1


ROOT = Path(__file__).resolve().parents[2]


class P1FormalPipelineTests(unittest.TestCase):
    def test_p1_compose_requires_digest_injection_and_network_none(self) -> None:
        compose = yaml.safe_load(
            (ROOT / "experiments/compose/p1_formal.compose.yaml").read_text(encoding="utf-8")
        )
        svc = compose["services"]["agent_sandbox"]
        self.assertIn("${MYPAPER_IMAGE_REF", svc["image"])
        self.assertEqual(svc["network_mode"], "none")
        self.assertIn("MYPAPER_IMAGE_REF", compose["x-required-env"])

    def test_run_p1_formal_refuses_draft_without_dry_run_and_rehearses_with_dry_run(self) -> None:
        contract_path = ROOT / "experiments/contracts/EXP-P1-B5-DJANGO-V1.json"
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "RUN-REHEARSAL"
            with self.assertRaisesRegex(RuntimeError, "REFUSE_NON_FROZEN_CONTRACT"):
                run_formal_p1(contract_path, bundle, dry_run=False)

            manifest1 = run_formal_p1(contract_path, bundle, dry_run=True)
            self.assertEqual(manifest1["run_kind"], "rehearsal")
            self.assertEqual(manifest1["scheduled_attempts"], 88)
            self.assertEqual(manifest1["completed_attempts"], 88)
            self.assertTrue((bundle / "environment.pre.json").is_file())
            self.assertTrue((bundle / "environment.post.json").is_file())
            self.assertTrue((bundle / "checksums.sha256").is_file())
            self.assertTrue((bundle / "run_manifest.json").is_file())

            # 增量恢复幂等：二次调用不重复写入已完成键
            manifest2 = run_formal_p1(contract_path, bundle, dry_run=True)
            self.assertEqual(manifest2["executed_this_invocation"], 0)
            self.assertEqual(manifest2["completed_attempts"], 88)

    def test_derive_p1_results_is_deterministic_and_null_safe(self) -> None:
        zero_metrics = derive_arm_required_metrics([
            {"resolved": 0, "cost_usd": 0.01, "wall_seconds": 12.0},
            {"resolved": 0, "cost_usd": 0.02, "wall_seconds": 18.0},
        ])
        self.assertEqual(zero_metrics["resolved_rate"], 0.0)
        self.assertIsNone(zero_metrics["cost_per_resolved"])
        self.assertAlmostEqual(zero_metrics["mean_cost_per_task"], 0.015)

        with tempfile.TemporaryDirectory() as tmp:
            raw_jsonl = Path(tmp) / "pairs.jsonl"
            rows = [
                {
                    "task_id": f"django__django-{10000 + i}",
                    "repeat": 1,
                    "control_resolved": 1,
                    "treatment_resolved": 1,
                    "control_cost_usd": 0.010,
                    "treatment_cost_usd": 0.007,
                    "control_wall_seconds": 30.0,
                    "treatment_wall_seconds": 20.0,
                    "control_model_calls": 10,
                    "treatment_model_calls": 6,
                    "attributed_omitted_model_calls": 2,
                    "bound_omitted_model_calls": 2,
                    "identity_valid": True,
                }
                for i in range(32)
            ]
            raw_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out1 = derive_p1_from_pair_jsonl(
                raw_jsonl, Path(tmp) / "d1", tier="paper_primary", claim_verdict="REPRODUCED"
            )
            out2 = derive_p1_from_pair_jsonl(
                raw_jsonl, Path(tmp) / "d2", tier="paper_primary", claim_verdict="REPRODUCED"
            )
            self.assertEqual(out1, out2)
            self.assertEqual(out1["joint_verdict"]["verdict"], "SUPPORTED")
            self.assertEqual(out1["policy_claim_status"]["claim_status"], "primary")


if __name__ == "__main__":
    unittest.main()
