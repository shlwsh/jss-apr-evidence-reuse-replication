"""T06/T07：主修复环停滞控制单测与离线回放。"""
from __future__ import annotations

import unittest
from pathlib import Path

from src.stagnation_control import (
    RepairStagnationController,
    StepObservation,
    fingerprint_commands,
    replay_arm_dir,
)

WORKSPACE = Path(__file__).resolve().parents[3]
EVIDENCE = WORKSPACE / "docs-md/audit-evidence/native_v27_blind_validation_20261120"


class FingerprintTests(unittest.TestCase):
    def test_normalize_whitespace(self) -> None:
        self.assertEqual(
            fingerprint_commands(["cd /testbed &&  ls"]),
            fingerprint_commands(["cd /testbed && ls"]),
        )


class ControllerUnitTests(unittest.TestCase):
    def test_off_mode_never_triggers(self) -> None:
        ctl = RepairStagnationController(mode="off", window_w=3, hits_before_intervene_k=1)
        for index in range(10):
            decision = ctl.observe(StepObservation(
                model_step_index=index,
                action_fingerprint="same",
                patch_fingerprint=None,
                empty_patch=True,
            ))
            self.assertFalse(decision.trigger)
            self.assertEqual(decision.chosen_action, "disabled")

    def test_repeated_empty_patch_triggers_soft_replan(self) -> None:
        ctl = RepairStagnationController(mode="on", window_w=3, hits_before_intervene_k=2)
        triggers = []
        for index in range(12):
            decision = ctl.observe(StepObservation(
                model_step_index=index,
                action_fingerprint="loop",
                patch_fingerprint=None,
                empty_patch=True,
            ))
            if decision.trigger:
                triggers.append(decision.chosen_action)
        self.assertIn("soft_replan_once", triggers)
        self.assertGreaterEqual(ctl.no_progress_loop_count, 2)

    def test_new_action_resets_late_repair_guard(self) -> None:
        ctl = RepairStagnationController(mode="shadow", window_w=3, hits_before_intervene_k=1)
        for index in range(20):
            decision = ctl.observe(StepObservation(
                model_step_index=index,
                action_fingerprint=f"cmd-{index}",
                patch_fingerprint=f"patch-{index // 5}",
                empty_patch=False,
            ))
            self.assertFalse(decision.trigger, msg=decision.reason)
        self.assertEqual(ctl.no_progress_loop_count, 0)


@unittest.skipUnless(EVIDENCE.exists(), "blind validation evidence not present")
class OfflineReplayTests(unittest.TestCase):
    def test_12125_late_effective_not_false_positive(self) -> None:
        arm = EVIDENCE / "task_2_django__django-12125/repeat_1/b5"
        ctl = replay_arm_dir(arm, mode="shadow", window_w=5, hits_before_intervene_k=2)
        self.assertEqual(ctl.no_progress_loop_count, 0)
        self.assertFalse(any(item.trigger for item in ctl.decisions))

    def test_13158_stagnation_positive(self) -> None:
        arm = EVIDENCE / "task_3_django__django-13158/repeat_2/b5"
        ctl = replay_arm_dir(arm, mode="shadow", window_w=5, hits_before_intervene_k=2)
        self.assertGreaterEqual(ctl.no_progress_loop_count, 2)
        self.assertTrue(any(item.trigger for item in ctl.decisions))
        self.assertTrue(any(
            item.chosen_action.startswith("shadow_") for item in ctl.decisions if item.trigger))

    def test_11999_early_submit_no_stagnation(self) -> None:
        arm = EVIDENCE / "task_1_django__django-11999/repeat_1/b5"
        ctl = replay_arm_dir(arm, mode="on", window_w=5, hits_before_intervene_k=2)
        self.assertEqual(ctl.no_progress_loop_count, 0)
        self.assertFalse(any(item.trigger for item in ctl.decisions))


if __name__ == "__main__":
    unittest.main()
