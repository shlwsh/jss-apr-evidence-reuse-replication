"""暴露台账与预注册样本准入的单元测试（离线，不触碰真实证据树）。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from experiments.runner.native_exposure import (
    build_ledger, check_plan_against_ledger, exposed_instance_ids, scan_exposure,
)

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "experiments/catalog/native_exposure_ledger_v1.json"
PLAN_V3 = ROOT / "experiments/catalog/native_value_plan_v3.json"


def _write_session(directory: Path, instance_id: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "agent_task.json").write_text(
        json.dumps({"instance_id": instance_id}), encoding="utf-8")
    (directory / "session_events.jsonl").write_text(
        json.dumps({"kind": "model_request", "data": {"call_id": "M1"}}) + "\n", encoding="utf-8")


class NativeExposureScanTests(unittest.TestCase):
    def test_session_artifact_marks_instance_exposed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _write_session(root / "run_a" / "task_1_django__django-11066" / "repeat_1" / "b4",
                           "django__django-11066")
            _write_session(root / "run_a" / "task_1_django__django-11066" / "repeat_1" / "public_fixture",
                           "django__django-11066")
            records = scan_exposure(root)
            self.assertIn("django__django-11066", records)
            record = records["django__django-11066"]
            self.assertEqual(record.phases, {"repair_b4", "public_reproduction"})
            self.assertEqual(record.artifact_count, 2)

    def test_metadata_without_session_is_not_exposure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest").mkdir(parents=True)
            (root / "manifest" / "agent_task.json").write_text(
                json.dumps({"instance_id": "django__django-11066"}), encoding="utf-8")
            self.assertEqual(scan_exposure(root), {})

    def test_ledger_payload_is_stable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _write_session(root / "run" / "task_1_django__django-11179" / "repeat_2" / "b5",
                           "django__django-11179")
            ledger = build_ledger(evidence_root=root, generated_at="2026-01-01T00:00:00Z")
            self.assertEqual(ledger["exposed_instance_count"], 1)
            self.assertEqual(ledger["instances"][0]["instance_id"], "django__django-11179")
            self.assertEqual(ledger["instances"][0]["phases"], ["repair_b5"])
            self.assertEqual(ledger["generated_at"], "2026-01-01T00:00:00Z")

    def test_plan_check_flags_overlap(self):
        ledger = {"instances": [{"instance_id": "django__django-10914"}]}
        plan = {"plan_id": "p", "sample_plan": {"task_ids": ["django__django-10914", "django__django-11179"]}}
        result = check_plan_against_ledger(plan=plan, ledger=ledger)
        self.assertFalse(result["clean"])
        self.assertEqual(result["overlap_with_exposed"], ["django__django-10914"])

    def test_plan_check_accepts_clean_sample(self):
        ledger = {"instances": [{"instance_id": "django__django-10914"}]}
        plan = {"plan_id": "p", "sample_plan": {"task_ids": ["django__django-11179"]}}
        self.assertTrue(check_plan_against_ledger(plan=plan, ledger=ledger)["clean"])


class NativeExposureCatalogTests(unittest.TestCase):
    def test_ledger_file_is_well_formed(self):
        self.assertTrue(LEDGER.is_file(), "暴露台账缺失，请先运行 scripts/native_exposure_ledger.py --build")
        ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        self.assertEqual(ledger["schema_version"], "2.0")
        self.assertGreaterEqual(ledger["exposed_instance_count"], 6)
        self.assertTrue(exposed_instance_ids(ledger))

    def test_plan_v3_sample_disjoint_from_recorded_exposure(self):
        plan = json.loads(PLAN_V3.read_text(encoding="utf-8"))
        recorded = set(plan["exposure_audit"]["exposed_at_plan_time"])
        sampled = set(plan["sample_plan"]["task_ids"])
        self.assertFalse(sampled & recorded, "预注册样本与已暴露实例重叠")
        self.assertEqual(len(sampled), len(plan["sample_plan"]["task_ids"]))

    def test_plan_v3_is_pre_registered_with_thresholds(self):
        plan = json.loads(PLAN_V3.read_text(encoding="utf-8"))
        self.assertEqual(plan["status"], "pre_registered")
        self.assertEqual(plan["supersedes"], "native_value_plan_v2")
        engineering = plan["acceptance"]["engineering_signal"]
        self.assertEqual(engineering["minimum_cost_reduction"], 0.1)
        self.assertEqual(engineering["effectiveness_non_inferiority_margin"], 0.1)
        self.assertGreaterEqual(plan["sample_plan"]["min_n_for_primary"], 30)


if __name__ == "__main__":
    unittest.main()
