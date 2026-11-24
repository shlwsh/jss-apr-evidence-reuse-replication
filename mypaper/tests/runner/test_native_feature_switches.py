"""原生路径开关与证据失效的离线回归。"""
import copy
from pathlib import Path
import tempfile
import unittest

import yaml

from experiments.runner.native_execution import active_config_version, load_config
from experiments.runner.native_pair import validate_pair
from src.evidence_store import EvidenceStore, command_sha256


ROOT = Path(__file__).resolve().parents[3]
ACTIVE_VERSION = active_config_version()


class NativeFeatureTests(unittest.TestCase):
    def test_enabled_arms_differ_only_by_cost_routing(self):
        directory = ROOT / "mypaper/configs/execution"
        b4 = load_config(directory / f"native_b4_evidence_v{ACTIVE_VERSION}.yaml")
        b5 = load_config(directory / f"native_b5_features_v{ACTIVE_VERSION}.yaml")
        b4_f = b4.pop("features")
        b5_f = b5.pop("features")
        self.assertEqual(b4_f["arm"], "B4")
        self.assertFalse(b4_f["cost_router"])
        self.assertEqual(b5_f["arm"], "B5")
        self.assertTrue(b5_f["cost_router"])
        self.assertIn(b5_f["stagnation_control"], {"off", "shadow", "on"})
        for key in ("evidence_check", "supervisor", "probe_execution", "early_submit", "public_reproduction"):
            self.assertEqual(b4_f[key], b5_f[key])
        self.assertEqual(b4, b5)

    def test_all_extensions_can_be_disabled(self):
        directory = ROOT / "mypaper/configs/execution"
        b4 = load_config(directory / f"native_b4_off_v{ACTIVE_VERSION}.yaml")
        b5 = load_config(directory / f"native_b5_off_v{ACTIVE_VERSION}.yaml")
        for config in (b4, b5):
            features = config.pop("features")
            self.assertFalse(any(
                value for key, value in features.items()
                if key not in {"arm", "routing_policy"} and value not in {False, "off", None}))
        self.assertEqual(b4, b5)

    def test_pair_rejects_different_common_generation_configuration(self):
        directory = ROOT / "mypaper/configs/execution"
        b4 = load_config(directory / f"native_b4_evidence_v{ACTIVE_VERSION}.yaml")
        b5 = load_config(directory / f"native_b5_features_v{ACTIVE_VERSION}.yaml")
        validate_pair(b4, b5)
        b5["model"]["temperature"] = 0.5
        with self.assertRaisesRegex(ValueError, "pair_common_configuration_mismatch"):
            validate_pair(b4, b5)

    def test_router_requires_b5_and_evidence(self):
        config = load_config(ROOT / f"mypaper/configs/execution/native_b4_evidence_v{ACTIVE_VERSION}.yaml")
        config["features"]["cost_router"] = True
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cost_router_requires_b5_and_evidence"):
                load_config(path)

    def test_early_submit_requires_b5_routing_and_common_probe_path(self):
        config = load_config(ROOT / f"mypaper/configs/execution/native_b4_evidence_v{ACTIVE_VERSION}.yaml")
        config["features"]["early_submit"] = True
        config["features"]["public_reproduction"] = False
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "early_submit_requires_public_reproduction_and_probe_execution"):
                load_config(path)

    def test_evidence_requires_same_patch_environment_and_base(self):
        argv = ["python", "-m", "compileall", "-q", "src/module.py"]
        record = {"evidence_id": "EV-20261028T000000Z-00001", "task_id": "task",
                  "base_commit": "a" * 40, "h_patch": "b" * 64, "h_env": "c" * 64,
                  "command": argv, "command_sha256": command_sha256(argv), "scope": "package:/testbed",
                  "exit_code": 0, "status": "PASS", "executed_at": "2026-10-28T00:00:00Z",
                  "source": {"kind": "executor_log", "path": "log", "sha256": "d" * 64},
                  "valid_until": {"h_patch": "b" * 64, "h_env": "c" * 64}}
        store = EvidenceStore().add(copy.deepcopy(record))
        def check(h_patch, h_env, base):
            return store.is_reusable(argv, h_patch, h_env, current_base_commit=base, scope="package:/testbed")
        self.assertIsNotNone(check("b" * 64, "c" * 64, "a" * 40))
        self.assertIsNone(check("e" * 64, "c" * 64, "a" * 40))
        self.assertIsNone(check("b" * 64, "e" * 64, "a" * 40))
        self.assertIsNone(check("b" * 64, "c" * 64, "e" * 40))
