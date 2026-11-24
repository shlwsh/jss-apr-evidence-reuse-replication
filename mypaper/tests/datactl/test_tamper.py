"""篡改测试：证明门禁真的会红。

方案 §8 的 W3-4 出口判据要求「篡改测试 5 项」。这里先落地 W1-W2 范围内
可成立的部分——schema / registry / runs 三层的负例。W3 起补 gate 与
provenance 的负例。

设计要点：每个用例都**构造真实违规**并断言退出码为 2，
而不是断言报告里有某个字符串。断言字符串会让「报错文案变了」的
重构悄悄削掉门禁。
"""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

from experiments.tools.datactl import registry_cmd, runs_cmd, schema_cmd
from experiments.tools.datactl.config import load, resolve_under, sha256_file
from experiments.tools.datactl.exitcodes import EXIT_BLOCKED

RUN_ID = "RUN-20261022T120000Z-abc123"


class SchemaTamperTests(unittest.TestCase):
    """schema 层的负例。每个用例用 contextmanager 式清理临时文件。"""

    def setUp(self) -> None:
        self.cfg = load(refresh=True)
        self._touched: list[Path] = []

    def tearDown(self) -> None:
        for path in self._touched:
            if path.exists():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)

    def _write(self, relpath: str, content: str) -> Path:
        path = resolve_under(self.cfg, relpath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        self._touched.append(path)
        return path

    def test_bad_contract_short_hash_is_blocked(self) -> None:
        """哈希不是 64 位 → DQ-SCHEMA-HASH-001。"""
        contract = {
            "schema_version": "2.0",
            "experiment_id": "EXP-TAMPER-DJANGO",
            "purpose": "exploratory",
            "phase": "P0",
            "source": {"git_commit": "a" * 40, "require_clean_tree": False},
            "runtime": {"compose_sha256": "deadbeef", "host_profile": "REF-CPU-LAPTOP",
                        "network_default": "disabled"},
            "images": {"base": {"digest": "sha256:" + "0" * 64}},
            "workload": {"sha256": "b" * 64},
            "derivation": {"sha256": "c" * 64},
            "rule_catalog_sha256": "d" * 64,
            "result_ids": ["RQ0_TAMPER_METRIC"],
            "created_at": "2026-10-22T12:00:00Z",
        }
        self._write("experiments/contracts/EXP-TAMPER-DJANGO.json",
                    json.dumps(contract, ensure_ascii=False))
        report = schema_cmd.run(self.cfg)
        codes = {f.code for f in report.findings}
        self.assertIn("DQ-SCHEMA-HASH-001", codes)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_local_timestamp_is_blocked(self) -> None:
        """非 UTC ISO 8601 秒级 → DQ-SCHEMA-DATE-001。"""
        contract = {
            "schema_version": "2.0",
            "experiment_id": "EXP-TAMPER-DJANGO",
            "purpose": "exploratory",
            "phase": "P0",
            "source": {"git_commit": "a" * 40, "require_clean_tree": False},
            "runtime": {"compose_sha256": "b" * 64, "host_profile": "REF-CPU-LAPTOP",
                        "network_default": "disabled"},
            "images": {"base": {"digest": "sha256:" + "0" * 64}},
            "workload": {"sha256": "c" * 64},
            "derivation": {"sha256": "d" * 64},
            "rule_catalog_sha256": "e" * 64,
            "result_ids": ["RQ0_TAMPER_METRIC"],
            "created_at": "2026-10-22 12:00:00",
        }
        self._write("experiments/contracts/EXP-TAMPER-DJANGO.json",
                    json.dumps(contract, ensure_ascii=False))
        report = schema_cmd.run(self.cfg)
        self.assertIn("DQ-SCHEMA-DATE-001", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_mutable_latest_image_is_blocked(self) -> None:
        """:latest 标签无 digest → schema 不匹配 + 路径检查双拦截。"""
        contract = {
            "schema_version": "2.0",
            "experiment_id": "EXP-TAMPER-DJANGO",
            "purpose": "exploratory",
            "phase": "P0",
            "source": {"git_commit": "a" * 40, "require_clean_tree": False},
            "runtime": {"compose_sha256": "b" * 64, "host_profile": "REF-CPU-LAPTOP",
                        "network_default": "disabled"},
            "images": {"base": {"digest": "latest", "repository": "python:latest"}},
            "workload": {"sha256": "c" * 64},
            "derivation": {"sha256": "d" * 64},
            "rule_catalog_sha256": "e" * 64,
            "result_ids": ["RQ0_TAMPER_METRIC"],
            "created_at": "2026-10-22T12:00:00Z",
        }
        self._write("experiments/contracts/EXP-TAMPER-DJANGO.json",
                    json.dumps(contract, ensure_ascii=False))
        report = schema_cmd.run(self.cfg)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)
        self.assertTrue(report.findings)

    def test_paper_primary_with_clean_tree_false_is_blocked(self) -> None:
        """paper_primary 必须 require_clean_tree=true → 条件 schema 拦截。"""
        contract = {
            "schema_version": "2.0",
            "experiment_id": "EXP-TAMPER-PRIMARY",
            "purpose": "paper_primary",
            "phase": "P2",
            "source": {"git_commit": "a" * 40, "require_clean_tree": False},
            "runtime": {"compose_sha256": "b" * 64, "host_profile": "REF-CPU-LABTOP",
                        "network_default": "disabled"},
            "images": {"base": {"digest": "sha256:" + "0" * 64}},
            "workload": {"sha256": "c" * 64},
            "derivation": {"sha256": "d" * 64},
            "rule_catalog_sha256": "e" * 64,
            "result_ids": ["RQ0_TAMPER_METRIC"],
            "created_at": "2026-10-22T12:00:00Z",
        }
        self._write("experiments/contracts/EXP-TAMPER-PRIMARY.json",
                    json.dumps(contract, ensure_ascii=False))
        report = schema_cmd.run(self.cfg)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)


class RegistryTamperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load(refresh=True)
        self.derived = self.cfg.project_root / "experiments" / "derived"
        self.registry = self.cfg.registry_path
        self.csv = self.cfg.result_master_csv
        self._backup = {
            p: p.read_text(encoding="utf-8") for p in (self.registry, self.csv) if p.is_file()
        }
        self._registry_existed = self.registry.is_file()
        self._csv_existed = self.csv.is_file()
        # 用 addCleanup 而非 tearDown：tearDown 在用例中途异常时仍会执行，
        # 但若上一个进程崩溃残留了夹具文件，会污染后续 registry build。
        # 这里在 setUp 里先清一次，保证每个用例都从「无残留」开始。
        self._fixtures = sorted(self.derived.glob("unit_test_records*.jsonl"))
        for stale in self._fixtures:
            stale.unlink()
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        for stale in sorted(self.derived.glob("unit_test_records*.jsonl")):
            stale.unlink(missing_ok=True)
        for p, content in self._backup.items():
            p.write_text(content, encoding="utf-8")
        if not self._registry_existed and self.registry.exists():
            self.registry.unlink()
        if not self._csv_existed and self.csv.exists():
            self.csv.unlink()

    def _write_derived(self, records: list[dict], name: str = "unit_test_records.jsonl") -> Path:
        self.derived.mkdir(parents=True, exist_ok=True)
        path = self.derived / name
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )
        return path

    def _base_record(self, **overrides) -> dict:
        rec = {
            "schema_version": "2.0",
            "result_id": "RQ2_RESOLVED_RATE_B5",
            "metric_id": "resolved_rate",
            "unit": "ratio",
            "analysis_profile": "proportion",
            "value": 0.5,
            "value_origin": "observed",
            "claim_status": "context_only",
            "claim_status_source": {
                "policy_id": "mypaper-publication-policy",
                "matched_rule_id": "PUB-SUPPORTING-DEFAULT",
                "policy_sha256": "0" * 64,
            },
            "evidence": {
                "run_ids": [],
                "source": {"kind": "derived", "path": "derived/x.jsonl", "sha256": "0" * 64},
                "sha256": "0" * 64,
                "capture_mode": "observed",
                "integrity_status": "verified",
                "claim_verdict": "REPRODUCED",
            },
            "publication": {"usable_in_paper": False},
            "arm": "B5",
            "recorded_at": "2026-10-22T12:00:00Z",
        }
        rec.update(overrides)
        return rec

    def test_main_algorithm_gain_without_b4_is_blocked(self) -> None:
        """DQ-GATE-ARM-001：主算法增益只引 B5 不引 B4 必须阻塞。"""
        self._write_derived([
            self._base_record(),
            self._base_record(
                result_id="RQ3_COST_RATIO_B5_OVER_B4",
                metric_id="cost_ratio_b5_over_b4",
                analysis_profile="descriptive",
                value_origin="derived",
                value=0.7,
                derived_from=["RQ2_RESOLVED_RATE_B5"],
                formula="cost(B5)/cost(B4)",
                main_algorithm_gain=True,
                arm=None,
            ),
        ])
        report = registry_cmd.build(self.cfg, write=False)
        self.assertIn("DQ-GATE-ARM-001", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_primary_without_stats_is_blocked(self) -> None:
        """DQ-GATE-POLICY-004：primary 缺统计量必须阻塞。"""
        self._write_derived([self._base_record(claim_status="primary")])
        report = registry_cmd.build(self.cfg, write=False)
        self.assertIn("DQ-GATE-POLICY-004", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_missing_run_bundle_is_blocked(self) -> None:
        """DQ-GATE-RUN-001：引用的 RUN 不存在必须阻塞。"""
        self._write_derived([
            self._base_record(evidence={
                "run_ids": [RUN_ID],
                "source": {"kind": "derived", "path": "derived/x.jsonl", "sha256": "0" * 64},
                "sha256": "0" * 64,
                "capture_mode": "observed",
                "integrity_status": "verified",
                "claim_verdict": "REPRODUCED",
            }),
        ])
        report = registry_cmd.build(self.cfg, write=False)
        self.assertIn("DQ-GATE-RUN-001", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_conflicting_values_are_blocked_not_overwritten(self) -> None:
        """DQ-REG-CONFLICT-001：同 id 数值冲突保留所有来源并阻塞。"""
        self._write_derived([self._base_record()])
        self._write_derived(
            [self._base_record(value=0.9)], name="unit_test_records_b.jsonl"
        )
        report = registry_cmd.build(self.cfg, write=False)
        self.assertIn("DQ-REG-CONFLICT-001", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)


class RunsTamperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load(refresh=True)
        self.bundle = self.cfg.runs_dir / RUN_ID

    def tearDown(self) -> None:
        if self.bundle.exists():
            shutil.rmtree(self.bundle)

    def _make_bundle(self) -> None:
        (self.bundle / "raw").mkdir(parents=True, exist_ok=True)
        raw_file = self.bundle / "raw" / "events.jsonl"
        raw_file.write_text('{"a":1}\n', encoding="utf-8")
        contract = {"schema_version": "2.0", "experiment_id": "EXP-TAMPER-DJANGO"}
        (self.bundle / "contract.json").write_text(
            json.dumps(contract), encoding="utf-8"
        )
        raw_digest = sha256_file(raw_file)
        (self.bundle / "checksums.sha256").write_text(
            f"{raw_digest}  raw/events.jsonl\n", encoding="utf-8"
        )
        (self.bundle / "run_manifest.json").write_text(
            json.dumps({
                "schema_version": "2.0",
                "run_id": RUN_ID,
                "experiment_id": "EXP-TAMPER-DJANGO",
                "contract_sha256": sha256_file(self.bundle / "contract.json"),
                "created_at": "2026-10-22T12:00:00Z",
                "files": [{"path": "raw/events.jsonl", "sha256": raw_digest,
                           "size_bytes": 8, "role": "raw", "immutable": True}],
                "checksums_sha256": sha256_file(self.bundle / "checksums.sha256"),
            }),
            encoding="utf-8",
        )

    def test_missing_contract_blocks(self) -> None:
        self._make_bundle()
        report = runs_cmd.run(self.cfg)
        self.assertIn("DQ-RUN-CONFIG-002", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_modified_raw_file_blocks(self) -> None:
        """篡改 raw/ → DQ-RUN-002。"""
        self._make_bundle()
        (self.bundle / "raw" / "events.jsonl").write_text('{"a":2}\n', encoding="utf-8")
        report = runs_cmd.run(self.cfg)
        self.assertIn("DQ-RUN-002", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_manifest_referencing_verdict_blocks(self) -> None:
        """循环引用检查：manifest 不得引用 reproduce_verdict.json。"""
        self._make_bundle()
        manifest_path = self.bundle / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"].append({
            "path": "reproduce_verdict.json", "sha256": "0" * 64,
            "size_bytes": 1, "role": "derived",
        })
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        report = runs_cmd.run(self.cfg)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)


class FixtureHygieneTests(unittest.TestCase):
    """回归测试：夹具残留曾污染 registry build。

    历史缺陷：测试在断言失败前抛异常时，``experiments/derived/`` 下会残留
    ``unit_test_records*.jsonl``。随后的 ``datactl all`` 会把这些残留当成
    真实派生数据，使 ``registry build`` 从 PASS 变 BLOCK——
    排查方向被完全带偏。
    """

    def setUp(self) -> None:
        self.cfg = load(refresh=True)
        self.derived = self.cfg.project_root / "experiments" / "derived"

    def test_no_fixture_leftovers_after_full_suite(self) -> None:
        leftovers = sorted(self.derived.glob("unit_test_records*.jsonl"))
        self.assertEqual(
            leftovers, [],
            f"测试夹具残留：{[p.name for p in leftovers]}；"
            f"它们会被 registry build 当作真实派生数据",
        )

    def test_registry_build_ignores_nothing_silently(self) -> None:
        """derived 目录下的每个 jsonl 都必须被实际读取（不留未消费输入）。

        该断言必须在「有真实派生数据」与「derived 为空」两种状态下都成立：
        derived 目录在本仓库中已存放真实 P0 产物，硬编码「目录为空」
        会让本测试随数据落地而失效；反过来只测非空态又会漏掉
        「空转 PASS 不构成证据」这条判据。故按目录实际内容分支断言。
        """
        inputs = sorted(self.derived.glob("*.jsonl"))
        report = registry_cmd.build(self.cfg, write=False)
        empty_advisories = [
            a.code for a in report.advisories if a.code == "DQ-REG-EMPTY-001"
        ]

        if inputs:
            # 有输入时不得报「空」告警，且每条输入都必须被读进来。
            self.assertEqual(
                empty_advisories, [],
                "derived 非空却报 DQ-REG-EMPTY-001，告警语义与实际输入矛盾",
            )
            self.assertEqual(
                report.stats.get("records"), len(inputs),
                "derived 下每个 jsonl 都必须被消费，不得静默跳过",
            )
        else:
            self.assertEqual(
                empty_advisories, ["DQ-REG-EMPTY-001"],
                "derived 为空时应给出显式告警，而不是空转 PASS",
            )


class ClaimStatusEngineTests(unittest.TestCase):
    """policy 引擎的行为测试：claim_status 只能算，不能编。"""

    def setUp(self) -> None:
        self.cfg = load(refresh=True)

    def _compute(self, **ctx):
        base = {
            "integrity_status": "verified",
            "capture_mode": "observed",
            "run_kind": "observed",
            "tier": "paper_primary",
            "claim_verdict": "REPRODUCED",
            "stats_missing": False,
            "conflict": False,
            "value_origin": "observed",
        }
        base.update(ctx)
        return registry_cmd.compute_claim_status(self.cfg, base)

    def test_primary_requires_full_evidence(self) -> None:
        self.assertEqual(self._compute()["claim_status"], "primary")

    def test_simulated_caps_at_context_only(self) -> None:
        self.assertEqual(self._compute(run_kind="simulated")["claim_status"], "context_only")

    def test_reconstructed_caps_at_supporting(self) -> None:
        self.assertEqual(
            self._compute(capture_mode="reconstructed")["claim_status"], "supporting"
        )

    def test_conflict_forces_blocked(self) -> None:
        self.assertEqual(self._compute(conflict=True)["claim_status"], "blocked")

    def test_eval_leak_forces_blocked(self) -> None:
        self.assertEqual(
            self._compute(y_source="runtime_own_result")["claim_status"], "blocked"
        )

    def test_inferred_is_context_only(self) -> None:
        self.assertEqual(self._compute(value_origin="inferred")["claim_status"], "context_only")

    def test_no_catch_all_primary(self) -> None:
        """任何未列举的组合都不得落到 primary。"""
        result = self._compute(tier="unknown_tier")
        self.assertNotEqual(result["claim_status"], "primary")


if __name__ == "__main__":
    unittest.main()