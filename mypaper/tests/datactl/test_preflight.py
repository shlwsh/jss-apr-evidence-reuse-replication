"""preflight 门禁的负例测试。

W3-4 出口判据要求「篡改测试 5 项」。``test_tamper.py`` 已覆盖 schema /
registry / runs 三层；本文件补上 preflight 层，重点验证三条「门禁真的会红」
的语义：

1. **哈希必须与文件内容相符**，不只是「字段存在」。这��� G1 从形式检查
   升级为实质核对之后，最容易退化的点。
2. **占位哈希必须被拒**。全零 compose_sha256 能通过 ``^[0-9a-f]{64}$``，
   若不额外拦截，P0 未建 compose 时会拿到一份「全绿」的假合同。
3. **draft → frozen 必须重新强校验**。生命周期分流是有豁免的，
   豁免不能变成永久逃逸通道。

设计要点：每个用例断言**退出码**，不只断言报告里出现某个字符串。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.tools.datactl import preflight_cmd, schema_cmd
from experiments.tools.datactl.config import load, resolve_under, sha256_file
from experiments.tools.datactl.exitcodes import EXIT_BLOCKED, EXIT_OK

# 现行生效合同：workload 加入 --parallel 后由 V9 承接，此前 V8 随之作废。
# 锚点必须指向当前生效合同 —— 断言「哈希与文件相符」只有对着真实
# 生效的那份才有意义；对着已作废的合同断言，会在代码改动后一直红，
# 久而久之被当成「测试坏了」而顺手改断言（台账 C-1 的教训）。
REAL_CONTRACT = "experiments/contracts/EXP-ENV-P0-DJANGO-V9.json"
SUPERSEDED_CONTRACT = "experiments/contracts/EXP-ENV-P0-DJANGO-V8.json"


class PreflightGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load(refresh=True)
        self._restore: dict[Path, bytes] = {}

    def tearDown(self) -> None:
        for path, blob in self._restore.items():
            path.write_bytes(blob)
        self._restore.clear()

    def _patch_contract(self, mutate) -> None:
        """就地改现行 P0 合同，tearDown 还原。"""
        path = self.cfg.project_root / REAL_CONTRACT
        self._restore[path] = path.read_bytes()
        doc = json.loads(path.read_text(encoding="utf-8"))
        mutate(doc)
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    def test_real_p0_contract_gates_are_individually_evaluable(self) -> None:
        """P0 draft 合同可诊断，但 G0 必须拒绝将其用于执行。"""
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G0,G2,G4,G5")
        codes = {f.code for f in report.findings}
        self.assertIn("REPRO-G0-005", codes)
        self.assertIn("REPRO-G0-003", codes)
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_diagnostic_mode_allows_draft_inspection_but_execution_mode_blocks(self) -> None:
        diagnostic = preflight_cmd.run(
            self.cfg, contract=REAL_CONTRACT, gates="G0", execution=False)
        execution = preflight_cmd.run(
            self.cfg, contract=REAL_CONTRACT, gates="G0", execution=True)
        self.assertIn("REPRO-G0-005", {a.code for a in diagnostic.advisories})
        self.assertNotIn("REPRO-G0-005", {f.code for f in diagnostic.findings})
        self.assertIn("REPRO-G0-005", {f.code for f in execution.findings})

    def test_unknown_lifecycle_is_always_blocked(self) -> None:
        self._patch_contract(lambda d: d.update(lifecycle="unknown"))
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G0")
        self.assertIn("REPRO-G0-005", {f.code for f in report.findings})

    def test_authorization_scope_requires_exact_experiment_phase_source_and_hash(self) -> None:
        contract = {
            "experiment_id": "EXP-P1-DJANGO-B1",
            "phase": "P1",
            "arm": "B1",
            "source": {"git_commit": "a" * 40},
        }
        grant = {
            "granted": True,
            "scope": {
                "experiment_id": "EXP-P1-DJANGO-B1",
                "phase": "P1",
                "arm": "B1",
                "source_git_commit": "a" * 40,
                "contract_sha256": "b" * 64,
                "tier": "paper_supporting",
            },
        }
        self.assertEqual(preflight_cmd._scope_mismatches(
            grant, contract, "b" * 64, "paper_supporting"), [])
        for key, value in (("experiment_id", "EXP-P0-DJANGO"), ("phase", "P0"),
                           ("arm", "B4"),
                           ("source_git_commit", "c" * 40), ("contract_sha256", "d" * 64),
                           ("tier", "exploratory")):
            with self.subTest(key=key):
                changed = {**grant, "scope": {**grant["scope"], key: value}}
                self.assertTrue(preflight_cmd._scope_mismatches(
                    changed, contract, "b" * 64, "paper_supporting"))

    def test_expired_or_invalid_authorization_expiry_is_blocked(self) -> None:
        self.assertTrue(preflight_cmd._authorization_expired(
            {"expires_at": "2000-01-01T00:00:00Z"}, {}))
        self.assertTrue(preflight_cmd._authorization_expired(
            {"expires_at": "not-a-date"}, {}))
        self.assertFalse(preflight_cmd._authorization_expired(
            {"expires_at": "2999-01-01T00:00:00Z"}, {}))

    def test_dirty_tree_blocks_exploratory_even_when_contract_disables_clean_requirement(self) -> None:
        self._patch_contract(lambda d: d["source"].update(require_clean_tree=False))
        answers = iter([(0, "a" * 40), (0, " M mypaper/experiments/runner/evaluator.py")])
        with patch.object(preflight_cmd, "_git", side_effect=lambda *_: next(answers)):
            report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G0")
        self.assertIn("REPRO-G0-002", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_workload_hash_mismatch_is_blocked(self) -> None:
        """workload.sha256 与文件内容不符 → REPRO-G1-002 阻塞。"""
        self._patch_contract(lambda d: d["workload"].update(sha256="f" * 64))
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G1")
        self.assertIn("REPRO-G1-002", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_compose_hash_mismatch_is_blocked(self) -> None:
        """compose_sha256 与文件内容不符 → REPRO-G1-001 阻塞。"""
        self._patch_contract(lambda d: d["runtime"].update(compose_sha256="a" * 64))
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G1")
        self.assertIn("REPRO-G1-001", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_placeholder_zero_compose_hash_is_blocked(self) -> None:
        """全零占位哈希虽符合 64 hex 正则，但必须被拒。"""
        self._patch_contract(
            lambda d: d["runtime"].update(compose_sha256="0" * 64)
        )
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G1")
        self.assertIn("REPRO-G1-001", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_missing_workload_path_is_blocked(self) -> None:
        """workload.path 指向不存在的文件 → REPRO-G1-002 阻塞。"""
        self._patch_contract(
            lambda d: d["workload"].update(path="experiments/scripts/__nope__.py")
        )
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G1")
        self.assertIn("REPRO-G1-002", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_rule_catalog_hash_mismatch_is_blocked(self) -> None:
        """rule_catalog_sha256 与 rules/*.yaml 实际合并哈希不符 → 阻塞。"""
        self._patch_contract(
            lambda d: d.update(rule_catalog_sha256="b" * 64)
        )
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G1")
        self.assertIn("DQ-GATE-RULECAT-001", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_empty_images_is_blocked(self) -> None:
        """images 为空 → REPRO-G1-004 阻塞。

        这里**主动清空** images 再验证，而不是依赖真实合同恰好还没解析
        digest —— 真实合同一旦解析完成，依赖其瞬时状态的断言会变成
        假绿或假红，门禁语义反而丢了。
        """
        self._patch_contract(lambda d: d.update(images={}))
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G1")
        self.assertIn("REPRO-G1-004", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_workload_instance_without_image_digest_is_blocked(self) -> None:
        """仅校验已声明镜像会漏过 workload 中未绑定镜像的实例。"""
        def remove_one_image(doc: dict) -> None:
            instance_id = doc["workload"]["instances"][0]
            del doc["images"][instance_id]

        self._patch_contract(remove_one_image)
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G1")
        self.assertIn("REPRO-G1-004", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_image_for_non_workload_instance_is_blocked(self) -> None:
        """额外镜像映射可能掩盖错误 cohort，也必须被拒绝。"""
        def add_extra_image(doc: dict) -> None:
            existing = next(iter(doc["images"].values()))
            doc["images"]["django__django-999999"] = dict(existing)

        self._patch_contract(add_extra_image)
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G1")
        self.assertIn("REPRO-G1-004", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_split_violation_is_blocked(self) -> None:
        """D1 层不允许 final 划分；把 split 改成 final 必须被 G5 拦下。"""
        self._patch_contract(lambda d: d["workload"].update(split="final"))
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G5")
        self.assertIn("REPRO-G5-003", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_instance_not_in_manifest_is_blocked(self) -> None:
        """引用冻结清单之外的 instance → REPRO-G5-001 阻塞。"""
        self._patch_contract(
            lambda d: d["workload"]["instances"].append("django__django-999999")
        )
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G5")
        self.assertIn("REPRO-G5-001", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_p1_instance_without_valid_p0_evidence_is_blocked(self) -> None:
        """P1+ 必须消费 P0 已核验的数据实例；P0 自身仍可建立该证据。"""
        def make_primary(doc: dict) -> None:
            doc.update(phase="P1", purpose="paper_primary", arm="B5")

        self._patch_contract(make_primary)
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G5")
        self.assertIn("DQ-GATE-DATASET-INFRA-001", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)

    def test_p0_contract_can_provision_pending_instances(self) -> None:
        """P0 的职责是核验基础环境，不能要求运行前已存在 P0 通过记录。"""
        report = preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G5")
        codes = {f.code for f in report.findings}
        self.assertNotIn("DQ-GATE-DATASET-INFRA-001", codes)

    def test_unknown_gate_is_usage_error(self) -> None:
        """未知门禁代号必须是用法错误，而不是静默跳过。"""
        with self.assertRaises(Exception) as ctx:
            preflight_cmd.run(self.cfg, contract=REAL_CONTRACT, gates="G9")
        self.assertIn("G9", str(ctx.exception))


class ContractLifecycleTests(unittest.TestCase):
    """draft 豁免必须是有期限的，不是永久逃逸通道。"""

    def setUp(self) -> None:
        self.cfg = load(refresh=True)
        self._restore: dict[Path, bytes] = {}

    def tearDown(self) -> None:
        for path, blob in self._restore.items():
            path.write_bytes(blob)
        self._restore.clear()

    def _set_lifecycle(self, value: str, *, clear_images: bool = False) -> None:
        path = self.cfg.project_root / REAL_CONTRACT
        self._restore[path] = path.read_bytes()
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["lifecycle"] = value
        if clear_images:
            doc["images"] = {}
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    def test_draft_contract_is_reported_but_not_blocking(self) -> None:
        """draft：不阻塞，但必须在 advisories 里显式出现，不能悄悄消失。"""
        self._set_lifecycle("draft")
        report = schema_cmd.run(self.cfg)
        self.assertEqual(report.exit_code, EXIT_OK)
        self.assertIn(
            "DQ-SCHEMA-CONTRACT-DRAFT", {a.code for a in report.advisories}
        )

    def test_frozen_contract_with_empty_images_is_blocked(self) -> None:
        """冻结即恢复强校验：images 为空必须重新阻塞。

        同样主动清空 images：契约「已冻结」不等于「images 一定非空」，
        空 images 必须被 schema 的 minProperties 拦下。
        """
        self._set_lifecycle("frozen", clear_images=True)
        report = schema_cmd.run(self.cfg)
        self.assertIn("DQ-SCHEMA-002", {f.code for f in report.findings})
        self.assertEqual(report.exit_code, EXIT_BLOCKED)


class SupersededContractTests(unittest.TestCase):
    """作废的合同必须留档，不能靠删除来「让门禁转绿」。"""

    def setUp(self) -> None:
        self.cfg = load(refresh=True)

    def test_superseded_contract_is_retained_and_marked(self) -> None:
        path = self.cfg.project_root / SUPERSEDED_CONTRACT
        self.assertTrue(path.is_file(), "被取代的合同不得删除")
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(doc.get("lifecycle"), "superseded")

    def test_current_contract_is_not_superseded(self) -> None:
        path = self.cfg.project_root / REAL_CONTRACT
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotEqual(doc.get("lifecycle"), "superseded")


class ComposeFileTests(unittest.TestCase):
    """compose 文件本身不得含可变 tag 或默认可用值。"""

    def setUp(self) -> None:
        self.cfg = load(refresh=True)

    def test_compose_has_no_mutable_tag(self) -> None:
        """实际生效的 image 值不得是 :latest 等可变 tag。

        只检查解析后的值，不做文本 grep——注释里出现「禁止使用 :latest」
        是在陈述规则，不是在使用可变 tag。文本 grep 会把这类说明误判为违规。
        """
        import yaml

        compose = self.cfg.project_root / "experiments/compose/p0_envcheck.compose.yaml"
        doc = yaml.safe_load(compose.read_text(encoding="utf-8"))
        for name, svc in (doc.get("services") or {}).items():
            image = str(svc.get("image", ""))
            self.assertTrue(image, f"service {name} 未声明 image")
            self.assertNotIn(":latest", image, f"service {name} 使用了可变 tag")
            # 镜像必须是 digest 引用，或强制注入的变量（: 语法带 ? 表示必填）
            self.assertTrue(
                "@sha256:" in image or "${" in image,
                f"service {name} 的 image 既非 digest 引用也非强制注入：{image}",
            )

    def test_compose_hash_matches_contract(self) -> None:
        contract = json.loads(
            (self.cfg.project_root / REAL_CONTRACT).read_text(encoding="utf-8")
        )
        compose = resolve_under(self.cfg, contract["runtime"]["compose_path"])
        self.assertEqual(contract["runtime"]["compose_sha256"], sha256_file(compose))

    def test_workload_and_derivation_hashes_match_files(self) -> None:
        """合同声明的 workload / derivation 哈希必须与真实文件一致。"""
        contract = json.loads(
            (self.cfg.project_root / REAL_CONTRACT).read_text(encoding="utf-8")
        )
        for section in ("workload", "derivation"):
            target = resolve_under(self.cfg, contract[section]["path"])
            self.assertTrue(target.is_file(), f"{section}.path 不存在")
            self.assertEqual(
                contract[section]["sha256"],
                sha256_file(target),
                f"{section}.sha256 与文件内容不符",
            )
        # workload 与 derivation 不得指向同一个文件——那说明派生层没独立
        self.assertNotEqual(
            contract["workload"]["path"], contract["derivation"]["path"]
        )


if __name__ == "__main__":
    unittest.main()
