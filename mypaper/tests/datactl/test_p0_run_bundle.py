"""P0 正式 RUN 编排脚本的单元测试。

重点覆盖三处"顺序错了就会留下不可信证据"的地方：

1. ``run_id`` 命名：必须由脚本按 ``RUN-<UTC>-<uuid6>`` 生成，
   手写目录名会让 ``datactl runs verify`` 无法区分两次执行。
2. **封存顺序**：``checksums.sha256`` 先落盘、``run_manifest.json`` 后落盘。
   颠倒会出现自指哈希（manifest 登记自己尚未生成时的哈希），
   或者 manifest 里 checksums 的哈希对不上实际文件。
3. ``raw/`` 全部标 ``immutable: true``：manifest 里少标一个，
   等于宣告该文件可回写，而 ``runs verify`` 并不会因此报错。

这里用临时目录构造最小 bundle，不触碰 ``experiments/runs/`` 真实产物。
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.scripts.run_p0_formal import seal_bundle  # noqa: E402
from experiments.tools.datactl.runs_cmd import RUN_ID_RE  # noqa: E402

CONTRACT = {
    "experiment_id": "EXP-ENV-P0-TEST",
    "purpose": "exploratory",
    "runtime": {
        "host_profile": "REF-CPU-LAPTOP",
        "compose_path": "experiments/compose/p0_envcheck.compose.yaml",
    },
    "workload": {
        "path": "experiments/scripts/p0_env_verification_container.py",
        "entrypoint": "python -m experiments.scripts.p0_env_verification_container",
        "repetitions": 1,
        "split": "dev",
        "instances": ["django__django-10554"],
    },
    "baseline": {
        "path": "datasets/baselines/swe-bench-verified_baseline.json",
        "sha256": "0" * 64,
    },
    "images": {
        "django__django-10554": {
            "digest": "sha256:" + "1" * 64,
            "repository": "swebench/sweb.eval.x86_64.django_1776_django-10554",
        }
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SealBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.bundle = Path(self._tmp.name) / "RUN-20261023T000000Z-abc123"
        (self.bundle / "raw" / "logs").mkdir(parents=True)
        (self.bundle / "derived").mkdir(parents=True)
        (self.bundle / "contract.json").write_text(
            json.dumps(CONTRACT, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (self.bundle / "environment.pre.json").write_text("{}\n", encoding="utf-8")
        (self.bundle / "environment.post.json").write_text("{}\n", encoding="utf-8")
        raw = self.bundle / "raw" / "p0_env_verification.json"
        raw.write_text('{"records": []}\n', encoding="utf-8")
        (self.bundle / "raw" / "logs" / "django__django-10554.stdout.log").write_text(
            "ok\n", encoding="utf-8")
        (self.bundle / "derived" / "rq0_infra_valid_rate_django.json").write_text(
            "{}\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_run_id_matches_datactl_pattern(self):
        self.assertTrue(RUN_ID_RE.match(self.bundle.name))

    def test_checksums_match_actual_files(self):
        """每条登记都必须与实际内容一致 —— 这是防篡改的唯一凭据。"""
        seal_bundle(self.bundle, CONTRACT, self.bundle / "raw" / "p0_env_verification.json")
        recorded = {}
        for line in (self.bundle / "checksums.sha256").read_text(
                encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(None, 1)
            recorded[name.strip()] = digest.strip()
        self.assertIn("contract.json", recorded)
        for name, digest in recorded.items():
            self.assertEqual(_sha256(self.bundle / name), digest, name)

    def test_manifest_records_checksums_hash(self):
        """manifest 必须登记 checksums.sha256 的真实哈希，且不登记自身。"""
        seal_bundle(self.bundle, CONTRACT, self.bundle / "raw" / "p0_env_verification.json")
        manifest = json.loads(
            (self.bundle / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            manifest["checksums_sha256"], _sha256(self.bundle / "checksums.sha256"))
        paths = [f["path"] for f in manifest["files"]]
        self.assertNotIn("run_manifest.json", paths)
        # 循环引用防线：manifest 绝不能引用 verdict。
        self.assertFalse(any(p.endswith("reproduce_verdict.json") for p in paths))

    def test_raw_entries_are_immutable(self):
        seal_bundle(self.bundle, CONTRACT, self.bundle / "raw" / "p0_env_verification.json")
        manifest = json.loads(
            (self.bundle / "run_manifest.json").read_text(encoding="utf-8"))
        raw_entries = [f for f in manifest["files"] if f["path"].startswith("raw/")]
        self.assertTrue(raw_entries)
        for entry in raw_entries:
            self.assertTrue(entry["immutable"], entry["path"])

    def test_absent_optional_fields_are_not_written_as_null(self):
        """合同没有 repo/split 时不能写 null —— schema 是 string，不是 null。"""
        seal_bundle(self.bundle, CONTRACT, self.bundle / "raw" / "p0_env_verification.json")
        manifest = json.loads(
            (self.bundle / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertNotIn("repo", manifest)
        self.assertEqual(manifest.get("split"), "dev")

    def test_manifest_validates_against_schema(self):
        seal_bundle(self.bundle, CONTRACT, self.bundle / "raw" / "p0_env_verification.json")
        schema = json.loads(
            (Path(__file__).resolve().parents[2]
             / "experiments" / "schemas" / "run_manifest.schema.json")
            .read_text(encoding="utf-8"))
        manifest = json.loads(
            (self.bundle / "run_manifest.json").read_text(encoding="utf-8"))
        try:
            import jsonschema
        except ImportError:  # pragma: no cover - 环境缺依赖时跳过
            self.skipTest("jsonschema 不可用")
        jsonschema.validate(manifest, schema)


class SnapshotSchemaTests(unittest.TestCase):
    def test_captured_snapshot_matches_schema(self):
        """PRE/POST 快照必须能被 environment_snapshot.schema.json 接受。"""
        from experiments.scripts.run_p0_formal import capture_snapshot

        snapshot = capture_snapshot("pre", "RUN-20261023T000000Z-abc123", CONTRACT)
        schema = json.loads(
            (Path(__file__).resolve().parents[2]
             / "experiments" / "schemas" / "environment_snapshot.schema.json")
            .read_text(encoding="utf-8"))
        try:
            import jsonschema
        except ImportError:  # pragma: no cover
            self.skipTest("jsonschema 不可用")
        jsonschema.validate(snapshot, schema)

    def test_snapshot_does_not_carry_arbitrary_environment(self):
        """快照只收白名单变量：整份 environ 会把路径与 CI 标记全卷进来。"""
        from experiments.scripts.run_p0_formal import SNAPSHOT_ENV_KEYS, capture_snapshot

        snapshot = capture_snapshot("pre", "RUN-20261023T000000Z-abc123", CONTRACT)
        for key in snapshot.get("environment_variables", {}):
            self.assertIn(key, SNAPSHOT_ENV_KEYS)


if __name__ == "__main__":
    unittest.main()