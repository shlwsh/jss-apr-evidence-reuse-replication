"""EES（可执行证据存储）与四值谓词的单测。

对应方案 §4.2 的两条硬约束：

* **I2**：证据的 ``h_patch`` 与当前 ``patch_hash`` 不一致时，
  该证据不得支持新的候选提交；
* **I6**：证据复用必须同时满足 ``command_sha256`` / ``h_patch`` /
  ``h_env`` 三者相等。

以及 §4.2 的四值谓词约束：**UNKNOWN 与 CONFLICT 一律不得当作 TRUE**。

这些用例是 ``DQ-GATE-EVID-001`` 与 ``DQ-GATE-CONFLICT-001`` 的**前置**
验证——门禁在 RUN 落地后检查结果，运行时必须在 RUN 开始前就拒绝
不合规的证据。
"""

from __future__ import annotations

import unittest
from typing import Any

from src.evidence_store import (
    EvidenceStore,
    build_evidence,
    command_sha256,
    next_evidence_id,
    scope_of,
)
from src.rule_engine import CONFLICT, FALSE, TRUE, UNKNOWN, evaluate_predicate

PATCH_A = "a" * 64
PATCH_B = "b" * 64
ENV_A = "e" * 64
ENV_B = "f" * 64
BASE_COMMIT = "0" * 40
TASK_ID = "django__django-10554"


def make_evidence(
    *,
    evidence_id: str = "EV-20260728T101530Z-00071",
    status: str = "PASS",
    h_patch: str = PATCH_A,
    h_env: str = ENV_A,
    scope: str = "module:tests.x",
    exit_code: int = 0,
    command: tuple[str, ...] = ("python", "-m", "pytest", "tests/x.py::TestY"),
    source_kind: str = "executor_log",
    valid_until: dict[str, str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return build_evidence(
        evidence_id=evidence_id,
        task_id=TASK_ID,
        base_commit=BASE_COMMIT,
        h_patch=h_patch,
        h_env=h_env,
        command=list(command),
        scope=scope,
        exit_code=exit_code,
        status=status,
        executed_at="2026-07-28T10:15:30Z",
        source={"kind": source_kind, "path": "raw/logs/tool.log", "sha256": "9" * 64},
        valid_until=valid_until or {"h_patch": h_patch, "h_env": h_env},
        **kwargs,
    )


class BuildEvidenceTests(unittest.TestCase):
    """证据构造层的三条业务规则。"""

    def test_nonzero_exit_cannot_be_pass(self) -> None:
        with self.assertRaises(ValueError):
            make_evidence(status="PASS", exit_code=1)

    def test_zero_collected_pass_is_downgraded_to_collect_fail(self) -> None:
        """退出码 0 但零收集：不得记 PASS（R05 / I5）。"""
        rec = make_evidence(status="PASS", exit_code=0, tests_collected=0, tests_passed=0)
        self.assertEqual(rec["status"], "COLLECT_FAIL")

    def test_command_hash_is_normalized(self) -> None:
        a = command_sha256(["python", "-m", "pytest", "tests/x.py"])
        b = command_sha256(["  python ", "-m", "pytest", "tests/x.py  "])
        self.assertEqual(a, b)

    def test_command_hash_separates_by_nul(self) -> None:
        """参数值内含空格时不得与拆成两个参数撞哈希。"""
        self.assertNotEqual(
            command_sha256(["a b"]), command_sha256(["a", "b"])
        )

    def test_empty_command_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            command_sha256([])

    def test_scope_of_test_path(self) -> None:
        self.assertEqual(scope_of("tests/test_foo.py"), "file:tests/test_foo.py")

    def test_scope_of_module_path(self) -> None:
        self.assertEqual(scope_of("django/db/models.py"), "module:django.db.models")

    def test_next_evidence_id_increments_within_second(self) -> None:
        from datetime import datetime, timezone

        now = datetime(2026, 7, 28, 10, 15, 30, tzinfo=timezone.utc)
        first = next_evidence_id([], now=now)
        second = next_evidence_id([first], now=now)
        self.assertEqual(first, "EV-20260728T101530Z-00000")
        self.assertEqual(second, "EV-20260728T101530Z-00001")


class EvidenceStoreTests(unittest.TestCase):
    """append-only 存储：只追加、不改写、不重复。"""

    def test_add_returns_new_store_and_does_not_mutate(self) -> None:
        store = EvidenceStore()
        new = store.add(make_evidence())
        self.assertEqual(len(store.records), 0)
        self.assertEqual(len(new.records), 1)

    def test_duplicate_evidence_id_is_rejected(self) -> None:
        store = EvidenceStore().add(make_evidence())
        with self.assertRaises(ValueError):
            store.add(make_evidence())

    def test_model_narration_source_is_rejected(self) -> None:
        """schema 的 source.kind 不接受 model_narration，存储层同样拒绝。"""
        store = EvidenceStore()
        with self.assertRaises(ValueError):
            store.add(make_evidence(source_kind="model_narration"))

    def test_missing_field_is_rejected(self) -> None:
        rec = make_evidence()
        rec.pop("h_env")
        with self.assertRaises(ValueError):
            EvidenceStore().add(rec)

    def test_illegal_evidence_id_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvidenceStore().add(make_evidence(evidence_id="EV-bad"))

    def test_write_and_load_roundtrip(self) -> None:
        import tempfile
        from pathlib import Path

        store = EvidenceStore().add(make_evidence())
        with tempfile.TemporaryDirectory() as tmp:
            path = store.write(Path(tmp) / "evidence.jsonl")
            loaded = EvidenceStore.load(path)
        self.assertEqual(len(loaded.records), 1)
        self.assertEqual(loaded.records[0]["evidence_id"], store.records[0]["evidence_id"])


class ReuseTests(unittest.TestCase):
    """R07 / I6：复用的三个必要条件。"""

    def setUp(self) -> None:
        self.store = EvidenceStore().add(make_evidence())
        self.command = ["python", "-m", "pytest", "tests/x.py::TestY"]

    def test_reusable_when_all_three_match(self) -> None:
        rec = self.store.is_reusable(self.command, PATCH_A, ENV_A)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["evidence_id"], "EV-20260728T101530Z-00071")

    def test_not_reusable_when_patch_changed(self) -> None:
        self.assertIsNone(self.store.is_reusable(self.command, PATCH_B, ENV_A))

    def test_not_reusable_when_env_changed(self) -> None:
        self.assertIsNone(self.store.is_reusable(self.command, PATCH_A, ENV_B))

    def test_not_reusable_when_command_changed(self) -> None:
        self.assertIsNone(
            self.store.is_reusable(["python", "-m", "pytest", "tests/other.py"], PATCH_A, ENV_A)
        )

    def test_failed_evidence_is_not_reusable(self) -> None:
        store = EvidenceStore().add(
            make_evidence(status="ASSERT_FAIL", exit_code=1)
        )
        self.assertIsNone(store.is_reusable(self.command, PATCH_A, ENV_A))


class StaleEvidenceTests(unittest.TestCase):
    """R03 / I2：补丁或环境变化导致证据失效。"""

    def test_patch_change_marks_evidence_stale(self) -> None:
        store = EvidenceStore().add(make_evidence())
        stale = store.stale_evidence(PATCH_B, ENV_A)
        self.assertEqual(len(stale), 1)

    def test_env_change_marks_evidence_stale(self) -> None:
        store = EvidenceStore().add(make_evidence())
        self.assertEqual(len(store.stale_evidence(PATCH_A, ENV_B)), 1)

    def test_unchanged_environment_keeps_evidence_valid(self) -> None:
        store = EvidenceStore().add(make_evidence())
        self.assertEqual(store.stale_evidence(PATCH_A, ENV_A), [])

    def test_stale_evidence_is_not_deleted_but_flagged(self) -> None:
        """旧证据不删除——删掉会毁掉「曾验证过什么」的审计链。"""
        store = EvidenceStore().add(make_evidence())
        store.stale_evidence(PATCH_B, ENV_A)
        self.assertEqual(len(store.records), 1)


class ConflictTests(unittest.TestCase):
    """同一 scope 下 PASS 与 ASSERT_FAIL 并存 → CONFLICT。"""

    def test_conflict_detected_in_same_scope(self) -> None:
        store = EvidenceStore().extend(
            [
                make_evidence(evidence_id="EV-20260728T101530Z-00071", status="PASS"),
                make_evidence(
                    evidence_id="EV-20260728T101530Z-00072",
                    status="ASSERT_FAIL",
                    exit_code=1,
                ),
            ]
        )
        self.assertTrue(store.has_conflict())
        self.assertTrue(store.has_conflict(scope="module:tests.x"))

    def test_no_conflict_across_different_scopes(self) -> None:
        store = EvidenceStore().extend(
            [
                make_evidence(evidence_id="EV-20260728T101530Z-00071", status="PASS"),
                make_evidence(
                    evidence_id="EV-20260728T101530Z-00072",
                    status="ASSERT_FAIL",
                    exit_code=1,
                    scope="module:tests.y",
                ),
            ]
        )
        self.assertFalse(store.has_conflict())


class ValidatedPredicateTests(unittest.TestCase):
    """四值谓词 ``validated(candidate)``。"""

    def test_true_when_all_conditions_met(self) -> None:
        result = evaluate_predicate(
            "validated", [make_evidence()], PATCH_A, ENV_A
        )
        self.assertEqual(result.value, TRUE)
        self.assertTrue(result.is_true)

    def test_unknown_when_no_evidence(self) -> None:
        """证据缺失是 UNKNOWN，不是 FALSE——两者处置不同。"""
        result = evaluate_predicate("validated", [], PATCH_A, ENV_A)
        self.assertEqual(result.value, UNKNOWN)
        self.assertFalse(result.is_true)

    def test_unknown_when_current_patch_unavailable(self) -> None:
        result = evaluate_predicate("validated", [make_evidence()], None, ENV_A)
        self.assertNotEqual(result.value, TRUE)

    def test_false_when_evidence_is_stale(self) -> None:
        """PASS 证据但指纹过期：不得支持当前候选。"""
        result = evaluate_predicate(
            "validated", [make_evidence(h_patch=PATCH_B)], PATCH_A, ENV_A
        )
        self.assertEqual(result.value, FALSE)
        self.assertFalse(result.is_true)

    def test_false_when_env_hash_mismatch(self) -> None:
        result = evaluate_predicate(
            "validated", [make_evidence(h_env=ENV_B)], PATCH_A, ENV_A
        )
        self.assertEqual(result.value, FALSE)

    def test_conflict_beats_pass(self) -> None:
        """矛盾证据里挑一个当真的，正是 I4 要禁止的。"""
        evidences = [
            make_evidence(evidence_id="EV-20260728T101530Z-00071", status="PASS"),
            make_evidence(
                evidence_id="EV-20260728T101530Z-00072",
                status="ASSERT_FAIL",
                exit_code=1,
            ),
        ]
        result = evaluate_predicate("validated", evidences, PATCH_A, ENV_A)
        self.assertEqual(result.value, CONFLICT)
        self.assertFalse(result.is_true)

    def test_valid_until_expiry_invalidates_evidence(self) -> None:
        ev = make_evidence(valid_until={"h_patch": PATCH_B, "h_env": ENV_A})
        result = evaluate_predicate("validated", [ev], PATCH_A, ENV_A)
        self.assertEqual(result.value, FALSE)

    def test_model_narration_evidence_is_not_trusted(self) -> None:
        """模型自述来源即使 schema 放行，谓词层也拒绝采信。"""
        ev = make_evidence()
        ev["source"] = {"kind": "model_narration", "path": "raw/events.jsonl"}
        result = evaluate_predicate("validated", [ev], PATCH_A, ENV_A)
        self.assertNotEqual(result.value, TRUE)

    def test_non_pass_evidence_yields_false(self) -> None:
        ev = make_evidence(status="ASSERT_FAIL", exit_code=1)
        result = evaluate_predicate("validated", [ev], PATCH_A, ENV_A)
        self.assertEqual(result.value, FALSE)


if __name__ == "__main__":
    unittest.main()

