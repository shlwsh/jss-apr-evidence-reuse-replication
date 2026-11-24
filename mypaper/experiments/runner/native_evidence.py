"""原生修复会话的追加式证据适配器。

该模块只管理探索性会话内的执行证据，不创建正式 RUN，也不产生论文结果。
它复用 ``src.evidence_store`` 的身份和 Schema 规则，避免出现第二套证据语义。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import jsonschema

from src.evidence_store import ASSERT_FAIL, PASS, EvidenceStore, command_sha256, utc_now


@dataclass(frozen=True)
class EvidenceSnapshot:
    """命令执行前后的任务、补丁和环境指纹。时间不参与状态身份比较。"""

    task_id: str
    base_commit: str
    h_patch: str
    h_env: str
    executed_at: str

    def same_identity(self, other: "EvidenceSnapshot") -> bool:
        return self.task_id == other.task_id and self.base_commit == other.base_commit

    def same_state(self, other: "EvidenceSnapshot") -> bool:
        return self.same_identity(other) and self.h_patch == other.h_patch and self.h_env == other.h_env


@dataclass
class SessionEvidenceIndex:
    """会话内 append-only 索引；真正的有效性判断委托给 :class:`EvidenceStore`。"""

    session_id: str
    records: list[dict[str, Any]] = field(default_factory=list)

    def append(self, record: dict[str, Any]) -> None:
        if any(old["evidence_id"] == record["evidence_id"] for old in self.records):
            raise ValueError("duplicate_evidence_id")
        self.records.append(record)

    def store(self) -> EvidenceStore:
        return EvidenceStore().extend(self.records)


class NativeEvidenceManager:
    """为一个原生会话采集、验证、导出可审计的探针证据。

    ``container`` 仅需提供 ``worktree_hash`` 和 ``env_hash``；因此可由真实
    Docker 容器或离线测试替身使用。每一条原始输出先落盘，再以 SHA-256 引用。
    """

    def __init__(self, *, session_id: str, task_id: str, base_commit: str, container: Any,
                 evidence_schema_path: Path, output_dir: Path, emit: Callable[[str, dict[str, Any]], None] | None = None):
        self.session_id = session_id
        self.task_id = task_id
        self.base_commit = base_commit
        self.container = container
        self.schema = json.loads(evidence_schema_path.read_text(encoding="utf-8"))
        self.output_dir = output_dir
        self.emit = emit
        self.index = SessionEvidenceIndex(session_id)

    def capture(self, *, refresh_environment: bool = False) -> EvidenceSnapshot:
        """捕获当前状态；命令后可清理环境哈希缓存以检测副作用。"""
        if refresh_environment and hasattr(self.container, "_env_hash"):
            self.container._env_hash = None
        return EvidenceSnapshot(
            task_id=self.task_id, base_commit=self.base_commit,
            h_patch=self.container.worktree_hash(), h_env=self.container.env_hash(),
            executed_at=utc_now(),
        )

    def reusable(self, *, fact_key: str, command: list[str], scope: str,
                 snapshot: EvidenceSnapshot) -> dict[str, Any] | None:
        """只复用相同 base/patch/env/argv/scope 下的 PASS 事实。"""
        record = self.index.store().is_reusable(
            command, snapshot.h_patch, snapshot.h_env,
            current_base_commit=snapshot.base_commit, scope=scope,
        )
        if record and record.get("fact_key") == fact_key:
            raw = self.output_dir / record["source"]["path"]
            if raw.is_file() and hashlib.sha256(raw.read_bytes()).hexdigest() == record["source"]["sha256"]:
                return record
        return None

    def conflicts(self, *, command: list[str], scope: str, snapshot: EvidenceSnapshot) -> list[dict[str, Any]]:
        """返回同一完整身份内的 PASS/ASSERT_FAIL 冲突，而非跨状态误报。"""
        identity = {"command_sha256": command_sha256(command), "h_patch": snapshot.h_patch,
                    "h_env": snapshot.h_env, "base_commit": snapshot.base_commit, "scope": scope}
        return self.index.store().conflicts_for(identity)

    def record(self, *, probe_id: str, fact_key: str, expected_parser: str, command: list[str],
               scope: str, exit_code: int, stdout: str, stderr: str,
               before: EvidenceSnapshot, after: EvidenceSnapshot, arm: str,
               parsed_run=None, duration_seconds: float = 0.0) -> dict[str, Any]:
        """持久化原始执行输出并写入 Schema 验证后的证据记录。

        非零退出码统一为 ``ASSERT_FAIL``，异常应由调用方记录为独立事件，避免
        把基础设施故障伪装为补丁错误。
        """
        if not before.same_identity(after):
            raise ValueError("evidence_snapshot_identity_changed")
        if not command:
            raise ValueError("empty_probe_command")
        status = PASS if exit_code == 0 else ASSERT_FAIL
        if expected_parser == "django_tests_v1":
            if parsed_run is None or parsed_run.reasons or not parsed_run.reported_tests_run:
                status = "COLLECT_FAIL"
            elif any(value not in {"PASSED", "SKIPPED"} for value in parsed_run.results.values()) or exit_code:
                status = ASSERT_FAIL
        elif expected_parser == "repo_lookup_v1":
            try:
                parsed = json.loads(stdout)
                if parsed["returncode"] not in {0, 1} or not isinstance(parsed["matches"], str):
                    status = "COLLECT_FAIL"
            except (ValueError, KeyError, TypeError):
                status = "COLLECT_FAIL"
        elif expected_parser not in {"compileall_v1", "git_apply_v1", "git_apply_check_v1", "git_diff_check_v1"}:
            status = "COLLECT_FAIL"
        if not before.same_state(after):
            status = "COLLECT_FAIL"
        if exit_code == 124:
            status = "TIMEOUT"
        ordinal = len(self.index.records) + 1
        evidence_id = "EV-{}Z-{:05d}".format(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"), ordinal)
        raw_name = "probe_{:05d}_{}.json".format(ordinal, probe_id)
        raw = {"probe_id": probe_id, "argv": command, "exit_code": exit_code,
               "stdout": stdout, "stderr": stderr, "before": before.__dict__, "after": after.__dict__,
               "structured_ndjson": getattr(parsed_run, "raw", None), "duration_seconds": duration_seconds}
        raw_path = self.output_dir / raw_name
        raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        record = {
            "schema_version": "2.0", "evidence_id": evidence_id, "task_id": self.task_id,
            "base_commit": self.base_commit, "h_patch": before.h_patch, "h_env": before.h_env,
            "command": command, "command_sha256": command_sha256(command), "scope": scope,
            "exit_code": exit_code, "status": status,
            "executed_at": utc_now(), "source": {"kind": "executor_log", "path": raw_name,
            "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest()},
            "valid_until": {"h_patch": after.h_patch, "h_env": after.h_env}, "arm": arm,
            "evidence_kind": "probe_fact", "fact_key": fact_key, "expected_parser": expected_parser,
            "duration_seconds": duration_seconds,
        }
        if parsed_run is not None:
            record.update(tests_collected=parsed_run.reported_tests_run,
                          tests_passed=sum(value == "PASSED" for value in parsed_run.results.values()),
                          tests_skipped=sum(value == "SKIPPED" for value in parsed_run.results.values()))
        jsonschema.validate(record, self.schema)
        self.index.append(record)
        if self.emit:
            self.emit("probe_executed", {"probe_id": probe_id, "evidence_id": evidence_id,
                                         "status": record["status"], "state_stable": before.same_state(after),
                                         "duration_seconds": duration_seconds})
        return record

    def write_index(self) -> Path:
        """输出会话索引；原始记录仍各自保留，索引不替代原始日志。"""
        path = self.output_dir / "session_evidence.json"
        path.write_text(json.dumps({"schema_version": "2.0", "session_id": self.session_id,
                                    "records": self.index.records}, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
