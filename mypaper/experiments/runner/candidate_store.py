"""候选补丁的内容寻址归档、状态转移和评测准入。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence


class CandidateStoreError(RuntimeError):
    """候选对象、记录、事件或身份校验失败。"""


def _resolve_signal_mode(policy: Any | None, delta: Any) -> str | None:
    delta_mode = getattr(delta, "signal_mode", None)
    if policy is None:
        return delta_mode
    policy_mode = getattr(policy, "mode", None)
    if policy_mode not in {"regression_guard", "baseline_failure_required"}:
        return None
    if delta_mode != policy_mode:
        return None
    return policy_mode


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40,64}$")
_FAILURE_DOMAINS = {
    "qualification_failure", "archive_failure", "protocol_failure",
    "precheck_failure", "public_verification_failure",
    "independent_evaluation_failure", "infrastructure_failure",
    "budget_exhausted",
}
_CANDIDATE_STATES = {
    "created", "precheck_failed", "precheck_passed", "public_incomplete",
    "public_failed", "public_passed", "evaluation_pending",
    "evaluation_failed", "evaluation_passed", "final_candidate",
    "archive_failure",
}
_TRANSITIONS = {
    "created": {"precheck_failed", "precheck_passed", "archive_failure"},
    "precheck_failed": {"precheck_failed"},
    "precheck_passed": {"public_incomplete", "public_failed", "public_passed"},
    "public_incomplete": {"public_incomplete"},
    "public_failed": {"public_failed"},
    "public_passed": {"evaluation_pending"},
    "evaluation_pending": {"evaluation_failed", "evaluation_passed"},
    "evaluation_failed": {"evaluation_failed"},
    "evaluation_passed": {"final_candidate"},
    "final_candidate": {"final_candidate"},
    "archive_failure": {"archive_failure"},
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _require_sha(value: Any, name: str, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise CandidateStoreError("invalid_sha256:" + name)
    return value


def _require_commit(value: Any) -> str:
    if not isinstance(value, str) or not _COMMIT_RE.fullmatch(value):
        raise CandidateStoreError("invalid_base_commit")
    return value


def _safe_paths(paths: Sequence[Any]) -> tuple[str, ...]:
    result: list[str] = []
    for item in paths:
        value = str(item).replace("\\", "/")
        path = PurePosixPath(value)
        if (not value or value in {".", ".."} or path.is_absolute()
                or not path.parts or ".." in path.parts or "." in path.parts):
            raise CandidateStoreError("invalid_changed_path")
        if value not in result:
            result.append(value)
    return tuple(sorted(result))


@dataclass(frozen=True)
class CandidateRecord:
    candidate_sha256: str
    parent_sha256: str | None
    source_sha256: str
    base_commit: str
    image_digest: str | None
    changed_paths: tuple[str, ...]
    full_diff: str
    full_diff_sha256: str
    delta_diff_sha256: str
    verification_plan_sha256: str | None
    command_sha256: str | None
    environment_sha256: str | None
    parser_ref: str | None
    coverage_status: str
    precheck_status: str
    public_status: str
    evaluation_status: str
    candidate_status: str
    failure_domain: str | None
    f2p_passed: int
    f2p_total: int
    p2p_regressed: int
    p2p_total: int
    created_at: str
    last_event_at: str
    metadata: Mapping[str, Any]

    @property
    def coverage_complete(self) -> bool:
        return self.coverage_status == "complete"


@dataclass(frozen=True)
class CandidateRef:
    candidate_sha256: str
    path: str
    record: CandidateRecord


@dataclass(frozen=True)
class ArchiveProbeResult:
    admissible: bool
    output_root: str
    object_root: str
    objects_checked: int = 0
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationAdmission:
    admitted: bool
    reasons: tuple[str, ...]
    candidate_sha256: str
    verification_plan_sha256: str | None


@dataclass(frozen=True)
class FinalizationEvidence:
    candidate_sha256: str
    base_commit: str
    source_sha256: str
    verification_plan_sha256: str
    qualification_admissible: bool
    qualification_identity_matches: bool
    public_identity_matches: bool
    evaluator_test_set_matches: bool
    syntax_pass: bool
    behavioral_change: bool
    coverage_complete: bool
    f2p_all_passed: bool
    p2p_zero_regression: bool
    discriminating_evidence: bool
    no_conflict: bool
    infrastructure_valid: bool
    evaluator_base_commit_matches: bool
    evaluator_image_matches: bool
    candidate_object_verified: bool
    resolved: int

    @property
    def admissible(self) -> bool:
        return all((
            self.qualification_admissible,
            self.qualification_identity_matches,
            self.public_identity_matches,
            self.evaluator_test_set_matches,
            self.syntax_pass, self.behavioral_change, self.coverage_complete,
            self.f2p_all_passed, self.p2p_zero_regression,
            self.discriminating_evidence, self.no_conflict,
            self.infrastructure_valid, self.evaluator_base_commit_matches,
            self.evaluator_image_matches, self.candidate_object_verified,
            self.resolved == 1,
        ))


def validate_candidate_archive_policy(policy: Mapping[str, Any]) -> None:
    required = {
        "backend", "object_root", "on_write_failure", "on_index_failure",
        "preserve_objects", "deduplicate",
    }
    if not isinstance(policy, Mapping) or set(policy) != required:
        raise CandidateStoreError("candidate_archive_policy_fields_invalid")
    if policy.get("backend") != "content_addressed":
        raise CandidateStoreError("candidate_archive_backend_invalid")
    if policy.get("on_write_failure") != "block_before_apply":
        raise CandidateStoreError("candidate_archive_write_failure_policy_invalid")
    if policy.get("on_index_failure") not in {"continue_with_object", "block_before_apply"}:
        raise CandidateStoreError("candidate_archive_index_failure_policy_invalid")
    if policy.get("preserve_objects") is not True or policy.get("deduplicate") is not True:
        raise CandidateStoreError("candidate_archive_preservation_policy_invalid")
    root = policy.get("object_root")
    if (not isinstance(root, str) or not root or Path(root).is_absolute()
            or ".." in PurePosixPath(root.replace("\\", "/")).parts
            or "latest" in root.lower()):
        raise CandidateStoreError("candidate_archive_object_root_invalid")
    normalized = PurePosixPath(root.replace("\\", "/"))
    forbidden = {"experiments/runs", "experiments/registry"}
    if any(str(normalized).startswith(prefix) for prefix in forbidden):
        raise CandidateStoreError("candidate_archive_protected_root")


def _candidate_root(output_root: Path | str, policy: Mapping[str, Any]) -> tuple[Path, Path]:
    validate_candidate_archive_policy(policy)
    root = Path(output_root).resolve()
    candidate_root = (root / str(policy["object_root"])).resolve()
    try:
        candidate_root.relative_to(root)
    except ValueError as exc:
        raise CandidateStoreError("candidate_archive_root_escapes_diagnostic") from exc
    if candidate_root == root:
        raise CandidateStoreError("candidate_archive_root_must_be_nested")
    return root, candidate_root


def check_candidate_archive(
    output_root: Path | str, policy: Mapping[str, Any]
) -> ArchiveProbeResult:
    """在当前诊断目录验证归档可写、可读、可校验，不触碰旧诊断数据。"""
    reasons: list[str] = []
    try:
        root, candidate_root = _candidate_root(output_root, policy)
        objects = candidate_root / "objects"
        records = candidate_root / "records"
        objects.mkdir(parents=True, exist_ok=True)
        records.mkdir(parents=True, exist_ok=True)
        probe = objects / (".probe-" + os.urandom(12).hex())
        payload = os.urandom(64)
        try:
            with probe.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if probe.read_bytes() != payload:
                reasons.append("probe_readback_mismatch")
        finally:
            probe.unlink(missing_ok=True)
        checked = 0
        for item in objects.glob("*.patch"):
            if not _SHA256_RE.fullmatch(item.stem):
                reasons.append("object_name_not_content_addressed")
                continue
            if _sha(item.read_bytes()) != item.stem:
                reasons.append("existing_object_hash_mismatch")
            checked += 1
        if any("latest" in part.lower() for part in candidate_root.parts):
            reasons.append("latest_alias_forbidden")
        return ArchiveProbeResult(
            not reasons, str(root), str(candidate_root), checked,
            tuple(dict.fromkeys(reasons)),
        )
    except (OSError, CandidateStoreError, ValueError) as exc:
        return ArchiveProbeResult(
            False, str(Path(output_root)), "", 0,
            ("{}:{}".format(type(exc).__name__, str(exc)[:160]),),
        )


def transition_candidate(
    record: CandidateRecord, event: str, outcome: Mapping[str, Any]
) -> CandidateRecord:
    """纯函数式状态转移；候选身份不允许跨计划或跨源码变化。"""
    next_status = outcome.get("status")
    if next_status not in _CANDIDATE_STATES:
        raise CandidateStoreError("candidate_status_unknown")
    observation_event = event in {"candidate_repeated", "candidate_reverted", "index_write_failed"}
    if (next_status not in _TRANSITIONS.get(record.candidate_status, set())
            and not (observation_event and next_status == record.candidate_status)):
        raise CandidateStoreError("illegal_candidate_transition:{}->{}".format(
            record.candidate_status, next_status))
    for key, expected in (
        ("verification_plan_sha256", record.verification_plan_sha256),
        ("source_sha256", record.source_sha256),
        ("base_commit", record.base_commit),
    ):
        if key in outcome and outcome[key] != expected:
            raise CandidateStoreError("candidate_identity_changed:" + key)
    failure = outcome.get("failure_domain", record.failure_domain)
    if failure == "":
        raise CandidateStoreError("empty_failure_domain")
    if failure is not None and failure not in _FAILURE_DOMAINS:
        raise CandidateStoreError("failure_domain_unknown")
    coverage = outcome.get("coverage_status", record.coverage_status)
    if coverage not in {"unknown", "complete", "incomplete", "ambiguous"}:
        raise CandidateStoreError("coverage_status_unknown")
    updated = replace(
        record,
        coverage_status=coverage,
        precheck_status=outcome.get("precheck_status", record.precheck_status),
        public_status=outcome.get("public_status", record.public_status),
        evaluation_status=outcome.get("evaluation_status", record.evaluation_status),
        candidate_status=str(next_status),
        failure_domain=failure,
        f2p_passed=int(outcome.get("f2p_passed", record.f2p_passed)),
        f2p_total=int(outcome.get("f2p_total", record.f2p_total)),
        p2p_regressed=int(outcome.get("p2p_regressed", record.p2p_regressed)),
        p2p_total=int(outcome.get("p2p_total", record.p2p_total)),
        last_event_at=_utc_now(),
        metadata={**dict(record.metadata), **dict(outcome.get("metadata") or {}),
                  "last_event": event},
    )
    if min(updated.f2p_passed, updated.f2p_total,
           updated.p2p_regressed, updated.p2p_total) < 0:
        raise CandidateStoreError("candidate_public_counts_negative")
    if updated.f2p_passed > updated.f2p_total or updated.p2p_regressed > updated.p2p_total:
        raise CandidateStoreError("candidate_public_counts_inconsistent")
    return updated


class CandidateArchive:
    """当前诊断作用域内的候选对象、记录及追加式生命周期事件。"""

    def __init__(
        self,
        output_root: Path,
        source_sha256: str,
        base_commit: str,
        verification_plan_sha256: str | None,
        parser_ref: str | None,
        retention_policy: Mapping[str, Any],
    ) -> None:
        self.output_root, self.root = _candidate_root(output_root, retention_policy)
        self.source_sha256 = str(_require_sha(source_sha256, "source_sha256"))
        self.base_commit = _require_commit(base_commit)
        self.verification_plan_sha256 = _require_sha(
            verification_plan_sha256, "verification_plan_sha256", optional=True)
        self.parser_ref = parser_ref
        self.policy = dict(retention_policy)
        self.objects = self.root / "objects"
        self.records = self.root / "records"
        self.events_path = self.root / "events.jsonl"
        self.index_path = self.root / "index.json"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.records.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def _write_exclusive(path: Path, payload: bytes, *, compare_existing: bool = True) -> bool:
        created = False
        try:
            with path.open("xb") as stream:
                created = True
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            return True
        except FileExistsError:
            if compare_existing and path.read_bytes() != payload:
                raise CandidateStoreError("immutable_hash_path_content_mismatch")
            return False
        except OSError:
            if created:
                path.unlink(missing_ok=True)
            raise

    def _read_base_record(self, digest: str) -> CandidateRecord | None:
        _require_sha(digest, "candidate_sha256")
        object_path = self.objects / (digest + ".patch")
        record_path = self.records / (digest + ".json")
        if not object_path.is_file() or not record_path.is_file():
            return None
        if _sha(object_path.read_bytes()) != digest:
            raise CandidateStoreError("candidate_object_hash_mismatch")
        try:
            raw = json.loads(record_path.read_text(encoding="utf-8"))
            record = CandidateRecord(
                **{**raw, "changed_paths": tuple(raw.get("changed_paths", ()))})
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise CandidateStoreError("candidate_record_invalid") from exc
        if record.candidate_sha256 != digest or _sha(record.full_diff.encode("utf-8")) != record.full_diff_sha256:
            raise CandidateStoreError("candidate_record_hash_mismatch")
        return record

    def _events(self) -> list[dict[str, Any]]:
        if not self.events_path.exists():
            return []
        events = []
        try:
            for line in self.events_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise ValueError("event_not_object")
                    events.append(item)
        except (OSError, ValueError) as exc:
            raise CandidateStoreError("candidate_event_log_invalid") from exc
        return events

    def _record_created_event(self, digest: str, details: Mapping[str, Any] | None = None) -> None:
        record = self._read_base_record(digest)
        if record is None:
            raise CandidateStoreError("candidate_object_or_record_missing")
        event = {
            "timestamp": _utc_now(), "event": "candidate_created",
            "candidate_sha256": digest, "status": "created",
            "failure_domain": None,
            "verification_plan_sha256": record.verification_plan_sha256,
            "source_sha256": record.source_sha256,
            "base_commit": record.base_commit,
            "details": dict(details or {}),
        }
        self._append_event(event)

    def _append_event(self, event: Mapping[str, Any]) -> None:
        line = _canonical_json(dict(event)) + b"\n"
        self.root.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.events_path.open("ab") as stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())

    def put(
        self,
        patch: str,
        *,
        parent_sha256: str | None,
        delta_diff: str,
        metadata: Mapping[str, Any],
        event: str = "candidate_created",
    ) -> CandidateRef:
        if not isinstance(patch, str) or not patch.strip() or not isinstance(delta_diff, str):
            raise CandidateStoreError("empty_candidate_patch")
        candidate_bytes = patch.encode("utf-8")
        digest = _sha(candidate_bytes)
        parent = _require_sha(parent_sha256, "parent_sha256", optional=True)
        source_sha = _require_sha(metadata.get("source_sha256", self.source_sha256), "source_sha256")
        if source_sha != self.source_sha256:
            raise CandidateStoreError("candidate_source_identity_mismatch")
        base_commit = _require_commit(str(metadata.get("base_commit", self.base_commit)))
        if base_commit != self.base_commit:
            raise CandidateStoreError("candidate_base_commit_mismatch")
        plan_sha = _require_sha(
            metadata.get("verification_plan_sha256", self.verification_plan_sha256),
            "verification_plan_sha256", optional=True)
        if plan_sha != self.verification_plan_sha256:
            raise CandidateStoreError("candidate_verification_plan_mismatch")
        command_sha = _require_sha(metadata.get("command_sha256"), "command_sha256", optional=True)
        env_sha = _require_sha(metadata.get("environment_sha256"), "environment_sha256", optional=True)
        image_digest = metadata.get("image_digest")
        if command_sha is None or env_sha is None:
            raise CandidateStoreError("candidate_command_or_environment_identity_missing")
        if image_digest is None or not re.fullmatch(r"sha256:[0-9a-f]{64}", str(image_digest)):
            raise CandidateStoreError("candidate_image_digest_invalid")
        verification_scope = metadata.get("verification_scope")
        expected_public_ids = metadata.get("expected_public_test_ids")
        if (not isinstance(verification_scope, str) or not verification_scope
                or not isinstance(expected_public_ids, (list, tuple))
                or not expected_public_ids
                or not all(isinstance(item, str) and item for item in expected_public_ids)
                or len(expected_public_ids) != len(set(expected_public_ids))):
            raise CandidateStoreError("candidate_public_scope_identity_missing")
        parser_ref = metadata.get("parser_ref", self.parser_ref)
        if parser_ref is not None and not isinstance(parser_ref, str):
            raise CandidateStoreError("candidate_parser_ref_invalid")
        changed_paths = _safe_paths(metadata.get("changed_paths", ()))
        delta_bytes = delta_diff.encode("utf-8")
        created_at = _utc_now()
        stable_metadata = {
            key: value for key, value in metadata.items()
            if key not in {"attempt", "event_details"}
        }
        record = CandidateRecord(
            candidate_sha256=digest,
            parent_sha256=parent,
            source_sha256=source_sha,
            base_commit=base_commit,
            image_digest=str(image_digest) if image_digest is not None else None,
            changed_paths=changed_paths,
            full_diff=patch,
            full_diff_sha256=_sha(candidate_bytes),
            delta_diff_sha256=_sha(delta_bytes),
            verification_plan_sha256=plan_sha,
            command_sha256=command_sha,
            environment_sha256=env_sha,
            parser_ref=parser_ref,
            coverage_status="unknown",
            precheck_status="pending",
            public_status="pending",
            evaluation_status="pending",
            candidate_status="created",
            failure_domain=None,
            f2p_passed=0,
            f2p_total=0,
            p2p_regressed=0,
            p2p_total=0,
            created_at=created_at,
            last_event_at=created_at,
            metadata=stable_metadata,
        )
        object_path = self.objects / (digest + ".patch")
        record_path = self.records / (digest + ".json")
        self._write_exclusive(object_path, candidate_bytes)
        record_payload = _canonical_json(asdict(record))
        if record_path.exists():
            existing = self._read_base_record(digest)
            identity_fields = (
                "candidate_sha256", "source_sha256", "base_commit",
                "image_digest", "changed_paths", "full_diff_sha256",
                "verification_plan_sha256", "command_sha256", "environment_sha256", "parser_ref",
                "metadata",
            )
            if existing is None or any(getattr(existing, f) != getattr(record, f) for f in identity_fields):
                raise CandidateStoreError("candidate_record_identity_conflict")
        else:
            self._write_exclusive(record_path, record_payload)
        creation_exists = any(
            item.get("candidate_sha256") == digest
            and item.get("event") == "candidate_created"
            for item in self._events()
        )
        event_details = {
            **dict(metadata.get("event_details") or {}),
            "attempt": metadata.get("attempt"),
            "delta_diff_sha256": record.delta_diff_sha256,
            "parent_sha256": parent,
        }
        if creation_exists:
            current = self.get(digest)
            if current is None:
                raise CandidateStoreError("candidate_event_readback_failed")
            self.record_event(
                digest, "candidate_repeated", status=current.record.candidate_status,
                details=event_details,
            )
        else:
            self._record_created_event(digest, event_details)
        try:
            self._write_index()
        except OSError as exc:
            index_policy = self.policy["on_index_failure"]
            try:
                current = self.get(digest)
                status = current.record.candidate_status if current else "created"
                self.record_event(
                    digest, "index_write_failed", status=status,
                    failure_domain=None,
                    details={"error_type": type(exc).__name__, "policy": index_policy},
                )
            except (OSError, CandidateStoreError):
                if index_policy == "block_before_apply":
                    raise
        ref = self.get(digest)
        if ref is None:
            raise CandidateStoreError("candidate_archive_readback_failed")
        return ref

    def _write_index(self) -> None:
        records = self.list_records()
        payload = _canonical_json({
            "schema_version": "1.0",
            "candidate_sha256": [item.candidate_sha256 for item in records],
            "rebuilt_from": "records and events.jsonl",
        })
        temporary = self.index_path.with_name(self.index_path.name + ".tmp-" + os.urandom(8).hex())
        try:
            with temporary.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.index_path)
        finally:
            temporary.unlink(missing_ok=True)

    def get(self, candidate_sha256: str) -> CandidateRef | None:
        digest = str(_require_sha(candidate_sha256, "candidate_sha256"))
        record = self._read_base_record(digest)
        if record is None:
            return None
        events = [item for item in self._events() if item.get("candidate_sha256") == digest]
        if not events:
            return None
        current = record
        for event in events:
            if event.get("event") == "candidate_created":
                if current.candidate_status == "created":
                    continue
                raise CandidateStoreError("candidate_creation_event_after_transition")
            outcome = {
                "status": event.get("status"),
                "failure_domain": event.get("failure_domain"),
                "verification_plan_sha256": event.get("verification_plan_sha256"),
                "source_sha256": event.get("source_sha256"),
                "base_commit": event.get("base_commit"),
                **dict(event.get("outcome") or {}),
            }
            current = transition_candidate(current, str(event.get("event")), outcome)
        object_path = self.objects / (digest + ".patch")
        return CandidateRef(digest, str(object_path), current)

    def list_records(
        self,
        *,
        verification_plan_sha256: str | None = None,
        statuses: Sequence[str] = (),
    ) -> tuple[CandidateRecord, ...]:
        wanted_plan = _require_sha(verification_plan_sha256, "verification_plan_sha256", optional=True)
        created_order: list[str] = []
        for event in self._events():
            digest = event.get("candidate_sha256")
            if event.get("event") == "candidate_created" and digest not in created_order:
                created_order.append(str(digest))
        values = []
        for digest in created_order:
            ref = self.get(digest)
            if ref is None:
                continue
            record = ref.record
            if wanted_plan is not None and record.verification_plan_sha256 != wanted_plan:
                continue
            if statuses and record.candidate_status not in set(statuses):
                continue
            values.append(record)
        return tuple(values)

    def record_event(
        self,
        candidate_sha256: str,
        event: str,
        *,
        status: str,
        failure_domain: str | None = None,
        details: Mapping[str, Any] | None = None,
        outcome: Mapping[str, Any] | None = None,
    ) -> CandidateRef:
        digest = str(_require_sha(candidate_sha256, "candidate_sha256"))
        current = self.get(digest)
        if current is None:
            raise CandidateStoreError("candidate_not_archived")
        event_outcome = {"status": status, **dict(outcome or {})}
        if failure_domain is not None:
            event_outcome["failure_domain"] = failure_domain
        next_record = transition_candidate(current.record, event, event_outcome)
        event_doc = {
            "timestamp": next_record.last_event_at,
            "event": event,
            "candidate_sha256": digest,
            "status": next_record.candidate_status,
            "failure_domain": next_record.failure_domain,
            "verification_plan_sha256": next_record.verification_plan_sha256,
            "source_sha256": next_record.source_sha256,
            "base_commit": next_record.base_commit,
            "outcome": {
                key: getattr(next_record, key)
                for key in (
                    "coverage_status", "precheck_status", "public_status",
                    "evaluation_status", "f2p_passed", "f2p_total",
                    "p2p_regressed", "p2p_total",
                )
            },
            "details": dict(details or {}),
        }
        metadata_updates = dict((outcome or {}).get("metadata") or {})
        if metadata_updates:
            event_doc["outcome"]["metadata"] = metadata_updates
        self._append_event(event_doc)
        ref = self.get(digest)
        if ref is None:
            raise CandidateStoreError("candidate_event_readback_failed")
        return ref

    def read_patch(self, candidate_sha256: str) -> bytes:
        digest = str(_require_sha(candidate_sha256, "candidate_sha256"))
        path = self.objects / (digest + ".patch")
        payload = path.read_bytes()
        if _sha(payload) != digest:
            raise CandidateStoreError("candidate_object_hash_mismatch")
        return payload


def update_public_verification(
    archive: CandidateArchive,
    candidate_sha256: str,
    plan: Any,
    delta: Any,
    evidence_id: str,
    evidence_status: str,
    has_conflict: bool = False,
    policy: Any | None = None,
) -> CandidateRef:
    """把结构化公开测试差分及全部身份写入候选事件。"""
    if delta.plan_sha256 != plan.verification_plan_sha256:
        raise CandidateStoreError("public_delta_plan_mismatch")
    if delta.command_sha256 != plan.command_sha256 or delta.environment_sha256 != plan.environment_sha256:
        raise CandidateStoreError("public_delta_identity_mismatch")
    if (getattr(delta, "identity_source", None) != getattr(plan, "identity_source", None)
            or getattr(delta, "result_sink_sha256", None)
            != getattr(plan, "result_sink_sha256", None)):
        raise CandidateStoreError("identity_source_mismatch")
    ref = archive.get(candidate_sha256)
    if ref is None:
        raise CandidateStoreError("candidate_object_or_record_missing")
    if (ref.record.metadata.get("verification_scope") != plan.scope
            or tuple(sorted(ref.record.metadata.get("expected_public_test_ids", ())))
            != tuple(plan.expected_test_ids)):
        raise CandidateStoreError("public_test_scope_identity_mismatch")
    mode = _resolve_signal_mode(policy, delta)
    if mode not in {"regression_guard", "baseline_failure_required"}:
        raise CandidateStoreError("public_signal_mode_unknown")
    scope_preflight_sha256 = getattr(plan, "scope_preflight_sha256", None)
    if (scope_preflight_sha256 is not None
            and ref.record.metadata.get("scope_preflight_sha256") != scope_preflight_sha256):
        raise CandidateStoreError("scope_preflight_mismatch")
    if (ref.record.metadata.get("identity_source") is not None
            and ref.record.metadata.get("identity_source") != getattr(plan, "identity_source", None)):
        raise CandidateStoreError("identity_source_mismatch")
    if (ref.record.metadata.get("result_sink_sha256") is not None
            and ref.record.metadata.get("result_sink_sha256") != getattr(plan, "result_sink_sha256", None)):
        raise CandidateStoreError("identity_source_mismatch")
    guard_passed = getattr(delta, "guard_status", None) == "passed"
    if evidence_status != "PASS":
        status, public_status, failure = "public_failed", "failed", "public_verification_failure"
    elif (delta.coverage_complete
            and not (delta.missing or delta.skipped or delta.duplicates or delta.invalid)
            and not getattr(delta, "reason_codes", ())):
        discrimination_ok = (
            mode == "regression_guard" and guard_passed
        ) or (
            mode == "baseline_failure_required" and bool(delta.f2p_passed)
        )
        if not delta.f2p_failed and not delta.p2p_regressed and discrimination_ok:
            status, public_status, failure = "public_passed", "passed", None
        else:
            status, public_status, failure = "public_failed", "failed", "public_verification_failure"
    else:
        status, public_status, failure = "public_incomplete", "incomplete", "public_verification_failure"
    ref = archive.record_event(
        candidate_sha256,
        "public_verification",
        status=status,
        failure_domain=failure,
        details={
            "evidence_id": evidence_id,
            "evidence_status": evidence_status,
            "verification_plan_sha256": plan.verification_plan_sha256,
            "scope": plan.scope,
            "command_sha256": plan.command_sha256,
            "environment_sha256": plan.environment_sha256,
            "parser_ref": plan.parser_ref,
            "expected": list(delta.expected),
            "missing": list(delta.missing),
            "skipped": list(delta.skipped),
            "duplicates": list(delta.duplicates),
            "invalid": list(delta.invalid),
            "f2p_passed_ids": list(delta.f2p_passed),
            "f2p_failed_count": len(delta.f2p_failed),
            "p2p_regressed_count": len(delta.p2p_regressed),
            "signal_mode": mode,
            "guard_status": getattr(delta, "guard_status", None),
            "discrimination_source": getattr(delta, "discrimination_source", None),
            "scope_preflight_sha256": scope_preflight_sha256,
            "duplicate_occurrences": int(getattr(delta, "duplicate_occurrences", 0)),
            "identity_source": getattr(plan, "identity_source", None),
            "result_sink_sha256": getattr(plan, "result_sink_sha256", None),
            "reason_codes": list(getattr(delta, "reason_codes", ())),
        },
        outcome={
            "coverage_status": "complete" if delta.coverage_complete else "incomplete",
            "public_status": public_status,
            "f2p_passed": len(delta.f2p_passed),
            "f2p_total": len(delta.f2p_passed) + len(delta.f2p_failed),
            "p2p_regressed": len(delta.p2p_regressed),
            "p2p_total": max(0, len(delta.expected) - len(delta.f2p_passed) - len(delta.f2p_failed)),
            "metadata": {"conflict": bool(has_conflict)},
        },
    )
    return ref


def admit_independent_evaluation(
    candidate: CandidateRef,
    qualification: Any,
    public_delta: Any,
    policy: Any | None = None,
) -> EvaluationAdmission:
    """基于结构化资格、公开差分和归档对象身份判定 evaluator 准入。"""
    reasons: list[str] = []
    record = candidate.record
    if getattr(qualification, "admissible", False) is not True:
        reasons.append("qualification_not_admissible")
    if record.candidate_status != "public_passed":
        reasons.append("candidate_not_public_passed")
    if record.precheck_status != "passed":
        reasons.append("candidate_precheck_not_passed")
    if record.verification_plan_sha256 != getattr(public_delta, "plan_sha256", None):
        reasons.append("verification_plan_mismatch")
    if record.metadata.get("verification_scope") != getattr(public_delta, "scope", None):
        reasons.append("public_scope_mismatch")
    if tuple(sorted(record.metadata.get("expected_public_test_ids", ()))) != tuple(
            getattr(public_delta, "expected", ())):
        reasons.append("public_test_set_mismatch")
    if record.base_commit != getattr(qualification, "base_commit", None):
        reasons.append("base_commit_mismatch")
    if record.source_sha256 != getattr(qualification, "source_sha256", None):
        reasons.append("source_snapshot_mismatch")
    if record.image_digest != getattr(qualification, "image_digest", None):
        reasons.append("image_digest_mismatch")
    if record.environment_sha256 != getattr(qualification, "environment_sha256", None):
        reasons.append("environment_mismatch")
    if (not getattr(public_delta, "coverage_complete", False)
            or getattr(public_delta, "missing", ())
            or getattr(public_delta, "skipped", ())
            or getattr(public_delta, "duplicates", ())
            or getattr(public_delta, "invalid", ())):
        reasons.append("public_coverage_incomplete")
    if getattr(public_delta, "f2p_failed", ()):
        reasons.append("public_f2p_not_passed")
    if getattr(public_delta, "p2p_regressed", ()):
        reasons.append("public_p2p_regressed")
    mode = _resolve_signal_mode(policy, public_delta)
    if mode == "regression_guard":
        if getattr(public_delta, "guard_status", None) != "passed":
            reasons.append("public_guard_failed")
    elif mode == "baseline_failure_required":
        if not getattr(public_delta, "f2p_passed", ()):
            reasons.append("public_evidence_not_discriminating")
    else:
        reasons.append("public_signal_mode_unknown")
    expected_preflight = record.metadata.get("scope_preflight_sha256")
    delta_preflight = getattr(public_delta, "scope_preflight_sha256", None)
    if ((expected_preflight is not None or delta_preflight is not None)
            and (not expected_preflight or expected_preflight != delta_preflight)):
        reasons.append("scope_preflight_mismatch")
    expected_identity_source = record.metadata.get("identity_source")
    expected_sink_sha = record.metadata.get("result_sink_sha256")
    if ((expected_preflight is not None or expected_identity_source is not None
         or expected_sink_sha is not None)
            and (expected_identity_source != getattr(public_delta, "identity_source", None)
                 or expected_sink_sha != getattr(public_delta, "result_sink_sha256", None))):
        reasons.append("identity_source_mismatch")
    if policy is not None:
        require_discrimination = getattr(policy, "require_public_discrimination", None)
        if not isinstance(require_discrimination, bool):
            reasons.append("public_signal_policy_invalid")
        elif require_discrimination and not getattr(public_delta, "f2p_passed", ()):
            reasons.append("public_evidence_not_discriminating")
    if (getattr(public_delta, "command_sha256", None) != record.command_sha256
            or getattr(public_delta, "environment_sha256", None) != record.environment_sha256):
        reasons.append("public_identity_mismatch")
    try:
        object_bytes = Path(candidate.path).read_bytes()
        if _sha(object_bytes) != candidate.candidate_sha256:
            reasons.append("candidate_object_hash_mismatch")
    except OSError:
        reasons.append("candidate_object_missing")
    return EvaluationAdmission(
        not reasons, tuple(dict.fromkeys(reasons)), candidate.candidate_sha256,
        record.verification_plan_sha256,
    )


def build_finalization_evidence(
    candidate: CandidateRef,
    qualification: Any,
    public_delta: Any,
    evaluation: Any,
) -> FinalizationEvidence:
    """只从归档记录、资格、公开差分和 evaluator 原始结果构造最终门禁。"""
    record = candidate.record
    outcome = getattr(evaluation, "outcome", None)
    evaluator_image = getattr(evaluation, "evaluator_image", {}) or {}
    baseline = getattr(qualification, "baseline", None)
    qualification_admissible = getattr(qualification, "admissible", False) is True
    qualification_identity_matches = bool(
        qualification_admissible
        and getattr(qualification, "source_sha256", None) == record.source_sha256
        and getattr(qualification, "base_commit", None) == record.base_commit
        and getattr(qualification, "image_digest", None) == record.image_digest
        and getattr(qualification, "environment_sha256", None) == record.environment_sha256
        and getattr(qualification, "command_sha256", None) == record.command_sha256
    )
    public_identity_matches = bool(
        getattr(public_delta, "plan_sha256", None) == record.verification_plan_sha256
        and getattr(public_delta, "command_sha256", None) == record.command_sha256
        and getattr(public_delta, "environment_sha256", None) == record.environment_sha256
        and getattr(public_delta, "scope", None) == record.metadata.get("verification_scope")
        and tuple(getattr(public_delta, "expected", ()))
        == tuple(record.metadata.get("expected_public_test_ids", ()))
        and record.public_status == "passed"
        and record.coverage_status == "complete"
        and record.metadata.get("scope_preflight_sha256")
        == getattr(public_delta, "scope_preflight_sha256", None)
    )
    public_ok = (
        getattr(public_delta, "coverage_complete", False)
        and not getattr(public_delta, "missing", ())
        and not getattr(public_delta, "skipped", ())
        and not getattr(public_delta, "duplicates", ())
        and not getattr(public_delta, "invalid", ())
        and not getattr(public_delta, "f2p_failed", ())
        and not getattr(public_delta, "p2p_regressed", ())
        and (bool(getattr(public_delta, "f2p_passed", ()))
             if getattr(public_delta, "signal_mode", None) == "baseline_failure_required"
             else getattr(public_delta, "guard_status", None) == "passed"
             if getattr(public_delta, "signal_mode", None) == "regression_guard"
             else False)
        and getattr(public_delta, "plan_sha256", None) == record.verification_plan_sha256
        and record.metadata.get("scope_preflight_sha256")
        == getattr(public_delta, "scope_preflight_sha256", None)
    )
    expected_f2p = set(getattr(outcome, "fail_to_pass", ()) or ()) if outcome else set()
    expected_p2p = set(getattr(outcome, "pass_to_pass", ()) or ()) if outcome else set()
    passed = set(getattr(outcome, "passed_tests", ()) or ()) if outcome else set()
    regressed = set(getattr(outcome, "regressed_tests", ()) or ()) if outcome else set()
    missing = set(getattr(outcome, "expected_missing", ()) or ()) if outcome else set()
    skipped = set(getattr(outcome, "expected_skipped", ()) or ()) if outcome else set()
    duplicate = set(getattr(outcome, "duplicate_expected", ()) or ()) | set(
        getattr(outcome, "duplicate_output", ()) or ()) if outcome else set()
    baseline_f2p = set(getattr(baseline, "expected_f2p", ()) or ()) if baseline else set()
    baseline_p2p = set(getattr(baseline, "expected_p2p", ()) or ()) if baseline else set()
    evaluator_test_set_matches = bool(
        baseline_f2p and baseline_p2p
        and expected_f2p == baseline_f2p
        and expected_p2p == baseline_p2p
    )
    infra = bool(
        outcome is not None
        and getattr(outcome, "infrastructure_valid", False)
        and getattr(evaluation, "infrastructure_valid", False)
        and not getattr(evaluation, "infra_reason", "")
    )
    evaluator_commit = str(getattr(outcome, "base_commit", "") or "") if outcome else ""
    evaluator_digest = str(evaluator_image.get("base_digest") or "")
    object_verified = False
    try:
        object_verified = (
            _sha(Path(candidate.path).read_bytes()) == candidate.candidate_sha256
            and getattr(outcome, "patch_sha256", None) == candidate.candidate_sha256
        )
    except OSError:
        pass
    conflict = bool(record.metadata.get("conflict", False))
    return FinalizationEvidence(
        candidate_sha256=candidate.candidate_sha256,
        base_commit=record.base_commit,
        source_sha256=record.source_sha256,
        verification_plan_sha256=str(record.verification_plan_sha256 or ""),
        qualification_admissible=qualification_admissible,
        qualification_identity_matches=qualification_identity_matches,
        public_identity_matches=public_identity_matches,
        evaluator_test_set_matches=evaluator_test_set_matches,
        syntax_pass=record.precheck_status == "passed",
        behavioral_change=record.metadata.get("behavioral_change") is True,
        coverage_complete=public_ok,
        f2p_all_passed=bool(expected_f2p) and expected_f2p.issubset(passed) and not missing and not skipped and not duplicate,
        p2p_zero_regression=bool(expected_p2p) and expected_p2p.issubset(passed) and not regressed,
        discriminating_evidence=public_ok,
        no_conflict=not conflict,
        infrastructure_valid=infra,
        evaluator_base_commit_matches=evaluator_commit == record.base_commit,
        evaluator_image_matches=evaluator_digest == record.image_digest,
        candidate_object_verified=object_verified,
        resolved=int(getattr(outcome, "resolved", 0)) if outcome is not None else 0,
    )


def archive_candidate(patch: str, metadata: Mapping[str, Any], output_root: Path | str) -> CandidateRecord:
    """旧接口薄封装；新执行路径应使用 CandidateArchive。"""
    required = (
        "source_sha256", "full_diff", "delta_diff", "base_commit",
        "verification_plan_sha256",
    )
    missing = [field for field in required if field not in metadata]
    if missing:
        raise CandidateStoreError("candidate metadata missing: {}".format(",".join(missing)))
    policy = {
        "backend": "content_addressed", "object_root": "raw/candidates",
        "on_write_failure": "block_before_apply",
        "on_index_failure": "continue_with_object",
        "preserve_objects": True, "deduplicate": True,
    }
    archive = CandidateArchive(
        Path(output_root), str(metadata["source_sha256"]),
        str(metadata["base_commit"]), metadata.get("verification_plan_sha256"),
        metadata.get("parser_ref"), policy,
    )
    ref = archive.put(
        patch, parent_sha256=metadata.get("parent_sha256"),
        delta_diff=str(metadata["delta_diff"]), metadata=metadata,
    )
    return ref.record


def select_parent(
    records: Sequence[CandidateRecord], public_baseline: Any, policy: Mapping[str, Any]
) -> CandidateRecord | None:
    plan_hash = getattr(getattr(public_baseline, "plan", None), "verification_plan_sha256", None)
    source_hash = getattr(getattr(public_baseline, "plan", None), "source_snapshot_sha256", None)
    mode = policy.get("retry_base", "head")
    if mode == "head":
        return None
    if mode != "best_public":
        raise CandidateStoreError("unknown retry_base policy")
    eligible = [
        record for record in records
        if record.verification_plan_sha256 == plan_hash
        and record.source_sha256 == source_hash
        and record.coverage_status == "complete"
        and record.public_status == "passed"
        and record.p2p_regressed == 0
        and record.candidate_status in {"public_passed", "evaluation_pending", "evaluation_failed", "evaluation_passed", "final_candidate"}
        and record.failure_domain is None
    ]
    if not eligible:
        return None
    return sorted(eligible, key=lambda record: (-record.f2p_passed, record.candidate_sha256))[0]


def export_final_candidate(candidate_ref: CandidateRef, evidence: FinalizationEvidence) -> str:
    if not isinstance(evidence, FinalizationEvidence) or not evidence.admissible:
        raise CandidateStoreError("runtime_finalization_gate_failed")
    record = candidate_ref.record
    if (candidate_ref.candidate_sha256 != evidence.candidate_sha256
            or record.candidate_status not in {"evaluation_passed", "final_candidate"}
            or not record.full_diff.strip()
            or _sha(Path(candidate_ref.path).read_bytes()) != candidate_ref.candidate_sha256):
        raise CandidateStoreError("candidate_finalization_identity_failed")
    return record.full_diff
