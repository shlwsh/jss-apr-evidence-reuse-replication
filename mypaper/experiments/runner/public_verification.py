"""版本锁定的公开测试身份、预检与候选差分。"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from experiments.runner.public_result_sink import (
    SinkInstallResult,
    collect_sink_records,
    install_public_result_sink,
    parse_sink_ndjson,
    validate_identity_completeness,
)


PUBLIC_REASON_CODES = {
    name: name for name in (
        "public_scope_identity_unavailable",
        "public_scope_identity_incomplete",
        "public_scope_identity_ambiguous",
        "public_scope_duplicate_rejected_by_policy",
        "public_scope_identity_status_conflict",
        "public_scope_not_tracked",
        "public_scope_not_in_preflight",
        "public_scope_guard_regressed",
        "public_scope_incomplete_coverage",
        "public_scope_not_discriminating",
        "public_scope_baseline_red",
        "result_sink_install_failed",
        "result_sink_identity_mismatch",
        "public_test_mapping_missing_or_invalid",
        "public_scope_label_limit_exceeded",
        "public_scope_timeout",
        "public_scope_policy_invalid",
        "excluded_baseline_red",
        "mode_downgraded_to_baseline_failure",
        "public_scope_status_error",
        "public_scope_status_skipped",
        "public_scope_status_unknown",
        "baseline_skipped_excluded",
    )
}

# 基线状态到稳定子码的映射。只用于聚合归因，不携带任何测试身份。
_UNCLOSED_STATUS_SUBCODES = {
    "ERROR": "public_scope_status_error",
    "SKIPPED": "public_scope_status_skipped",
    "UNKNOWN": "public_scope_status_unknown",
}


class PublicVerificationError(ValueError):
    """公开验证失败。

    ``status_counts`` 仅在状态闭合失败时填充，键为状态名、值为计数，
    不包含测试 ID，可安全写入诊断摘要。
    """

    def __init__(self, message: str = "", *, status_counts: Mapping[str, int] | None = None):
        super().__init__(message)
        self.status_counts = dict(status_counts) if status_counts else None


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _profile_raw(profile: Any) -> Mapping[str, Any]:
    if isinstance(profile, Mapping):
        return profile
    raw = getattr(profile, "raw", None)
    return raw if isinstance(raw, Mapping) else {}


@dataclass(frozen=True)
class PublicSignalPolicy:
    mode: str
    identity_source: str
    duplicate_policy: str
    require_public_discrimination: bool
    fail_on_baseline_scope_red: bool
    max_scope_labels: int
    scope_timeout_seconds: int
    policy_sha256: str
    result_sink_sha256: str
    failure_domain_precedence: tuple[str, ...] = ()
    # reject：基线含 SKIPPED 即整体拒绝（历史默认）。
    # exclude_non_signal：仅 SKIPPED 的基线项视为非信号项并从期望集剔除，
    # ERROR/UNKNOWN 仍然 fail-closed。
    baseline_skipped_policy: str = "reject"


_BASELINE_SKIPPED_POLICIES = ("reject", "exclude_non_signal")


def resolve_public_signal_policy(
    profile: Any,
    verification_config: Mapping[str, Any],
    policy_document: Mapping[str, Any],
) -> PublicSignalPolicy:
    required = (
        "schema_version", "policy_id", "scope", "mode", "identity_source", "duplicate_policy",
        "require_public_discrimination", "fail_on_baseline_scope_red",
        "max_scope_labels", "scope_timeout_seconds",
        "result_sink_sha256", "failure_domain_precedence",
    )
    if not isinstance(policy_document, Mapping) or any(
            key not in policy_document for key in required):
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    if (policy_document.get("schema_version") != "2.0"
            or policy_document.get("scope") != "exploratory_engineering_only"
            or not isinstance(policy_document.get("policy_id"), str)
            or not policy_document.get("policy_id")):
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    mode = policy_document["mode"]
    identity_source = policy_document["identity_source"]
    duplicate_policy = policy_document["duplicate_policy"]
    if mode not in {"regression_guard", "baseline_failure_required"}:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    if identity_source not in {"structured_sink", "text_verbose"}:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    if duplicate_policy not in {"reject", "dedupe_identical_id"}:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    for field in ("require_public_discrimination", "fail_on_baseline_scope_red"):
        if not isinstance(policy_document[field], bool):
            raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    for field in ("max_scope_labels", "scope_timeout_seconds"):
        value = policy_document[field]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    sink_sha = policy_document["result_sink_sha256"]
    if not isinstance(sink_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sink_sha):
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    if not isinstance(policy_document["failure_domain_precedence"], list) or not all(
            isinstance(item, str) and item for item in policy_document["failure_domain_precedence"]):
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    try:
        from experiments.runner.failure_domain import _validate_precedence
        _validate_precedence(policy_document["failure_domain_precedence"])
    except (ImportError, ValueError) as exc:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"]) from exc
    skipped_policy = policy_document.get("baseline_skipped_policy", "reject")
    if skipped_policy not in _BASELINE_SKIPPED_POLICIES:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    verification_config = verification_config or {}
    if verification_config.get("public_signal_policy_ref") is None or verification_config.get("result_sink_ref") is None:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    raw = _profile_raw(profile)
    declared = ((raw.get("test_discovery") or {}).get("identity_source"))
    if declared != identity_source:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    sink_contract = ((raw.get("test_discovery") or {}).get("result_sink_contract_version"))
    if identity_source == "structured_sink" and sink_contract != "1":
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    return PublicSignalPolicy(
        mode=mode,
        identity_source=identity_source,
        duplicate_policy=duplicate_policy,
        require_public_discrimination=policy_document["require_public_discrimination"],
        fail_on_baseline_scope_red=policy_document["fail_on_baseline_scope_red"],
        max_scope_labels=policy_document["max_scope_labels"],
        scope_timeout_seconds=policy_document["scope_timeout_seconds"],
        policy_sha256=_canonical_sha(dict(policy_document)),
        result_sink_sha256=sink_sha,
        failure_domain_precedence=tuple(policy_document["failure_domain_precedence"]),
        baseline_skipped_policy=skipped_policy,
    )


@dataclass(frozen=True)
class VerificationPlan:
    command: tuple[str, ...]
    command_sha256: str
    parser_ref: str
    expected_test_ids: tuple[str, ...]
    environment_sha256: str
    source_snapshot_sha256: str
    verification_plan_sha256: str
    scope: str
    identity_source: str
    result_sink_sha256: str | None
    signal_mode: str
    duplicate_policy: str
    scope_preflight_sha256: str | None = None
    # 基线中仅 SKIPPED 且被策略剔除的非信号测试 ID；候选侧若上报这些 ID 不计入 extra。
    excluded_test_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TestResultSet:
    results: Mapping[str, str]
    duplicates: tuple[str, ...] = ()
    unknown_ids: tuple[str, ...] = ()
    occurrences: Mapping[str, int] | None = None
    conflicts: tuple[str, ...] = ()
    summary_records: tuple[Mapping[str, Any], ...] = ()
    reported_tests_run: int | None = None
    identity_source: str | None = None
    reason_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PublicBaseline:
    plan: VerificationPlan
    result_set: TestResultSet
    public_f2p: tuple[str, ...]
    public_p2p: tuple[str, ...]
    signal_mode: str
    scope_preflight_sha256: str | None = None
    signal_policy: PublicSignalPolicy | None = None


@dataclass(frozen=True)
class PublicDelta:
    plan_sha256: str
    command_sha256: str
    environment_sha256: str
    scope: str
    expected: tuple[str, ...]
    missing: tuple[str, ...]
    skipped: tuple[str, ...]
    duplicates: tuple[str, ...]
    invalid: tuple[str, ...]
    f2p_passed: tuple[str, ...]
    f2p_failed: tuple[str, ...]
    p2p_regressed: tuple[str, ...]
    coverage_complete: bool
    signal_mode: str
    guard_status: str
    discrimination_source: str
    identity_source: str
    scope_preflight_sha256: str | None = None
    duplicate_occurrences: int = 0
    reason_codes: tuple[str, ...] = ()
    result_sink_sha256: str | None = None

    @property
    def has_discriminating_change(self) -> bool:
        return bool(self.f2p_passed)


@dataclass(frozen=True)
class ScopePreflight:
    preflight_sha256: str
    labels: tuple[str, ...]
    command_template: str
    command_sha256: str
    identity_source: str
    result_sink_sha256: str | None
    duplicate_policy: str
    signal_mode: str
    expected_test_ids: tuple[str, ...]
    baseline_status: Mapping[str, str]
    reported_tests_run: int
    source_snapshot_sha256: str
    environment_sha256: str
    evidence: Mapping[str, Any]
    reasons: tuple[str, ...] = ()
    label_test_ids: Mapping[str, tuple[str, ...]] | None = None
    parser_ref: str = ""
    sink_dir: str | None = None
    sink_path: str | None = None
    signal_policy: PublicSignalPolicy | None = None
    excluded_test_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class LocalizedScope:
    labels: tuple[str, ...]
    expected_test_ids: tuple[str, ...]
    baseline_status: Mapping[str, str]
    subset_sha256: str
    excluded_test_ids: tuple[str, ...] = ()


def build_public_verification_plan(
    profile: Mapping[str, Any],
    source_snapshot: Mapping[str, Any],
    policy: Mapping[str, Any],
    *,
    identity_source: str,
    result_sink_sha256: str | None,
    signal_mode: str,
    scope_preflight_sha256: str | None = None,
    duplicate_policy: str,
) -> VerificationPlan:
    command = profile.get("public_command")
    expected = policy.get("expected_test_ids")
    parser_ref = profile.get("parser_ref")
    env_sha = source_snapshot.get("environment_sha256")
    source_sha = source_snapshot.get("source_sha256")
    scope = policy.get("scope")
    if not isinstance(command, list) or not command or not all(isinstance(x, str) and x for x in command):
        raise PublicVerificationError("public command must be a nonempty argv")
    if not isinstance(expected, list) or not expected or not all(isinstance(x, str) and x for x in expected):
        raise PublicVerificationError("expected public test ids must be explicit and nonempty")
    if len(expected) != len(set(expected)):
        raise PublicVerificationError("duplicate expected test id")
    if not isinstance(parser_ref, str) or not parser_ref or not isinstance(scope, str) or not scope:
        raise PublicVerificationError("parser_ref and scope are required")
    for label, value in (("environment_sha256", env_sha), ("source_sha256", source_sha)):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise PublicVerificationError("{} missing or malformed".format(label))
    from src.evidence_store import command_sha256
    command_sha = command_sha256(command)
    if identity_source not in {"structured_sink", "text_verbose"}:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    if signal_mode not in {"regression_guard", "baseline_failure_required"}:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    if duplicate_policy not in {"reject", "dedupe_identical_id"}:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    if identity_source == "structured_sink" and (
            not isinstance(result_sink_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", result_sink_sha256)):
        raise PublicVerificationError(PUBLIC_REASON_CODES["result_sink_identity_mismatch"])
    identity = {
        "command_sha256": command_sha,
        "expected_test_ids": sorted(expected),
        "parser_ref": parser_ref,
        "environment_sha256": env_sha,
        "source_snapshot_sha256": source_sha,
        "scope": scope,
        "identity_source": identity_source,
        "result_sink_sha256": result_sink_sha256,
        "signal_mode": signal_mode,
        "scope_preflight_sha256": scope_preflight_sha256,
        "duplicate_policy": duplicate_policy,
    }
    return VerificationPlan(
        tuple(command), command_sha, parser_ref, tuple(sorted(expected)),
        str(env_sha), str(source_sha), _canonical_sha(identity), str(scope),
        str(identity_source), result_sink_sha256, str(signal_mode),
        str(duplicate_policy), scope_preflight_sha256,
    )


def parse_public_results(
    log: Any,
    parser_ref: str | Callable[..., Any],
    *,
    result_sink_sha256: str | None = None,
    duplicate_policy: str,
    identity_source: str,
    phase: str | None = None,
    text_parser: Callable[..., Any] | None = None,
    expected_test_ids: Sequence[str] | None = None,
    ran_count: int | None = None,
    excluded_test_ids: Sequence[str] = (),
) -> TestResultSet:
    """解析结构化 sink；旧文本解析必须由调用方显式传入锁定 callable。

    ``excluded_test_ids`` 是基线中被策略剔除的非信号项：候选侧上报这些 ID
    既不算 extra，也不进入返回的结果集；其余完整性校验保持不变。
    """
    if callable(parser_ref):
        rows = parser_ref(log)
        if isinstance(rows, TestResultSet):
            return rows
        if isinstance(rows, Mapping):
            rows = [{"test_id": key, "status": value} for key, value in rows.items()]
        if not isinstance(rows, Sequence):
            raise PublicVerificationError("parser result must be a sequence")
        results: dict[str, str] = {}
        occurrences: dict[str, int] = {}
        conflicts: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping) or not row.get("test_id"):
                raise PublicVerificationError("parser emitted an invalid result row")
            test_id = str(row["test_id"])
            status = str(row.get("status", "UNKNOWN")).upper()
            if status not in {"PASSED", "FAILED", "SKIPPED", "ERROR", "UNKNOWN"}:
                raise PublicVerificationError("parser emitted an unknown status")
            occurrences[test_id] = occurrences.get(test_id, 0) + 1
            if test_id in results and results[test_id] != status:
                conflicts.add(test_id)
            else:
                results[test_id] = status
        duplicates = tuple(sorted(
            key for key, count in occurrences.items()
            if count > 1 and duplicate_policy == "reject"))
        return TestResultSet(results, duplicates, (), occurrences,
                             tuple(sorted(conflicts)), (), None, identity_source)
    if not isinstance(parser_ref, str):
        raise PublicVerificationError("parser_ref_unresolved")
    if parser_ref.startswith("sink_ndjson@"):
        digest = parser_ref.partition("@")[2]
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest != result_sink_sha256:
            raise PublicVerificationError(PUBLIC_REASON_CODES["result_sink_identity_mismatch"])
        try:
            parsed = parse_sink_ndjson(log, duplicate_policy=duplicate_policy, phase=phase)
        except (TypeError, ValueError) as exc:
            raise PublicVerificationError(str(exc)) from exc
        excluded = frozenset(excluded_test_ids or ())
        if expected_test_ids is not None:
            # 被剔除项只在候选实际上报时才计入已知集合，缺失不算 missing。
            expected_for_validation = (
                set(expected_test_ids) | (excluded & set(parsed.results)))
        else:
            expected_for_validation = parsed.results
        reason_codes = validate_identity_completeness(
            parsed, expected_for_validation,
            ran_count=ran_count, duplicate_policy=duplicate_policy,
            present=bool(parsed.results)).reason_codes
        if not excluded:
            return TestResultSet(
                parsed.results, parsed.duplicates, (), parsed.occurrences,
                parsed.conflicts, parsed.summary_records, parsed.reported_tests_run,
                parsed.identity_source, reason_codes,
            )
        return TestResultSet(
            {key: value for key, value in parsed.results.items() if key not in excluded},
            tuple(item for item in parsed.duplicates if item not in excluded), (),
            {key: value for key, value in (parsed.occurrences or {}).items()
             if key not in excluded},
            tuple(item for item in parsed.conflicts if item not in excluded),
            parsed.summary_records, parsed.reported_tests_run,
            parsed.identity_source, reason_codes,
        )
    if parser_ref.startswith("algorithm_code_02@") and callable(text_parser):
        return parse_public_results(log, text_parser, duplicate_policy=duplicate_policy,
                                    identity_source=identity_source)
    raise PublicVerificationError("parser_ref_unresolved")


def _delta(baseline: PublicBaseline, candidate: TestResultSet, signal_mode: str) -> PublicDelta:
    if (baseline.signal_mode != baseline.plan.signal_mode
            or signal_mode != baseline.plan.signal_mode):
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    expected = set(baseline.plan.expected_test_ids)
    excluded = set(baseline.plan.excluded_test_ids or ())
    if excluded and (excluded & set(candidate.results) or excluded & set(candidate.duplicates)
                     or excluded & set(candidate.conflicts)):
        # 非信号项不参与覆盖/回归判定；解析器未剔除时在此兜底。
        candidate = replace(
            candidate,
            results={k: v for k, v in candidate.results.items() if k not in excluded},
            duplicates=tuple(i for i in candidate.duplicates if i not in excluded),
            conflicts=tuple(i for i in candidate.conflicts if i not in excluded),
            occurrences=({k: v for k, v in candidate.occurrences.items() if k not in excluded}
                         if candidate.occurrences else candidate.occurrences),
        )
    missing = tuple(sorted(expected - set(candidate.results)))
    extra = tuple(sorted(set(candidate.results) - expected))
    skipped = tuple(sorted(test_id for test_id in expected if candidate.results.get(test_id) == "SKIPPED"))
    f2p_passed = tuple(test_id for test_id in baseline.public_f2p if candidate.results.get(test_id) == "PASSED")
    f2p_failed = tuple(test_id for test_id in baseline.public_f2p if candidate.results.get(test_id) != "PASSED")
    p2p_regressed = tuple(test_id for test_id in baseline.public_p2p if candidate.results.get(test_id) != "PASSED")
    duplicate_occurrences = sum(
        max(0, count - 1) for count in (candidate.occurrences or {}).values())
    duplicates = tuple(sorted(set(candidate.duplicates) | set(extra)))
    invalid = tuple(sorted(
        test_id for test_id in expected
        if candidate.results.get(test_id) not in {"PASSED", "FAILED", "SKIPPED"}))
    identity_mismatch = (
        baseline.result_set.identity_source != baseline.plan.identity_source
        or candidate.identity_source != baseline.plan.identity_source)
    coverage = not (missing or skipped or duplicates or invalid or candidate.conflicts
                    or identity_mismatch)
    reasons: list[str] = list(candidate.reason_codes)
    if identity_mismatch:
        reasons.append(PUBLIC_REASON_CODES["result_sink_identity_mismatch"])
    if candidate.conflicts:
        reasons.append(PUBLIC_REASON_CODES["public_scope_identity_status_conflict"])
    if missing or extra or skipped or invalid or not coverage:
        reasons.append(PUBLIC_REASON_CODES["public_scope_incomplete_coverage"])
    guard_status = "passed" if coverage and not p2p_regressed and not f2p_failed else "regressed"
    if signal_mode == "baseline_failure_required":
        discrimination = "public_f2p"
        if not f2p_passed:
            guard_status = "incomplete"
            reasons.append(PUBLIC_REASON_CODES["public_scope_not_discriminating"])
    elif signal_mode == "regression_guard":
        discrimination = "independent_evaluator"
        if p2p_regressed:
            guard_status = "regressed"
            reasons.append(PUBLIC_REASON_CODES["public_scope_guard_regressed"])
    else:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    return PublicDelta(
        baseline.plan.verification_plan_sha256, baseline.plan.command_sha256,
        baseline.plan.environment_sha256, baseline.plan.scope,
        baseline.plan.expected_test_ids, missing, skipped, duplicates, invalid,
        f2p_passed, f2p_failed, p2p_regressed, coverage, signal_mode,
        guard_status, discrimination, baseline.plan.identity_source,
        baseline.scope_preflight_sha256,
        duplicate_occurrences, tuple(dict.fromkeys(reasons)),
        baseline.plan.result_sink_sha256,
    )


def evaluate_public_signal(
    baseline: PublicBaseline,
    candidate: TestResultSet,
    policy: PublicSignalPolicy,
) -> PublicDelta:
    if not isinstance(policy, PublicSignalPolicy):
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_policy_invalid"])
    if (policy.mode != baseline.plan.signal_mode
            or policy.identity_source != baseline.plan.identity_source
            or policy.result_sink_sha256 != baseline.plan.result_sink_sha256):
        raise PublicVerificationError(PUBLIC_REASON_CODES["result_sink_identity_mismatch"])
    return _delta(baseline, candidate, policy.mode)


def compare_public_results(baseline: PublicBaseline, candidate: TestResultSet) -> PublicDelta:
    """兼容旧调用点；新执行路径应显式使用 ``evaluate_public_signal``。"""
    return _delta(baseline, candidate, baseline.signal_mode)


def public_signal_satisfied(delta: PublicDelta, evidence_refs: Sequence[Mapping[str, Any]]) -> bool:
    if (not delta.coverage_complete or delta.missing or delta.skipped or delta.duplicates
            or delta.invalid or delta.f2p_failed or delta.p2p_regressed):
        return False
    if delta.signal_mode == "regression_guard":
        if delta.guard_status != "passed":
            return False
    elif delta.signal_mode == "baseline_failure_required":
        if not delta.f2p_passed:
            return False
    else:
        return False
    expected_identity = (delta.plan_sha256, delta.command_sha256,
                         delta.environment_sha256, delta.scope)
    for evidence in evidence_refs:
        identity = (evidence.get("verification_plan_sha256"),
                    evidence.get("command_sha256"), evidence.get("h_env"),
                    evidence.get("scope"))
        preflight_matches = (
            delta.scope_preflight_sha256 is None
            or evidence.get("scope_preflight_sha256") == delta.scope_preflight_sha256)
        if (identity == expected_identity and preflight_matches
                and evidence.get("status") == "PASS"
                and evidence.get("evidence_kind") == "public_test"):
            return True
    return False


def has_discriminating_public_evidence(
    delta: PublicDelta, evidence_refs: Sequence[Mapping[str, Any]]
) -> bool:
    """兼容别名，按 legacy F2P 区分策略执行。"""
    if delta.signal_mode != "baseline_failure_required":
        return False
    return public_signal_satisfied(delta, evidence_refs)


def persist_evidence_blob(evidence_root: Path, relpath: str, payload: bytes) -> dict[str, Any]:
    root = Path(evidence_root).resolve()
    target = (root / relpath).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise PublicVerificationError("evidence_path_outside_root") from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = _sha256(payload)
    if target.exists():
        if _sha256(target.read_bytes()) != digest:
            raise PublicVerificationError("evidence_conflict")
    else:
        target.write_bytes(payload)
    return {"path": target.relative_to(root).as_posix(), "sha256": digest,
            "bytes": len(payload)}


def _assert_public_only(paths: Sequence[str]) -> None:
    for value in paths:
        normalized = str(value).replace("\\", "/")
        if normalized.startswith("/") or ".." in normalized.split("/") or not normalized.startswith("tests/"):
            raise PublicVerificationError("public_evidence_path_not_public")


def _execute(container: Any, execute: Any, command: str, timeout: int, kind: str):
    if callable(execute):
        try:
            return execute(command, kind=kind, timeout=timeout)
        except TypeError:
            return execute(command, timeout=timeout)
    method = getattr(container, "exec", None) or getattr(container, "run", None)
    if method is None:
        raise PublicVerificationError("container_execution_unavailable")
    return method(command, timeout=timeout)


def _ran_count(output: str) -> int | None:
    matches = re.findall(r"^Ran\s+(\d+)\s+tests?\b", output or "", flags=re.MULTILINE)
    return sum(int(item) for item in matches) if matches else None


def preflight_public_scope(
    container: Any,
    profile: Any,
    task: Any,
    *,
    execute: Any,
    evidence_root: Path,
    source_snapshot_sha256: str,
    environment_sha256: str,
    policy: PublicSignalPolicy,
    sink_dir: str,
    sink: Any = None,
    text_parser: Callable[..., Any] | None = None,
    parser_sha256: str | None = None,
) -> ScopePreflight:
    """在 AgentLoop 和模型初始化之前执行全画像公开范围基线。"""
    raw = _profile_raw(profile)
    discovery = raw.get("test_discovery") or {}
    form = getattr(profile, "test_command_form", None)
    if not isinstance(form, str):
        form = ((raw.get("environment") or {}).get("setup") or {}).get("test_command_form")
    if (discovery.get("framework") != "django_custom_runner"
            or not isinstance(form, str) or form.count("<test_label>") != 1):
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_test_mapping_missing_or_invalid"])
    if (policy.identity_source == "text_verbose"
            and (not isinstance(parser_sha256, str)
                 or not re.fullmatch(r"[0-9a-f]{64}", parser_sha256))):
        raise PublicVerificationError("parser_ref_unresolved")
    related = discovery.get("related_test_labels_by_source_path") or {}
    if not isinstance(related, Mapping) or not related:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_test_mapping_missing_or_invalid"])
    labels = []
    for values in related.values():
        if (not isinstance(values, list) or not values
                or any(not isinstance(item, str)
                       or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", item)
                       or ".." in item.split(".") for item in values)):
            raise PublicVerificationError(PUBLIC_REASON_CODES["public_test_mapping_missing_or_invalid"])
        labels.extend(values)
    labels = tuple(sorted(set(labels)))
    if len(labels) > policy.max_scope_labels:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_label_limit_exceeded"])
    roots = tuple("tests/" + label.replace(".", "/") for label in labels)
    _assert_public_only(roots)
    lookup_command = "cd /testbed && git ls-files -- {}".format(
        " ".join(shlex.quote(item) for item in roots))
    lookup = _execute(container, execute, lookup_command,
                      policy.scope_timeout_seconds, "public_test_scope_probe")
    tracked = [line.strip().replace("\\", "/")
               for line in (getattr(lookup, "stdout", "") or "").splitlines()]
    if (getattr(lookup, "exit_code", 1) != 0 or not all(
            any(path == root or path == root + ".py" or path.startswith(root + "/")
                for path in tracked) for root in roots)):
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_not_tracked"])

    installed = sink
    sink_directory = sink_dir
    sink_dir = None
    result_path = None
    sink_sha = policy.result_sink_sha256
    if policy.identity_source == "structured_sink":
        if not isinstance(sink_directory, str) or not sink_directory:
            raise PublicVerificationError(PUBLIC_REASON_CODES["result_sink_install_failed"])
        sink_path = Path(__file__).with_name("public_result_sink.py")
        sink_bytes = sink_path.read_bytes()
        sink_sha = _sha256(sink_bytes)
        if sink_sha != getattr(policy, "result_sink_sha256", sink_sha):
            raise PublicVerificationError(PUBLIC_REASON_CODES["result_sink_identity_mismatch"])
        if installed is None or not getattr(installed, "present", False):
            installed = install_public_result_sink(
                container, sink_bytes, sink_dir=sink_directory, sink_sha256=sink_sha,
                timeout_seconds=policy.scope_timeout_seconds)
        if not getattr(installed, "present", False):
            raise PublicVerificationError(PUBLIC_REASON_CODES["result_sink_install_failed"])
        if getattr(installed, "source_sha256", None) != sink_sha:
            raise PublicVerificationError(PUBLIC_REASON_CODES["result_sink_identity_mismatch"])
        sink_dir = str(installed.sink_dir)
        result_path = sink_dir.rstrip("/") + "/results.jsonl"
        reset = _execute(container, execute, ": > {}".format(shlex.quote(result_path)),
                         policy.scope_timeout_seconds, "public_result_sink_reset")
        if getattr(reset, "exit_code", 1) != 0:
            raise PublicVerificationError(PUBLIC_REASON_CODES["result_sink_install_failed"])
        probe_cmd = "env PYTHONPATH={}:$PYTHONPATH python -c {}".format(
            shlex.quote(sink_dir), shlex.quote("import sitecustomize; print(sitecustomize.source_sha256())"))
        probe = _execute(container, execute, probe_cmd,
                         policy.scope_timeout_seconds, "public_result_sink_probe")
        if (getattr(probe, "exit_code", 1) != 0
                or (getattr(probe, "stdout", "") or "").strip() != sink_sha):
            raise PublicVerificationError(PUBLIC_REASON_CODES["result_sink_install_failed"])

    command_by_label: dict[str, tuple[str, ...]] = {}
    label_test_ids: dict[str, tuple[str, ...]] = {}
    baseline_status: dict[str, str] = {}
    all_outputs = []
    all_sink_records = []
    reported_total = 0
    for index, label in enumerate(labels):
        raw_command = form.replace("<test_label>", shlex.quote(label))
        if policy.identity_source == "structured_sink":
            from experiments.runner.public_result_sink import build_sink_command
            phase = "baseline-{}".format(index)
            wrapped = build_sink_command(
                shlex.split(raw_command), sink_dir, result_path, phase)
        else:
            wrapped = raw_command
        command_by_label[label] = (wrapped,)
        try:
            result = _execute(container, execute, wrapped,
                              policy.scope_timeout_seconds, "public_scope_preflight")
        except TimeoutError as exc:
            raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_timeout"]) from exc
        if getattr(result, "timed_out", False):
            raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_timeout"])
        output = (getattr(result, "stdout", "") or "") + "\n" + (getattr(result, "stderr", "") or "")
        all_outputs.append("# label={} exit={}\n{}".format(label, getattr(result, "exit_code", -1), output))
        ran = _ran_count(output)
        if policy.identity_source == "structured_sink":
            records = collect_sink_records(
                container, result_path, timeout_seconds=policy.scope_timeout_seconds)
            if records is None:
                raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_identity_unavailable"])
            phase_records = []
            for record_line in records.splitlines():
                try:
                    record = json.loads(record_line)
                except ValueError:
                    continue
                if record.get("phase") == "baseline-{}".format(index):
                    phase_records.append(record_line)
            all_sink_records.extend(phase_records)
            try:
                parsed_label = parse_sink_ndjson(records, policy.duplicate_policy,
                                                 phase="baseline-{}".format(index))
            except ValueError as exc:
                raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_identity_ambiguous"]) from exc
            validation = validate_identity_completeness(
                parsed_label, parsed_label.results, ran_count=ran,
                duplicate_policy=policy.duplicate_policy,
                present=bool(parsed_label.results))
            if not validation.complete:
                reason = (PUBLIC_REASON_CODES["public_scope_identity_unavailable"]
                          if "public_scope_identity_unavailable" in validation.reason_codes
                          else PUBLIC_REASON_CODES["public_scope_identity_incomplete"])
                raise PublicVerificationError(reason + ":" + ",".join(validation.reason_codes))
            label_results = dict(parsed_label.results)
            reported_total += int(parsed_label.reported_tests_run or 0)
        else:
            if not callable(text_parser):
                raise PublicVerificationError("parser_ref_unresolved")
            parsed_text = parse_public_results(
                output, text_parser, duplicate_policy=policy.duplicate_policy,
                identity_source=policy.identity_source)
            label_results = dict(parsed_text.results)
            if (not label_results or ran is None or ran <= 0
                    or len(label_results) != ran or parsed_text.duplicates
                    or parsed_text.conflicts):
                raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_identity_incomplete"])
            reported_total += ran
        label_test_ids[label] = tuple(sorted(label_results))
        for test_id, status in label_results.items():
            if test_id in baseline_status and baseline_status[test_id] != status:
                raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_identity_status_conflict"])
            baseline_status[test_id] = status

    if not baseline_status:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_identity_unavailable"])
    status_counts: dict[str, int] = {}
    for status in baseline_status.values():
        status_counts[status] = status_counts.get(status, 0) + 1
    excluded_skipped: tuple[str, ...] = ()
    if policy.baseline_skipped_policy == "exclude_non_signal":
        # 仅剔除纯 SKIPPED 项：身份已完整，SKIPPED 只表示该环境下无信号。
        # ERROR/UNKNOWN 仍保持 fail-closed。
        excluded_skipped = tuple(sorted(
            test_id for test_id, status in baseline_status.items() if status == "SKIPPED"))
        if excluded_skipped:
            skipped_set = set(excluded_skipped)
            baseline_status = {key: value for key, value in baseline_status.items()
                               if key not in skipped_set}
            label_test_ids = {
                label: tuple(item for item in ids if item not in skipped_set)
                for label, ids in label_test_ids.items()}
            label_test_ids = {label: ids for label, ids in label_test_ids.items() if ids}
            if not baseline_status:
                raise PublicVerificationError(
                    PUBLIC_REASON_CODES["public_scope_identity_unavailable"],
                    status_counts=status_counts)
    unclosed = {status: count for status, count in status_counts.items()
                if status not in {"PASSED", "FAILED"}
                and not (excluded_skipped and status == "SKIPPED")}
    if unclosed:
        subcodes = list(dict.fromkeys(
            _UNCLOSED_STATUS_SUBCODES.get(status, _UNCLOSED_STATUS_SUBCODES["UNKNOWN"])
            for status in sorted(unclosed)))
        raise PublicVerificationError(
            PUBLIC_REASON_CODES["public_scope_identity_incomplete"] + ":" + ",".join(subcodes),
            status_counts=status_counts)
    signal_mode = policy.mode
    reasons = []
    has_red = any(status == "FAILED" for status in baseline_status.values())
    if policy.mode == "regression_guard" and has_red:
        reasons.append(PUBLIC_REASON_CODES["public_scope_baseline_red"])
        if policy.fail_on_baseline_scope_red:
            reasons.append(PUBLIC_REASON_CODES["excluded_baseline_red"])
        else:
            signal_mode = "baseline_failure_required"
            reasons.append(PUBLIC_REASON_CODES["mode_downgraded_to_baseline_failure"])
    if signal_mode == "baseline_failure_required" and not has_red:
        reasons.append(PUBLIC_REASON_CODES["public_scope_not_discriminating"])
    if excluded_skipped:
        reasons.append(PUBLIC_REASON_CODES["baseline_skipped_excluded"])

    command_template_sha = _sha256(form.encode("utf-8"))
    raw_output = "\n".join(all_outputs).encode("utf-8")
    sink_payload = (("\n".join(all_sink_records) + "\n").encode("utf-8")
                    if policy.identity_source == "structured_sink" else b"")
    identity = {
        "labels": list(labels),
        "command_template_sha256": command_template_sha,
        "identity_source": policy.identity_source,
        "result_sink_sha256": sink_sha,
        "duplicate_policy": policy.duplicate_policy,
        "signal_mode": signal_mode,
        "expected_test_ids": sorted(baseline_status),
        "baseline_status": baseline_status,
        "reported_tests_run": reported_total,
        "source_snapshot_sha256": source_snapshot_sha256,
        "environment_sha256": environment_sha256,
        "policy_sha256": policy.policy_sha256,
        "raw_log_sha256": _sha256(raw_output),
        "sink_log_sha256": _sha256(sink_payload) if policy.identity_source == "structured_sink" else None,
        "label_test_ids": {key: list(value) for key, value in sorted(label_test_ids.items())},
    }
    if excluded_skipped:
        # 仅非空时纳入身份，保证未启用剔除策略时旧哈希保持稳定。
        identity["excluded_skipped_test_ids"] = list(excluded_skipped)
    preflight_sha = _canonical_sha(identity)
    evidence = {}
    evidence["log"] = persist_evidence_blob(
        evidence_root, "raw/logs/public-scope-preflight-{}.log".format(preflight_sha), raw_output)
    if policy.identity_source == "structured_sink":
        evidence["sink"] = persist_evidence_blob(
            evidence_root,
            "raw/logs/public-scope-preflight-{}.sink.jsonl".format(preflight_sha),
            sink_payload,
        )
    preflight_doc = {**identity, "schema_version": "2.0",
                     "preflight_sha256": preflight_sha,
                     "reasons": reasons, "evidence": evidence}
    evidence["preflight"] = persist_evidence_blob(
        evidence_root, "public-scope-preflight.json",
        (json.dumps(preflight_doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return ScopePreflight(
        preflight_sha, labels, form, command_template_sha,
        policy.identity_source, sink_sha, policy.duplicate_policy,
        signal_mode, tuple(sorted(baseline_status)), dict(baseline_status),
        reported_total, source_snapshot_sha256, environment_sha256,
        evidence, tuple(reasons), label_test_ids,
        ("sink_ndjson@{}".format(sink_sha) if policy.identity_source == "structured_sink"
         else "algorithm_code_02@{}".format(parser_sha256 or "")),
        sink_dir, result_path,
        replace(policy, mode=signal_mode),
        excluded_skipped,
    )


def resolve_localized_scope(
    preflight: ScopePreflight,
    localized_paths: Sequence[str],
    profile: Any,
) -> LocalizedScope:
    related = (_profile_raw(profile).get("test_discovery") or {}).get(
        "related_test_labels_by_source_path") or {}
    labels = []
    for path in localized_paths:
        normalized = str(path).replace("\\", "/")
        values = related.get(normalized)
        if (not isinstance(values, list) or not values
                or any(not isinstance(item, str)
                       or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", item)
                       or ".." in item.split(".") for item in values)):
            raise PublicVerificationError(PUBLIC_REASON_CODES["public_test_mapping_missing_or_invalid"])
        labels.extend(values)
    labels = tuple(sorted(set(labels)))
    if not labels:
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_test_mapping_missing_or_invalid"])
    if not set(labels).issubset(set(preflight.labels)):
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_not_in_preflight"])
    id_map = preflight.label_test_ids or {}
    expected = tuple(sorted({test_id for label in labels for test_id in id_map.get(label, ())}))
    baseline = {test_id: preflight.baseline_status[test_id]
                for test_id in expected if test_id in preflight.baseline_status}
    if not expected or set(expected) != set(baseline):
        raise PublicVerificationError(PUBLIC_REASON_CODES["public_scope_identity_incomplete"])
    subset_identity = {"labels": list(labels), "expected_test_ids": list(expected),
                       "baseline_status": baseline,
                       "scope_preflight_sha256": preflight.preflight_sha256}
    excluded = tuple(preflight.excluded_test_ids or ())
    if excluded:
        subset_identity["excluded_test_ids"] = list(excluded)
    subset_sha = _canonical_sha(subset_identity)
    return LocalizedScope(labels, expected, baseline, subset_sha, excluded)


def build_localized_plan(
    preflight: ScopePreflight,
    scope: LocalizedScope,
    *,
    scope_label: str,
) -> VerificationPlan:
    from src.evidence_store import command_sha256
    command = preflight.command_template.replace(
        "<test_label>", " ".join(shlex.quote(label) for label in scope.labels))
    if preflight.identity_source == "structured_sink":
        from experiments.runner.public_result_sink import build_sink_command
        argv = shlex.split(command)
        wrapped = build_sink_command(argv, preflight.sink_dir,
                                     str(preflight.sink_path), "candidate")
        command = ": > {} && {}".format(
            shlex.quote(str(preflight.sink_path)), wrapped)
    command_tuple = (command,)
    command_sha = command_sha256([command])
    signal_mode = preflight.signal_mode
    plan_identity = {
        "command_sha256": command_sha,
        "expected_test_ids": list(scope.expected_test_ids),
        "parser_ref": preflight.parser_ref,
        "environment_sha256": preflight.environment_sha256,
        "source_snapshot_sha256": preflight.source_snapshot_sha256,
        "scope": scope_label,
        "identity_source": preflight.identity_source,
        "result_sink_sha256": preflight.result_sink_sha256,
        "signal_mode": signal_mode,
        "scope_preflight_sha256": preflight.preflight_sha256,
        "duplicate_policy": preflight.duplicate_policy,
        "localized_subset_sha256": scope.subset_sha256,
    }
    if scope.excluded_test_ids:
        plan_identity["excluded_test_ids"] = list(scope.excluded_test_ids)
    return VerificationPlan(
        command_tuple, command_sha, preflight.parser_ref,
        scope.expected_test_ids, preflight.environment_sha256,
        preflight.source_snapshot_sha256, _canonical_sha(plan_identity),
        scope_label, preflight.identity_source, preflight.result_sink_sha256,
        signal_mode, preflight.duplicate_policy, preflight.preflight_sha256,
        tuple(scope.excluded_test_ids),
    )
