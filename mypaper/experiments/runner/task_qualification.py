"""宿主侧任务资格判定；Agent admission 不包含隐藏评测材料。"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40,64}$")


@dataclass(frozen=True)
class BaselineQualification:
    admissible: bool
    expected_f2p: tuple[str, ...]
    expected_p2p: tuple[str, ...]
    observed: Mapping[str, str]
    missing: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    duplicate: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class QualificationRecord:
    dataset_sha256: str
    source_sha256: str
    base_commit: str
    image_digest: str
    profile_sha256: str
    parser_sha256: str
    environment_sha256: str
    command_sha256: str
    source_admissible: bool
    baseline: BaselineQualification
    admissible: bool
    reasons: tuple[str, ...] = ()
    record_type: str = "host_qualification"
    hidden_test_ids: tuple[str, ...] = field(default=(), repr=False)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["baseline"] = asdict(self.baseline)
        result["qualification_sha256"] = hashlib.sha256(
            json.dumps(result, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return result


@dataclass(frozen=True)
class AgentAdmission:
    admitted: bool
    base_commit: str
    image_digest: str
    profile_sha256: str
    public_profile_ref: str
    reasons: tuple[str, ...] = ()


def classify_baseline(
    evaluator_task: Mapping[str, Any], evaluation_result: Mapping[str, Any]
) -> BaselineQualification:
    """要求预期集合唯一完整；F2P 失败可作为正常基线，P2P 必须通过。"""
    f2p = tuple(str(x) for x in evaluator_task.get("f2p_ids", ()))
    p2p = tuple(str(x) for x in evaluator_task.get("p2p_ids", ()))
    observed_rows = list(evaluation_result.get("results", ()))
    ids = [str(row.get("test_id", "")) for row in observed_rows]
    observed: dict[str, str] = {}
    duplicate = tuple(sorted({item for item in ids if ids.count(item) > 1 and item}))
    for row in observed_rows:
        test_id = str(row.get("test_id", ""))
        if test_id and test_id not in observed:
            observed[test_id] = str(row.get("status", "UNKNOWN")).upper()
    expected = set(f2p) | set(p2p)
    reasons: list[str] = []
    if not f2p:
        reasons.append("empty_f2p")
    if not p2p:
        reasons.append("empty_p2p")
    if len(f2p) != len(set(f2p)) or len(p2p) != len(set(p2p)):
        reasons.append("duplicate_expected_id")
    if set(f2p) & set(p2p):
        reasons.append("f2p_p2p_overlap")
    missing = tuple(sorted((expected - set(ids)) | set(evaluation_result.get("expected_missing", ()))))
    skipped = tuple(sorted(
        {test_id for test_id in expected if observed.get(test_id) in {"SKIPPED", "SKIP"}}
        | set(evaluation_result.get("expected_skipped", ()))
    ))
    duplicate = tuple(sorted(set(duplicate) | set(evaluation_result.get("duplicate_test_ids", ()))))
    extras = set(ids) - expected
    infra = bool(evaluation_result.get("infrastructure_error")) or bool(evaluation_result.get("timed_out"))
    if missing:
        reasons.append("expected_missing")
    if skipped:
        reasons.append("expected_skipped")
    if duplicate:
        reasons.append("duplicate_observation")
    if extras:
        reasons.append("unexpected_test_ids")
    if infra:
        reasons.append("infrastructure_failure")
    collected = evaluation_result.get("tests_collected")
    if collected is not None:
        if isinstance(collected, bool) or not isinstance(collected, int) or collected <= 0:
            reasons.append("zero_or_invalid_collection")
        elif collected != len(ids):
            reasons.append("collection_count_mismatch")
    if evaluation_result.get("timed_out"):
        reasons.append("timed_out")
    if any(observed.get(test_id) != "PASSED" for test_id in p2p):
        reasons.append("p2p_not_all_passed")
    if any(observed.get(test_id) != "FAILED" for test_id in f2p):
        reasons.append("f2p_not_all_failed")
    return BaselineQualification(
        admissible=not reasons,
        expected_f2p=f2p,
        expected_p2p=p2p,
        observed=observed,
        missing=missing,
        skipped=skipped,
        duplicate=duplicate,
        reasons=tuple(dict.fromkeys(reasons)),
    )


def qualify_source(container: Any, agent_task: Any, image_lock: Mapping[str, Any]) -> dict[str, Any]:
    """对容器源码身份做最小失败关闭校验。"""
    source = dict(container) if isinstance(container, Mapping) else container.source_state()
    expected_commit = str(getattr(agent_task, "base_commit", "") or "")
    observed_commit = str(
        source.get("container_head") or source.get("base_commit") or "")
    digest = str(image_lock.get("digest", ""))
    changed = int(source.get("content_changed_file_count", -1))
    reasons = []
    if (not expected_commit or observed_commit != expected_commit
            or source.get("base_ancestor") is False):
        reasons.append("base_commit_mismatch")
    if not digest or source.get("image_digest") not in {None, digest}:
        reasons.append("image_digest_mismatch")
    if changed != 0:
        reasons.append("source_tree_changed")
    return {"admissible": not reasons, "source_state": source, "reasons": reasons}


def qualify_task(
    assets: Mapping[str, Any], source_state: Mapping[str, Any],
    baseline_result: BaselineQualification, policy: Mapping[str, Any],
) -> QualificationRecord:
    required = (
        "dataset_sha256", "source_sha256", "base_commit", "image_digest",
        "profile_sha256", "parser_sha256", "environment_sha256", "command_sha256",
    )
    missing = [key for key in required if not assets.get(key)]
    reasons = list(baseline_result.reasons)
    if missing:
        reasons.append("identity_missing:" + ",".join(missing))
    if source_state.get("admissible") is not True:
        reasons.extend(source_state.get("reasons", ("source_not_admissible",)))
    for key in (
        "dataset_sha256", "source_sha256", "profile_sha256", "parser_sha256",
        "environment_sha256", "command_sha256",
    ):
        if assets.get(key) and not _SHA256.fullmatch(str(assets[key])):
            reasons.append("identity_invalid:" + key)
    if assets.get("base_commit") and not _COMMIT.fullmatch(str(assets["base_commit"])):
        reasons.append("identity_invalid:base_commit")
    if assets.get("image_digest") and not re.fullmatch(
        r"sha256:[0-9a-f]{64}", str(assets["image_digest"])
    ):
        reasons.append("identity_invalid:image_digest")
    admissible = not reasons and baseline_result.admissible
    hidden = tuple(baseline_result.expected_f2p + baseline_result.expected_p2p)
    return QualificationRecord(
        dataset_sha256=str(assets.get("dataset_sha256", "")),
        source_sha256=str(assets.get("source_sha256", "")),
        base_commit=str(assets.get("base_commit", "")),
        image_digest=str(assets.get("image_digest", "")),
        profile_sha256=str(assets.get("profile_sha256", "")),
        parser_sha256=str(assets.get("parser_sha256", "")),
        environment_sha256=str(assets.get("environment_sha256", "")),
        command_sha256=str(assets.get("command_sha256", "")),
        source_admissible=source_state.get("admissible") is True,
        baseline=baseline_result,
        admissible=admissible,
        reasons=tuple(dict.fromkeys(reasons)),
        hidden_test_ids=hidden,
    )


def build_agent_admission(record: QualificationRecord, public_profile_ref: str) -> AgentAdmission:
    """投影为 Agent 安全字段，不序列化完整 qualification/baseline。"""
    return AgentAdmission(
        admitted=record.admissible,
        base_commit=record.base_commit,
        image_digest=record.image_digest,
        profile_sha256=record.profile_sha256,
        public_profile_ref=public_profile_ref,
        reasons=record.reasons,
    )
