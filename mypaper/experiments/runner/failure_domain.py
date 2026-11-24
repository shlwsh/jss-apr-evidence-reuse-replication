"""按冻结策略聚合失败域，结果状态不参与失败域排序。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


FAILURE_DOMAINS = (
    "qualification_failure", "archive_failure", "protocol_failure",
    "precheck_failure", "public_verification_failure",
    "independent_evaluation_failure", "infrastructure_failure", "budget_exhausted",
)
OUTCOME_STATUSES = ("no_candidate", "evaluation_pending", "final_candidate", "inconclusive")


class FailureDomainError(ValueError):
    pass


def _validate_precedence(precedence: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(precedence, Sequence) or isinstance(precedence, (str, bytes)):
        raise FailureDomainError("failure_domain_precedence_invalid")
    values = tuple(precedence)
    if (len(values) != len(set(values)) or set(values) != set(FAILURE_DOMAINS)):
        raise FailureDomainError("failure_domain_precedence_incomplete")
    return values


def resolve_primary_failure_domain(
    candidates: Sequence[tuple[str, str | None]],
    precedence: Sequence[str],
) -> tuple[str | None, tuple[str, ...]]:
    ordered = _validate_precedence(precedence)
    observed = []
    for source, domain in candidates:
        if not isinstance(source, str) or not source:
            raise FailureDomainError("failure_domain_source_invalid")
        if domain in (None, "", "no_candidate"):
            continue
        if domain not in FAILURE_DOMAINS:
            raise FailureDomainError("failure_domain_unknown")
        if domain not in observed:
            observed.append(domain)
    if not observed:
        return None, ()
    rank = {domain: index for index, domain in enumerate(ordered)}
    observed.sort(key=rank.__getitem__)
    return observed[0], tuple(observed[1:])


def build_failure_summary(
    result_doc: Mapping[str, Any],
    *,
    precedence: Sequence[str],
) -> dict[str, Any]:
    candidates = []
    for source, value in (
        ("diagnostic", result_doc.get("failure_domain")),
        ("agent", (result_doc.get("agent") or {}).get("failure_domain")),
        ("candidate_evaluation", (result_doc.get("candidate_evaluation") or {}).get("failure_domain")),
        ("qualification", (result_doc.get("qualification_summary") or {}).get("failure_domain")),
    ):
        candidates.append((source, value))
    primary, contributing = resolve_primary_failure_domain(candidates, precedence)
    evaluation_status = str((result_doc.get("candidate_evaluation") or {}).get("evaluation_status") or "")
    agent_outcome = str((result_doc.get("agent") or {}).get("outcome_status") or "")
    top_outcome = str(result_doc.get("outcome_status") or "")
    if primary is None:
        if evaluation_status in {"FINAL_CANDIDATE", "final_candidate"}:
            outcome_status = "final_candidate"
        elif evaluation_status in {"EVALUATION_PENDING", "evaluation_pending"} or agent_outcome == "evaluation_pending":
            outcome_status = "evaluation_pending"
        elif top_outcome == "no_candidate" or agent_outcome == "no_candidate" or not result_doc.get("agent"):
            outcome_status = "no_candidate"
        else:
            outcome_status = "inconclusive"
    else:
        outcome_status = "inconclusive"
    reason_codes = []
    for record in (
        result_doc.get("public_scope_preflight") or {},
        result_doc.get("candidate_evaluation") or {},
    ):
        for value in record.get("reason_codes", record.get("reasons", ())):
            if isinstance(value, str) and value and value not in reason_codes:
                reason_codes.append(value)
    return {
        "primary_failure_domain": primary,
        "contributing_failure_domains": list(contributing),
        "outcome_status": outcome_status,
        "reason_codes": reason_codes,
    }
