"""原生 B5 的成本路由适配器。

路由选择完全委托 ``src.cost_router.CostRouter``。统计或成本未测量时只记录
回退，不把静态零成本臆造为可避免模型调用的收益。
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from src.cost_router import CostRouter, route_from_document
import uuid


VALID_ROUTING_POLICIES = frozenset(("dynamic_cost", "fixed_order", "cheapest_first", "reuse_only"))

_EXPECTS_FALLBACK_PROBE_ID = {
    "patch_applies": "DJ-P01",
    "syntax_ok": "DJ-P02",
    "test_result": "DJ-P03",
    "regression_free": "DJ-P04",
}


def _augment_document_for_cross_repo(document: dict[str, Any], candidates: list[Any]) -> dict[str, Any]:
    """为跨仓库探针按语义角色（expects）补充经验统计映射，不修改磁盘文件。"""
    probes_list = document.get("probes")
    if not isinstance(probes_list, list):
        return document
    by_id = {str(item.get("probe_id")): item for item in probes_list if isinstance(item, dict)}
    extras = []
    for cand in candidates:
        pid = getattr(cand, "probe_id", None)
        if not pid or pid in by_id:
            continue
        expects = getattr(cand, "expects", None)
        fallback_id = _EXPECTS_FALLBACK_PROBE_ID.get(str(expects or ""))
        if fallback_id and fallback_id in by_id:
            cloned = dict(by_id[fallback_id])
            cloned["probe_id"] = pid
            cloned["cross_repo_mapped_from"] = fallback_id
            extras.append(cloned)
            by_id[pid] = cloned
    if not extras:
        return document
    augmented = dict(document)
    augmented["probes"] = list(probes_list) + extras
    return augmented


class NativeRouter:
    def __init__(
        self,
        *,
        stats_path: Path,
        c_llm_usd: float | None,
        routing_policy: str = "dynamic_cost",
    ):
        if routing_policy not in VALID_ROUTING_POLICIES:
            raise ValueError(f"routing_policy_invalid: {routing_policy}")
        self.document = json.loads(stats_path.read_text(encoding="utf-8"))
        self.c_llm_usd = c_llm_usd
        self.routing_policy = routing_policy

    def decide(self, probes: list[Any], *, budget_remaining_usd: float | None,
               context: dict | None = None) -> dict[str, Any]:
        """对可执行探针作可回放决定；所有策略共享相同的安全与验证义务。"""
        context = context or {}
        base_meta = {
            "routing_policy": self.routing_policy,
            "probe_stats_status": self.document.get("status"),
            "decision_id": uuid.uuid4().hex,
            "state_hash": context.get("state_hash"),
        }
        if budget_remaining_usd is not None and budget_remaining_usd <= 0:
            return base_meta | {
                "decision": {"action": "BLOCKED", "chosen_probe": None, "reason": "budget_exhausted"},
                "eligible_probes": [],
            }
        if context.get("negative_lookup_patterns"):
            return base_meta | {
                "decision": {
                    "action": "EXPAND_NEGATIVE_LOOKUP",
                    "chosen_probe": "repository_lookup",
                    "reason": "repeated_negative_lookup_same_state",
                },
                "eligible_probes": ["repository_lookup"],
            }
        if context.get("required_public_check"):
            return base_meta | {
                "decision": {
                    "action": "RUN_REQUIRED_PUBLIC_CHECK",
                    "chosen_probe": "public_reproduction",
                    "reason": "execute_declared_validation_obligation",
                },
                "eligible_probes": [item.probe_id for item in probes],
            }
        reusable = context.get("reusable_evidence") or {}
        if reusable:
            return base_meta | {
                "decision": {
                    "action": "REUSE_EVIDENCE",
                    "chosen_probe": reusable["probe_id"],
                    "reason": "exact_same_state_fact",
                },
                "eligible_probes": [item.probe_id for item in probes],
                "evidence_id": reusable["evidence_id"],
            }
        if self.routing_policy == "reuse_only":
            return base_meta | {
                "decision": {
                    "action": "CALL_LLM_OR_BLOCK",
                    "chosen_probe": None,
                    "reason": "reuse_only_no_optional_probe",
                },
                "eligible_probes": [item.probe_id for item in probes],
            }
        if self.routing_policy == "fixed_order":
            if probes:
                chosen = probes[0]
                return base_meta | {
                    "decision": {
                        "action": "RUN_PROBE",
                        "chosen_probe": chosen.probe_id,
                        "reason": "fixed_order_deterministic_probe",
                    },
                    "chosen_argv": list(chosen.argv),
                    "eligible_probes": [item.probe_id for item in probes],
                }
            return base_meta | {
                "decision": {
                    "action": "CALL_LLM_OR_BLOCK",
                    "chosen_probe": None,
                    "reason": "fixed_order_no_eligible_probe",
                },
                "eligible_probes": [],
            }
        if self.routing_policy == "cheapest_first":
            if probes:
                def _probe_cost(item: Any) -> float:
                    val = getattr(item.probe, "estimated_cost_usd", None)
                    if val is None:
                        val = getattr(item.probe, "cost_usd", None)
                    return float(val) if val is not None else float("inf")
                chosen = min(probes, key=lambda item: (_probe_cost(item), item.probe_id))
                return base_meta | {
                    "decision": {
                        "action": "RUN_PROBE",
                        "chosen_probe": chosen.probe_id,
                        "reason": "cheapest_first_probe",
                    },
                    "chosen_argv": list(chosen.argv),
                    "eligible_probes": [item.probe_id for item in probes],
                }
            return base_meta | {
                "decision": {
                    "action": "CALL_LLM_OR_BLOCK",
                    "chosen_probe": None,
                    "reason": "cheapest_first_no_eligible_probe",
                },
                "eligible_probes": [],
            }
        if self.c_llm_usd is None:
            return base_meta | {
                "decision": {
                    "action": "CALL_LLM_OR_BLOCK",
                    "chosen_probe": None,
                    "reason": "model_call_cost_unmeasured",
                },
                "eligible_probes": [item.probe_id for item in probes],
            }
        candidates = [item.probe for item in probes]
        routed_doc = _augment_document_for_cross_repo(self.document, candidates)
        decision = route_from_document(routed_doc, self.c_llm_usd, candidates,
                                       budget_remaining_usd=budget_remaining_usd)
        return base_meta | {
            "decision": asdict(decision),
            "chosen_argv": next((list(item.argv) for item in probes if item.probe_id == decision.chosen_probe), None),
            "eligible_probes": [item.probe_id for item in probes],
        }
