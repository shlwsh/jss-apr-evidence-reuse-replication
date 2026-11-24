"""从合格、未暴露的 train 观测派生探针概率；不估造未测成功率。"""
from __future__ import annotations

import hashlib
import json
import math
from statistics import NormalDist
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


class ProbeStatsError(ValueError):
    pass


@dataclass(frozen=True)
class ProbeObservation:
    probe_id: str
    split: str
    task_key: str
    qualified: bool
    exposed: bool
    avoided_llm_action: bool | None
    source_ref: str
    source_sha256: str
    decision_id: str = ""
    state_hash: str = ""
    action_id: str = ""


def load_probe_observations(source_refs: Sequence[Mapping[str, Any]], qualification_policy: Mapping[str, Any]) -> list[ProbeObservation]:
    out: list[ProbeObservation] = []
    for ref in source_refs:
        path = Path(str(ref.get("path", "")))
        if not path.is_file():
            raise ProbeStatsError("observation source missing: {}".format(path))
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != ref.get("sha256"):
            raise ProbeStatsError("observation source hash mismatch")
        doc = json.loads(payload)
        if not isinstance(doc, dict) or not isinstance(doc.get("observations"), list):
            raise ProbeStatsError("observation document malformed")
        for row in doc["observations"]:
            if row.get("split") not in set(qualification_policy.get("allowed_splits", ("train",))):
                raise ProbeStatsError("probe observations must come from allowed train splits")
            if row.get("exposed"):
                raise ProbeStatsError("exposed observation cannot fit probe statistics")
            result = row.get("avoided_llm_action")
            if result is not None and not isinstance(result, bool):
                raise ProbeStatsError("avoided_llm_action must be boolean or unmeasured")
            out.append(ProbeObservation(str(row["probe_id"]), str(row["split"]), str(row["task_key"]), row.get("qualified") is True, False, result if row.get("qualified") is True else None, str(path), digest,
                str(row.get("decision_id", "")), str(row.get("state_hash", "")), str(row.get("action_id", ""))))
    return out


def observations_from_session_events(events: Sequence[Mapping[str, Any]], *, split: str, task_key: str,
                                      qualified: bool, exposed: bool, source_ref: str,
                                      source_sha256: str) -> list[dict[str, Any]]:
    """仅从显式 route_effect 提取观测，不推断缺失的模型调用省略。"""
    effects = {str((event.get("data") or {}).get("decision_id")): event.get("data") or {}
               for event in events if event.get("kind") == "route_effect"}
    rows = []
    for event in events:
        if event.get("kind") != "cost_route":
            continue
        data = event.get("data") or {}
        decision = data.get("decision") or {}
        probe_id = decision.get("chosen_probe")
        effect = effects.get(str(data.get("decision_id")))
        if not probe_id or effect is None or not isinstance(effect.get("model_call_omitted"), bool):
            continue
        rows.append({"probe_id": str(probe_id), "split": split, "task_key": task_key,
                     "qualified": bool(qualified), "exposed": bool(exposed),
                     "avoided_llm_action": effect["model_call_omitted"],
                     "source_ref": source_ref, "source_sha256": source_sha256,
                     "decision_id": str(data.get("decision_id") or ""),
                     "state_hash": str(data.get("state_hash") or ""),
                     "action_id": str(effect.get("omitted_action_id") or "")})
    return rows


def derive_probe_stats(observations: Sequence[ProbeObservation], estimator_policy: Mapping[str, Any]) -> dict[str, Any]:
    minimum_n = int(estimator_policy.get("minimum_n", 2))
    if minimum_n < 2:
        raise ProbeStatsError("minimum_n must be at least 2")
    grouped: dict[str, list[ProbeObservation]] = {}
    seen = {}
    for row in observations:
        if row.qualified and not row.exposed and row.avoided_llm_action is not None:
            if row.split != "train":
                raise ProbeStatsError("only unexposed train observations may fit production statistics")
            identity = (row.probe_id, row.task_key, row.decision_id, row.state_hash, row.action_id)
            if identity in seen:
                if seen[identity] != row.avoided_llm_action:
                    raise ProbeStatsError("conflicting duplicate observation")
                continue
            seen[identity] = row.avoided_llm_action
            grouped.setdefault(row.probe_id, []).append(row)
    probes = []
    confidence = float(estimator_policy.get("confidence_level", 0.90))
    if not 0.5 < confidence < 1:
        raise ProbeStatsError("confidence_level must be between .5 and 1")
    z = NormalDist().inv_cdf(confidence)
    for probe_id, rows in sorted(grouped.items()):
        n = len(rows)
        if n < minimum_n:
            continue
        p = sum(row.avoided_llm_action is True for row in rows) / n
        se = math.sqrt(p * (1.0 - p) / n)
        # Effective probability samples are task clusters, not repeated decisions.
        task_success = {}
        for row in rows:
            task_success.setdefault(row.task_key, []).append(row.avoided_llm_action)
        n_tasks = len(task_success)
        if n_tasks < minimum_n:
            continue
        task_p = sum(all(values) for values in task_success.values()) / n_tasks
        lower = (task_p + z*z/(2*n_tasks) - z*math.sqrt(
            task_p*(1-task_p)/n_tasks + z*z/(4*n_tasks*n_tasks))) / (1+z*z/n_tasks)
        probes.append({
            "probe_id": probe_id,
            "p": p,
            "se": se,
            "n": n,
            "n_decisions": n, "n_tasks": n_tasks, "successful_tasks": sum(all(values) for values in task_success.values()),
            "p_lower_bound": lower, "estimator": "task_cluster_wilson_v1",
            "confidence_level": confidence,
            "derived_from": [{"split": row.split, "source": row.source_ref, "sha256": row.source_sha256, "task_key_sha256": hashlib.sha256(row.task_key.encode()).hexdigest()} for row in rows],
        })
    payload = {"schema_version": "2.0", "status": "measured" if probes else "unmeasured", "simulated": False, "estimator_policy": dict(estimator_policy), "probes": probes}
    payload["provenance_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return payload


def validate_probe_stats_sources(document: Mapping[str, Any], frozen_split_refs: Mapping[str, str], exposure_refs: Sequence[str]) -> None:
    exposed = set(exposure_refs)
    for probe in document.get("probes", []):
        for source in probe.get("derived_from", []):
            if source.get("split") != "train":
                raise ProbeStatsError("non-train statistics source")
            if source.get("source") in exposed:
                raise ProbeStatsError("exposed source used for probe statistics")
            if frozen_split_refs.get(source.get("source")) != source.get("sha256"):
                raise ProbeStatsError("source SHA is not in frozen split references")
    from src.cost_router import load_probe_stats_from_document
    load_probe_stats_from_document(document, allowed_splits=("train",))
