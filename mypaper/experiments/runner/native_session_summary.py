"""从已记录的原生会话派生可对比的调用和结果摘要。

本模块是**采集层**：只把已经落盘的会话事件整理成可审计的用量与路由产物，
不解释结果、不做统计推断。统计与主张门禁在
``experiments/runner/native_metrics.py`` 中完成。

新增产物与 ``metric_catalog.yaml`` 声明的数据源对应：

* ``llm_usage.jsonl``  ← ``raw/llm_usage.jsonl``（逐次模型用量）
* ``tool_usage.jsonl`` ← ``raw/tool_usage.jsonl``（逐次工具耗时）
* ``route_audit.json``  ← ``derived/route_audit.json``（逐决策路由审计）
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

DECISION_ACTIONS = (
    "RUN_PROBE",
    "REUSE_EVIDENCE",
    "EXPAND_NEGATIVE_LOOKUP",
    "RUN_REQUIRED_PUBLIC_CHECK",
    "CALL_LLM_OR_BLOCK",
    "BLOCKED",
)


def read_events(directory: Path) -> list[dict[str, Any]]:
    path = directory / "session_events.jsonl"
    if not path.is_file():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events


def llm_usage_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐次模型用量：token 三元组（输入/输出/缓存命中）与请求标识。"""
    rows: list[dict[str, Any]] = []
    for event in events:
        if event.get("kind") != "model_response":
            continue
        data = event.get("data") or {}
        response = data.get("response", data)
        usage = response.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
        if cached is None:
            cached = response.get("prompt_cache_hit_tokens")
        rows.append({
            "call_id": data.get("call_id"),
            "phase": data.get("phase"),
            "at": event.get("at"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "cached_tokens": cached,
            "uncached_prompt_tokens": response.get("prompt_cache_miss_tokens"),
        })
    return rows


def tool_usage_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐次工具调用耗时；缺少配对响应时 duration 记为 null，不做零替代。"""
    starts: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for event in events:
        data = event.get("data") or {}
        kind = event.get("kind")
        if kind == "tool_request":
            key = data.get("tool_call_id")
            if key:
                starts[key] = {"requested_at": event.get("at"), "phase": data.get("phase")}
            rows.append({"tool_call_id": key, "phase": data.get("phase"), "requested_at": event.get("at"),
                         "duration_seconds": None, "returncode": None})
        elif kind == "tool_response":
            key = data.get("tool_call_id")
            result = data.get("result") or {}
            for row in rows:
                if row["tool_call_id"] == key:
                    row["returncode"] = result.get("returncode")
                    if row["requested_at"] and event.get("at"):
                        try:
                            delta = (datetime.fromisoformat(event["at"])
                                     - datetime.fromisoformat(row["requested_at"])).total_seconds()
                            row["duration_seconds"] = round(max(0.0, delta), 3)
                        except ValueError:
                            row["duration_seconds"] = None
    return rows


def route_audit_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐决策路由审计行：动作身份、证据绑定与可判定真值的输入。

    ``truth_input`` 只记录判定所需的事实，不在本层下结论；结论由分析层
    （``native_metrics``）按同一规则计算。
    """
    effects = {event["data"].get("decision_id"): event["data"]
               for event in events if event.get("kind") == "route_effect"}
    rows: list[dict[str, Any]] = []
    for event in events:
        if event.get("kind") != "cost_route":
            continue
        data = event.get("data") or {}
        decision = data.get("decision") or {}
        evidence_ids = list(data.get("evidence_ids") or [])
        if data.get("evidence_id"):
            evidence_ids.append(data["evidence_id"])
        effect = effects.get(data.get("decision_id")) or {}
        action = decision.get("action")
        rows.append({
            "decision_id": data.get("decision_id"),
            "phase": data.get("phase"),
            "action": action,
            "reason": decision.get("reason"),
            "chosen_probe": decision.get("chosen_probe"),
            "state_hash": data.get("state_hash"),
            "probe_stats_status": data.get("probe_stats_status"),
            "eligible_probe_count": len(data.get("eligible_probes") or []),
            "evidence_ids": evidence_ids,
            "model_call_omitted": bool(effect.get("model_call_omitted")),
            "omitted_model_call_index": effect.get("omitted_model_call_index"),
            "model_calls_used_at_submit": effect.get("model_calls_used_at_submit"),
            "verified": effect.get("verified"),
            "at": event.get("at"),
        })
    return rows


def route_action_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {action: 0 for action in DECISION_ACTIONS}
    for row in rows:
        action = row.get("action")
        if action:
            counts[action] = counts.get(action, 0) + 1
    return counts


def summarize_session(directory: Path) -> dict:
    result_path = directory / "result.json"
    events_path = directory / "session_events.jsonl"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    events = read_events(directory)
    usage_rows = llm_usage_rows(events)
    input_tokens = [row["prompt_tokens"] for row in usage_rows]
    output_tokens = [row["completion_tokens"] for row in usage_rows]
    cached_tokens = [row["cached_tokens"] for row in usage_rows]
    request_count = sum(e["kind"] == "model_request" for e in events)
    known_tokens = (len(usage_rows) == request_count
                    and all(isinstance(v, int) and not isinstance(v, bool)
                            for v in input_tokens + output_tokens))
    known_cached = known_tokens and all(isinstance(v, int) and not isinstance(v, bool) for v in cached_tokens)
    with_sequence = bool(events) and all("seq" in e for e in events)
    valid_sequence = with_sequence and [e["seq"] for e in events] == list(range(len(events)))
    omitted = {e["data"]["omitted_action_id"] for e in events
               if e["kind"] == "evidence_reuse" and e["data"].get("omitted_action_id")
               and e["data"].get("omission_basis") in {"exact_state_native_tool", "negative_lookup_route"}}
    model_call_omitted = {e["data"]["omitted_action_id"] for e in events
                          if e["kind"] == "route_effect" and e["data"].get("model_call_omitted")}
    probes = [e["data"] for e in events if e["kind"] == "probe_executed"]
    tool_rows = tool_usage_rows(events)
    durations = [row["duration_seconds"] for row in tool_rows if row["duration_seconds"] is not None]
    audit_rows = route_audit_rows(events)
    return {"session_id": directory.name, "status": result.get("status"),
            "model": result.get("model_requested"), "model_catalog_version": result.get("model_catalog_version"),
            "upstream_config_sha256": result.get("upstream_config_sha256"),
            "model_requests": sum(e["kind"] == "model_request" for e in events),
            "model_requests_by_phase": _phase_counts(events),
            "model_responses": len(usage_rows), "model_errors": sum(e["kind"] == "model_error" for e in events),
            "tool_requests": sum(e["kind"] == "tool_request" for e in events),
            "tool_results": sum(e["kind"] in {"tool_response", "tool_interrupt"} for e in events),
            "tool_wall_seconds_total": round(sum(durations), 3) if durations else None,
            "input_tokens": sum(input_tokens) if known_tokens else None,
            "output_tokens": sum(output_tokens) if known_tokens else None,
            "cached_tokens": sum(cached_tokens) if known_cached else None,
            "event_sequence_valid": valid_sequence if with_sequence else None,
            "candidate_sha256": result.get("candidate_sha256"), "patch_ready": result.get("patch_ready"),
            "evaluation": result.get("evaluation"), "wall_seconds": result.get("wall_seconds"),
            "estimated_model_cost_usd": result.get("model_estimated_cost_usd") if known_tokens else None,
            "shared_public_reproduction": result.get("shared_public_reproduction"),
            "estimated_local_model_cost_usd": result.get("local_model_estimated_cost_usd", result.get("model_estimated_cost_usd")) if known_tokens else None,
            "omitted_action_ids": sorted(omitted | model_call_omitted),
            "attributed_omitted_actions": len(omitted | model_call_omitted),
            "attributed_omitted_model_calls": len(model_call_omitted),
            "attributed_omitted_tool_actions": len(omitted),
            "route_actions": route_action_counts(audit_rows),
            "attributed_omitted_model_calls_from_events": sum(bool(e["data"].get("model_call_omitted"))
                                                              for e in events if e["kind"] == "route_effect"),
            "probe_wall_seconds_total": sum(p.get("duration_seconds", 0) for p in probes),
            "cost_scope": "model_api_estimate_excludes_host_cost",
            "cost_basis": result.get("cost_basis"),
            "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (result_path, events_path)}}


def _phase_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        if event.get("kind") != "model_request":
            continue
        phase = (event.get("data") or {}).get("phase") or "unknown"
        counts[phase] = counts.get(phase, 0) + 1
    return counts
