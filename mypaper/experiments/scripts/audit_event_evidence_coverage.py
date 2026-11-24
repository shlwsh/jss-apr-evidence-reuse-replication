"""按封存 session_summary_sha256 匹配原始会话，区分事件状态与动作排程状态。

默认读取仓库内正式会话目录（docs-md/audit-evidence 下六批），写入：
- mypaper/experiments/derived/event_evidence_coverage.json（论文消费摘要）
- docs-md/audit-evidence/t42_event_evidence_coverage_<stamp>.json（审计快照）

不修改任何正式 RUN raw/ 字节。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
MYPAPER = Path(__file__).resolve().parents[2]
RUNS_DIR = MYPAPER / "experiments/runs"
DERIVED_OUT = MYPAPER / "experiments/derived/event_evidence_coverage.json"
SPLITS_PATH = MYPAPER / "experiments/catalog/phase2_subbatch_splits.json"

FORMAL_RUN_IDS = [
    "RUN-20261122T113621Z-bc7a84",
    "RUN-20261122T113621Z-721527",
    "RUN-20261122T113621Z-f1d635",
    "RUN-20261122T143905Z-72b84a",
    "RUN-20261122T143905Z-f5e68a",
    "RUN-20261123T025819Z-871adf",
    "RUN-20261123T025819Z-11da32",
    "RUN-20261123T025819Z-836b7c",
    "RUN-20261123T025819Z-dd877f",
]

DEFAULT_SESSION_ROOTS = [
    REPO / "docs-md/audit-evidence/t16_django_formal_32_20261122",
    REPO / "docs-md/audit-evidence/t17_sympy_formal_16_20261122",
    REPO / "docs-md/audit-evidence/t20_django_v33_fresh12_20261123",
    REPO / "docs-md/audit-evidence/t20_sympy_v33_retest6_20261123",
    REPO / "docs-md/audit-evidence/t21_django_v33_rem15_20261123",
    REPO / "docs-md/audit-evidence/t21_sympy_v33_rem10_20261123",
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_sealed() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_id in FORMAL_RUN_IDS:
        path = RUNS_DIR / run_id / "raw/p1_sessions.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row["_run_id"] = run_id
            rows.append(row)
    if len(rows) != 214:
        raise RuntimeError(f"Expected 214 sealed attempts, got {len(rows)}")
    return rows


def _index_sessions(roots: list[Path]) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Missing session root: {root}")
        for summary in root.rglob("session_summary.json"):
            index[_sha256_file(summary)].append(summary.parent)
    return index


def _evidence_ids(data: dict[str, Any]) -> list[str]:
    if data.get("evidence_ids"):
        return list(data["evidence_ids"])
    if data.get("evidence_id"):
        return [str(data["evidence_id"])]
    return []


def _bound_state_hash(
    data: dict[str, Any], evidence_id: str, task_id: str, actions: dict[str, list[dict[str, Any]]]
) -> tuple[str | None, str]:
    """读取事件状态，或明确关联到监督动作排程时的补丁快照。"""
    if data.get("state_hash"):
        return str(data["state_hash"]), "direct"
    matches = actions.get(data.get("omitted_action_id"), [])
    if data.get("omission_basis") != "exact_state_fact" or len(matches) != 1:
        return None, "unknown"
    action = matches[0]
    identity = action.get("identity")
    probe_id = data.get("probe_id")
    if (
        probe_id
        and action.get("probe_id") == probe_id
        and action.get("evidence_id") == evidence_id
        and isinstance(identity, list)
        and len(identity) >= 5
        and identity[0] == task_id
        and identity[4] == probe_id
        and identity[2]
    ):
        return str(identity[2]), "supervisor_action_at_scheduling"
    return None, "unknown"


def audit(session_roots: list[Path]) -> dict[str, Any]:
    sealed = _load_sealed()
    index = _index_sessions(session_roots)
    per_arm: dict[str, Counter] = defaultdict(Counter)
    totals = Counter()
    match_status = Counter()
    recovery_rules = Counter()
    supervisor_keys = Counter()
    anomalies: list[dict[str, Any]] = []
    session_source_hashes: dict[str, dict[str, str]] = {}

    for row in sealed:
        digest = row["session_summary_sha256"]
        arm = str(row["arm"])
        run_id = str(row["_run_id"])
        task_id = str(row["task_id"])
        bucket = per_arm[f"{run_id}:{arm}"]
        bucket["attempts"] += 1
        totals["attempts"] += 1

        dirs = index.get(digest, [])
        if not dirs:
            match_status["missing"] += 1
            totals["session_match_missing"] += 1
            anomalies.append({"task_id": task_id, "run_id": run_id, "issue": "session_summary_unmatched"})
            continue
        if len(dirs) > 1:
            match_status["ambiguous"] += 1
            totals["session_match_ambiguous"] += 1
            anomalies.append({"task_id": task_id, "run_id": run_id, "issue": "session_summary_ambiguous", "n": len(dirs)})
            continue
        match_status["unique"] += 1
        totals["session_match_unique"] += 1
        session_dir = dirs[0]

        supervisor = session_dir / "supervisor.json"
        actions: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if supervisor.is_file():
            totals["supervisor_present"] += 1
            bucket["supervisor_present"] += 1
            try:
                sup = json.loads(supervisor.read_text(encoding="utf-8"))
                for key in sorted(sup.keys()):
                    supervisor_keys[key] += 1
                if "summary" not in sup:
                    totals["supervisor_missing_summary_field"] += 1
                if sup.get("task_id") == task_id:
                    for action in sup.get("actions", []):
                        if action.get("action_id"):
                            actions[action["action_id"]].append(action)
            except json.JSONDecodeError:
                totals["supervisor_invalid_json"] += 1
                anomalies.append({"task_id": task_id, "run_id": run_id, "issue": "supervisor_invalid_json"})
        else:
            totals["supervisor_missing"] += 1
            anomalies.append({"task_id": task_id, "run_id": run_id, "issue": "supervisor_missing"})

        events_path = session_dir / "session_events.jsonl"
        evidence_path = session_dir / "session_evidence.json"
        session_source_hashes[digest] = {
            path.name: _sha256_file(path)
            for path in (supervisor, events_path, evidence_path)
            if path.is_file()
        }
        events = (
            [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if events_path.is_file()
            else []
        )
        evidence_index: dict[str, Any] = {}
        if evidence_path.is_file():
            payload = json.loads(evidence_path.read_text(encoding="utf-8"))
            evidence_index = {rec["evidence_id"]: rec for rec in payload.get("records", [])}

        reuse_events = [event for event in events if event.get("kind") == "evidence_reuse"]
        if reuse_events:
            totals["sessions_with_reuse"] += 1
            bucket["sessions_with_reuse"] += 1

        for event in reuse_events:
            totals["reuse_events"] += 1
            bucket["reuse_events"] += 1
            data = event.get("data") or {}
            ids = _evidence_ids(data)
            if len(ids) != 1:
                totals["reuse_events_unexpected_id_count"] += 1
                anomalies.append(
                    {
                        "task_id": task_id,
                        "run_id": run_id,
                        "issue": "reuse_id_count_not_one",
                        "count": len(ids),
                    }
                )

            for evidence_id in ids:
                totals["reuse_references"] += 1
                bucket["reuse_references"] += 1
                state_hash, rule = _bound_state_hash(data, evidence_id, task_id, actions)
                recovery_rules[rule] += 1
                record = evidence_index.get(evidence_id)
                if record is None:
                    totals["file_missing_record"] += 1
                    anomalies.append(
                        {
                            "task_id": task_id,
                            "run_id": run_id,
                            "issue": "evidence_record_missing",
                            "evidence_id": evidence_id,
                        }
                    )
                    continue
                source = session_dir / record["source"]["path"]
                if not source.is_file():
                    totals["file_missing"] += 1
                    anomalies.append(
                        {
                            "task_id": task_id,
                            "run_id": run_id,
                            "issue": "evidence_file_missing",
                            "evidence_id": evidence_id,
                            "path": record["source"]["path"],
                        }
                    )
                    continue
                digest_src = _sha256_file(source)
                if digest_src != record["source"]["sha256"]:
                    totals["file_hash_mismatch"] += 1
                    anomalies.append(
                        {
                            "task_id": task_id,
                            "run_id": run_id,
                            "issue": "evidence_file_hash_mismatch",
                            "evidence_id": evidence_id,
                        }
                    )
                else:
                    totals["file_hash_ok"] += 1
                    bucket["file_hash_ok"] += 1

                record_patch = record.get("h_patch")
                if state_hash is None or not record_patch:
                    totals["state_unknown"] += 1
                    bucket["state_unknown"] += 1
                    continue
                scope = "state_direct" if rule == "direct" else "state_scheduled_action"
                totals[f"{scope}_comparable"] += 1
                bucket[f"{scope}_comparable"] += 1
                if state_hash == record_patch:
                    totals["state_fresh_match"] += 1
                    bucket["state_fresh_match"] += 1
                    totals[f"{scope}_match"] += 1
                    bucket[f"{scope}_match"] += 1
                else:
                    totals["state_stale_mismatch"] += 1
                    bucket["state_stale_mismatch"] += 1
                    anomalies.append(
                        {
                            "task_id": task_id,
                            "run_id": run_id,
                            "issue": "state_stale_mismatch",
                            "evidence_id": evidence_id,
                            "recovery_rule": rule,
                        }
                    )

    report = {
        "schema_version": "2.0",
        "generated_at": _utc_now(),
        "task_id": "T42",
        "formal_run_ids": FORMAL_RUN_IDS,
        "session_roots": [str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p) for p in session_roots],
        "recovery_rules": {
            "direct": "evidence_reuse.data.state_hash present",
            "supervisor_action_at_scheduling": (
                "exact_state_fact joined to a unique supervisor action by action ID, "
                "task ID, probe ID and evidence ID; compare the action's scheduled patch hash"
            ),
            "unknown": "reuse has neither an event hash nor a verifiable scheduled-action hash",
        },
        "match_status": dict(match_status),
        "totals": dict(totals),
        "recovery_rule_counts": dict(recovery_rules),
        "supervisor_key_presence": dict(supervisor_keys),
        "paper_claim_denominators": {
            "supervisor_logs_present": {
                "numerator": totals["supervisor_present"],
                "denominator": totals["attempts"],
            },
            "reuse_file_sha256_verified": {
                "numerator": totals["file_hash_ok"],
                "denominator": totals["reuse_references"],
                "mismatches": totals["file_hash_mismatch"] + totals["file_missing"] + totals["file_missing_record"],
            },
            "state_direct_comparable": {
                "comparable": totals["state_direct_comparable"],
                "match": totals["state_direct_match"],
                "unknown_without_direct_state_hash": totals["reuse_references"]
                - totals["state_direct_comparable"],
                "note": "R5-compatible denominator: only reuse events that already carry state_hash.",
            },
            "state_scheduled_action": {
                "comparable": totals["state_scheduled_action_comparable"],
                "match": totals["state_scheduled_action_match"],
            },
            "state_direct_or_derived_comparable": {
                "comparable": totals["state_direct_comparable"] + totals["state_scheduled_action_comparable"],
                "fresh_match": totals["state_fresh_match"],
                "stale_mismatch": totals["state_stale_mismatch"],
                "unknown": totals["state_unknown"],
            },
            "sealed_counter_path_note": (
                "All 214 supervisor.json files contain only task_id/actions and lack the "
                "summary field read by seal_p1_campaign_runs.py; sealed invalid_reuse/stale_use "
                "zeros follow that default path and are not a substitute for event-level checks."
            ),
            "r5_aligned": {
                "supervisor_logs": f"{totals['supervisor_present']}/{totals['attempts']}",
                "file_sha256_ok": f"{totals['file_hash_ok']}/{totals['reuse_references']}",
                "direct_state_comparable": totals["state_direct_comparable"],
                "direct_state_unknown": totals["reuse_references"] - totals["state_direct_comparable"],
                "derived_recovery_applied": totals["state_scheduled_action_comparable"],
                "derived_or_direct_fresh_match": totals["state_fresh_match"],
                "derived_or_direct_stale_mismatch": totals["state_stale_mismatch"],
                "still_unknown_after_recovery": totals["state_unknown"],
            },
        },
        "per_arm": {key: dict(val) for key, val in sorted(per_arm.items())},
        "anomalies": anomalies[:50],
        "anomaly_count": len(anomalies),
        "input_hashes": {
            "sealed_raw_sha256": {
                run_id: _sha256_file(RUNS_DIR / run_id / "raw/p1_sessions.jsonl") for run_id in FORMAL_RUN_IDS
            },
            "session_sources_by_summary_sha256": session_source_hashes,
        },
    }
    return report


def _update_splits(report: dict[str, Any]) -> None:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    totals = report["totals"]
    splits["supervisor_observability_audit"] = {
        "total_attempts": totals["attempts"],
        "supervisor_json_present": totals["supervisor_present"],
        "supervisor_json_missing": totals.get("supervisor_missing", 0),
        "supervisor_missing_summary_field": totals.get("supervisor_missing_summary_field", 0),
        "session_summary_unique_matches": report["match_status"].get("unique", 0),
        "reuse_sessions": totals.get("sessions_with_reuse", 0),
        "reuse_references": totals.get("reuse_references", 0),
        "file_sha256_ok": totals.get("file_hash_ok", 0),
        "file_identity_mismatches": (
            totals.get("file_hash_mismatch", 0)
            + totals.get("file_missing", 0)
            + totals.get("file_missing_record", 0)
        ),
        "state_direct_comparable": totals.get("state_direct_comparable", 0),
        "state_direct_unknown": totals.get("reuse_references", 0) - totals.get("state_direct_comparable", 0),
        "state_derived_comparable": totals.get("state_scheduled_action_comparable", 0),
        "state_scheduled_action_match": totals.get("state_scheduled_action_match", 0),
        "state_fresh_match_direct_or_derived": totals.get("state_fresh_match", 0),
        "state_stale_mismatch_direct_or_derived": totals.get("state_stale_mismatch", 0),
        "state_still_unknown_after_recovery": totals.get("state_unknown", 0),
        "invalid_reuse_total": totals.get("file_hash_mismatch", 0)
        + totals.get("file_missing", 0)
        + totals.get("file_missing_record", 0),
        "stale_evidence_use_total": totals.get("state_stale_mismatch", 0),
        "coverage_rate": (
            totals["supervisor_present"] / totals["attempts"] if totals["attempts"] else 0.0
        ),
        "source_report": "experiments/derived/event_evidence_coverage.json",
    }
    SPLITS_PATH.write_text(json.dumps(splits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session-root",
        action="append",
        type=Path,
        help="Override/add session roots containing session_summary.json trees",
    )
    parser.add_argument("--skip-splits-update", action="store_true")
    args = parser.parse_args()
    roots = args.session_root or DEFAULT_SESSION_ROOTS
    report = audit(roots)

    DERIVED_OUT.parent.mkdir(parents=True, exist_ok=True)
    DERIVED_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    audit_dir = REPO / "docs-md/audit-evidence"
    audit_dir.mkdir(parents=True, exist_ok=True)
    full_path = audit_dir / f"t42_event_evidence_coverage_{stamp}.json"
    full_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.skip_splits_update:
        _update_splits(report)

    r5 = report["paper_claim_denominators"]["r5_aligned"]
    print(f"Wrote {DERIVED_OUT}")
    print(f"Wrote {full_path}")
    print(
        "R5-aligned:",
        f"logs {r5['supervisor_logs']},",
        f"files {r5['file_sha256_ok']},",
        f"direct_state {r5['direct_state_comparable']}/{r5['direct_state_comparable'] + r5['direct_state_unknown']},",
        f"scheduled_action_matches {report['totals']['state_scheduled_action_match']},",
        f"mismatches {r5['derived_or_direct_stale_mismatch']},",
        f"still_unknown {r5['still_unknown_after_recovery']},",
        f"anomalies {report['anomaly_count']}",
    )
    # Missing state hashes remain unknown. Observed mismatches fail validation.
    if report["match_status"].get("unique", 0) != 214:
        return 2
    if report["totals"].get("file_hash_ok", 0) != report["totals"].get("reuse_references", 0):
        return 3
    if report["totals"].get("state_stale_mismatch", 0) != 0:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
