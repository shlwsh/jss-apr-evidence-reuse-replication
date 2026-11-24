"""按封存 session_summary_sha256 匹配 v33/Phase I B5 会话，复算 cost_route 口径。

写入：
- mypaper/experiments/derived/route_event_coverage.json（论文/组包消费摘要）
- mypaper/experiments/derived/review/route_decision_index_anonymized.jsonl
- docs-md/audit-evidence/t49_route_event_coverage_<stamp>.json（审计快照）

前置决策的执行/复用按 cost_route→route_effect 窗口内的 probe_executed /
evidence_reuse 事件归类（R10），不读取监督动作最终 status。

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

import yaml

REPO = Path(__file__).resolve().parents[3]
MYPAPER = Path(__file__).resolve().parents[2]
RUNS_DIR = MYPAPER / "experiments/runs"
DERIVED_OUT = MYPAPER / "experiments/derived/route_event_coverage.json"
# Keep under a subdirectory so datactl registry does not treat it as result_registry input.
ANON_INDEX_OUT = MYPAPER / "experiments/derived/review/route_decision_index_anonymized.jsonl"

# Phase II v33 B5 sealed runs (Django N=27, SymPy N=16)
V33_B5_RUNS = {
    "django": "RUN-20261123T025819Z-11da32",
    "sympy": "RUN-20261123T025819Z-dd877f",
}
# Phase I SymPy B5 for zero-RUN_PROBE same-cohort baseline
PHASE1_SYMPY_B5_RUN = "RUN-20261122T143905Z-f5e68a"

FREEZE_CONFIGS = {
    "django": MYPAPER / "configs/execution/native_b5_features_v33.yaml",
    "sympy": MYPAPER / "configs/execution/native_b5_sympy_v33.yaml",
}

DEFAULT_SESSION_ROOTS = [
    REPO / "docs-md/audit-evidence/t20_django_v33_fresh12_20261123",
    REPO / "docs-md/audit-evidence/t21_django_v33_rem15_20261123",
    REPO / "docs-md/audit-evidence/t20_sympy_v33_retest6_20261123",
    REPO / "docs-md/audit-evidence/t21_sympy_v33_rem10_20261123",
    REPO / "docs-md/audit-evidence/t17_sympy_formal_16_20261122",
]

# R8 reconciliation targets (syntax-check probe decision records)
R8_TARGETS = {
    "django": {"pre_model_run_probe": 104, "terminal_verification_run_probe": 25, "probe_id": "DJ-P02"},
    "sympy": {"pre_model_run_probe": 258, "terminal_verification_run_probe": 13, "probe_id": "SY-P02"},
    "phase1_sympy": {"pre_model_run_probe": 0, "terminal_verification_run_probe": 0},
}

TERMINAL_CHECK_KINDS = {"probe_executed", "evidence_reuse", "evidence_conflict"}

GENERATOR_VERSION = "t49-route-event-coverage-v2"
SCHEMA_VERSION = "1.1"

# R10 event-window execution/reuse targets (pre_model syntax probes)
R10_BINDING_TARGETS = {
    "django_v33_b5": {"executed": 14, "reused": 90},
    "sympy_v33_b5": {"executed": 47, "reused": 211},
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_sealed(run_id: str) -> list[dict[str, Any]]:
    path = RUNS_DIR / run_id / "raw/p1_sessions.jsonl"
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["_run_id"] = run_id
        rows.append(row)
    return rows


def _index_sessions(roots: list[Path]) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Missing session root: {root}")
        for summary in root.rglob("session_summary.json"):
            index[_sha256_file(summary)].append(summary.parent)
    return index


def _probe_id_of(data: dict[str, Any]) -> str | None:
    chosen = (data.get("decision") or {}).get("chosen_probe")
    if isinstance(chosen, str):
        return chosen
    if isinstance(chosen, dict):
        return chosen.get("probe_id") or chosen.get("id")
    return None


def _classify_intervening_kinds(kinds: list[str]) -> str:
    """Map probe_executed / evidence_reuse events between a decision and its effect."""
    if not kinds:
        return "unknown"
    unique = set(kinds)
    if unique == {"evidence_reuse"}:
        return "reused"
    if "probe_executed" in unique and "evidence_reuse" not in unique:
        return "executed"
    if "probe_executed" in unique and "evidence_reuse" in unique:
        return "mixed"
    if unique == {"evidence_conflict"}:
        return "conflict"
    return "unknown:" + ",".join(sorted(unique))


def _bind_pre_model(
    events: list[dict[str, Any]],
    index: int,
    decision_id: str | None,
    probe_id: str | None,
) -> str:
    """Classify pre_model RUN_PROBE by intervening events, not final action status.

    Supervisor actions keep status=passed after the first successful execution; later
    reuse of the same action_id must be read from evidence_reuse events in the window
    between this cost_route and its matching route_effect (R10 / T49).
    When route_effect lists evidence_ids (or action_ids), only intervening events that
    reference those identities are counted (R12 / T56).
    """
    if not decision_id:
        return "unknown"
    window: list[dict[str, Any]] = []
    effect_data: dict[str, Any] | None = None
    for j in range(index + 1, len(events)):
        event = events[j]
        kind = event.get("kind")
        data = event.get("data") or {}
        if kind == "route_effect" and data.get("decision_id") == decision_id:
            effect_data = data
            break
        if kind in TERMINAL_CHECK_KINDS:
            window.append(event)
    if effect_data is None:
        return "unknown"
    evidence_ids = {eid for eid in (effect_data.get("evidence_ids") or []) if eid}
    action_ids = {aid for aid in (effect_data.get("action_ids") or []) if aid}
    kinds: list[str] = []
    for event in window:
        data = event.get("data") or {}
        if probe_id is not None and data.get("probe_id") != probe_id:
            continue
        eid = data.get("evidence_id")
        aid = data.get("action_id")
        if evidence_ids:
            if eid not in evidence_ids:
                continue
        elif action_ids and aid is not None and aid not in action_ids:
            continue
        kinds.append(event.get("kind") or "")
    return _classify_intervening_kinds(kinds)


def _bind_terminal(events: list[dict[str, Any]], index: int, probe_id: str | None) -> str:
    """Classify chosen-probe fate in the contiguous terminal check batch preceding the record."""
    kinds: list[str] = []
    for j in range(index - 1, -1, -1):
        event = events[j]
        kind = event.get("kind")
        if kind in TERMINAL_CHECK_KINDS:
            if (event.get("data") or {}).get("probe_id") == probe_id:
                kinds.append(kind)
            continue
        break
    return _classify_intervening_kinds(kinds)


def _verify_freeze(repo_key: str) -> dict[str, Any]:
    config_path = FREEZE_CONFIGS[repo_key]
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    refs = config["references"]
    checked: dict[str, Any] = {
        "config_path": str(config_path.relative_to(REPO)),
        "config_sha256": _sha256_file(config_path),
        "references": {},
        "probe_costs": [],
        "all_reference_hashes_match": True,
    }
    for key in ("native_router_source", "router_source", "profile_source", "probe_stats"):
        ref = refs[key]
        path = REPO / ref["path"]
        digest = _sha256_file(path)
        ok = digest == ref["sha256"]
        checked["references"][key] = {
            "path": ref["path"],
            "declared_sha256": ref["sha256"],
            "actual_sha256": digest,
            "match": ok,
        }
        if not ok:
            checked["all_reference_hashes_match"] = False

    profile = yaml.safe_load((REPO / refs["profile_source"]["path"]).read_text(encoding="utf-8"))
    for probe in profile.get("probes") or []:
        checked["probe_costs"].append(
            {
                "probe_id": probe.get("probe_id") or probe.get("id"),
                "kind": probe.get("kind") or probe.get("type"),
                "estimated_cost_usd": probe.get("estimated_cost_usd"),
                "cost_missing": probe.get("estimated_cost_usd") is None,
            }
        )
    checked["optional_test_probe_costs_null"] = all(
        item["cost_missing"]
        for item in checked["probe_costs"]
        if item.get("kind") == "dynamic"
    )
    return checked


def _audit_cohort(
    *,
    label: str,
    repo: str,
    run_id: str,
    index: dict[str, list[Path]],
    expected_n: int,
) -> dict[str, Any]:
    rows = _load_sealed(run_id)
    if len(rows) != expected_n:
        raise RuntimeError(f"{label}: expected {expected_n} sealed sessions, got {len(rows)}")

    match_status: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    phase_action_probe: Counter[tuple[str, str, str, str]] = Counter()
    binding: Counter[tuple[str, str, str]] = Counter()
    decision_ids: set[str] = set()
    duplicate_decision_ids = 0
    anomalies: list[dict[str, Any]] = []
    session_hashes: dict[str, dict[str, str]] = {}
    blocked_or_empty_events = 0
    anon_rows: list[dict[str, Any]] = []

    for row in rows:
        digest = row["session_summary_sha256"]
        task_id = str(row["task_id"])
        dirs = index.get(digest, [])
        if not dirs:
            match_status["missing"] += 1
            anomalies.append({"task_id": task_id, "run_id": run_id, "issue": "session_summary_unmatched"})
            continue
        if len(dirs) > 1:
            match_status["ambiguous"] += 1
            anomalies.append(
                {"task_id": task_id, "run_id": run_id, "issue": "session_summary_ambiguous", "n": len(dirs)}
            )
            continue
        match_status["unique"] += 1
        session_dir = dirs[0]
        events_path = session_dir / "session_events.jsonl"
        supervisor_path = session_dir / "supervisor.json"
        config_path = session_dir / "configuration.json"
        session_hashes[digest] = {
            path.name: _sha256_file(path)
            for path in (events_path, supervisor_path, config_path, session_dir / "session_summary.json")
            if path.is_file()
        }

        if not events_path.is_file():
            blocked_or_empty_events += 1
            anomalies.append({"task_id": task_id, "run_id": run_id, "issue": "session_events_missing"})
            continue

        events = [
            json.loads(line)
            for line in events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not events:
            blocked_or_empty_events += 1

        # Optional: verify session config freeze refs equal current freeze file refs
        if config_path.is_file() and repo in FREEZE_CONFIGS:
            session_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            freeze = yaml.safe_load(FREEZE_CONFIGS[repo].read_text(encoding="utf-8"))
            for key in ("profile_source", "probe_stats", "native_router_source", "router_source"):
                sess_ref = (session_cfg.get("references") or {}).get(key) or {}
                freeze_ref = (freeze.get("references") or {}).get(key) or {}
                if sess_ref.get("sha256") and freeze_ref.get("sha256") and sess_ref["sha256"] != freeze_ref["sha256"]:
                    anomalies.append(
                        {
                            "task_id": task_id,
                            "run_id": run_id,
                            "issue": "session_freeze_ref_mismatch",
                            "key": key,
                            "session_sha256": sess_ref["sha256"],
                            "freeze_sha256": freeze_ref["sha256"],
                        }
                    )

        for i, event in enumerate(events):
            if event.get("kind") != "cost_route":
                continue
            data = event.get("data") or {}
            phase = data.get("phase") or "unknown"
            decision = data.get("decision") or {}
            action = decision.get("action") or "unknown"
            probe_id = _probe_id_of(data) or "-"
            implemented = data.get("implemented_action") or "-"
            decision_id = data.get("decision_id")
            if decision_id:
                if decision_id in decision_ids:
                    duplicate_decision_ids += 1
                else:
                    decision_ids.add(decision_id)

            action_counts[action] += 1
            phase_action_probe[(phase, action, probe_id, implemented)] += 1

            if action != "RUN_PROBE":
                continue
            if phase == "pre_model":
                cls = _bind_pre_model(
                    events, i, decision_id, None if probe_id == "-" else probe_id
                )
            elif phase == "terminal_verification":
                cls = _bind_terminal(events, i, None if probe_id == "-" else probe_id)
            else:
                cls = "unknown_phase"
            binding[(phase, probe_id, cls)] += 1
            anon_session = hashlib.sha256(f"{run_id}:{digest}".encode()).hexdigest()[:16]
            anon_decision = hashlib.sha256((decision_id or f"{digest}:{i}").encode()).hexdigest()[:16]
            anon_rows.append(
                {
                    "anonymous_session_id": anon_session,
                    "repo": repo,
                    "arm": "B5",
                    "phase": phase,
                    "action": action,
                    "probe_id": probe_id,
                    "implemented_action": implemented,
                    "decision_id_hash": anon_decision,
                    "execution_or_reuse": cls,
                    "event_seq": event.get("seq"),
                    "cohort": label,
                }
            )

    by_phase: dict[str, Any] = {}
    for (phase, action, probe_id, implemented), count in sorted(phase_action_probe.items()):
        bucket = by_phase.setdefault(phase, {"actions": {}, "run_probe_by_probe": {}, "records": []})
        bucket["actions"][action] = bucket["actions"].get(action, 0) + count
        if action == "RUN_PROBE":
            bucket["run_probe_by_probe"][probe_id] = bucket["run_probe_by_probe"].get(probe_id, 0) + count
        bucket["records"].append(
            {
                "action": action,
                "probe_id": probe_id,
                "implemented_action": implemented,
                "count": count,
            }
        )

    binding_rows = [
        {"phase": phase, "probe_id": probe_id, "execution_or_reuse": cls, "count": count}
        for (phase, probe_id, cls), count in sorted(binding.items())
    ]

    pre_run = by_phase.get("pre_model", {}).get("actions", {}).get("RUN_PROBE", 0)
    term_run = by_phase.get("terminal_verification", {}).get("actions", {}).get("RUN_PROBE", 0)
    target_key = {
        "django_v33_b5": "django",
        "sympy_v33_b5": "sympy",
        "phase1_sympy_b5": "phase1_sympy",
    }.get(label, label)
    target = R8_TARGETS[target_key]

    return {
        "label": label,
        "repo": repo,
        "run_id": run_id,
        "sealed_sessions": len(rows),
        "match_status": dict(match_status),
        "blocked_or_empty_event_sessions": blocked_or_empty_events,
        "duplicate_decision_ids": duplicate_decision_ids,
        "action_counts": dict(action_counts),
        "by_phase": by_phase,
        "run_probe_decision_records": {
            "pre_model": pre_run,
            "terminal_verification": term_run,
            "total": pre_run + term_run,
        },
        "execution_or_reuse_binding": binding_rows,
        "r8_reconciliation": {
            "target_pre_model_run_probe": target["pre_model_run_probe"],
            "target_terminal_verification_run_probe": target["terminal_verification_run_probe"],
            "observed_pre_model_run_probe": pre_run,
            "observed_terminal_verification_run_probe": term_run,
            "match": pre_run == target["pre_model_run_probe"]
            and term_run == target["terminal_verification_run_probe"],
            "target_probe_id": target.get("probe_id"),
        },
        "anomalies": anomalies[:50],
        "anomaly_count": len(anomalies),
        "session_source_hashes_by_summary_sha256": session_hashes,
        "anonymized_decision_rows": anon_rows,
    }


def build_report(session_roots: list[Path]) -> dict[str, Any]:
    index = _index_sessions(session_roots)
    freeze = {key: _verify_freeze(key) for key in ("django", "sympy")}

    cohorts = {
        "django_v33_b5": _audit_cohort(
            label="django_v33_b5", repo="django", run_id=V33_B5_RUNS["django"], index=index, expected_n=27
        ),
        "sympy_v33_b5": _audit_cohort(
            label="sympy_v33_b5", repo="sympy", run_id=V33_B5_RUNS["sympy"], index=index, expected_n=16
        ),
        "phase1_sympy_b5": _audit_cohort(
            label="phase1_sympy_b5",
            repo="sympy",
            run_id=PHASE1_SYMPY_B5_RUN,
            index=index,
            expected_n=16,
        ),
    }

    django = cohorts["django_v33_b5"]["run_probe_decision_records"]
    sympy = cohorts["sympy_v33_b5"]["run_probe_decision_records"]
    phase1 = cohorts["phase1_sympy_b5"]["run_probe_decision_records"]

    def _pre_binding_counts(label: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in cohorts[label]["execution_or_reuse_binding"]:
            if row["phase"] != "pre_model":
                continue
            counts[row["execution_or_reuse"]] = counts.get(row["execution_or_reuse"], 0) + int(
                row["count"]
            )
        return counts

    django_pre_bind = _pre_binding_counts("django_v33_b5")
    sympy_pre_bind = _pre_binding_counts("sympy_v33_b5")

    definitions = {
        "route_decision_record": (
            "One cost_route event. Counting unit for paper denominators that previously "
            "said '271 probe executions'. Not identical to a shell command execution."
        ),
        "pre_model_selection": (
            "cost_route with phase=pre_model emitted before a model call. Optional cost "
            "routing among eligible probes; missing estimated_cost_usd candidates are skipped."
        ),
        "required_public_check": (
            "Independent branch action RUN_REQUIRED_PUBLIC_CHECK; not counted in the "
            "syntax-probe RUN_PROBE decision totals."
        ),
        "terminal_verification_record": (
            "cost_route with phase=terminal_verification and implemented_action="
            "shared_required_check, logged after the shared post-agent syntax checks."
        ),
        "command_execution": (
            "Intervening probe_executed event for the chosen probe_id between a pre_model "
            "cost_route and its matching route_effect, or a contiguous terminal "
            "probe_executed for the chosen probe_id. Final supervisor action status is not "
            "used (passed persists across later reuse of the same action_id)."
        ),
        "evidence_reuse": (
            "Intervening evidence_reuse event for the chosen probe_id between a pre_model "
            "cost_route and its matching route_effect, or contiguous terminal "
            "evidence_reuse for the chosen probe_id. Distinct from the decision-record count."
        ),
        "unknown_binding": (
            "Decision record could not be uniquely joined to intervening probe events "
            "before its route_effect."
        ),
        "paper_consumption_rule": (
            "Abstract/results/conclusion/figure copy for SymPy activation must say "
            "'RUN_PROBE decision records' (pre_model + terminal_verification), and "
            "separately report verified command executions vs evidence reuse when claimed."
        ),
    }

    t46_minimal_fields = {
        "per_decision_record": [
            "anonymous_session_id",
            "repo",
            "arm",
            "phase",
            "action",
            "probe_id",
            "implemented_action",
            "decision_id_hash",
            "execution_or_reuse",
            "event_seq",
        ],
        "aggregate_enough_for_r8_p0": [
            "repo",
            "phase",
            "action",
            "probe_id",
            "count",
            "execution_or_reuse_counts",
        ],
        "recompute_entry": "mypaper/experiments/scripts/audit_route_event_coverage.py",
        "author_side_inputs": [
            "experiments/runs/<RUN>/raw/p1_sessions.jsonl",
            "docs-md/audit-evidence/t20_* and t21_* session trees",
            "docs-md/audit-evidence/t17_sympy_formal_16_20261122 for Phase I zero baseline",
        ],
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "generated_at": _utc_now(),
        "task_id": "T49",
        "counting_unit": "cost_route_decision_record",
        "binding_rule": "intervening_probe_events_between_cost_route_and_route_effect",
        "session_roots": [
            str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path) for path in session_roots
        ],
        "definitions_for_t45": definitions,
        "minimal_fields_for_t46": t46_minimal_fields,
        "freeze_verification": freeze,
        "cohorts": cohorts,
        "paper_claim_numbers": {
            "django_v33_b5_pre_model_run_probe": django["pre_model"],
            "django_v33_b5_terminal_verification_run_probe": django["terminal_verification"],
            "django_v33_b5_pre_model_executed": django_pre_bind.get("executed", 0),
            "django_v33_b5_pre_model_reused": django_pre_bind.get("reused", 0),
            "sympy_v33_b5_pre_model_run_probe": sympy["pre_model"],
            "sympy_v33_b5_terminal_verification_run_probe": sympy["terminal_verification"],
            "sympy_v33_b5_pre_model_executed": sympy_pre_bind.get("executed", 0),
            "sympy_v33_b5_pre_model_reused": sympy_pre_bind.get("reused", 0),
            "sympy_v33_b5_total_run_probe_decision_records": sympy["total"],
            "phase1_sympy_b5_total_run_probe_decision_records": phase1["total"],
            "sympy_activation_0_to_total": {
                "phase1": phase1["total"],
                "v33": sympy["total"],
                "note": "Previously written as 0→271 probe executions; both ends are decision records.",
            },
        },
        "input_hashes": {
            "sealed_raw_sha256": {
                run_id: _sha256_file(RUNS_DIR / run_id / "raw/p1_sessions.jsonl")
                for run_id in [*V33_B5_RUNS.values(), PHASE1_SYMPY_B5_RUN]
            },
            "freeze_config_sha256": {key: _sha256_file(path) for key, path in FREEZE_CONFIGS.items()},
        },
        "acceptance": {
            "v33_b5_sessions_unique_match": (
                cohorts["django_v33_b5"]["match_status"].get("unique", 0) == 27
                and cohorts["sympy_v33_b5"]["match_status"].get("unique", 0) == 16
            ),
            "phase1_sympy_unique_match": cohorts["phase1_sympy_b5"]["match_status"].get("unique", 0) == 16,
            "r8_counts_match": all(cohort["r8_reconciliation"]["match"] for cohort in cohorts.values()),
            "r10_pre_model_binding_match": (
                django_pre_bind.get("executed", 0) == R10_BINDING_TARGETS["django_v33_b5"]["executed"]
                and django_pre_bind.get("reused", 0) == R10_BINDING_TARGETS["django_v33_b5"]["reused"]
                and sympy_pre_bind.get("executed", 0) == R10_BINDING_TARGETS["sympy_v33_b5"]["executed"]
                and sympy_pre_bind.get("reused", 0) == R10_BINDING_TARGETS["sympy_v33_b5"]["reused"]
            ),
            "freeze_refs_match": all(item["all_reference_hashes_match"] for item in freeze.values()),
            "optional_test_probe_costs_null": all(
                item["optional_test_probe_costs_null"] for item in freeze.values()
            ),
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session-root",
        action="append",
        type=Path,
        help="Override/add session roots containing session_summary.json trees",
    )
    args = parser.parse_args()
    roots = args.session_root or DEFAULT_SESSION_ROOTS
    report = build_report(roots)

    DERIVED_OUT.parent.mkdir(parents=True, exist_ok=True)
    # Strip bulky per-session hashes and anon rows from the paper-facing summary;
    # keep anon rows in the dedicated jsonl for T46 package consumers.
    paper_report = dict(report)
    anon_rows: list[dict[str, Any]] = []
    cohorts_out = {}
    for key, cohort in report["cohorts"].items():
        cohort_copy = dict(cohort)
        anon_rows.extend(cohort_copy.pop("anonymized_decision_rows", []))
        cohort_copy.pop("session_source_hashes_by_summary_sha256", None)
        cohorts_out[key] = cohort_copy
    paper_report["cohorts"] = cohorts_out
    payload = json.dumps(paper_report, indent=2, ensure_ascii=False) + "\n"
    DERIVED_OUT.write_text(payload, encoding="utf-8")

    ANON_INDEX_OUT.parent.mkdir(parents=True, exist_ok=True)
    ANON_INDEX_OUT.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in anon_rows),
        encoding="utf-8",
    )

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    audit_dir = REPO / "docs-md/audit-evidence"
    audit_dir.mkdir(parents=True, exist_ok=True)
    full_path = audit_dir / f"t49_route_event_coverage_{stamp}.json"
    # Audit snapshot retains session hashes for author-side traceability.
    full_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    claims = report["paper_claim_numbers"]
    acc = report["acceptance"]
    print(f"Wrote {DERIVED_OUT}")
    print(f"Wrote {ANON_INDEX_OUT} ({len(anon_rows)} rows)")
    print(f"Wrote {full_path}")
    print(
        "Claims:",
        f"Django pre/term {claims['django_v33_b5_pre_model_run_probe']}/{claims['django_v33_b5_terminal_verification_run_probe']},",
        f"SymPy pre/term {claims['sympy_v33_b5_pre_model_run_probe']}/{claims['sympy_v33_b5_terminal_verification_run_probe']}",
        f"(total {claims['sympy_v33_b5_total_run_probe_decision_records']}),",
        f"Phase I SymPy total {claims['phase1_sympy_b5_total_run_probe_decision_records']}",
    )
    print(
        "Pre-model binding:",
        f"Django executed/reused {claims['django_v33_b5_pre_model_executed']}/{claims['django_v33_b5_pre_model_reused']},",
        f"SymPy executed/reused {claims['sympy_v33_b5_pre_model_executed']}/{claims['sympy_v33_b5_pre_model_reused']}",
    )
    print("Acceptance:", acc)

    if not acc["v33_b5_sessions_unique_match"]:
        return 2
    if not acc["phase1_sympy_unique_match"]:
        return 3
    if not acc["r8_counts_match"]:
        return 4
    if not acc["freeze_refs_match"]:
        return 5
    if not acc["r10_pre_model_binding_match"]:
        return 6
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
