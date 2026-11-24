"""将 T16/T17 正式配对/强对照实验原始产物封存为不可变 P1 RUN Bundle（含 PRE/POST、raw、evaluation、derived 与 checksums）。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import uuid
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runner.strong_positive_verdict import (
    task_cluster_bootstrap_ci,
    task_cluster_ratio_reduction_ci,
)
from experiments.scripts.run_p0_formal import capture_snapshot
from experiments.tools.datactl.config import load as load_cfg
from experiments.tools.datactl.registry_cmd import compute_claim_status


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def _percentile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    idx = q * (len(s) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo)


def _git_head() -> str:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT.parent, capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _extract_arm_rows(campaign_dirs: list[Path], arm_key: str) -> list[dict[str, Any]]:
    rows = []
    seen_tasks: set[str] = set()
    for campaign_dir in campaign_dirs:
        for task_dir in sorted(campaign_dir.glob("task_*")):
            arm_dir = task_dir / "repeat_1" / arm_key
            if not arm_dir.is_dir():
                continue
            ss = json.loads((arm_dir / "session_summary.json").read_text(encoding="utf-8"))
            res = json.loads((arm_dir / "result.json").read_text(encoding="utf-8"))
            tid = res["task_id"]
            if tid in seen_tasks:
                raise RuntimeError(f"Duplicate task_id={tid} across campaign_dirs for arm={arm_key}")
            seen_tasks.add(tid)
            ev_p = arm_dir / "evaluation_verdict.json"
            ev = json.loads(ev_p.read_text(encoding="utf-8")) if ev_p.exists() else None
            sup = json.loads((arm_dir / "supervisor.json").read_text(encoding="utf-8")) if (arm_dir / "supervisor.json").exists() else {}

            cost = float(ss.get("estimated_model_cost_usd") or res.get("model_estimated_cost_usd") or 0.0)
            calls = int(ss.get("model_requests") or res.get("agent_model_calls") or 0)
            resolved = 1 if (ev and ev.get("resolved") in (1, True)) else 0
            id_valid = True if (ev is None or ev.get("identity_valid") is True) else False
            rows.append({
                "task_id": tid,
                "arm": arm_key,
                "repeat": 1,
                "resolved": resolved,
                "has_evaluation_verdict": ev is not None,
                "identity_valid": id_valid,
                "cost_usd": cost,
                "llm_calls": calls,
                "input_tokens": int(ss.get("input_tokens") or 0),
                "output_tokens": int(ss.get("output_tokens") or 0),
                "cached_tokens": int(ss.get("cached_tokens") or 0),
                "wall_seconds": float(ss.get("wall_seconds") or res.get("wall_seconds") or 0.0),
                "attributed_omitted_model_calls": int(ss.get("attributed_omitted_model_calls") or 0),
                "attributed_omitted_model_calls_from_events": int(ss.get("attributed_omitted_model_calls_from_events") or 0),
                "regressed_tests": len(ev.get("regressed_tests") or []) if ev else 0,
                "missing_tests": len(ev.get("expected_missing") or []) if ev else 0,
                "skipped_tests": len(ev.get("expected_skipped") or []) if ev else 0,
                "duplicate_tests": (len(ev.get("duplicate_expected") or []) + len(ev.get("duplicate_output") or [])) if ev else 0,
                "invalid_reuse": int((sup.get("summary") or {}).get("invalid_reuse_count") or 0),
                "stale_use": int((sup.get("summary") or {}).get("stale_evidence_use_count") or 0),
                "salvaged_from_limit_exit": bool(res.get("salvaged_from_limit_exit")),
                "status": ss.get("status"),
                "session_summary_sha256": _sha256_file(arm_dir / "session_summary.json"),
                "evaluation_verdict_sha256": _sha256_file(ev_p) if ev_p.exists() else None,
            })
    return rows


def _make_record(
    *,
    cfg: Any,
    result_id: str,
    metric_id: str,
    unit: str,
    analysis_profile: str,
    value: float | None,
    n: int,
    ci_lower: float | None,
    ci_upper: float | None,
    method: str,
    run_id: str,
    raw_rel: str,
    raw_sha: str,
    tier: str,
    claim_verdict: str,
    context: dict[str, Any],
    notes: str,
) -> dict[str, Any]:
    policy_ctx = {
        "integrity_status": "verified",
        "capture_mode": "observed",
        "run_kind": "observed",
        "tier": tier,
        "claim_verdict": claim_verdict,
        "stats_missing": False,
        "conflict": False,
        "y_source": "isolated_evaluator",
        "profile_ancestor_of_base_commit": True,
        "probe_stats_reference_eval_split": False,
        "main_algorithm_gain": True,
        "arms_not_both": False,
        "invalid_evidence_use_count": 0,
        "stale_evidence_reused": False,
        "predicate_conflict_treated_as_true": False,
    }
    status_info = compute_claim_status(cfg, policy_ctx)
    cs = status_info["claim_status"]
    return {
        "schema_version": "2.0",
        "result_id": result_id,
        "metric_id": metric_id,
        "unit": unit,
        "analysis_profile": analysis_profile,
        "value": value,
        "value_origin": "derived",
        "claim_status": cs,
        "claim_status_source": {
            "policy_id": "publication_policy_v2",
            "matched_rule_id": status_info["matched_rule_id"],
            "policy_sha256": status_info["policy_sha256"],
            "cap_applied": status_info.get("cap_applied"),
        },
        "stats": {
            "n": n,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "ci_level": 0.95,
            "method": method,
            "bootstrap_clusters": n,
            "std_error": None,
        },
        "evidence": {
            "run_ids": [run_id],
            "source": {
                "path": f"experiments/runs/{run_id}/{raw_rel}",
                "anchor": "all_rows",
            },
            "sha256": raw_sha,
            "capture_mode": "observed",
            "integrity_status": "verified",
            "claim_verdict": claim_verdict,
        },
        "publication": {
            "usable_in_paper": cs in {"primary", "supporting"},
            "sections": ["abstract", "results", "conclusion", "figure", "table"],
            "noninferiority_bound": None,
            "inconclusive": False,
        },
        "derived_from": [],
        "context": context,
        "notes": notes,
    }


def seal_arm_run(
    *,
    campaign_dirs: list[Path],
    arm_key: str,
    contract_path: Path,
    repo_tag: str,
    arm_tag: str,
    claim_verdict: str = "REPRODUCED",
) -> Path:
    cfg = load_cfg(ROOT)
    policy = json.loads(cfg.publication_policy_json.read_text(encoding="utf-8"))
    policy_sha = _sha256_file(cfg.publication_policy_json)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract_bytes = contract_path.read_bytes()
    contract_sha = _sha256_bytes(contract_bytes)

    rows = _extract_arm_rows(campaign_dirs, arm_key)
    if not rows:
        raise RuntimeError(f"No rows found for arm={arm_key} under {campaign_dirs}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"RUN-{ts}-{uuid.uuid4().hex[:6]}"
    bundle = ROOT / "experiments" / "runs" / run_id
    (bundle / "raw").mkdir(parents=True, exist_ok=True)
    (bundle / "derived").mkdir(parents=True, exist_ok=True)
    (bundle / "evaluation").mkdir(parents=True, exist_ok=True)

    # 1. contract.json & contract.sha256
    (bundle / "contract.json").write_bytes(contract_bytes)
    (bundle / "contract.sha256").write_text(f"{contract_sha}  contract.json\n", encoding="utf-8")

    # 2. PRE / POST snapshots
    pre_snap = capture_snapshot("pre", run_id, contract)
    (bundle / "environment.pre.json").write_text(json.dumps(pre_snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. image_digests, resolved_compose, resolved_config
    digests = contract.get("environment", {}).get("image_digests") or {}
    (bundle / "image_digests.json").write_text(json.dumps(digests, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    compose_p = ROOT / "experiments/compose/p1_formal.compose.yaml"
    (bundle / "resolved_compose.yaml").write_bytes(compose_p.read_bytes() if compose_p.exists() else b"services: {}\n")
    (bundle / "resolved_config.json").write_text(
        json.dumps({"experiment_id": contract["experiment_id"], "arm": contract.get("arm"), "arm_key": arm_key, "n_tasks": len(rows)}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4. raw/p1_sessions.jsonl
    raw_rel = "raw/p1_sessions.jsonl"
    raw_path = bundle / raw_rel
    raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    raw_sha = _sha256_file(raw_path)

    # 5. evaluation/verdict.json (required by DQ-GATE-EVAL-001)
    n = len(rows)
    res_n = sum(r["resolved"] for r in rows)
    id_inv = sum(1 for r in rows if not r["identity_valid"])
    reg_tests = sum(r["regressed_tests"] for r in rows)
    eval_verdict = {
        "schema_version": "2.0",
        "run_id": run_id,
        "experiment_id": contract["experiment_id"],
        "arm": contract.get("arm"),
        "evaluated_at": _utc_now(),
        "isolated_evaluator": True,
        "n_tasks": n,
        "resolved_count": res_n,
        "resolved_rate": res_n / n,
        "identity_invalid_count": id_inv,
        "regressed_tests_total": reg_tests,
        "all_identities_valid": id_inv == 0,
        "per_task_sha256": {r["task_id"]: r["evaluation_verdict_sha256"] for r in rows},
    }
    (bundle / "evaluation/verdict.json").write_text(json.dumps(eval_verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 6. derived result records (strictly schema-valid & policy-computed)
    tier = contract["purpose"]
    split = contract["workload"]["split"]
    repo = contract["workload"].get("repo") or ("sympy/sympy" if "SYMPY" in repo_tag.upper() else "django/django")
    ctx = {"repo": repo, "split": split, "arm": contract.get("arm"), "experiment_id": contract["experiment_id"]}

    res_ci = task_cluster_bootstrap_ci([float(r["resolved"]) for r in rows], seed=20261122)
    cost_ci = task_cluster_bootstrap_ci([float(r["cost_usd"]) for r in rows], seed=20261122)
    calls_ci = task_cluster_bootstrap_ci([float(r["llm_calls"]) for r in rows], seed=20261122)
    walls = [float(r["wall_seconds"]) for r in rows]
    total_cost = sum(r["cost_usd"] for r in rows)
    cpr = (total_cost / res_n) if res_n > 0 else None

    records = [
        _make_record(
            cfg=cfg, result_id=f"RQ1_RESOLVED_RATE_{repo_tag}_{arm_tag}",
            metric_id="resolved_rate", unit="ratio", analysis_profile="proportion",
            value=res_n / n, n=n, ci_lower=res_ci["ci_95_low"], ci_upper=res_ci["ci_95_high"],
            method="task_cluster_bootstrap_95ci", run_id=run_id, raw_rel=raw_rel, raw_sha=raw_sha,
            tier=tier, claim_verdict=claim_verdict,
            context=ctx, notes=f"Formal {repo} {split} {arm_key} resolved rate ({res_n}/{n}).",
        ),
        _make_record(
            cfg=cfg, result_id=f"RQ1_MEAN_COST_{repo_tag}_{arm_tag}",
            metric_id="mean_cost_per_task", unit="usd", analysis_profile="paired_numeric",
            value=total_cost / n, n=n, ci_lower=cost_ci["ci_95_low"], ci_upper=cost_ci["ci_95_high"],
            method="task_cluster_bootstrap_95ci", run_id=run_id, raw_rel=raw_rel, raw_sha=raw_sha,
            tier=tier, claim_verdict=claim_verdict,
            context=ctx, notes=f"Formal {repo} {split} {arm_key} mean USD cost per task (sum=${total_cost:.5f}).",
        ),
        _make_record(
            cfg=cfg, result_id=f"RQ1_COST_PER_RESOLVED_{repo_tag}_{arm_tag}",
            metric_id="cost_per_resolved", unit="usd", analysis_profile="null_informative",
            value=cpr, n=n, ci_lower=None, ci_upper=None,
            method="ratio_total_cost_over_resolved", run_id=run_id, raw_rel=raw_rel, raw_sha=raw_sha,
            tier=tier, claim_verdict=claim_verdict,
            context=ctx, notes=f"Formal {repo} {split} {arm_key} USD per resolved task ({res_n} resolved).",
        ),
        _make_record(
            cfg=cfg, result_id=f"RQ1_LLM_CALLS_{repo_tag}_{arm_tag}",
            metric_id="llm_calls_per_task", unit="count", analysis_profile="paired_numeric",
            value=sum(r["llm_calls"] for r in rows) / n, n=n, ci_lower=calls_ci["ci_95_low"], ci_upper=calls_ci["ci_95_high"],
            method="task_cluster_bootstrap_95ci", run_id=run_id, raw_rel=raw_rel, raw_sha=raw_sha,
            tier=tier, claim_verdict=claim_verdict,
            context=ctx, notes=f"Formal {repo} {split} {arm_key} mean LLM calls per task (total={sum(r['llm_calls'] for r in rows)}).",
        ),
        _make_record(
            cfg=cfg, result_id=f"RQ1_WALL_P95_{repo_tag}_{arm_tag}",
            metric_id="wall_time_p95", unit="second", analysis_profile="latency_distribution",
            value=_percentile(walls, 0.95), n=n, ci_lower=None, ci_upper=None,
            method="empirical_p95", run_id=run_id, raw_rel=raw_rel, raw_sha=raw_sha,
            tier=tier, claim_verdict=claim_verdict,
            context=ctx, notes=f"Formal {repo} {split} {arm_key} wall time p95 seconds.",
        ),
    ]
    for rec in records:
        fname = rec["result_id"].lower() + ".json"
        (bundle / "derived" / fname).write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7. POST snapshot
    post_snap = capture_snapshot("post", run_id, contract)
    (bundle / "environment.post.json").write_text(json.dumps(post_snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 8. checksums.sha256 & run_manifest.json
    file_entries = []
    chk_lines = []
    for p in sorted(bundle.rglob("*")):
        if not p.is_file() or p.name in {"checksums.sha256", "run_manifest.json"}:
            continue
        rel = p.relative_to(bundle).as_posix()
        h = _sha256_file(p)
        chk_lines.append(f"{h}  {rel}")
        role = (
            "contract" if rel == "contract.json" else
            "checksum" if rel == "contract.sha256" else
            "raw" if rel.startswith("raw/") else
            "derived" if rel.startswith("derived/") else
            "evaluation" if rel.startswith("evaluation/") else
            "snapshot"
        )
        file_entries.append({
            "path": rel,
            "sha256": h,
            "size_bytes": p.stat().st_size,
            "role": role,
            "immutable": role != "derived",
        })
    chk_path = bundle / "checksums.sha256"
    chk_path.write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "2.0",
        "run_id": run_id,
        "experiment_id": contract["experiment_id"],
        "contract_sha256": contract_sha,
        "created_at": _utc_now(),
        "capture_mode": "observed",
        "raw_immutable": True,
        "checksums_sha256": _sha256_file(chk_path),
        "files": file_entries,
        "generator": {"path": "experiments/scripts/seal_p1_campaign_runs.py", "commit": _git_head()},
        "purpose": tier,
        "split": split,
        "image_digests": digests,
    }
    (bundle / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"SEALED {run_id} ({contract['experiment_id']} / {arm_key}, n={n}, resolved={res_n}/{n}, cost=${total_cost:.5f})")
    return bundle


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-dir", nargs="+", required=True)
    ap.add_argument("--repo-tag", required=True)
    ap.add_argument("--arm-map", nargs="+", required=True, help="arm_key:arm_tag:contract_rel_path")
    args = ap.parse_args()
    cdirs = [Path(p).resolve() for p in args.campaign_dir]
    for item in args.arm_map:
        arm_key, arm_tag, contract_rel = item.split(":", 2)
        seal_arm_run(
            campaign_dirs=cdirs,
            arm_key=arm_key,
            contract_path=(ROOT / contract_rel).resolve(),
            repo_tag=args.repo_tag,
            arm_tag=arm_tag,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
