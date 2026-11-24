"""运行三任务 B4→B5 探索性配对试验。

该入口只用于小样本工程准入，不创建正式 RUN、不修改 registry，也不把三任务
结果解释为总体统计结论。任务 ID 由命令行传入，算法与画像不携带任务特例。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.runner.native_pair import WORKSPACE, run_pair


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_task_config(source: Path, target: Path, task_id: str) -> None:
    doc = yaml.safe_load(source.read_text(encoding="utf-8"))
    doc["task_id"] = task_id
    target.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _repair_gate(result: dict[str, Any]) -> bool:
    evaluation = result.get("evaluation") or {}
    return bool(result.get("patch_ready") is True
                and evaluation.get("resolved") == 1
                and evaluation.get("infrastructure_valid") is True
                and evaluation.get("execution_valid") is True
                and evaluation.get("identity_valid") is True
                and evaluation.get("baseline_qualified") is True
                and all(evaluation.get(name, 0) == 0 for name in
                        ("missing", "skipped", "duplicates", "regressed")))


def _route_stats(events_path: Path) -> dict[str, Any]:
    routes: list[dict[str, Any]] = []
    model_requests = 0
    probes = 0
    early_submit = 0
    omitted_ids = set()
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("kind") == "cost_route":
            routes.append(event.get("data") or {})
        elif event.get("kind") == "model_request":
            model_requests += 1
        elif event.get("kind") == "probe_executed":
            probes += 1
        elif event.get("kind") == "b5_deterministic_route":
            early_submit += int(bool((event.get("data") or {}).get("candidate_next_model_call_omitted", 0)))
        elif (event.get("kind") == "evidence_reuse" and (event.get("data") or {}).get("omitted_action_id")
              and event["data"].get("omission_basis") in {"exact_state_native_tool", "negative_lookup_route"}):
            omitted_ids.add(event["data"]["omitted_action_id"])
        elif event.get("kind") == "route_effect" and event["data"].get("model_call_omitted"):
            omitted_ids.add(event["data"]["omitted_action_id"])
    actions = [str((item.get("decision") or {}).get("action") or "") for item in routes]
    return {"route_events": len(routes), "model_requests": model_requests, "probe_executed": probes,
            "early_submit": early_submit,
            "attributed_omitted_actions": len(omitted_ids),
            "run_probe": actions.count("RUN_PROBE"), "call_llm_or_block": actions.count("CALL_LLM_OR_BLOCK"),
            "blocked": actions.count("BLOCKED")}


def summarize_paired_rows(rows: list[dict], *, repetitions: int, minimum_reduction: float) -> dict:
    repaired = bool(rows) and len(rows) == 3 * repetitions and all(
        row["b4_repair_gate"] and row["b5_repair_gate"] for row in rows)
    costs_known = all(isinstance(row.get(name), (int, float)) for row in rows
                      for name in ("b4_estimated_cost_usd", "b5_estimated_cost_usd"))
    c4 = sum(row["b4_estimated_cost_usd"] for row in rows) if costs_known else None
    c5 = sum(row["b5_estimated_cost_usd"] for row in rows) if costs_known else None
    reduction = (c4-c5)/c4 if c4 and c5 is not None else None
    tasks = sorted({row["task_id"] for row in rows})
    improved = sum(sum(row["b5_estimated_cost_usd"] for row in rows if row["task_id"] == task)
                   < sum(row["b4_estimated_cost_usd"] for row in rows if row["task_id"] == task)
                   for task in tasks) if costs_known else 0
    directions = [sum(row["b5_estimated_cost_usd"] for row in rows if row.get("repeat", 1) == repeat)
                  < sum(row["b4_estimated_cost_usd"] for row in rows if row.get("repeat", 1) == repeat)
                  for repeat in range(1, repetitions+1)] if costs_known else []
    omissions = sum(row["b5_route"].get("attributed_omitted_actions", 0) for row in rows)
    passed = bool(repaired and repetitions >= 2 and reduction is not None and reduction >= minimum_reduction
                  and improved >= 2 and all(directions) and omissions > 0)
    return {"repair_gate": repaired, "engineering_value_gate": passed,
            "aggregate_model_cost_reduction": reduction, "improved_tasks": improved,
            "repeat_cost_directions": directions, "attributed_omitted_actions": omissions,
            "model_costs_usd": {"b4": c4, "b5": c5},
            "status": "pilot_pass_value_signal" if passed else ("pilot_pass_repair_only" if repaired else "pilot_blocked")}


def run_pilot(*, b4_config: Path, b5_config: Path, task_ids: list[str], output: Path,
              repetitions: int = 2, minimum_reduction: float = .10) -> dict[str, Any]:
    if len(task_ids) != 3 or len(set(task_ids)) != 3:
        raise ValueError("pilot_requires_three_distinct_task_ids")
    if repetitions < 1 or not 0 <= minimum_reduction < 1:
        raise ValueError("invalid_pilot_policy")
    output = output.resolve()
    if not output.is_relative_to((WORKSPACE / "docs-md/audit-evidence").resolve()):
        raise ValueError("output_outside_audit_root")
    output.mkdir(parents=True, exist_ok=False)
    (output / "pilot_plan.json").write_text(json.dumps({
        "schema_version": "2.0", "tier": "exploratory", "sample_size": 3,
        "repetitions": repetitions, "minimum_aggregate_model_cost_reduction": minimum_reduction,
        "task_ids": task_ids, "b4_config_sha256": _sha(b4_config), "b5_config_sha256": _sha(b5_config),
        "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy": "B4 must pass before B5; B4/B5 share all generation and evaluation settings",
        "public_fixture_policy": "generate once before both arms; identical frozen artifact; allocate half actual setup cost to each arm",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    rows: list[dict[str, Any]] = []
    temp_root = WORKSPACE / ".temp"
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="native-three-task-", dir=temp_root) as temp:
        temp_dir = Path(temp)
        for ordinal, task_id in enumerate(task_ids, start=1):
            b4_path = temp_dir / f"b4_{ordinal}.yaml"
            b5_path = temp_dir / f"b5_{ordinal}.yaml"
            _write_task_config(b4_config, b4_path, task_id)
            _write_task_config(b5_config, b5_path, task_id)
            for repeat in range(1, repetitions+1):
                target = output / f"task_{ordinal}_{task_id}" / f"repeat_{repeat}"
                pair = run_pair(b4_path, b5_path, target, qualification="resolved")
                b4 = _load(target / "b4/result.json")
                b5_file = target / "b5/result.json"
                b5 = _load(b5_file) if b5_file.is_file() else {}
                b4_route = _route_stats(target / "b4/session_events.jsonl")
                b5_route = _route_stats(target / "b5/session_events.jsonl") if b5 else {}
                rows.append({"ordinal": ordinal, "repeat": repeat, "task_id": task_id, "pair": pair,
                    "b4_repair_gate": _repair_gate(b4), "b5_repair_gate": _repair_gate(b5),
                    "b4_route": b4_route, "b5_route": b5_route,
                    "b4_estimated_cost_usd": _load(target / "b4/session_summary.json").get("estimated_model_cost_usd"),
                    "b5_estimated_cost_usd": _load(target / "b5/session_summary.json").get("estimated_model_cost_usd") if b5 else None})
                (output / "pilot_progress.json").write_bytes(json.dumps(rows, ensure_ascii=False, indent=2).encode())
    summary = {"schema_version": "2.0", "tier": "exploratory", "paper_evidence": False,
               "sample_size": 3, "repetitions": repetitions, "tasks": rows,
               **summarize_paired_rows(rows, repetitions=repetitions, minimum_reduction=minimum_reduction)}
    (output / "pilot_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b4-config", required=True)
    parser.add_argument("--b5-config", required=True)
    parser.add_argument("--task-id", action="append", required=True, help="恰好三个不同任务 ID")
    parser.add_argument("--output", required=True)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--minimum-reduction", type=float, default=.10)
    args = parser.parse_args()
    summary = run_pilot(b4_config=WORKSPACE / args.b4_config, b5_config=WORKSPACE / args.b5_config,
                        task_ids=args.task_id, output=Path(args.output), repetitions=args.repetitions,
                        minimum_reduction=args.minimum_reduction)
    print(json.dumps({"status": summary["status"], "repair_gate": summary["repair_gate"],
                      "engineering_value_gate": summary["engineering_value_gate"]}, ensure_ascii=False))
    return 0 if summary["engineering_value_gate"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
