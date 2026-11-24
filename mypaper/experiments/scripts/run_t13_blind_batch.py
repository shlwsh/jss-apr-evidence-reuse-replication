"""T13 独立盲测批次编排器（可恢复、严格隔离、支持 B4/B5 配对 + B3_fixed_order 强对照验证）。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from experiments.runner.native_execution import run as run_single_arm
from experiments.runner.native_pair import run_pair


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--b3-config", default="")
    parser.add_argument("--b3-tasks", type=int, default=2, help="前 N 题在 repeat_1 同步跑 B3_fixed_order 强对照")
    args = parser.parse_args()

    plan_path = Path(args.plan).resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    b4_cfg = (WORKSPACE / plan["algorithm_binding"]["b4_config"]["path"]).resolve()
    b5_cfg = (WORKSPACE / plan["algorithm_binding"]["b5_config"]["path"]).resolve()
    b3_cfg = Path(args.b3_config).resolve() if args.b3_config else None
    task_ids: list[str] = list(plan["sample_plan"]["task_ids"])
    repetitions: int = int(plan["sample_plan"]["repetitions"])

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_plan = {
        "schema_version": "2.0",
        "plan_id": plan["plan_id"],
        "plan_sha256": _sha256(plan_path),
        "tier": "exploratory",
        "paper_evidence": False,
        "sample_size": len(task_ids),
        "repetitions": repetitions,
        "b5_gate": "independent",
        "task_ids": task_ids,
        "b4_config_sha256": _sha256(b4_cfg),
        "b5_config_sha256": _sha256(b5_cfg),
        "b3_config_sha256": _sha256(b3_cfg) if b3_cfg else None,
        "started_at": _utc_now(),
    }
    (out_dir / "batch_plan.json").write_text(
        json.dumps(batch_plan, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    progress_rows: list[dict[str, Any]] = []
    for idx, tid in enumerate(task_ids, start=1):
        task_dir = out_dir / f"task_{idx}_{tid}"
        for rep in range(1, repetitions + 1):
            rep_dir = task_dir / f"repeat_{rep}"
            summary_file = rep_dir / "pair_summary.json"
            if summary_file.is_file():
                pair_res = json.loads(summary_file.read_text(encoding="utf-8"))
                print(f"[batch] SKIP existing {tid} repeat_{rep}", flush=True)
            else:
                t0 = time.monotonic()
                print(f"[batch] START {idx}/{len(task_ids)} {tid} repeat_{rep}", flush=True)
                pair_res = run_pair(
                    b4_cfg, b5_cfg, rep_dir, task_id=tid, b5_gate="independent"
                )
                print(
                    f"[batch] DONE  {idx}/{len(task_ids)} {tid} repeat_{rep} "
                    f"({time.monotonic() - t0:.1f}s) b4={pair_res.get('b4_status')} b5={pair_res.get('b5_status')}",
                    flush=True,
                )
            row: dict[str, Any] = {
                "task_index": idx,
                "task_id": tid,
                "repeat": rep,
                "pair_summary": pair_res,
            }
            # 在前 b3_tasks 题的 repeat_1 上复用同一冻结 public_fixture 验证 B3_fixed_order 强对照
            if b3_cfg is not None and idx <= args.b3_tasks and rep == 1:
                b3_dir = rep_dir / "b3_fixed_order"
                if not (b3_dir / "result.json").is_file():
                    fixture_ref = (pair_res.get("public_fixture") or {}).get("reference")
                    b3_opts: dict[str, Any] = {"task_id": tid}
                    if fixture_ref:
                        b3_opts["shared_public_reproduction"] = fixture_ref
                    print(f"[batch] START B3_fixed_order {tid} repeat_1", flush=True)
                    b3_res = run_single_arm(b3_cfg, b3_dir, **b3_opts)
                    print(
                        f"[batch] DONE  B3_fixed_order {tid} repeat_1 status={b3_res.get('status')}",
                        flush=True,
                    )
                    row["b3_fixed_order_status"] = b3_res.get("status")
                else:
                    row["b3_fixed_order_status"] = json.loads(
                        (b3_dir / "result.json").read_text(encoding="utf-8")
                    ).get("status")
            progress_rows.append(row)
            (out_dir / "batch_progress.json").write_text(
                json.dumps(
                    {"updated_at": _utc_now(), "completed": len(progress_rows), "rows": progress_rows},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

    summary = {
        "schema_version": "2.0",
        "plan_id": plan["plan_id"],
        "completed_pairs": len(progress_rows),
        "finished_at": _utc_now(),
        "rows": progress_rows,
    }
    (out_dir / "batch_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[batch] ALL DONE: {len(progress_rows)} pairs -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
