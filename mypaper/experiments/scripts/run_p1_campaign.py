"""T16/T17 正式大规模配对与强对照并行实验编排器（支持多并发、可恢复与不可变 RUN 封存）。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from experiments.runner.native_execution import run as run_single_arm


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_done(arm_dir: Path) -> bool:
    rf = arm_dir / "result.json"
    if not rf.is_file():
        return False
    try:
        st = json.loads(rf.read_text(encoding="utf-8")).get("status")
        return st not in {None, "started"}
    except Exception:
        return False


def _run_task(
    idx: int,
    tid: str,
    out_dir: Path,
    b4_cfg: Path,
    b5_cfg: Path,
    b3_cfg: Path | None,
    rep: int,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rep_dir = out_dir / f"task_{idx:02d}_{tid}" / f"repeat_{rep}"
    rep_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = rep_dir / "public_fixture"
    if not _is_done(pub_dir):
        if pub_dir.exists():
            import shutil
            shutil.rmtree(pub_dir, ignore_errors=True)
        run_single_arm(b4_cfg, pub_dir, operation="public_reproduction", task_id=tid)
    ref_file = pub_dir / "artifact_hashes.json"
    arm_opts: dict[str, Any] = {"task_id": tid}
    if ref_file.is_file():
        arm_opts["shared_public_reproduction"] = {
            "path": str(pub_dir),
            "sha256": _sha256(ref_file),
        }

    results: dict[str, Any] = {"task_index": idx, "task_id": tid, "repeat": rep}
    arms = [("b4", b4_cfg), ("b5", b5_cfg)]
    if b3_cfg is not None:
        arms.append(("b3_fixed_order", b3_cfg))

    for slug, cfg in arms:
        adir = rep_dir / slug
        if not _is_done(adir):
            if adir.exists():
                import shutil
                shutil.rmtree(adir, ignore_errors=True)
            res = run_single_arm(cfg, adir, **arm_opts)
        else:
            res = json.loads((adir / "result.json").read_text(encoding="utf-8"))
        ev = res.get("evaluation") or {}
        results[slug] = {
            "status": res.get("status"),
            "resolved": ev.get("resolved"),
            "identity_valid": ev.get("identity_valid"),
            "regressed": ev.get("regressed"),
            "model_calls": res.get("agent_model_calls"),
            "cost_usd": res.get("model_estimated_cost_usd"),
            "wall_seconds": res.get("wall_seconds"),
        }

    results["wall_seconds_total"] = round(time.monotonic() - t0, 1)
    (rep_dir / "pair_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[p1-campaign] DONE {idx:02d} {tid} r{rep} ({results['wall_seconds_total']}s) "
        f"b4={results['b4']['resolved']}/${results['b4']['cost_usd']} "
        f"b5={results['b5']['resolved']}/${results['b5']['cost_usd']}"
        + (f" b3={results['b3_fixed_order']['resolved']}/${results['b3_fixed_order']['cost_usd']}" if b3_cfg else ""),
        flush=True,
    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-json", required=True, help="包含 qualified_instance_ids 的 JSON")
    parser.add_argument("--max-tasks", type=int, default=30)
    parser.add_argument("--b4-config", required=True)
    parser.add_argument("--b5-config", required=True)
    parser.add_argument("--b3-config", default="")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    qdoc = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
    task_ids = list(qdoc["qualified_instance_ids"])[: args.max_tasks]
    b4_cfg = Path(args.b4_config).resolve()
    b5_cfg = Path(args.b5_config).resolve()
    b3_cfg = Path(args.b3_config).resolve() if args.b3_config else None
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "schema_version": "2.0",
        "started_at": _utc_now(),
        "task_count": len(task_ids),
        "repetitions": args.repetitions,
        "workers": args.workers,
        "task_ids": task_ids,
        "b4_config": str(b4_cfg),
        "b5_config": str(b5_cfg),
        "b3_config": str(b3_cfg) if b3_cfg else None,
    }
    (out_dir / "campaign_plan.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    work_items = [
        (idx, tid, rep)
        for rep in range(1, args.repetitions + 1)
        for idx, tid in enumerate(task_ids, start=1)
    ]
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_run_task, idx, tid, out_dir, b4_cfg, b5_cfg, b3_cfg, rep): (idx, tid, rep)
            for idx, tid, rep in work_items
        }
        for fut in as_completed(futs):
            idx, tid, rep = futs[fut]
            try:
                row = fut.result()
                rows.append(row)
            except Exception as exc:
                print(f"[p1-campaign] ERROR {idx:02d} {tid} r{rep}: {type(exc).__name__}: {exc}", flush=True)
                rows.append({"task_index": idx, "task_id": tid, "repeat": rep, "error": f"{type(exc).__name__}:{exc}"})
            rows.sort(key=lambda r: (r["repeat"], r["task_index"]))
            (out_dir / "campaign_progress.json").write_text(
                json.dumps(
                    {"updated_at": _utc_now(), "completed": len(rows), "total": len(work_items), "rows": rows},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

    (out_dir / "campaign_summary.json").write_text(
        json.dumps({"finished_at": _utc_now(), "completed": len(rows), "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[p1-campaign] ALL DONE: {len(rows)}/{len(work_items)} -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
