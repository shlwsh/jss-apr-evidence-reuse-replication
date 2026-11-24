"""P1 正式实验执行入口（对齐 task_id × arm × repeat 唯一键与不可变 RUN Bundle）。

安全与治理约束：
- 严禁在 contract.lifecycle != "frozen" 时执行非 dry-run 的正式运行；
- 严禁跳过 G0–G5 预检或代签 _session_authorization.json；
- 增量恢复时按 (task_id, arm, repeat) 唯一键跳过已完成条目，绝不覆盖已有原始记录；
- --dry-run 模式用于在隔离目录执行 T15-02 演练（不调用外部模型 API）。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def build_execution_schedule(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """按合同生成确定性、无重复的 (task_id, arm, repeat) 执行计划表。"""
    arm = str(contract["arm"])
    workload = contract["workload"]
    instances = list(workload["instances"])
    repetitions = int(workload.get("repetitions", 1))
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    seen: set[tuple[str, str, int]] = set()
    schedule: list[dict[str, Any]] = []
    for rep in range(1, repetitions + 1):
        for idx, tid in enumerate(instances, start=1):
            key = (tid, arm, rep)
            if key in seen:
                raise ValueError(f"duplicate_schedule_key:{key}")
            seen.add(key)
            schedule.append({
                "unique_key": f"{tid}::{arm}::r{rep}",
                "order": len(schedule) + 1,
                "task_id": tid,
                "arm": arm,
                "repeat": rep,
                "split": workload.get("split", "unknown"),
            })
    return schedule


def capture_env_snapshot(phase: str, contract_path: Path) -> dict[str, Any]:
    return {
        "schema_version": "2.0",
        "phase": phase,
        "captured_at": _utc_now(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "contract_path": str(contract_path),
        "contract_sha256": _sha256_file(contract_path),
    }


def write_checksums(bundle_dir: Path) -> Path:
    lines = []
    for path in sorted(bundle_dir.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            rel = path.relative_to(bundle_dir).as_posix()
            lines.append(f"{_sha256_file(path)}  {rel}")
    out = bundle_dir / "checksums.sha256"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def run_formal_p1(
    contract_path: Path,
    bundle_dir: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    lifecycle = contract.get("lifecycle", "draft")
    if not dry_run and lifecycle != "frozen":
        raise RuntimeError(
            f"REFUSE_NON_FROZEN_CONTRACT: lifecycle={lifecycle!r}; "
            "正式 RUN 必须使用 frozen 合同且通过 G0-G5 与 owner 精确授权。"
        )
    if not dry_run:
        auth_ref = contract.get("authorization_ref")
        if not auth_ref or not (ROOT / auth_ref).is_file():
            raise RuntimeError("REFUSE_MISSING_OWNER_AUTHORIZATION")

    bundle_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = bundle_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 锁定合同副本与 PRE 快照
    contract_copy = bundle_dir / "contract.json"
    if not contract_copy.exists():
        contract_copy.write_bytes(contract_path.read_bytes())
    (bundle_dir / "environment.pre.json").write_text(
        json.dumps(capture_env_snapshot("PRE", contract_path), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    schedule = build_execution_schedule(contract)
    progress_path = raw_dir / "p1_progress.json"
    completed_keys: set[str] = set()
    if progress_path.exists():
        prev = json.loads(progress_path.read_text(encoding="utf-8"))
        completed_keys = set(prev.get("completed_keys", []))

    records_path = raw_dir / "p1_raw_attempts.jsonl"
    executed_now = 0
    for item in schedule:
        if item["unique_key"] in completed_keys:
            continue
        if dry_run:
            rec = {
                "unique_key": item["unique_key"],
                "task_id": item["task_id"],
                "arm": item["arm"],
                "repeat": item["repeat"],
                "mode": "dry_run_rehearsal",
                "status": "rehearsal_recorded",
                "resolved": None,
                "cost_usd": None,
                "wall_seconds": 0.0,
                "identity_valid": True,
                "recorded_at": _utc_now(),
            }
            with records_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            completed_keys.add(item["unique_key"])
            executed_now += 1
        else:
            raise NotImplementedError(
                "Live formal execution requires owner-signed frozen contract and G0-G5 pass; "
                "invoke via authorized formal campaign runner after T15-05."
            )

    progress_path.write_text(
        json.dumps(
            {
                "experiment_id": contract["experiment_id"],
                "total_scheduled": len(schedule),
                "completed_count": len(completed_keys),
                "completed_keys": sorted(completed_keys),
                "updated_at": _utc_now(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (bundle_dir / "environment.post.json").write_text(
        json.dumps(capture_env_snapshot("POST", contract_path), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "2.0",
        "experiment_id": contract["experiment_id"],
        "tier": "exploratory" if dry_run else contract.get("purpose", "exploratory"),
        "run_kind": "rehearsal" if dry_run else "observed",
        "contract_sha256": _sha256_file(contract_copy),
        "scheduled_attempts": len(schedule),
        "completed_attempts": len(completed_keys),
        "executed_this_invocation": executed_now,
        "sealed_at": _utc_now(),
    }
    (bundle_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_checksums(bundle_dir)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = run_formal_p1(Path(args.contract), Path(args.output), dry_run=args.dry_run)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
