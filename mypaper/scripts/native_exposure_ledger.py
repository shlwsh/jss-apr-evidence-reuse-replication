"""实例暴露台账的构建与样本准入核查（只读证据树，不修改历史产物）。

用法::

    # 生成/刷新台账快照
    python scripts/native_exposure_ledger.py --build \\
        --output experiments/catalog/native_exposure_ledger_v1.json

    # 核查预注册计划的样本是否与台账互斥（运行前必须执行）
    python scripts/native_exposure_ledger.py --check-plan \\
        --plan experiments/catalog/native_value_plan_v3.json \\
        --output docs-md/audit-evidence/<run>/exposure_check.json

退出码：0 = 通过；2 = 样本与已暴露实例重叠或台账缺失。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from experiments.runner.native_exposure import (  # noqa: E402
    build_ledger, check_plan_against_ledger, scan_exposure,
)

DEFAULT_EVIDENCE_ROOT = WORKSPACE / "docs-md/audit-evidence"
DEFAULT_LEDGER = ROOT / "experiments/catalog/native_exposure_ledger_v1.json"


def _resolve(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    for base in (ROOT, WORKSPACE):
        candidate = base / path
        if candidate.exists():
            return candidate
    return ROOT / path


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="生成台账快照")
    parser.add_argument("--check-plan", action="store_true", help="核查计划样本准入")
    parser.add_argument("--evidence-root", default=str(DEFAULT_EVIDENCE_ROOT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--plan")
    parser.add_argument("--output")
    args = parser.parse_args()

    evidence_root = _resolve(args.evidence_root)
    ledger_path = _resolve(args.ledger)

    if args.build:
        ledger = build_ledger(evidence_root=evidence_root)
        _write(ledger_path, ledger)
        print(json.dumps({
            "ledger": str(ledger_path),
            "exposed_instance_count": ledger["exposed_instance_count"],
            "instances": [row["instance_id"] for row in ledger["instances"]],
        }, ensure_ascii=False))
        return 0

    if args.check_plan:
        if not args.plan:
            raise SystemExit("check-plan 需要 --plan")
        plan_path = _resolve(args.plan)
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if ledger_path.is_file():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            ledger_source = "snapshot"
        else:
            records = scan_exposure(evidence_root)
            ledger = {
                "schema_version": "2.0",
                "instances": [record.to_json() for record in records.values()],
            }
            ledger_source = "live_scan"
        result = check_plan_against_ledger(plan=plan, ledger=ledger)
        result.update({
            "schema_version": "2.0",
            "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "plan_sha256": __import__("hashlib").sha256(plan_path.read_bytes()).hexdigest(),
            "ledger_source": ledger_source,
            "ledger_path": str(ledger_path),
            "evidence_root": str(evidence_root),
        })
        if args.output:
            _write(_resolve(args.output), result)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["clean"] else 2

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
