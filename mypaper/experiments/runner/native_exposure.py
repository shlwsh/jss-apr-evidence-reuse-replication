"""实例暴露台账：机读重建哪些 SWE-bench 实例已被工程验证使用过。

用途：验证样本的「未暴露」声明必须可被机器复核，而不是靠人工记忆。
本模块只做**读取与归类**，不修改任何历史产物、不回填任何数值。

暴露判定口径（唯一）：

* 证据树中出现该实例的会话产物（``session_events.jsonl``）即视为**已暴露**，
  无论该次运行成功、失败、中断或只完成了公开输入阶段；
* 只出现在清单、基线索引、P0 环境观测或数据集文件中**不算暴露**，
  因为这些对象不包含模型轨迹，也不用于算法决策。

阶段归类：``public_reproduction``（共同公开输入生成）、``repair_b4``、
``repair_b5``（两臂主修复）。阶段信息用于说明暴露强度，不参与样本准入判定。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

INSTANCE_PATTERN = re.compile(r"django__django-\d+")
SESSION_ARTIFACT = "session_events.jsonl"
TASK_METADATA_FILES = ("agent_task.json", "configuration.json", "environment.pre.json")

PHASE_BY_DIRECTORY = {
    "public_fixture": "public_reproduction",
    "b4": "repair_b4",
    "b5": "repair_b5",
}


@dataclass
class ExposureRecord:
    """单个实例的暴露事实。"""

    instance_id: str
    phases: set[str] = field(default_factory=set)
    run_roots: set[str] = field(default_factory=set)
    artifact_count: int = 0
    first_seen_utc: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "phases": sorted(self.phases),
            "run_roots": sorted(self.run_roots),
            "session_artifact_count": self.artifact_count,
            "first_seen_utc": self.first_seen_utc,
        }


def _instance_from_metadata(directory: Path) -> str | None:
    for name in TASK_METADATA_FILES:
        path = directory / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        instance = payload.get("instance_id")
        if isinstance(instance, str) and instance:
            return instance
    return None


def _phase_for(directory: Path) -> str:
    for part in reversed(directory.parts):
        if part in PHASE_BY_DIRECTORY:
            return PHASE_BY_DIRECTORY[part]
    return "repair"


def _run_root(artifact: Path, root: Path) -> str:
    try:
        relative = artifact.relative_to(root)
    except ValueError:
        return str(artifact.parent)
    parts = relative.parts
    for index, part in enumerate(parts):
        if part.startswith("task_") and len(parts) > index + 1 and parts[index + 1].startswith("repeat_"):
            return "/".join(parts[: index + 2])
    return parts[0] if parts else ""


def scan_exposure(root: Path) -> dict[str, ExposureRecord]:
    """扫描证据树，返回按实例归并的暴露事实。"""
    root = Path(root).resolve()
    records: dict[str, ExposureRecord] = {}
    if not root.is_dir():
        return records
    for artifact in sorted(root.rglob(SESSION_ARTIFACT)):
        directory = artifact.parent
        instance = _instance_from_metadata(directory)
        if instance is None:
            try:
                head = artifact.read_text(encoding="utf-8", errors="ignore")[:65536]
            except OSError:
                continue
            match = INSTANCE_PATTERN.search(head)
            instance = match.group(0) if match else None
        if instance is None:
            continue
        record = records.setdefault(instance, ExposureRecord(instance_id=instance))
        record.phases.add(_phase_for(directory))
        record.run_roots.add(_run_root(artifact, root))
        record.artifact_count += 1
        seen = datetime.fromtimestamp(artifact.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if not record.first_seen_utc or seen < record.first_seen_utc:
            record.first_seen_utc = seen
    return records


def build_ledger(*, evidence_root: Path, generated_at: str | None = None) -> dict[str, Any]:
    """生成暴露台账载荷（纯函数，可写入文件）。"""
    records = scan_exposure(evidence_root)
    instances = [records[key].to_json() for key in sorted(records)]
    return {
        "schema_version": "2.0",
        "ledger_id": "native_exposure_ledger_v1",
        "generated_at": generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence_root": str(Path(evidence_root)),
        "exposure_rule": "证据树中存在该实例的 session_events.jsonl 即视为已暴露；"
                         "清单、基线索引与 P0 环境观测不构成暴露。",
        "exposed_instance_count": len(instances),
        "instances": instances,
    }


def exposed_instance_ids(ledger: dict[str, Any]) -> set[str]:
    return {str(row.get("instance_id")) for row in ledger.get("instances", []) if row.get("instance_id")}


def check_plan_against_ledger(*, plan: dict[str, Any], ledger: dict[str, Any]) -> dict[str, Any]:
    """核对预注册计划的样本集合是否与暴露台账互斥。"""
    exposed = exposed_instance_ids(ledger)
    sampled = [str(item) for item in (plan.get("sample_plan") or {}).get("task_ids", [])]
    overlap = sorted(set(sampled) & exposed)
    return {
        "plan_id": plan.get("plan_id"),
        "sampled_task_count": len(sampled),
        "exposed_instance_count": len(exposed),
        "overlap_with_exposed": overlap,
        "clean": not overlap,
    }
