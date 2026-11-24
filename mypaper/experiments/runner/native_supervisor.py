"""不改变上游生成协议的共同验证动作监督器。"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any
from src.evidence_store import command_sha256


class ActionStatus(str, Enum):
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"
    REUSED = "reused"
    SKIPPED = "skipped"


@dataclass
class PendingAction:
    action_id: str
    probe_id: str
    status: ActionStatus = ActionStatus.PENDING
    evidence_id: str | None = None
    key: tuple = ()


class NativeSupervisor:
    """只编排终端验证动作，不干预模型请求、提示词、工具协议或补丁内容。"""

    def __init__(self, task_id: str):
        self.task_id = task_id
        self.actions: list[PendingAction] = []
        self.required_action_ids: list[str] = []

    def schedule_terminal(self, probes: list[Any], snapshot=None, plan_sha256: str = "") -> list[PendingAction]:
        """为当前候选的静态语法探针创建幂等待办动作。"""
        existing = {item.key: item for item in self.actions}
        required = []
        for probe in probes:
            key = (self.task_id, getattr(snapshot, "base_commit", ""), getattr(snapshot, "h_patch", ""),
                   getattr(snapshot, "h_env", ""), probe.probe_id,
                   command_sha256(getattr(probe, "argv", ())), getattr(probe, "scope", ""), plan_sha256)
            if key not in existing:
                action = PendingAction("ACT-{:05d}".format(len(self.actions) + 1), probe.probe_id, key=key)
                self.actions.append(action)
                existing[key] = action
            required.append(existing[key])
        self.required_action_ids = [item.action_id for item in required]
        return required

    def settle(self, probe_id: str, *, evidence_id: str | None, passed: bool, reused: bool = False) -> None:
        for action in self.actions:
            if (action.action_id == probe_id or action.probe_id == probe_id) and action.status == ActionStatus.PENDING:
                action.status = ActionStatus.REUSED if reused else (ActionStatus.PASSED if passed else ActionStatus.FAILED)
                action.evidence_id = evidence_id
                return
        raise ValueError("unknown_or_settled_action")

    def succeeded(self, action_ids=None, current_snapshot=None) -> bool:
        required = set(self.required_action_ids if action_ids is None else action_ids)
        actions = [item for item in self.actions if item.action_id in required]
        return bool(required) and len(actions) == len(required) and all(
            item.status in {ActionStatus.PASSED, ActionStatus.REUSED}
            and (current_snapshot is None or item.key[1:4] == (
                current_snapshot.base_commit, current_snapshot.h_patch, current_snapshot.h_env)) for item in actions)

    def to_json(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "actions": [{"action_id": action.action_id, "probe_id": action.probe_id,
                "status": action.status.value, "evidence_id": action.evidence_id,
                "identity": list(action.key)} for action in self.actions]}
