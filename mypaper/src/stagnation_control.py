"""B5 主修复环停滞检测（T06 决策表）。

默认关闭。观察单位为一次已完成的模型步及其随后工具动作。
进展信号（任一即可重置窗口）：新动作指纹、新补丁指纹、验证结果改善、新绑定证据。
仅「失败公开检查次数」不足以触发（避免误杀 django-12125 类有效晚修复）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

Mode = Literal["off", "shadow", "on"]


def normalize_command(command: str | None) -> str:
    if command is None:
        return ""
    return " ".join(str(command).split())


def fingerprint_commands(commands: Sequence[str | None]) -> str:
    payload = "\n".join(normalize_command(item) for item in commands)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fingerprint_probe_results(results: Sequence[tuple[str, str]] | None) -> str | None:
    if not results:
        return None
    normalized = sorted((str(probe), str(status)) for probe, status in results)
    return hashlib.sha256(json.dumps(normalized, ensure_ascii=False).encode("utf-8")).hexdigest()


def _probe_rank(status: str) -> int:
    order = {
        "PASS": 4,
        "PASSED": 4,
        "FAIL": 2,
        "FAILED": 2,
        "ASSERT_FAIL": 2,
        "COLLECT_FAIL": 1,
        "TIMEOUT": 1,
        "ERROR": 1,
        "UNKNOWN": 0,
    }
    return order.get(str(status).upper(), 0)


def probe_improved(previous: Sequence[tuple[str, str]] | None,
                   current: Sequence[tuple[str, str]] | None) -> bool:
    if not current:
        return False
    if not previous:
        return any(_probe_rank(status) >= 4 for _, status in current)
    prev = {probe: _probe_rank(status) for probe, status in previous}
    cur = {probe: _probe_rank(status) for probe, status in current}
    if sum(cur.values()) > sum(prev.values()):
        return True
    return any(cur.get(probe, 0) > prev.get(probe, 0) for probe in cur)


@dataclass(frozen=True)
class StepObservation:
    """一次模型步结束后的可审计观察。"""
    model_step_index: int
    action_fingerprint: str
    patch_fingerprint: str | None
    probe_results: tuple[tuple[str, str], ...] = ()
    evidence_ids: tuple[str, ...] = ()
    empty_patch: bool = True


@dataclass
class StagnationDecision:
    mode: Mode
    trigger: bool
    reason: str | None
    counts_toward_no_progress_loop: bool
    streak: int
    window_hits: int
    action_fingerprint: str | None
    patch_fingerprint: str | None
    probe_result_fingerprint: str | None
    chosen_action: str
    counts_toward_attributed_omission: bool = False
    evidence_ids: list[str] = field(default_factory=list)

    def as_audit_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepairStagnationController:
    """主修复环停滞控制器。"""

    mode: Mode = "off"
    window_w: int = 5
    hits_before_intervene_k: int = 2
    soft_replan_used: bool = False
    _streak: int = 0
    _window_hits: int = 0
    _last_action_fp: str | None = None
    _last_patch_fp: str | None = None
    _last_probe_fp: str | None = None
    _last_probe_results: tuple[tuple[str, str], ...] = ()
    _seen_evidence: set[str] = field(default_factory=set)
    no_progress_loop_count: int = 0
    decisions: list[StagnationDecision] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.mode not in {"off", "shadow", "on"}:
            raise ValueError("stagnation_mode_invalid")
        if self.window_w < 2:
            raise ValueError("window_w_must_be_at_least_two")
        if self.hits_before_intervene_k < 1:
            raise ValueError("hits_before_intervene_k_must_be_positive")

    def reset_window(self) -> None:
        self._streak = 0
        self._window_hits = 0

    def observe(self, step: StepObservation) -> StagnationDecision:
        if self.mode == "off":
            decision = StagnationDecision(
                mode=self.mode, trigger=False, reason=None,
                counts_toward_no_progress_loop=False, streak=0, window_hits=0,
                action_fingerprint=step.action_fingerprint,
                patch_fingerprint=step.patch_fingerprint,
                probe_result_fingerprint=fingerprint_probe_results(step.probe_results),
                chosen_action="disabled")
            self.decisions.append(decision)
            return decision

        probe_fp = fingerprint_probe_results(step.probe_results)
        new_evidence = [item for item in step.evidence_ids if item not in self._seen_evidence]
        for item in new_evidence:
            self._seen_evidence.add(item)

        progress = False
        reason_parts: list[str] = []
        if self._last_action_fp is None or step.action_fingerprint != self._last_action_fp:
            progress = True
            reason_parts.append("P1_new_action_fingerprint")
        if step.patch_fingerprint and step.patch_fingerprint != self._last_patch_fp:
            progress = True
            reason_parts.append("P2_new_patch_fingerprint")
        if probe_improved(self._last_probe_results, step.probe_results):
            progress = True
            reason_parts.append("P3_probe_improved")
        if new_evidence:
            progress = True
            reason_parts.append("P4_new_evidence")

        same_action = self._last_action_fp is not None and step.action_fingerprint == self._last_action_fp
        same_patch = (
            self._last_patch_fp == step.patch_fingerprint
            or (step.empty_patch and not step.patch_fingerprint and not self._last_patch_fp)
        )
        same_probe = probe_fp is not None and probe_fp == self._last_probe_fp

        stagnant = False
        stagnant_reason = None
        if same_action and same_patch:
            stagnant = True
            stagnant_reason = "S1_same_action_and_patch"
        elif same_patch and same_probe and not progress:
            stagnant = True
            stagnant_reason = "S2_same_patch_and_probe_no_improvement"

        counted_loop = False
        if progress and not stagnant:
            self.reset_window()
        elif stagnant:
            self._streak += 1
            if self._streak >= self.window_w:
                self._window_hits += 1
                self.no_progress_loop_count += 1
                counted_loop = True
                self._streak = 0
        else:
            self.reset_window()

        self._last_action_fp = step.action_fingerprint
        self._last_patch_fp = step.patch_fingerprint
        self._last_probe_fp = probe_fp
        self._last_probe_results = tuple(step.probe_results)

        trigger = counted_loop and self._window_hits >= self.hits_before_intervene_k
        chosen = "observe_only"
        count_omission = False
        if trigger:
            if step.patch_fingerprint and not step.empty_patch:
                chosen = "force_public_check_for_early_submit"
                count_omission = self.mode == "on"
            elif not self.soft_replan_used:
                chosen = "soft_replan_once"
                self.soft_replan_used = True
            else:
                chosen = "budget_preserving_stop"
            if self.mode == "shadow":
                chosen = "shadow_" + chosen

        decision = StagnationDecision(
            mode=self.mode,
            trigger=trigger,
            reason=(stagnant_reason if stagnant else
                    ("progress:" + ",".join(reason_parts) if progress else None)),
            counts_toward_no_progress_loop=counted_loop,
            streak=self._streak,
            window_hits=self._window_hits,
            action_fingerprint=step.action_fingerprint,
            patch_fingerprint=step.patch_fingerprint,
            probe_result_fingerprint=probe_fp,
            chosen_action=chosen if self.mode != "off" else "disabled",
            counts_toward_attributed_omission=count_omission,
            evidence_ids=list(step.evidence_ids),
        )
        self.decisions.append(decision)
        return decision


def extract_tool_commands(events: Iterable[dict[str, Any]], start_seq: int, end_seq: int | None) -> list[str]:
    commands: list[str] = []
    for event in events:
        seq = event.get("seq")
        if seq is None or seq <= start_seq:
            continue
        if end_seq is not None and seq >= end_seq:
            break
        if event.get("kind") != "tool_request":
            continue
        action = (event.get("data") or {}).get("action") or {}
        if isinstance(action, dict) and "command" in action:
            commands.append(str(action.get("command") or ""))
        elif event.get("kind") == "tool_request":
            commands.append(json.dumps(action, sort_keys=True, ensure_ascii=False))
    return commands


def replay_session_events(events: Sequence[dict[str, Any]], *, mode: Mode = "shadow",
                          window_w: int = 5, hits_before_intervene_k: int = 2) -> RepairStagnationController:
    """从 session_events.jsonl 结构回放主修复环观察。"""
    controller = RepairStagnationController(
        mode=mode, window_w=window_w, hits_before_intervene_k=hits_before_intervene_k)
    model_indices = [index for index, event in enumerate(events) if event.get("kind") == "model_request"]
    for step_i, event_i in enumerate(model_indices):
        start_seq = events[event_i].get("seq", event_i)
        end_seq = events[model_indices[step_i + 1]].get("seq") if step_i + 1 < len(model_indices) else None
        commands = extract_tool_commands(events, start_seq, end_seq)
        patch_fp = None
        empty_patch = True
        probe_results: list[tuple[str, str]] = []
        evidence_ids: list[str] = []
        for event in events[event_i + 1:]:
            if end_seq is not None and event.get("seq", 0) >= end_seq:
                break
            data = event.get("data") or {}
            kind = event.get("kind")
            if kind == "public_reproduction_candidate" and data.get("h_patch"):
                patch_fp = str(data["h_patch"])
                empty_patch = False
            if kind == "cost_route" and data.get("state_hash"):
                patch_fp = str(data["state_hash"])
                empty_patch = False
            if kind == "probe_executed":
                probe_results.append((str(data.get("probe_id")), str(data.get("status"))))
                if data.get("evidence_id"):
                    evidence_ids.append(str(data["evidence_id"]))
            if kind == "route_effect":
                for item in data.get("evidence_ids") or []:
                    evidence_ids.append(str(item))
        controller.observe(StepObservation(
            model_step_index=step_i,
            action_fingerprint=fingerprint_commands(commands),
            patch_fingerprint=patch_fp,
            probe_results=tuple(probe_results),
            evidence_ids=tuple(evidence_ids),
            empty_patch=empty_patch and not patch_fp,
        ))
    return controller


def replay_arm_dir(arm_dir: Path, **kwargs: Any) -> RepairStagnationController:
    path = Path(arm_dir) / "session_events.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return replay_session_events(events, **kwargs)


__all__ = [
    "Mode",
    "StepObservation",
    "StagnationDecision",
    "RepairStagnationController",
    "normalize_command",
    "fingerprint_commands",
    "fingerprint_probe_results",
    "probe_improved",
    "replay_session_events",
    "replay_arm_dir",
]
