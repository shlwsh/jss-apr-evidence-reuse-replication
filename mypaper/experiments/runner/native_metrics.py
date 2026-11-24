"""原生配对实验的证据抽取、统计检验与学术主张门禁。

设计约束
--------
* 只读已封存的工程证据，不写 registry、不改历史结果、不生成正式 RUN。
* 指标 id 与 ``experiments/catalog/metric_catalog.yaml`` 严格对齐；统计方法
  遵循该目录声明的 ``analysis_profile``：
  ``paired_numeric`` 使用**任务聚类配对 bootstrap**（以 instance_id 为聚类单位），
  ``proportion`` 使用 Wilson 区间；配对二分类差异使用 McNemar 精确检验。
* 样本量不足 ``min_n_for_primary`` 时，输出必须标记为工程信号，不能作为论文
  primary 主张。模块只做标记，不代替作者决定主张强度。
* 机制归因只承认带动作身份和证据绑定的省略；无法定位到动作的调用差额一律
  记为"轨迹差异"，不计入路由收益。

因此本模块可以回答三个不同的问题：
1. B5 是否保持修复有效性（配对非劣）；
2. B5 是否降低模型成本（配对成本差与区间）；
3. 降低是否真的来自证据路由（逐决策真值判定）。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

# 与 metric_catalog.yaml 一致的主张级指标 id。
CATALOG_PRIMARY_METRICS = (
    "resolved_rate",
    "paired_delta_resolved_rate",
    "mean_cost_per_task",
    "cost_per_resolved",
    "cost_ratio_b5_over_b4",
    "llm_calls_per_task",
    "wrong_route_rate",
    "abstain_rate",
    "invalid_evidence_reuse",
)

DECISION_ACTIONS = (
    "RUN_PROBE",
    "REUSE_EVIDENCE",
    "EXPAND_NEGATIVE_LOOKUP",
    "RUN_REQUIRED_PUBLIC_CHECK",
    "CALL_LLM_OR_BLOCK",
    "BLOCKED",
)


# --------------------------------------------------------------------------
# 统计工具
# --------------------------------------------------------------------------

def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, float | None]:
    """比例的 Wilson 区间；分母为零返回 null，不做零替代。"""
    if total <= 0:
        return {"point": None, "low": None, "high": None, "n": 0, "successes": 0}
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = (z / denominator) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return {"point": p, "low": max(0.0, center - margin), "high": min(1.0, center + margin),
            "n": total, "successes": successes}


def exact_sign_test(deltas: Iterable[float]) -> dict[str, Any]:
    """双向符号检验：H0 为差值分布对称于 0（配对差的中位数检验）。"""
    values = [float(value) for value in deltas]
    nonzero = [value for value in values if value != 0]
    n = len(nonzero)
    if n == 0:
        return {"n": 0, "positives": 0, "negatives": 0, "p_value": None, "method": "exact_sign_test"}
    positives = sum(1 for value in nonzero if value > 0)
    k = min(positives, n - positives)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return {"n": n, "positives": positives, "negatives": n - positives,
            "p_value": min(1.0, 2 * tail), "method": "exact_sign_test"}


def exact_permutation_test(deltas: Iterable[float], *, seed: int = 20261029,
                           max_exact_pairs: int = 20) -> dict[str, Any]:
    """配对置换检验（随机化符号翻转）。样本足够小时做精确枚举。"""
    values = [float(value) for value in deltas]
    n = len(values)
    if n == 0:
        return {"n": 0, "p_value": None, "method": "exact_permutation"}
    observed = abs(sum(values) / n)
    if n <= max_exact_pairs:
        count, total = 0, 0
        for mask in range(2 ** n):
            signs = [1 if (mask >> index) & 1 else -1 for index in range(n)]
            total += 1
            if abs(sum(sign * value for sign, value in zip(signs, values)) / n) >= observed - 1e-15:
                count += 1
        return {"n": n, "p_value": count / total, "method": "exact_permutation", "enumerations": total}
    generator = random.Random(seed)
    count = 0
    trials = 10000
    for _ in range(trials):
        signs = [1 if generator.random() < 0.5 else -1 for _ in values]
        if abs(sum(sign * value for sign, value in zip(signs, values)) / n) >= observed - 1e-15:
            count += 1
    return {"n": n, "p_value": (count + 1) / (trials + 1), "method": "monte_carlo_permutation",
            "trials": trials, "seed": seed}


def mcnemar_exact(b: int, c: int) -> dict[str, Any]:
    """McNemar 精确检验：b 为 B4 通过/B5 不通过，c 为 B5 通过/B4 不通过。"""
    n = b + c
    if n == 0:
        return {"discordant": 0, "b": 0, "c": 0, "p_value": None, "method": "mcnemar_exact"}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return {"discordant": n, "b": b, "c": c, "p_value": min(1.0, 2 * tail), "method": "mcnemar_exact"}


def task_clustered_bootstrap(values_by_task: dict[str, list[float]], *, seed: int = 20261029,
                              resamples: int = 10000, confidence: float = 0.95) -> dict[str, Any]:
    """任务聚类配对 bootstrap：以 instance_id 为聚类单位重抽样，再取均值。

    每个被抽中的任务携带其全部重复，避免把同一任务内的重复当成独立样本。
    """
    tasks = sorted(key for key, values in values_by_task.items() if values)
    if not tasks:
        return {"point": None, "low": None, "high": None, "clusters": 0, "samples": 0,
                "method": "task_clustered_paired_bootstrap"}
    flat = [value for task in tasks for value in values_by_task[task]]
    point = sum(flat) / len(flat)
    generator = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        picked = [generator.choice(tasks) for _ in range(len(tasks))]
        sample = [value for task in picked for value in values_by_task[task]]
        means.append(sum(sample) / len(sample))
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    low = means[max(0, int(math.floor(alpha * resamples)) - 0)]
    high = means[min(resamples - 1, int(math.ceil((1.0 - alpha) * resamples)) - 1)]
    return {"point": point, "low": low, "high": high, "clusters": len(tasks), "samples": len(flat),
            "method": "task_clustered_paired_bootstrap", "resamples": resamples,
            "seed": seed, "confidence": confidence}


def mean(values: Iterable[float]) -> float | None:
    items = [float(value) for value in values if value is not None]
    return sum(items) / len(items) if items else None


def median(values: Iterable[float]) -> float | None:
    items = sorted(float(value) for value in values if value is not None)
    if not items:
        return None
    middle = len(items) // 2
    if len(items) % 2:
        return items[middle]
    return (items[middle - 1] + items[middle]) / 2.0


# --------------------------------------------------------------------------
# 证据抽取
# --------------------------------------------------------------------------

def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_events(directory: Path) -> list[dict]:
    path = directory / "session_events.jsonl"
    if not path.is_file():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events


@dataclass
class ArmEvidence:
    """单臂（一个任务的一次配对执行）的可审计证据切片。"""

    arm: str
    task_id: str
    repeat: int
    directory: Path
    present: bool = False
    status: str | None = None
    resolved: bool | None = None
    repair_gate: bool = False
    evaluation: dict[str, Any] = field(default_factory=dict)
    model_requests: int = 0
    model_requests_by_phase: dict[str, int] = field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    tool_requests: int = 0
    tool_wall_seconds: float | None = None
    wall_seconds: float | None = None
    local_cost_usd: float | None = None
    allocated_cost_usd: float | None = None
    decisions: list[dict[str, Any]] = field(default_factory=list)
    omissions: list[dict[str, Any]] = field(default_factory=list)
    invalid_evidence_reuse: int = 0
    stale_evidence_detected: int = 0
    evidence_reuse_events: int = 0
    early_submit_model_call_index: int | None = None
    trajectory_signature: tuple | None = None
    trajectory_observed: bool = False

    @property
    def omission_count(self) -> int:
        return len(self.omissions)

    @property
    def model_call_omissions(self) -> list[dict[str, Any]]:
        """真正省掉一次模型调用的省略；其余省略只省掉容器侧动作。"""
        return [item for item in self.omissions if item.get("saving_type") == "model_call"]

    @property
    def omission_with_evidence(self) -> int:
        return sum(1 for item in self.omissions if item.get("evidence_ids"))

    @property
    def abstentions(self) -> int:
        return sum(1 for item in self.decisions
                   if item.get("action") in {"CALL_LLM_OR_BLOCK", "BLOCKED"})


def _decision_truth(item: dict[str, Any], arm: ArmEvidence) -> str | None:
    """判定一次路由决策的真值：``ok`` / ``violated`` / ``unknown``。"""
    action = item.get("action")
    if action in {"CALL_LLM_OR_BLOCK", "BLOCKED"}:
        return None
    if action == "REUSE_EVIDENCE":
        if item.get("evidence_ids"):
            return "ok" if arm.invalid_evidence_reuse == 0 else "violated"
        return "unknown"
    if action == "EXPAND_NEGATIVE_LOOKUP":
        return "ok" if item.get("evidence_ids") else "violated"
    if action == "RUN_PROBE":
        return "ok" if item.get("evidence_ids") else "violated"
    if action == "RUN_REQUIRED_PUBLIC_CHECK":
        if item.get("verified") is True:
            return "ok"
        if item.get("verified") is False:
            return "violated"
        return "unknown"
    return "unknown"


def read_arm(directory: Path, *, arm: str, task_id: str, repeat: int) -> ArmEvidence:
    """从一个执行目录读取单臂证据；目录缺失返回 present=False。"""
    evidence = ArmEvidence(arm=arm, task_id=task_id, repeat=repeat, directory=directory)
    if not directory.is_dir():
        return evidence
    result_path = directory / "result.json"
    if not result_path.is_file():
        return evidence
    evidence.present = True
    result = _load_json(result_path)
    evidence.status = result.get("status")
    evaluation = result.get("evaluation") or {}
    evidence.evaluation = evaluation
    resolved = evaluation.get("resolved")
    evidence.resolved = None if resolved is None else bool(resolved)
    evidence.repair_gate = bool(
        result.get("patch_ready") is True
        and evaluation.get("resolved") == 1
        and evaluation.get("infrastructure_valid") is True
        and evaluation.get("execution_valid") is True
        and evaluation.get("identity_valid") is True
        and evaluation.get("baseline_qualified") is True
        and all(evaluation.get(name, 0) == 0 for name in ("missing", "skipped", "duplicates", "regressed")))
    evidence.allocated_cost_usd = result.get("model_estimated_cost_usd")
    evidence.local_cost_usd = result.get("local_model_estimated_cost_usd", evidence.allocated_cost_usd)
    evidence.wall_seconds = result.get("wall_seconds")

    events = _read_events(directory)
    responses = [event for event in events if event["kind"] == "model_response"]
    evidence.model_requests = sum(1 for event in events if event["kind"] == "model_request")
    for event in events:
        if event["kind"] == "model_request":
            phase = (event["data"] or {}).get("phase") or "unknown"
            evidence.model_requests_by_phase[phase] = evidence.model_requests_by_phase.get(phase, 0) + 1
    usage_rows = []
    for event in responses:
        data = event["data"] or {}
        response = data.get("response", data)
        usage = response.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
        if cached is None:
            cached = response.get("prompt_cache_hit_tokens")
        usage_rows.append((usage.get("prompt_tokens"), usage.get("completion_tokens"), cached))
    if usage_rows and all(isinstance(value, int) and not isinstance(value, bool)
                          for row in usage_rows for value in row):
        evidence.input_tokens = sum(row[0] for row in usage_rows)
        evidence.output_tokens = sum(row[1] for row in usage_rows)
        evidence.cached_tokens = sum(row[2] for row in usage_rows)
    tool_requests = [event for event in events if event["kind"] == "tool_request"]
    evidence.tool_requests = len(tool_requests)
    tool_seconds = _tool_wall_seconds(events)
    evidence.tool_wall_seconds = tool_seconds

    # 路由决策与省略：只承认带动作身份和证据绑定的省略。
    effects = {event["data"].get("decision_id"): event["data"]
               for event in events if event["kind"] == "route_effect"}
    for event in events:
        if event["kind"] != "cost_route":
            continue
        data = event["data"] or {}
        decision = data.get("decision") or {}
        evidence_ids = list(data.get("evidence_ids") or [])
        if data.get("evidence_id"):
            evidence_ids.append(data["evidence_id"])
        effect = effects.get(data.get("decision_id")) or {}
        evidence.decisions.append({
            "decision_id": data.get("decision_id"),
            "phase": data.get("phase"),
            "action": decision.get("action"),
            "reason": decision.get("reason"),
            "chosen_probe": decision.get("chosen_probe"),
            "state_hash": data.get("state_hash"),
            "probe_stats_status": data.get("probe_stats_status"),
            "eligible_probe_count": len(data.get("eligible_probes") or []),
            "evidence_ids": evidence_ids,
            "verified": effect.get("verified"),
        })
    seen_omission_ids: set[str] = set()
    for event in events:
        data = event["data"] or {}
        if event["kind"] == "evidence_reuse" and data.get("omitted_action_id"):
            action_id = str(data.get("omitted_action_id"))
            if action_id in seen_omission_ids:
                continue
            seen_omission_ids.add(action_id)
            evidence.evidence_reuse_events += 1
            evidence.omissions.append({
                "omitted_action_id": action_id,
                "omission_basis": data.get("omission_basis"),
                "saving_type": "tool_or_probe_action",
                "evidence_ids": list(data.get("evidence_ids") or ([data["evidence_id"]] if data.get("evidence_id") else [])),
                "state_hash": data.get("state_hash"),
            })
        elif event["kind"] == "route_effect" and data.get("model_call_omitted"):
            action_id = str(data.get("omitted_action_id") or "")
            if action_id and action_id in seen_omission_ids:
                continue
            if action_id:
                seen_omission_ids.add(action_id)
            evidence.omissions.append({
                "omitted_action_id": data.get("omitted_action_id"),
                "omission_basis": data.get("omission_basis") or "early_submit_route",
                "saving_type": "model_call",
                "evidence_ids": list(data.get("evidence_ids") or []),
                "state_hash": data.get("state_hash"),
                "omitted_model_call_index": data.get("omitted_model_call_index"),
                "model_calls_used_at_submit": data.get("model_calls_used_at_submit"),
            })
            if isinstance(data.get("omitted_model_call_index"), int):
                evidence.early_submit_model_call_index = data["omitted_model_call_index"]
    evidence.invalid_evidence_reuse, evidence.stale_evidence_detected = _verify_reuse_integrity(directory, events)
    evidence.trajectory_signature = _trajectory_signature(events)
    evidence.trajectory_observed = any(event.get("kind") == "model_response" for event in events)
    return evidence


def _trajectory_signature(events: list[dict]) -> tuple | None:
    first = next((i for i, event in enumerate(events) if event.get("kind") == "model_response"), None)
    if first is None:
        return None
    return tuple((event.get("kind"), (event.get("data") or {}).get("phase"),
                  ((event.get("data") or {}).get("action") or {}).get("command"))
                 for event in events[first + 1:]
                 if event.get("kind") in {"model_request", "tool_request"})


def _tool_wall_seconds(events: list[dict]) -> float | None:
    starts: dict[str, str] = {}
    total = 0.0
    seen = False
    for event in events:
        data = event["data"] or {}
        if event["kind"] == "tool_request":
            key = data.get("tool_call_id")
            if key:
                starts[key] = event.get("at")
        elif event["kind"] == "tool_response":
            key = data.get("tool_call_id")
            if key and key in starts and starts[key] and event.get("at"):
                try:
                    delta = (datetime.fromisoformat(event["at"]) - datetime.fromisoformat(starts[key])).total_seconds()
                except ValueError:
                    continue
                total += max(0.0, delta)
                seen = True
    return round(total, 3) if seen else None


def _verify_reuse_integrity(directory: Path, events: list[dict]) -> tuple[int, int]:
    """校验被复用的证据：文件字节身份与状态身份。返回 (无效复用数, 过期证据数)。"""
    index_path = directory / "session_evidence.json"
    if not index_path.is_file():
        return 0, 0
    index = _load_json(index_path)
    records = {record["evidence_id"]: record for record in index.get("records", [])}
    invalid = 0
    stale = 0
    for event in events:
        if event["kind"] != "evidence_reuse":
            continue
        data = event["data"] or {}
        for evidence_id in data.get("evidence_ids") or ([data["evidence_id"]] if data.get("evidence_id") else []):
            record = records.get(evidence_id)
            if record is None:
                invalid += 1
                continue
            source = directory / record["source"]["path"]
            if not source.is_file():
                invalid += 1
                continue
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest != record["source"]["sha256"]:
                invalid += 1
            if data.get("state_hash") and record.get("h_patch") and record["h_patch"] != data["state_hash"]:
                stale += 1
    return invalid, stale


@dataclass
class PairEvidence:
    """一次 B4→B5 配对的合并证据。"""

    task_id: str
    repeat: int
    directory: Path
    b4: ArmEvidence
    b5: ArmEvidence
    shared: dict[str, Any] = field(default_factory=dict)

    @property
    def cost_delta(self) -> float | None:
        if self.b4.allocated_cost_usd is None or self.b5.allocated_cost_usd is None:
            return None
        return self.b5.allocated_cost_usd - self.b4.allocated_cost_usd

    @property
    def cost_relative_reduction(self) -> float | None:
        if not self.b4.allocated_cost_usd:
            return None
        delta = self.cost_delta
        return None if delta is None else -delta / self.b4.allocated_cost_usd


def discover_pair_directories(root: Path) -> list[tuple[str, int, Path]]:
    """在配对输出根目录中发现 task_* / repeat_* 层级。"""
    found: list[tuple[str, int, Path]] = []
    if not root.is_dir():
        return found
    for task_dir in sorted(root.glob("task_*")):
        if not task_dir.is_dir():
            continue
        task_id = task_dir.name.split("_", 2)[2] if task_dir.name.count("_") >= 2 else task_dir.name
        for repeat_dir in sorted(task_dir.glob("repeat_*")):
            if not repeat_dir.is_dir():
                continue
            try:
                repeat = int(repeat_dir.name.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            found.append((task_id, repeat, repeat_dir))
    return found


def build_pairs(root: Path) -> list[PairEvidence]:
    """读取一个配对输出根目录下的全部配对。"""
    pairs: list[PairEvidence] = []
    for task_id, repeat, directory in discover_pair_directories(root):
        pair_summary = directory / "pair_summary.json"
        shared = _load_json(pair_summary) if pair_summary.is_file() else {}
        pairs.append(PairEvidence(
            task_id=task_id, repeat=repeat, directory=directory,
            b4=read_arm(directory / "b4", arm="B4", task_id=task_id, repeat=repeat),
            b5=read_arm(directory / "b5", arm="B5", task_id=task_id, repeat=repeat),
            shared=shared.get("public_fixture") or {}))
    return pairs


# --------------------------------------------------------------------------
# 指标汇总
# --------------------------------------------------------------------------

def _trajectory_diverged(pair: PairEvidence) -> bool:
    if not pair.b4.trajectory_observed or not pair.b5.trajectory_observed:
        return True
    s4 = pair.b4.trajectory_signature or ()
    s5 = pair.b5.trajectory_signature or ()
    shared = min(len(s4), len(s5))
    if shared == 0:
        return s4 != s5
    return s4[:shared] != s5[:shared]


def _by_task(pairs: list[PairEvidence], extractor) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = {}
    for pair in pairs:
        value = extractor(pair)
        if value is None:
            continue
        grouped.setdefault(pair.task_id, []).append(float(value))
    return grouped


def compute_metrics(pairs: list[PairEvidence], plan: dict[str, Any]) -> dict[str, Any]:
    """按指标目录口径汇总配对证据，并按预注册方案给出主张门禁。"""
    statistics = plan.get("statistics", {})
    seed = int(statistics.get("seed", 20261029))
    resamples = int(statistics.get("resamples", 10000))
    confidence = float(statistics.get("confidence", 0.95))

    comparable = [pair for pair in pairs if pair.b4.present and pair.b5.present]
    divergent_pairs = [pair for pair in comparable if _trajectory_diverged(pair)]
    attributable_pairs = [pair for pair in comparable if not _trajectory_diverged(pair)]
    cost_pairs = [pair for pair in comparable if pair.cost_delta is not None]
    attributable_cost_pairs = [pair for pair in attributable_pairs if pair.cost_delta is not None]
    reduction_groups = _by_task(cost_pairs, lambda pair: pair.cost_relative_reduction)
    delta_groups = _by_task(cost_pairs, lambda pair: pair.cost_delta)
    attributable_delta_groups = _by_task(attributable_cost_pairs, lambda pair: pair.cost_delta)
    attributable_reduction_groups = _by_task(attributable_cost_pairs, lambda pair: pair.cost_relative_reduction)
    call_groups = _by_task(comparable, lambda pair: pair.b5.model_requests - pair.b4.model_requests)

    b4_resolved = sum(1 for pair in comparable if pair.b4.resolved)
    b5_resolved = sum(1 for pair in comparable if pair.b5.resolved)
    b4_evaluated = [pair for pair in comparable if pair.b4.resolved is not None]
    b5_evaluated = [pair for pair in comparable if pair.b5.resolved is not None]
    both_evaluated = [pair for pair in comparable if pair.b4.resolved is not None and pair.b5.resolved is not None]
    b4_blocked_or_unevaluated = len(comparable) - len(b4_evaluated)
    b5_blocked_or_unevaluated = len(comparable) - len(b5_evaluated)
    discord_b = sum(1 for pair in comparable if pair.b4.resolved and not pair.b5.resolved)
    discord_c = sum(1 for pair in comparable if pair.b5.resolved and not pair.b4.resolved)
    independent_tasks = sorted({pair.task_id for pair in comparable})

    decisions_total = 0
    decisions_with_truth = 0
    decisions_violated = 0
    abstentions = 0
    omissions = 0
    omissions_with_evidence = 0
    model_call_omissions = 0
    model_call_omissions_with_evidence = 0
    action_omissions = 0
    invalid_reuse = 0
    stale_evidence = 0
    for pair in comparable:
        for arm in (pair.b4, pair.b5):
            decisions_total += len(arm.decisions)
            abstentions += arm.abstentions
            omissions += arm.omission_count
            omissions_with_evidence += arm.omission_with_evidence
            model_call_omissions += len(arm.model_call_omissions)
            model_call_omissions_with_evidence += sum(1 for item in arm.model_call_omissions if item.get("evidence_ids"))
            action_omissions += arm.omission_count - len(arm.model_call_omissions)
            invalid_reuse += arm.invalid_evidence_reuse
            stale_evidence += arm.stale_evidence_detected
            for decision in arm.decisions:
                truth = _decision_truth(decision, arm)
                if truth is None:
                    continue
                decisions_with_truth += 1
                if truth == "violated":
                    decisions_violated += 1

    cpr_b4 = _cost_per_resolved(cost_pairs, "b4")
    cpr_b5 = _cost_per_resolved(cost_pairs, "b5")
    cpr_ratio = (cpr_b5 / cpr_b4) if (cpr_b4 and cpr_b5 is not None) else None

    metrics: dict[str, Any] = {
        "sample": {
            "pairs_total": len(pairs),
            "pairs_comparable": len(comparable),
            "pairs_evaluated_both": len(both_evaluated),
            "independent_task_count": len(independent_tasks),
            "tasks": sorted({pair.task_id for pair in pairs}),
            "repetitions": len({pair.repeat for pair in pairs}),
            "b4_evaluated": len(b4_evaluated),
            "b5_evaluated": len(b5_evaluated),
            "b4_blocked_or_unevaluated": b4_blocked_or_unevaluated,
            "b5_blocked_or_unevaluated": b5_blocked_or_unevaluated,
        },
        "effectiveness": {
            "resolved_rate_b4": wilson_interval(b4_resolved, len(comparable)),
            "resolved_rate_b5": wilson_interval(b5_resolved, len(comparable)),
            "resolved_rate_b4_evaluated": wilson_interval(
                sum(1 for pair in b4_evaluated if pair.b4.resolved), len(b4_evaluated)),
            "resolved_rate_b5_evaluated": wilson_interval(
                sum(1 for pair in b5_evaluated if pair.b5.resolved), len(b5_evaluated)),
            "paired_delta_resolved_rate": ((b5_resolved - b4_resolved) / len(comparable)) if comparable else None,
            "paired_delta_resolved_rate_evaluated": (
                (sum(1 for pair in both_evaluated if pair.b5.resolved)
                 - sum(1 for pair in both_evaluated if pair.b4.resolved)) / len(both_evaluated)
                if both_evaluated else None),
            "mcnemar": mcnemar_exact(discord_b, discord_c),
            "repair_gate_pass_b4": sum(1 for pair in comparable if pair.b4.repair_gate),
            "repair_gate_pass_b5": sum(1 for pair in comparable if pair.b5.repair_gate),
        },
        "cost": {
            "mean_cost_per_task_b4": mean(pair.b4.allocated_cost_usd for pair in cost_pairs),
            "mean_cost_per_task_b5": mean(pair.b5.allocated_cost_usd for pair in cost_pairs),
            "paired_cost_delta": task_clustered_bootstrap(delta_groups, seed=seed, resamples=resamples,
                                                          confidence=confidence),
            "paired_cost_relative_reduction": task_clustered_bootstrap(reduction_groups, seed=seed,
                                                                     resamples=resamples, confidence=confidence),
            "attributable_paired_cost_delta": task_clustered_bootstrap(
                attributable_delta_groups, seed=seed, resamples=resamples, confidence=confidence),
            "attributable_paired_cost_relative_reduction": task_clustered_bootstrap(
                attributable_reduction_groups, seed=seed, resamples=resamples, confidence=confidence),
            "divergent_pair_count": len(divergent_pairs),
            "attributable_pair_count": len(attributable_cost_pairs),
            "sign_test_cost_delta": exact_sign_test(pair.cost_delta for pair in cost_pairs),
            "permutation_test_cost_delta": exact_permutation_test(
                [pair.cost_delta for pair in cost_pairs], seed=seed),
            "shared_public_reproduction_cost_usd": sum(
                float((pair.shared or {}).get("model_cost_usd") or 0.0) for pair in pairs),
            "tasks_improved": _tasks_improved(cost_pairs),
            "repeat_cost_directions": _repeat_directions(cost_pairs),
            "cost_per_resolved_b4": cpr_b4,
            "cost_per_resolved_b5": cpr_b5,
            "cost_per_resolved_ratio_b5_over_b4": cpr_ratio,
            "cost_ratio_b5_over_b4": _cost_ratio(cost_pairs),
            "cost_ratio_definition": "aggregate_total_b5_over_b4",
        },
        "efficiency": {
            "llm_calls_per_task_delta": task_clustered_bootstrap(call_groups, seed=seed, resamples=resamples,
                                                                 confidence=confidence),
            "model_requests_b4": sum(pair.b4.model_requests for pair in comparable),
            "model_requests_b5": sum(pair.b5.model_requests for pair in comparable),
            "input_tokens_delta": task_clustered_bootstrap(
                _by_task(comparable, lambda pair: (pair.b5.input_tokens or 0) - (pair.b4.input_tokens or 0)),
                seed=seed, resamples=resamples, confidence=confidence),
            "output_tokens_delta": task_clustered_bootstrap(
                _by_task(comparable, lambda pair: (pair.b5.output_tokens or 0) - (pair.b4.output_tokens or 0)),
                seed=seed, resamples=resamples, confidence=confidence),
            "cached_tokens_delta": task_clustered_bootstrap(
                _by_task(comparable, lambda pair: (pair.b5.cached_tokens or 0) - (pair.b4.cached_tokens or 0)),
                seed=seed, resamples=resamples, confidence=confidence),
            "tool_requests_b4": sum(pair.b4.tool_requests for pair in comparable),
            "tool_requests_b5": sum(pair.b5.tool_requests for pair in comparable),
            "wall_time_p50_b4": median(pair.b4.wall_seconds for pair in comparable),
            "wall_time_p50_b5": median(pair.b5.wall_seconds for pair in comparable),
        },
        "mechanism": {
            "route_decisions_total": decisions_total,
            "route_decisions_with_determinable_truth": decisions_with_truth,
            "wrong_route_rate": (decisions_violated / decisions_with_truth) if decisions_with_truth else None,
            "abstain_rate": (abstentions / decisions_total) if decisions_total else None,
            "attributed_omitted_actions": omissions,
            "attributed_omitted_model_calls": model_call_omissions,
            "attributed_omitted_tool_or_probe_actions": action_omissions,
            "omissions_with_evidence_binding": omissions_with_evidence,
            "model_call_omissions_with_evidence_binding": model_call_omissions_with_evidence,
            "omission_evidence_binding_rate": (omissions_with_evidence / omissions) if omissions else None,
            "model_call_omission_evidence_binding_rate": ((model_call_omissions_with_evidence / model_call_omissions)
                                                          if model_call_omissions else None),
            "invalid_evidence_reuse": invalid_reuse,
            "stale_evidence_detected": stale_evidence,
            "pairs_with_early_submit": sum(1 for pair in comparable
                                           if pair.b5.early_submit_model_call_index is not None),
            "pairs_with_decidable_route": sum(1 for pair in comparable
                                               if any(_decision_truth(decision, pair.b5) is not None
                                                      for decision in pair.b5.decisions)),
            "paired_model_call_reduction_total": sum(max(0, pair.b4.model_requests - pair.b5.model_requests)
                                                     for pair in comparable),
            "divergent_pair_count": len(divergent_pairs),
            "auditable_share_of_paired_model_call_reduction": (
                (model_call_omissions / sum(max(0, pair.b4.model_requests - pair.b5.model_requests)
                                            for pair in comparable))
                if comparable and sum(max(0, pair.b4.model_requests - pair.b5.model_requests)
                                      for pair in comparable) else None),
            "shared_fixture_qualified_pairs": sum(1 for pair in comparable
                                                  if (pair.shared or {}).get("status") == "public_reproduction_ready"),
        },
        "safety": {
            "regressed_total": sum(int(pair.b4.evaluation.get("regressed", 0) or 0)
                                   + int(pair.b5.evaluation.get("regressed", 0) or 0) for pair in comparable),
            "missing_total": sum(int(pair.b4.evaluation.get("missing", 0) or 0)
                                 + int(pair.b5.evaluation.get("missing", 0) or 0) for pair in comparable),
            "skipped_total": sum(int(pair.b4.evaluation.get("skipped", 0) or 0)
                                 + int(pair.b5.evaluation.get("skipped", 0) or 0) for pair in comparable),
            "duplicates_total": sum(int(pair.b4.evaluation.get("duplicates", 0) or 0)
                                    + int(pair.b5.evaluation.get("duplicates", 0) or 0) for pair in comparable),
            "identity_invalid_total": sum(1 for pair in comparable for arm in (pair.b4, pair.b5)
                                          if arm.evaluation.get("identity_valid") is False),
        },
        "attribution": {
            "model_request_delta_total": sum(pair.b5.model_requests - pair.b4.model_requests for pair in comparable),
            "attributable_model_request_delta_total": sum(pair.b5.model_requests - pair.b4.model_requests for pair in attributable_pairs),
            "divergent_model_request_delta_total": sum(pair.b5.model_requests - pair.b4.model_requests for pair in divergent_pairs),
            "divergent_pair_count": len(divergent_pairs),
            "attributable_pair_count": len(attributable_pairs),
            "attributed_omitted_model_calls": model_call_omissions,
            "unattributed_request_delta": (sum(pair.b5.model_requests - pair.b4.model_requests
                                               for pair in attributable_pairs) + model_call_omissions),
            "note": "首个模型响应后的轨迹分歧单独报告，其调用差额不计入路由收益。",
        },
    }

    thresholds = plan.get("acceptance", {}).get("engineering_signal", {})
    gates = {
        "effectiveness_non_inferiority": _gate_effectiveness(metrics, thresholds),
        "cost_reduction": _gate_cost(metrics, thresholds),
        "mechanism_attribution": _gate_mechanism(metrics, thresholds),
        "safety": _gate_safety(metrics, thresholds),
    }
    min_n = int(plan.get("sample_plan", {}).get("min_n_for_primary", 30))
    primary_eligible = len(independent_tasks) >= min_n
    gates["primary_claim"] = _gate_primary(metrics, plan.get("acceptance", {}).get("primary_claim", {}),
                                           primary_eligible=primary_eligible, min_n=min_n,
                                           independent_tasks=len(independent_tasks))
    return {
        "schema_version": "2.0",
        "plan_id": plan.get("plan_id"),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "claim_level": "primary_eligible" if primary_eligible else "engineering_signal_only",
        "min_n_for_primary": min_n,
        "metrics": metrics,
        "gates": gates,
        "all_gates_pass": all(gate["pass"] for gate in gates.values()),
    }


def _cost_ratio(pairs: list[PairEvidence]) -> float | None:
    """聚合口径的成本比：sum(B5) / sum(B4)，分母为零时返回 null。"""
    b4 = sum(float(pair.b4.allocated_cost_usd or 0.0) for pair in pairs)
    b5 = sum(float(pair.b5.allocated_cost_usd or 0.0) for pair in pairs)
    return (b5 / b4) if b4 else None


def _tasks_improved(pairs: list[PairEvidence]) -> int:
    """按任务聚合后 B5 总成本低于 B4 的任务数。"""
    totals: dict[str, dict[str, float]] = {}
    for pair in pairs:
        bucket = totals.setdefault(pair.task_id, {"b4": 0.0, "b5": 0.0})
        bucket["b4"] += float(pair.b4.allocated_cost_usd or 0.0)
        bucket["b5"] += float(pair.b5.allocated_cost_usd or 0.0)
    return sum(1 for bucket in totals.values() if bucket["b5"] < bucket["b4"])


def _repeat_directions(pairs: list[PairEvidence]) -> list[bool]:
    """按重复序号聚合后 B5 是否更便宜。"""
    totals: dict[int, dict[str, float]] = {}
    for pair in pairs:
        bucket = totals.setdefault(pair.repeat, {"b4": 0.0, "b5": 0.0})
        bucket["b4"] += float(pair.b4.allocated_cost_usd or 0.0)
        bucket["b5"] += float(pair.b5.allocated_cost_usd or 0.0)
    return [bucket["b5"] < bucket["b4"] for _, bucket in sorted(totals.items())]


def _cost_per_resolved(pairs: list[PairEvidence], arm: str) -> float | None:
    total = 0.0
    resolved = 0
    for pair in pairs:
        evidence = pair.b4 if arm == "b4" else pair.b5
        if evidence.allocated_cost_usd is None:
            continue
        total += evidence.allocated_cost_usd
        resolved += 1 if evidence.resolved else 0
    if not resolved:
        return None
    return total / resolved


def _gate_primary(metrics: dict[str, Any], thresholds: dict[str, Any], *, primary_eligible: bool,
                  min_n: int, independent_tasks: int = 0) -> dict[str, Any]:
    """论文 primary 主张门禁：独立任务数不足时必须显式不通过，不得降格通过。"""
    reduction = metrics["cost"]["paired_cost_relative_reduction"]
    minimum = float(thresholds.get("minimum_cost_reduction", 0.05))
    require_ci = bool(thresholds.get("require_ci_lower_bound_above_zero", True))
    point = reduction.get("point") if reduction else None
    low = reduction.get("low") if reduction else None
    criteria_met = bool(point is not None and point >= minimum and (not require_ci or (low is not None and low > 0)))
    return {"metric": "paired_cost_relative_reduction", "threshold": f">= {minimum} 且 95% CI 下界 > 0",
            "observed": point, "ci_lower_bound": low, "criteria_met": criteria_met,
            "min_n_for_primary": min_n, "independent_task_count": independent_tasks,
            "sample_eligible": primary_eligible,
            "reason": None if primary_eligible else "独立任务数不足 min_n_for_primary，只能作为工程信号",
            "pass": bool(primary_eligible and criteria_met)}


def _gate_effectiveness(metrics: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    margin = float(thresholds.get("effectiveness_non_inferiority_margin", 0.10))
    delta = metrics["effectiveness"]["paired_delta_resolved_rate"]
    discord = metrics["effectiveness"]["mcnemar"]
    passed = delta is not None and delta >= -margin
    return {"metric": "paired_delta_resolved_rate", "threshold": f">= -{margin}", "observed": delta,
            "discordant_pairs": discord["discordant"], "discordant_p_value": discord["p_value"],
            "pass": bool(passed)}


def _gate_cost(metrics: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    minimum = float(thresholds.get("minimum_cost_reduction", 0.10))
    minimum_tasks = int(thresholds.get("minimum_improved_tasks", 1))
    require_ci = bool(thresholds.get("require_ci_lower_bound_above_zero", False))
    reduction = metrics["cost"]["paired_cost_relative_reduction"]
    low = reduction.get("low") if reduction else None
    passed = bool(reduction and reduction.get("point") is not None and reduction["point"] >= minimum)
    if require_ci and low is not None:
        passed = passed and low > 0
    improved = metrics["cost"]["tasks_improved"]
    if improved < minimum_tasks:
        passed = False
    directions = metrics["cost"]["repeat_cost_directions"]
    if directions and not all(directions):
        passed = False
    return {"metric": "paired_cost_relative_reduction", "threshold": f">= {minimum}",
            "ci_lower_bound_above_zero": low, "observed": reduction.get("point") if reduction else None,
            "tasks_improved": improved, "minimum_improved_tasks": minimum_tasks,
            "repeat_cost_directions": directions,
            "sign_test_p_value": metrics["cost"]["sign_test_cost_delta"]["p_value"],
            "permutation_p_value": metrics["cost"]["permutation_test_cost_delta"]["p_value"],
            "pass": passed}


def _gate_mechanism(metrics: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    mechanism = metrics["mechanism"]
    minimum = int(thresholds.get("minimum_attributed_model_call_omissions",
                                 thresholds.get("minimum_attributed_omissions", 1)))
    require_binding = bool(thresholds.get("require_omission_evidence_binding", True))
    minimum_share = thresholds.get("minimum_auditable_share_of_paired_model_call_reduction")
    binding = mechanism["model_call_omission_evidence_binding_rate"]
    observed = mechanism["attributed_omitted_model_calls"]
    share = mechanism["auditable_share_of_paired_model_call_reduction"]
    passed = observed >= minimum and mechanism["invalid_evidence_reuse"] == 0
    if require_binding and observed:
        passed = passed and binding == 1.0
    if minimum_share is not None:
        passed = passed and share is not None and share >= float(minimum_share)
    return {"metric": "attributed_omitted_model_calls", "threshold": f">= {minimum}",
            "observed": observed,
            "attributed_omitted_actions_total": mechanism["attributed_omitted_actions"],
            "model_call_omission_evidence_binding_rate": binding,
            "invalid_evidence_reuse": mechanism["invalid_evidence_reuse"],
            "wrong_route_rate": mechanism["wrong_route_rate"],
            "pairs_with_early_submit": mechanism["pairs_with_early_submit"],
            "pairs_with_decidable_route": mechanism["pairs_with_decidable_route"],
            "auditable_share_of_paired_model_call_reduction": share,
            "minimum_auditable_share_threshold": minimum_share,
            "pass": bool(passed)}


def _gate_safety(metrics: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    safety = metrics["safety"]
    require_zero = bool(thresholds.get("require_zero_regression_and_missing", True))
    passed = not require_zero or (safety["regressed_total"] == 0 and safety["missing_total"] == 0
                                  and safety["identity_invalid_total"] == 0)
    return {"metric": "regressed_total/missing_total/identity_invalid_total",
            "threshold": "== 0", "observed": {key: safety[key] for key in
                                              ("regressed_total", "missing_total", "skipped_total",
                                               "duplicates_total", "identity_invalid_total")},
            "pass": bool(passed)}


# --------------------------------------------------------------------------
# 报告渲染
# --------------------------------------------------------------------------

def render_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    lines = [
        "# 原生 B4/B5 配对价值指标报告",
        "",
        "> 方案版本：v1.0",
        "> 生成时间：{}".format(report["generated_at"]),
        "> 指标方案：`{}`".format(report.get("plan_id")),
        "> 主张级别：{}".format(report["claim_level"]),
        "",
        "## 1. 样本",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        "| 配对总数 | {} |".format(metrics["sample"]["pairs_total"]),
        "| 可比较配对 | {} |".format(metrics["sample"]["pairs_comparable"]),
        "| 任务数 | {} |".format(len(metrics["sample"]["tasks"])),
        "| 任务列表 | {} |".format(", ".join(metrics["sample"]["tasks"])),
        "",
        "## 2. 主张门禁",
        "",
        "| 门禁 | 指标 | 阈值 | 观测 | 结果 |",
        "|---|---|---|---|---|",
    ]
    for name, gate in report["gates"].items():
        lines.append("| {} | `{}` | {} | {} | {} |".format(
            name, gate.get("metric"), gate.get("threshold"), gate.get("observed"),
            "PASS" if gate.get("pass") else "FAIL"))
    effectiveness = metrics["effectiveness"]
    cost = metrics["cost"]
    mechanism = metrics["mechanism"]
    lines += [
        "",
        "## 3. 有效性与成本",
        "",
        "| 指标 | B4 | B5 |",
        "|---|---:|---:|",
        "| resolved_rate | {} | {} |".format(
            _fmt(effectiveness["resolved_rate_b4"]["point"]), _fmt(effectiveness["resolved_rate_b5"]["point"])),
        "| mean_cost_per_task (USD) | {} | {} |".format(
            _fmt(cost["mean_cost_per_task_b4"], 6), _fmt(cost["mean_cost_per_task_b5"], 6)),
        "",
        "- 聚合口径成本比 B5/B4：{}。".format(_fmt(cost.get("cost_ratio_b5_over_b4"))),
        "- 配对成本相对降幅：点估计 {}，95% CI [{}, {}]（任务聚类配对 bootstrap）。".format(
            _fmt(cost["paired_cost_relative_reduction"]["point"]),
            _fmt(cost["paired_cost_relative_reduction"]["low"]),
            _fmt(cost["paired_cost_relative_reduction"]["high"])),
        "- 符号检验 p = {}；置换检验 p = {}。".format(
            cost["sign_test_cost_delta"]["p_value"], cost["permutation_test_cost_delta"]["p_value"]),
        "- McNemar 精确检验：不一致配对 {}，p = {}。".format(
            effectiveness["mcnemar"]["discordant"], effectiveness["mcnemar"]["p_value"]),
        "",
        "## 4. 机制归因与安全",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
        "| 路由决策总数 | {} |".format(mechanism["route_decisions_total"]),
        "| 可判定真值的决策数 | {} |".format(mechanism["route_decisions_with_determinable_truth"]),
        "| wrong_route_rate | {} |".format(_fmt(mechanism["wrong_route_rate"])),
        "| abstain_rate | {} |".format(_fmt(mechanism["abstain_rate"])),
        "| 可归因省略（省掉模型调用） | {} |".format(mechanism["attributed_omitted_model_calls"]),
        "| 可归因省略（省掉容器侧动作） | {} |".format(mechanism["attributed_omitted_tool_or_probe_actions"]),
        "| 省略证据绑定率 | {} |".format(_fmt(mechanism["omission_evidence_binding_rate"])),
        "| invalid_evidence_reuse | {} |".format(mechanism["invalid_evidence_reuse"]),
        "| 发生早提交的配对数 | {} |".format(mechanism["pairs_with_early_submit"]),
        "| 出现可判定路由的配对数 | {} |".format(mechanism["pairs_with_decidable_route"]),
        "| 配对级模型调用减少总量 | {} |".format(mechanism["paired_model_call_reduction_total"]),
        "| 可审计省略占配对级减少份额 | {} |".format(
            _fmt(mechanism["auditable_share_of_paired_model_call_reduction"])),
        "| 共同公开脚本资格通过的配对数 | {} |".format(mechanism["shared_fixture_qualified_pairs"]),
        "| 回归测试数 | {} |".format(metrics["safety"]["regressed_total"]),
        "",
        "> {}".format(metrics["attribution"]["note"]),
        "",
        "## 5. 结论边界",
        "",
        "- 主张级别为 `{}`：最小 primary 样本量要求 {} 个可比较配对，当前 {}。".format(
            report["claim_level"], report["min_n_for_primary"], metrics["sample"]["pairs_comparable"]),
        "- 本报告只描述配对运行结果，不构成跨仓库或总体统计结论。",
        "",
    ]
    return "\n".join(lines)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "null"
    if isinstance(value, (int, bool)):
        return str(value)
    try:
        return "{:.{}f}".format(float(value), digits)
    except (TypeError, ValueError):
        return str(value)
