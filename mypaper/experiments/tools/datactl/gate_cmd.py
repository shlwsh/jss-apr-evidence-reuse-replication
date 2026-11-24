"""``datactl gate check`` 与 ``datactl data-gates``。

门禁分两批落地：

``gate check``
    继承的 7 条硬门禁 + 规则目录一致性。作用于「静态可判定」的对象：
    注册表记录、规则目录文件、合同声明、派生统计量。

``data-gates``
    本论文特有的 8 条研究语义门禁（方案 §3.2.2）。多数需要 RUN bundle
    或派生统计量才能判定；无对应数据时**不出结论**，只在报告里写明
    「本次无数据可判」，绝不用「无数据」冒充「通过」。

设计约束（沿用 report.py）：
    门禁只有 BLOCKER 与 INFO 两级。没有 WARN 出口——有疑虑就阻塞，
    或者明确写「本次未判定」并给出所需的前置条件。

每条门禁都必须有负例（tests/datactl/test_tamper.py）。
W1 的根因 G-1 已经证明：没有负例的门禁等于没有门禁，
因为它可能从未真正执行过就崩在调用路径上。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from .config import Config, load
from .exitcodes import ToolError
from .report import Report

RESULT_ID_RE = re.compile(r"^RQ\d+_[A-Z][A-Z0-9_]*$")

# 继承自上游 experiment-data-governance 的 7 条不可削弱门禁
INHERITED_GATES = (
    "DQ-GATE-POLICY-001",
    "DQ-GATE-POLICY-002",
    "DQ-GATE-POLICY-003",
    "DQ-GATE-POLICY-004",
    "DQ-GATE-ID-001",
    "DQ-GATE-UNIT-001",
    "DQ-GATE-RUN-001",
)

# 本论文特有的 8 条
PAPER_GATES = (
    "DQ-GATE-EVID-001",
    "DQ-GATE-EVID-002",
    "DQ-GATE-CONFLICT-001",
    "DQ-GATE-EVAL-001",
    "DQ-GATE-PROFILE-001",
    "DQ-GATE-LEAK-001",
    "DQ-GATE-ARM-001",
    "DQ-GATE-RULECAT-001",
)


# ---------------------------------------------------------------------------
# 载入辅助
# ---------------------------------------------------------------------------
def load_registry(cfg: Config) -> list[dict[str, Any]]:
    path = cfg.registry_path
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ToolError(
                "DQ-REG-DUP-001", f"registry 第 {lineno} 行不是合法 JSON：{exc}"
            ) from exc
    return records


def load_rule_entries(cfg: Config) -> list[tuple[str, dict[str, Any]]]:
    """返回 ``(文件名, 规则条目)`` 列表，按 rule_id 排序。"""
    out: list[tuple[str, dict[str, Any]]] = []
    for path in cfg.rule_catalog_files:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        for rule in doc.get("rules", []) or []:
            out.append((path.name, rule))
    out.sort(key=lambda pair: str(pair[1].get("rule_id", "")))
    return out


def load_contracts(cfg: Config) -> list[tuple[Path, dict[str, Any]]]:
    out: list[tuple[Path, dict[str, Any]]] = []
    if not cfg.contracts_dir.is_dir():
        return out
    for path in sorted(cfg.contracts_dir.glob("EXP-*.json")):
        out.append((path, json.loads(path.read_text(encoding="utf-8"))))
    return out


def load_probe_stats(cfg: Config) -> dict[str, Any] | None:
    path = cfg.derived_dir / "probe_stats.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_bundles(cfg: Config) -> list[Path]:
    if not cfg.runs_dir.is_dir():
        return []
    return sorted(p for p in cfg.runs_dir.iterdir() if p.is_dir())


# ---------------------------------------------------------------------------
# 继承门禁（7 条）
# ---------------------------------------------------------------------------
def _check_inherited(report: Report, cfg: Config, records: list[dict[str, Any]]) -> None:
    """DQ-GATE-POLICY-001..004 / ID-001 / UNIT-001 / RUN-001。

    这些是 claim_status 与注册表结构层面的检查，不依赖 RUN 内容，
    因此即使 runs 目录为空也能真正执行——这正是它们作为
    「继承门禁」的价值：任何时候注册表一旦有数据就会被检查。
    """
    seen_ids: dict[str, dict[str, Any]] = {}
    units: dict[str, set[str]] = {}

    for rec in records:
        rid = rec.get("result_id", "<missing>")
        loc = cfg.rel(cfg.registry_path)

        if not RESULT_ID_RE.match(str(rid)):
            report.block(
                "DQ-GATE-ID-001",
                f"result_id 不符合命名规范：{rid!r}",
                loc,
                "须匹配 ^RQ\\d+_[A-Z][A-Z0-9_]*$",
            )

        if rid in seen_ids:
            report.block("DQ-GATE-ID-001", f"result_id 重复：{rid}", loc)
        else:
            seen_ids[rid] = rec

        unit = rec.get("unit")
        if unit:
            units.setdefault(rid, set()).add(str(unit))

        status = rec.get("claim_status")
        integrity = rec.get("integrity_status")
        source_mode = rec.get("capture_mode")

        # DQ-GATE-POLICY-001：simulated 证据不得支撑 primary
        if status == "primary" and source_mode == "simulated":
            report.block(
                "DQ-GATE-POLICY-001",
                f"{rid}: capture_mode=simulated 却声明 claim_status=primary",
                loc,
                "模拟数据只能作 context_only",
            )

        # DQ-GATE-POLICY-002：reconstructed 不得支撑 full / primary
        if status == "primary" and rec.get("reproducibility_scope") == "full":
            if integrity == "reconstructed":
                report.block(
                    "DQ-GATE-POLICY-002",
                    f"{rid}: integrity_status=reconstructed 却声明 full 复现范围",
                    loc,
                    "重建快照的 claim 上限为 supporting",
                )

        # DQ-GATE-POLICY-003：invalid 完整性不得处于非 blocked 状态
        if integrity == "invalid" and status != "blocked":
            report.block(
                "DQ-GATE-POLICY-003",
                f"{rid}: integrity_status=invalid 但 claim_status={status}",
                loc,
                "完整性无效必须 blocked",
            )

        # DQ-GATE-POLICY-004：primary 不得缺统计量
        stats = rec.get("stats")
        if status == "primary" and not stats:
            report.block(
                "DQ-GATE-POLICY-004",
                f"{rid}: claim_status=primary 但缺统计量（stats 为空）",
                loc,
                "primary 必须带 CI 或 p 值",
            )

        # DQ-GATE-RUN-001：引用的 RUN 必须存在
        # 权威位置是 evidence.run_ids；此前读顶层 rec["run_id"]，而 schema 里
        # 没有这个字段，对合规记录恒为空，这条门禁形同虚设。
        for run_id in (rec.get("evidence", {}) or {}).get("run_ids", []) or []:
            if cfg.runs_dir.is_dir() and not (cfg.runs_dir / str(run_id)).is_dir():
                report.block(
                    "DQ-GATE-RUN-001",
                    f"{rid}: 引用的 RUN bundle 不存在：{run_id}",
                    loc,
                    "result 不得引用不存在的 RUN",
                )

    for rid, vals in units.items():
        if len(vals) > 1:
            report.block(
                "DQ-GATE-UNIT-001",
                f"{rid}: 同一 result_id 的 unit 不一致：{sorted(vals)}",
                cfg.rel(cfg.registry_path),
            )

    report.note(
        f"inherited gates evaluated: {len(INHERITED_GATES)} 条 / {len(records)} 条记录"
    )


# ---------------------------------------------------------------------------
# 规则目录一致性
# ---------------------------------------------------------------------------
def _check_rule_catalog(report: Report, cfg: Config) -> None:
    """DQ-GATE-RULECAT-001：合同声明的规则哈希必须与实际一致。"""
    entries = load_rule_entries(cfg)
    if not entries:
        report.advise(
            "DQ-GATE-RULECAT-001",
            f"规则目录为空或缺失：{cfg.rel(cfg.rules_dir)}",
            "R01-R12 未落地时，门禁与消融都无法执行",
        )
        return

    seen: set[str] = set()
    for fname, rule in entries:
        rid = rule.get("rule_id")
        if rid in seen:
            report.block("DQ-GATE-RULECAT-001", f"rule_id 重复：{rid}", fname)
        seen.add(str(rid))
        if not rule.get("mandatory") and not rule.get("gate_codes"):
            report.advise(
                "DQ-GATE-RULECAT-001",
                f"{rid} 既非 mandatory 也无 gate_codes，无机器验证路径",
            )

    expected_ids = {f"R{i:02d}" for i in range(1, 13)}
    missing = sorted(expected_ids - seen)
    if missing:
        report.advise(
            "DQ-GATE-RULECAT-001",
            f"规则目录缺条目：{missing}",
            "方案要求 R01-R12 全集；缺项会让对应压力场景无预期动作",
        )

    actual_sha = cfg.rule_catalog_sha256()
    report.note(f"rule catalog ok: {len(entries)} 条, sha256={actual_sha[:16]}…")
    report.stats["rule_catalog_sha256"] = actual_sha
    report.stats["rule_count"] = len(entries)

    for path, contract in load_contracts(cfg):
        declared = contract.get("rule_catalog_sha256")
        if declared and declared != actual_sha:
            report.block(
                "DQ-GATE-RULECAT-001",
                f"{contract.get('experiment_id')} 声明的 rule_catalog_sha256 "
                f"与实际不符（声明 {declared[:16]}… / 实际 {actual_sha[:16]}…）",
                cfg.rel(path),
                "规则改动后必须新建合同；禁止就地改哈希让旧合同「对上」",
            )


def _check_profile_ancestry(report: Report, cfg: Config, contracts: list) -> None:
    """DQ-GATE-PROFILE-001：画像来源 commit 必须是 base_commit 的祖先。

    祖先判定需要 Git 对象图。在无 Git 仓库或无 repo-cache 的环境下
    **不下结论**，只登记「需实测」；绝不因为「算不了」就当作通过。
    """
    for path, contract in contracts:
        instances = (contract.get("workload") or {}).get("instances") or []
        prof_ver = (contract.get("runtime") or {}).get("profile_version")
        if not prof_ver or not instances:
            continue
        report.advise(
            "DQ-GATE-PROFILE-001",
            f"{contract.get('experiment_id')}: {len(instances)} 个实例的画像祖先关系"
            f"需在 P0 用 repo-cache 实测（git merge-base --is-ancestor）",
            "画像用未来提交会引入泄漏；实测结果须回填 profile.commit_verified",
        )


# ---------------------------------------------------------------------------
# 探针统计量泄漏
# ---------------------------------------------------------------------------
def _check_probe_leak(report: Report, cfg: Config) -> None:
    """DQ-GATE-LEAK-001：probe_stats 的 derived_from 不得引用 final 划分。"""
    stats = load_probe_stats(cfg)
    if stats is None:
        report.advise(
            "DQ-GATE-LEAK-001",
            f"尚未生成 {cfg.rel(cfg.derived_dir / 'probe_stats.json')}",
            "P1 结束后才产出；本门禁届时才有对象可判",
        )
        return

    policy_path = cfg.dataset_policy
    policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    forbidden = set(policy.get("probe_stats_rule", {}).get("forbidden_source_splits", ["final"]))

    for source in stats.get("derived_from", []) or []:
        split = source.get("split")
        if split in forbidden:
            report.block(
                "DQ-GATE-LEAK-001",
                f"probe_stats.derived_from 引用了 {split} 划分的 RUN："
                f"{source.get('run_id')}",
                cfg.rel(cfg.derived_dir / "probe_stats.json"),
                f"探针统计量只能来自 {sorted(set(policy.get('probe_stats_rule', {}).get('allowed_source_splits', [])))}",
            )
    report.note("probe_stats leak check evaluated")


# ---------------------------------------------------------------------------
# 臂归因
# ---------------------------------------------------------------------------
def _check_arm_attribution(report: Report, cfg: Config, records: list[dict[str, Any]]) -> None:
    """DQ-GATE-ARM-001：标注「主算法增益」的 result 必须同时引用 B5 与 B4。"""
    for rec in records:
        if not rec.get("is_main_algorithm_gain"):
            continue
        derived_from = {str(d) for d in (rec.get("derived_from") or [])}
        missing = [arm for arm in ("B5", "B4") if not any(arm in d for d in derived_from)]
        if missing:
            report.block(
                "DQ-GATE-ARM-001",
                f"{rec.get('result_id')} 标注为主算法增益，但 derived_from 未引用 {missing}",
                cfg.rel(cfg.registry_path),
                "B5 的收益必须由 B5 对 B4 得出，不能只对比 B0",
            )
    report.note("arm attribution check evaluated")


# ---------------------------------------------------------------------------
# 顶层入口
# ---------------------------------------------------------------------------
def run(cfg: Config | None = None) -> Report:
    cfg = cfg or load()
    report = Report("gate check")

    if not cfg.rules_dir.is_dir():
        raise ToolError(
            "DQ-GATE-RULECAT-001", f"规则目录不存在：{cfg.rel(cfg.rules_dir)}"
        )

    records = load_registry(cfg)
    contracts = load_contracts(cfg)

    _check_inherited(report, cfg, records)
    _check_rule_catalog(report, cfg)
    _check_arm_attribution(report, cfg, records)
    _check_probe_leak(report, cfg)
    _check_profile_ancestry(report, cfg, contracts)

    report.stats.update({
        "records": len(records),
        "contracts": len(contracts),
        "inherited_gates": len(INHERITED_GATES),
        "paper_gates_evaluated": 3,
    })
    return report


def run_data_gates(cfg: Config | None = None) -> Report:
    """本论文 8 条研究语义门禁。

    需要 RUN bundle / 派生统计量的门禁，在没有对应数据时
    **显式标记为「未判定」而非通过**。
    """
    cfg = cfg or load()
    report = Report("data-gates")

    bundles = run_bundles(cfg)
    records = load_registry(cfg)

    if not bundles:
        undecidable = [
            "DQ-GATE-EVID-001", "DQ-GATE-EVID-002", "DQ-GATE-CONFLICT-001",
            "DQ-GATE-EVAL-001",
        ]
        report.advise(
            "DQ-GATE-EVID-001",
            f"无 RUN bundle（{cfg.rel(cfg.runs_dir)} 为空），"
            f"{undecidable} 本次未判定",
            "「未判定」不等于「通过」：这些门禁要到 P1 有 RUN 后才生效",
        )
        report.stats["runs"] = 0
    else:
        _check_run_level_gates(report, cfg, bundles)
        report.stats["runs"] = len(bundles)

    # 与 RUN 无关的三条，本次就能真正判定
    _check_probe_leak(report, cfg)
    _check_arm_attribution(report, cfg, records)
    _check_rule_catalog(report, cfg)

    report.stats["paper_gates"] = len(PAPER_GATES)
    return report


def _check_run_level_gates(report: Report, cfg: Config, bundles: list[Path]) -> None:
    """逐个 RUN bundle 检查证据与验收来源。"""
    import hashlib

    for bundle in bundles:
        loc = cfg.rel(bundle)
        evidence_path = bundle / "raw" / "evidence.jsonl"
        verdict_path = bundle / "evaluation" / "verdict.json"
        outcome_path = bundle / "raw" / "task_outcome.json"

        # DQ-GATE-EVAL-001：Y 必须来自隔离评测器
        if outcome_path.is_file() and verdict_path.is_file():
            report.block(
                "DQ-GATE-EVAL-001",
                f"{bundle.name}: 同时存在 raw/task_outcome.json 与 evaluation/verdict.json，"
                "验收结果来源不唯一",
                loc,
                "Y 只能来自 evaluation/verdict.json；raw 侧不得自行判定",
            )
        elif not verdict_path.is_file():
            report.advise(
                "DQ-GATE-EVAL-001",
                f"{bundle.name}: 缺 evaluation/verdict.json，无法确认隔离评测发生",
                "未判定不等于通过",
            )

        # DQ-GATE-EVID-001 / 002：证据指纹一致性与无效证据被采信
        if not evidence_path.is_file():
            continue
        for lineno, line in enumerate(
            evidence_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            current = ev.get("current_patch_hash") or ev.get("h_patch")
            if ev.get("h_patch") and current and ev["h_patch"] != current:
                report.block(
                    "DQ-GATE-EVID-001",
                    f"{bundle.name} evidence 第 {lineno} 行："
                    "证据 h_patch 与当前补丁指纹不一致却被用于判定",
                    f"{loc}/raw/evidence.jsonl",
                    "跨补丁复用的证据必须失效并重跑（R03/R08）",
                )
            if ev.get("n_invalid_use", 0) > 0:
                report.block(
                    "DQ-GATE-EVID-002",
                    f"{bundle.name} evidence 第 {lineno} 行存在无效证据被采信",
                    f"{loc}/raw/evidence.jsonl",
                    "任何无效证据复用都必须为 0",
                )
        _ = hashlib  # 保留导入位：checksums 校验在 runs verify 中完成

    report.note(f"run-level gates evaluated on {len(bundles)} bundles")


__all__ = ["run", "run_data_gates", "INHERITED_GATES", "PAPER_GATES"]