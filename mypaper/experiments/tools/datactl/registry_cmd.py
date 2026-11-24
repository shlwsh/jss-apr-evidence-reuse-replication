"""``datactl registry build`` / ``registry export-csv``。

注册表是**生成物**，禁止手改。build 做增量 merge，绝不覆盖既有条目；
同一 result_id 出现数值差异 > 1% 视为冲突（DQ-REG-CONFLICT-001）。

``claim_status`` 由 :func:`compute_claim_status` 从 publication_policy.json 计算，
本模块任何位置都不允许直接赋值 claim_status。

错误码：

==================== ==================================================
 DQ-REG-DUP-001       result_id 重复
 DQ-REG-UNIT-001      同一 result_id 的 unit 不一致
 DQ-REG-CONFLICT-001  同一 result_id 多来源数值冲突 > 1%
 DQ-REG-SCHEMA-001    记录不满足 result_record.schema.json
 DQ-REG-INPUT-001     derived_from 引用的 result_id 不存在
 DQ-REG-ARM-001       主算法增益未同时引用 B5 与 B4
==================== ==================================================
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft202012Validator

from .config import Config, load, sha256_file
from .exitcodes import ToolError
from .report import Report

CONFLICT_TOLERANCE = 0.01  # 相对差异 > 1% 即冲突
CAP_ORDER = {"context_only": 0, "supporting": 1, "primary": 2}


# --------------------------------------------------------------------------
# policy 引擎
# --------------------------------------------------------------------------
def _load_policy(cfg: Config) -> dict[str, Any]:
    path = cfg.publication_policy_json
    if not path.is_file():
        raise ToolError("DQ-SCHEMA-POLICY-001", f"权威策略缺失：{cfg.rel(path)}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ToolError("DQ-SCHEMA-POLICY-001", f"策略解析失败：{exc}") from exc


def _match_condition(when: dict[str, Any], ctx: dict[str, Any]) -> bool:
    """全部条件为真才匹配。空 when 视为恒真（只允许兜底规则使用）。"""
    for key, expected in (when or {}).items():
        actual = ctx.get(key)
        if isinstance(expected, list):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def compute_claim_status(cfg: Config, ctx: dict[str, Any]) -> dict[str, Any]:
    """按 priority 顺序取第一条匹配规则，返回 claim_status 与命中规则 ID。

    返回值形状::

        {"claim_status": "...", "matched_rule_id": "...", "cap_applied": None|str,
         "reason": "...", "policy_sha256": "..."}

    调用方**不得**改写 ``claim_status``；只能读。
    """
    policy = _load_policy(cfg)
    for rule in policy["rules"]:
        if not _match_condition(rule.get("when", {}), ctx):
            continue
        then = rule.get("then", {})
        status = then.get("claim_status")
        cap = then.get("claim_status_cap")

        if cap and status is None:
            order = policy.get("cap_order", ["context_only", "supporting", "primary"])
            current = CAP_ORDER[cap]
            status = order[min(current, len(order) - 1)]

        return {
            "claim_status": status,
            "matched_rule_id": rule["rule_id"],
            "cap_applied": cap,
            "reason": then.get("reason", ""),
            "policy_sha256": sha256_file(cfg.publication_policy_json),
        }
    # 策略穷尽仍无匹配：保守阻塞，不得默认放行
    return {
        "claim_status": "blocked",
        "matched_rule_id": "PUB-NO-MATCH",
        "cap_applied": None,
        "reason": "没有任何策略规则匹配，按保守原则阻塞",
        "policy_sha256": sha256_file(cfg.publication_policy_json),
    }


# --------------------------------------------------------------------------
# 输入收集
# --------------------------------------------------------------------------
def _iter_input_documents(cfg: Config) -> Iterable[tuple[Path, list[dict]]]:
    """收集候选记录来源。当前实现只认 experiments/derived/*.jsonl。

    刻意不扫描任意目录：隐式发现会把临时文件、历史草稿一并吃进注册表。
    """
    derived = cfg.project_root / "experiments" / "derived"
    if not derived.is_dir():
        return
    for path in sorted(derived.glob("*.jsonl")):
        rows: list[dict] = []
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ToolError(
                    "DQ-REG-INPUT-001",
                    f"{cfg.rel(path)}:{lineno} 不是合法 JSON：{exc}",
                ) from exc
        yield path, rows


def _merge(existing: dict[str, dict], incoming: dict, source: str) -> list[str]:
    """增量 merge。返回冲突描述列表；不覆盖既有条目。"""
    conflicts: list[str] = []
    for rid, rec in incoming.items():
        if rid not in existing:
            existing[rid] = dict(rec, _source=source)
            continue
        old = existing[rid]
        if old.get("unit") != rec.get("unit"):
            conflicts.append(f"{rid}: unit {old.get('unit')} -> {rec.get('unit')}")
            continue
        old_v, new_v = old.get("value"), rec.get("value")
        if isinstance(old_v, (int, float)) and isinstance(new_v, (int, float)):
            denom = max(abs(old_v), abs(new_v))
            if denom > 0 and abs(old_v - new_v) / denom > CONFLICT_TOLERANCE:
                conflicts.append(
                    f"{rid}: {old_v} vs {new_v}（相对差 > {CONFLICT_TOLERANCE:.0%}）"
                )
                continue
        # 无冲突：保留既有条目，但合并来源列表
        sources = set(old.get("_sources", [old.get("_source", source)]))
        sources.add(source)
        old["_sources"] = sorted(s for s in sources if s)
    return conflicts


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------
def _validate_records(report: Report, cfg: Config, rows: dict[str, dict],
                      schemas_cache: dict[str, Any]) -> None:
    schema_path = cfg.schema_dir / "result_record.schema.json"
    if not schema_path.is_file():
        raise ToolError("DQ-REG-SCHEMA-001", "缺少 result_record.schema.json")
    if "result_record" not in schemas_cache:
        schemas_cache["result_record"] = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schemas_cache["result_record"])

    for rid, rec in rows.items():
        payload = {k: v for k, v in rec.items() if not k.startswith("_")}
        for err in sorted(validator.iter_errors(payload), key=lambda e: list(e.path)):
            pointer = "/" + "/".join(str(p) for p in err.path) if err.path else ""
            report.block(
                "DQ-REG-SCHEMA-001",
                f"{rid} schema 不匹配 {pointer}：{err.message}",
                rec.get("_source"),
            )


def _check_gate_invariants(report: Report, cfg: Config, rows: dict[str, dict]) -> None:
    for rid, rec in rows.items():
        # DQ-GATE-RUN-001：run bundle 必须存在
        # 只认 evidence.run_ids（schema 里的权威位置）；gate_cmd 早期用单数
        # run_id 读顶层字段，对合规记录恒为空，等于这条门禁从未真正执行过。
        for run_id in rec.get("evidence", {}).get("run_ids", []):
            if not str(run_id).startswith("RUN-"):
                continue
            if not (cfg.runs_dir / str(run_id)).is_dir():
                report.block(
                    "DQ-GATE-RUN-001",
                    f"{rid} 引用的 RUN bundle 不存在：{run_id}",
                    rec.get("_source"),
                    "RUN bundle 必须实际存在；未执行的结果不得入表",
                )

        # DQ-GATE-POLICY-004：primary 不得缺统计量
        if rec.get("claim_status") == "primary" and not rec.get("stats"):
            report.block(
                "DQ-GATE-POLICY-004",
                f"{rid} 为 primary 但缺统计量",
                rec.get("_source"),
            )

        # DQ-GATE-ARM-001：主算法增益必须同时引用 B5 与 B4
        if rec.get("main_algorithm_gain"):
            derived = rec.get("derived_from", [])
            arms = {rows[d].get("arm") for d in derived if d in rows}
            if not {"B5", "B4"}.issubset(arms):
                report.block(
                    "DQ-GATE-ARM-001",
                    f"{rid} 标记为主算法增益，但 derived_from 未同时覆盖 B5 与 B4"
                    f"（实际覆盖 {sorted(a for a in arms if a)}）",
                    rec.get("_source"),
                    "B5 只优于 B0 而不优于 B4 时不得作为主结论",
                )

        # DQ-GATE-EVAL-001：Y 不得来自运行时自身结果
        ev = rec.get("evidence", {})
        if rec.get("y_source") == "runtime_own_result":
            report.block(
                "DQ-GATE-EVAL-001",
                f"{rid} 的 Y 取自运行时自身结果而非隔离评测器",
                rec.get("_source"),
            )
        if "raw/task_outcome.json" in str(ev.get("source", {}).get("path", "")):
            report.block(
                "DQ-GATE-EVAL-001",
                f"{rid} 的证据路径指向 raw/task_outcome.json",
                rec.get("_source"),
                "Y 的唯一合法来源是 evaluation/verdict.json",
            )

        # DQ-PUB-WRONG-ROUTE-PROXY-001 / TRUTH-001：禁止以未解题比例代理或缺失真值置零填充 wrong_route_rate
        if str(rec.get("metric_id", "")) == "wrong_route_rate":
            formula_l = str(rec.get("formula", "") or "").lower()
            stats = rec.get("stats") or {}
            n_obs = stats.get("n")
            val = rec.get("value")
            status = str(rec.get("claim_status", ""))
            usable = bool((rec.get("publication") or {}).get("usable_in_paper", False))
            if any(
                tok in formula_l
                for tok in (
                    "unresolved",
                    "n_tasks",
                    "routed_and_unresolved",
                    "terminal_route_decision_with_unresolved_outcome",
                )
            ):
                if status != "blocked" or usable:
                    report.block(
                        "DQ-PUB-WRONG-ROUTE-PROXY-001",
                        f"{rid} 使用尝试级未解题代理公式填充 wrong_route_rate",
                        rec.get("_source"),
                        "禁止用尝试级未解题比例代理决策级 wrong_route_rate",
                    )
            elif n_obs == 0 and val is not None:
                report.block(
                    "DQ-PUB-WRONG-ROUTE-TRUTH-001",
                    f"{rid} 决策真值分母 n=0 但 value={val!r} 非 null",
                    rec.get("_source"),
                    "缺失决策真值时 value 必须为 null，禁止置 0",
                )
            elif val is None and (status in ("primary", "supporting") or usable):
                report.block(
                    "DQ-PUB-WRONG-ROUTE-UNMEASURED-001",
                    f"{rid} 未测量(value=null)但 claim_status={status} 或 usable_in_paper={usable}",
                    rec.get("_source"),
                )


def build(cfg: Config | None = None, write: bool = True) -> Report:
    cfg = cfg or load()
    report = Report("registry build")

    rows: dict[str, dict] = {}
    all_conflicts: list[tuple[str, str, str]] = []

    for path, docs in _iter_input_documents(cfg):
        incoming: dict[str, dict] = {}
        for doc in docs:
            rid = doc.get("result_id")
            if not rid:
                raise ToolError(
                    "DQ-REG-INPUT-001",
                    f"{cfg.rel(path)} 中存在无 result_id 的记录",
                )
            if rid in incoming:
                report.block(
                    "DQ-REG-DUP-001",
                    f"result_id 重复：{rid}",
                    cfg.rel(path),
                    "同一 result_id 在同一来源内出现多次",
                )
            incoming[rid] = doc
        for conflict in _merge(rows, incoming, cfg.rel(path)):
            rid, detail = conflict.split(":", 1)
            all_conflicts.append((rid.strip(), detail.strip(), cfg.rel(path)))

    schemas_cache: dict[str, Any] = {}
    if rows:
        _validate_records(report, cfg, rows, schemas_cache)
        _check_gate_invariants(report, cfg, rows)

    for rid, detail, src in all_conflicts:
        report.block(
            "DQ-REG-CONFLICT-001",
            f"{rid} 来源冲突：{detail}",
            src,
            "保留所有来源并阻塞，等待 project_owner 在 manual_decisions.yaml 裁决；"
            "禁止自动采用最新值",
        )

    ordered = [rows[k] for k in sorted(rows)]
    if write and not report.blocked:
        cfg.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in ordered
        )
        cfg.registry_path.write_text(payload, encoding="utf-8")
        report.note(f"registry written: {cfg.rel(cfg.registry_path)} ({len(ordered)} records)")
        export_csv(cfg, ordered)
    elif report.blocked:
        report.note("registry 未写入：存在阻塞项，生成物保持原样")
    elif not ordered:
        report.advise(
            "DQ-REG-EMPTY-001",
            "未发现任何派生输入，registry build 校验了 0 条记录",
            "空转通过不构成证据；无实验数据时不得据此声称注册表正确",
        )
    else:
        report.note(f"dry-run：{len(ordered)} 条记录待写入")

    report.stats.update({
        "records": len(ordered),
        "conflicts": len(all_conflicts),
        "findings": len(report.findings),
        "registry_sha256": sha256_file(cfg.registry_path) if cfg.registry_path.is_file() else None,
    })
    return report


# --------------------------------------------------------------------------
# export-csv
# --------------------------------------------------------------------------
CSV_COLUMNS = [
    "result_id", "metric_id", "unit", "analysis_profile", "value", "value_origin",
    "claim_status", "matched_rule_id", "arm", "split", "repo", "run_ids",
    "capture_mode", "integrity_status", "claim_verdict", "n", "ci_lower", "ci_upper",
    "main_algorithm_gain", "derived_from", "recorded_at",
]


def export_csv(cfg: Config, rows: list[dict] | None = None) -> Path:
    if rows is None:
        rows = load_registry(cfg)
    cfg.result_master_csv.parent.mkdir(parents=True, exist_ok=True)
    with cfg.result_master_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            ev = r.get("evidence", {}) or {}
            stats = r.get("stats", {}) or {}
            src = r.get("claim_status_source", {}) or {}
            writer.writerow({
                "result_id": r.get("result_id", ""),
                "metric_id": r.get("metric_id", ""),
                "unit": r.get("unit", ""),
                "analysis_profile": r.get("analysis_profile", ""),
                "value": "" if r.get("value") is None else r.get("value"),
                "value_origin": r.get("value_origin", ""),
                "claim_status": r.get("claim_status", ""),
                "matched_rule_id": src.get("matched_rule_id", ""),
                "arm": r.get("arm", ""),
                "split": r.get("split", ""),
                "repo": r.get("repo", ""),
                "run_ids": ";".join(ev.get("run_ids", [])),
                "capture_mode": ev.get("capture_mode", ""),
                "integrity_status": ev.get("integrity_status", ""),
                "claim_verdict": ev.get("claim_verdict", ""),
                "n": stats.get("n", ""),
                "ci_lower": "" if stats.get("ci_lower") is None else stats.get("ci_lower"),
                "ci_upper": "" if stats.get("ci_upper") is None else stats.get("ci_upper"),
                "main_algorithm_gain": r.get("main_algorithm_gain", ""),
                "derived_from": ";".join(r.get("derived_from", [])),
                "recorded_at": r.get("recorded_at", ""),
            })
    return cfg.result_master_csv


def load_registry(cfg: Config) -> list[dict]:
    path = cfg.registry_path
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_export_csv(cfg: Config | None = None) -> Report:
    cfg = cfg or load()
    report = Report("registry export-csv")
    rows = load_registry(cfg)
    if not rows:
        report.advise(
            "DQ-REG-EMPTY-001",
            "注册表为空，未生成 result_master.csv",
            "先执行 registry build",
        )
        report.stats.update({"records": 0})
        return report
    out = export_csv(cfg, rows)
    report.note(f"csv written: {cfg.rel(out)} ({len(rows)} rows)")
    report.stats.update({
        "records": len(rows),
        "csv_sha256": sha256_file(out),
    })
    return report