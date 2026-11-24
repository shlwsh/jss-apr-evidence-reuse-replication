"""``datactl schema validate``。

检查项（错误码见方案附录 C）：

======================== ===============================================
 DQ-SCHEMA-001           schema 自身不合法，或必填文件缺失
 DQ-SCHEMA-002           实例不满足其 schema
 DQ-SCHEMA-HASH-001      哈希字段不是 64 位小写十六进制
 DQ-SCHEMA-DATE-001      时间戳不是 UTC ISO 8601（秒级）
 DQ-SCHEMA-PATH-001      产物路径含绝对路径 / ``..`` / ``latest``
 DQ-SCHEMA-POLICY-001    publication_policy 的 JSON 权威与 YAML 镜像不一致
 DQ-SCHEMA-TIER-001      project-config 与 tier_policy 的自动提交开关不一致
 DQ-SCHEMA-CATALOG-001   catalog 的枚举与 schema / 方案约束不一致
 DQ-SCHEMA-NET-001       默认校验配置允许联网
======================== ===============================================

本命令**不联网**：不拉镜像、不调模型 API、不访问任何外部服务。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import yaml
from jsonschema import Draft202012Validator

from .config import Config, load, resolve_under, sha256_file
from .exitcodes import ToolError
from .report import Report

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
BAD_PATH_RE = re.compile(r"(^/|^[A-Za-z]:|\.\.|\\)")
LATEST_RE = re.compile(r"(^|[/\\])latest([/\\._-]|$)")

REQUIRED_SCHEMAS = (
    "artifact_provenance.schema.json",
    "environment_snapshot.schema.json",
    "evaluation_verdict.schema.json",
    "evidence_record.schema.json",
    "execution_config.schema.json",
    "experiment_contract.schema.json",
    "native_reference_config.schema.json",
    "native_session_event.schema.json",
    "raw_result.schema.json",
    "reproduce_verdict.schema.json",
    "result_record.schema.json",
    "routing_event.schema.json",
    "run_manifest.schema.json",
    "rule_catalog.schema.json",
    "public_signal_policy.schema.json",
    "public_scope_preflight.schema.json",
)

HASH_FIELD_RE = re.compile(r"(_sha256|_sha|_digest)$")
DATE_FIELD_RE = re.compile(r"(_at|_time|_timestamp)$")

REQUIRED_CATALOGS = (
    "dataset_policy.yaml",
    "host_profiles.yaml",
    "metric_catalog.yaml",
    "model_pricing.yaml",
    "publication_policy.yaml",
    "redaction_policy.yaml",
    "tier_policy.yaml",
)


def _load_schema(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ToolError("DQ-SCHEMA-001", f"{path.name} 不是合法 JSON：{exc}") from exc


def _walk(node: Any, pointer: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(node, dict):
        for k, v in node.items():
            yield f"{pointer}/{k}", v
            yield from _walk(v, f"{pointer}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, f"{pointer}/{i}")


def _check_generic_fields(report: Report, instance: Any, location: str) -> None:
    for ptr, val in _walk(instance):
        key = ptr.rsplit("/", 1)[-1]
        if not isinstance(val, str):
            continue
        if HASH_FIELD_RE.search(key):
            candidate = val.split(":", 1)[-1] if val.startswith("sha256:") else val
            if not SHA256_RE.match(candidate):
                report.block(
                    "DQ-SCHEMA-HASH-001",
                    f"哈希字段 {ptr} 不是 64 位小写十六进制：{val!r}",
                    location,
                    "用 sha256sum / hashlib.sha256 重新计算完整哈希",
                )
        elif DATE_FIELD_RE.search(key):
            if not UTC_RE.match(val):
                report.block(
                    "DQ-SCHEMA-DATE-001",
                    f"时间戳 {ptr} 不符合 UTC ISO 8601 秒级：{val!r}",
                    location,
                    "格式须为 YYYY-MM-DDTHH:MM:SSZ",
                )
            else:
                try:
                    datetime.strptime(val, "%Y-%m-%dT%H:%M:%SZ")
                except ValueError:
                    report.block(
                        "DQ-SCHEMA-DATE-001", f"时间戳 {ptr} 不是合法日期：{val!r}", location
                    )
        elif key.endswith(("_path", "_file", "path")):
            if BAD_PATH_RE.search(val):
                report.block(
                    "DQ-SCHEMA-PATH-001",
                    f"路径 {ptr} 含绝对路径或上跳：{val!r}",
                    location,
                    "rules.no_absolute_paths=true；只允许相对 code_root 的路径",
                )
            if LATEST_RE.search(val):
                report.block(
                    "DQ-SCHEMA-PATH-001",
                    f"路径 {ptr} 使用可变来源 latest：{val!r}",
                    location,
                    "禁止 latest；请指向带 digest 或 commit 的固定来源",
                )


def _validate_schemas_themselves(report: Report, cfg: Config) -> dict[str, Any]:
    schema_dir = cfg.schema_dir
    if not schema_dir.is_dir():
        raise ToolError("DQ-SCHEMA-001", f"schema 目录不存在：{cfg.rel(schema_dir)}")

    present = sorted(p.name for p in schema_dir.glob("*.schema.json"))
    missing = [n for n in REQUIRED_SCHEMAS if n not in present]
    for name in missing:
        report.block(
            "DQ-SCHEMA-001",
            f"缺少必需的 schema：{name}",
            cfg.rel(schema_dir),
            "M 层要求 11 个 schema 齐备，缺一不可",
        )

    loaded: dict[str, Any] = {}
    for name in present:
        path = schema_dir / name
        doc = _load_schema(path)
        try:
            Draft202012Validator.check_schema(doc)
        except Exception as exc:
            report.block(
                "DQ-SCHEMA-001",
                f"{name} 不是合法的 Draft 2020-12 schema：{exc}",
                cfg.rel(path),
            )
            continue
        loaded[name] = doc
        if doc.get("properties", {}).get("schema_version", {}).get("const") != "2.0":
            report.block(
                "DQ-SCHEMA-001", f"{name} 缺少 schema_version const=2.0", cfg.rel(path)
            )
        else:
            report.note(f"schema ok: {cfg.rel(path)}")
    return loaded


def _check_policy_mirror(report: Report, cfg: Config) -> dict[str, Any]:
    json_path = cfg.publication_policy_json
    yaml_path = cfg.publication_policy_yaml
    if not json_path.is_file():
        raise ToolError("DQ-SCHEMA-POLICY-001", f"权威策略缺失：{cfg.rel(json_path)}")
    if not yaml_path.is_file():
        raise ToolError("DQ-SCHEMA-POLICY-001", f"只读镜像缺失：{cfg.rel(yaml_path)}")

    try:
        authoritative = json.loads(json_path.read_text(encoding="utf-8"))
        mirror = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ToolError("DQ-SCHEMA-POLICY-001", f"策略文件解析失败：{exc}") from exc

    for field_name in ("enums", "cap_order", "cap_resolution", "required_report_metrics", "conditional_report_metrics"):
        if authoritative.get(field_name) != mirror.get(field_name):
            report.block(
                "DQ-SCHEMA-POLICY-001",
                f"策略镜像字段 {field_name} 与 JSON 权威不一致",
                cfg.rel(yaml_path),
                "重新生成镜像（scripts/check_policy_mirror.py），禁止手工编辑",
            )

    auth_order = [r["rule_id"] for r in authoritative.get("rules", [])]
    mirror_order = [r["rule_id"] for r in mirror.get("rules_priority_order", [])]
    if auth_order != mirror_order:
        report.block(
            "DQ-SCHEMA-POLICY-001",
            "策略镜像的规则优先级顺序与 JSON 权威不一致",
            cfg.rel(yaml_path),
        )

    priorities = [r["priority"] for r in authoritative.get("rules", [])]
    if priorities != sorted(priorities):
        report.block(
            "DQ-SCHEMA-POLICY-001",
            "publication_policy.json 的规则未按 priority 升序排列",
            cfg.rel(json_path),
            "第一条匹配者生效，顺序即语义",
        )

    for r in authoritative.get("rules", []):
        if r.get("when") == {} and r.get("then", {}).get("claim_status") == "primary":
            report.block(
                "DQ-SCHEMA-POLICY-001",
                f"策略含 catch-all primary 规则（{r['rule_id']}），违反优先级铁律",
                cfg.rel(json_path),
                "兜底规则只能是 blocking 或 context_only",
            )

    report.note(f"policy ok: {cfg.rel(json_path)}")
    report.note(f"policy mirror ok: {cfg.rel(yaml_path)}")
    report.stats["policy_sha256"] = sha256_file(json_path)
    return authoritative


def _check_tier_consistency(report: Report, cfg: Config) -> dict:
    path = cfg.tier_policy
    if not path.is_file():
        raise ToolError("DQ-SCHEMA-CATALOG-001", f"tier_policy 缺失：{cfg.rel(path)}")
    tier = yaml.safe_load(path.read_text(encoding="utf-8"))

    tiers = tier.get("tiers", {})
    expected = {"paper_primary", "paper_supporting", "exploratory"}
    if set(tiers) != expected:
        report.block(
            "DQ-SCHEMA-CATALOG-001",
            f"tier_policy 的 tier 集合应为 {sorted(expected)}，实际 {sorted(tiers)}",
            cfg.rel(path),
        )

    rules = cfg.data.get("rules", {})
    for cfg_key, tier_key in (
        ("auto_commit", "auto_commit_enabled"),
        ("auto_refresh_contract_sha", "auto_refresh_contract_sha"),
    ):
        declared = rules.get(cfg_key)
        expected_value = tier.get("global", {}).get(tier_key)
        if expected_value is None:
            continue
        if bool(declared) != bool(expected_value):
            report.block(
                "DQ-SCHEMA-TIER-001",
                f"project-config.rules.{cfg_key}={declared} 与 "
                f"tier_policy.global.{tier_key}={expected_value} 不一致",
                cfg.rel(path),
                "两者必须同向；本项目全部关闭自动修复",
            )

    for name, body in tiers.items():
        dirty = body.get("dirty_tree", {})
        if dirty.get("auto_commit"):
            report.block(
                "DQ-SCHEMA-TIER-001",
                f"tier {name} 开启了 auto_commit，违反本项目裁剪策略",
                cfg.rel(path),
                "AUTO_COMMIT 全部关闭，dirty tree 在三个 tier 下均 BLOCK",
            )
        if dirty.get("action") != "BLOCK":
            report.block(
                "DQ-SCHEMA-TIER-001",
                f"tier {name} 的 dirty_tree.action 必须是 BLOCK，当前 {dirty.get('action')!r}",
                cfg.rel(path),
            )

    report.note(f"tier policy ok: {cfg.rel(path)}")
    return tier


def _check_metric_catalog(report: Report, cfg: Config, tier: dict) -> None:
    path = cfg.metric_catalog
    if not path.is_file():
        raise ToolError("DQ-SCHEMA-CATALOG-001", f"metric_catalog 缺失：{cfg.rel(path)}")
    cat = yaml.safe_load(path.read_text(encoding="utf-8"))

    profiles = set(cat.get("analysis_profiles", {}))
    units = set(cat.get("units", {}))
    metrics = cat.get("metrics", [])
    seen: set[str] = set()

    for m in metrics:
        mid = m.get("metric_id", "<missing>")
        if mid in seen:
            report.block("DQ-SCHEMA-CATALOG-001", f"metric_id 重复：{mid}", cfg.rel(path))
        seen.add(mid)

        prof = m.get("analysis_profile")
        if not prof:
            report.block(
                "DQ-SCHEMA-CATALOG-001", f"metric {mid} 未声明 analysis_profile", cfg.rel(path)
            )
        elif prof not in profiles:
            report.block(
                "DQ-SCHEMA-CATALOG-001",
                f"metric {mid} 的 analysis_profile={prof} 未在 analysis_profiles 块定义",
                cfg.rel(path),
                "新增 profile 必须同时更新 analysis_profiles 块",
            )
        unit = m.get("unit")
        if unit not in units:
            report.block(
                "DQ-SCHEMA-CATALOG-001",
                f"metric {mid} 的 unit={unit} 未在 units 块定义",
                cfg.rel(path),
            )

    for name in REQUIRED_CATALOGS:
        if not (cfg.catalog_dir / name).is_file():
            report.block(
                "DQ-SCHEMA-CATALOG-001",
                f"缺少必需的 catalog：{name}",
                cfg.rel(cfg.catalog_dir),
            )

    if len(metrics) != 23:
        report.block(
            "DQ-SCHEMA-CATALOG-001",
            f"metric_catalog 应含 23 项指标，当前 {len(metrics)} 项",
            cfg.rel(path),
            "新增第 24 项需同步更新方案附录 D 与 tests/datactl/test_schema.py",
        )

    arms = tier.get("arms_to_tier", {})
    for arm in ("B4", "B5"):
        if arms.get(arm) != "paper_primary":
            report.block(
                "DQ-SCHEMA-CATALOG-001",
                f"tier_policy.arms_to_tier.{arm} 必须是 paper_primary",
                cfg.rel(cfg.tier_policy),
                "主对照与主算法同为 paper_primary；归因靠 DQ-GATE-ARM-001 而非降级",
            )

    report.note(f"metric catalog ok: {cfg.rel(path)} ({len(metrics)} metrics)")


def _check_dataset_policy(report: Report, cfg: Config) -> None:
    path = cfg.dataset_policy
    if not path.is_file():
        raise ToolError("DQ-SCHEMA-CATALOG-001", f"dataset_policy 缺失：{cfg.rel(path)}")
    dp = yaml.safe_load(path.read_text(encoding="utf-8"))

    stats_rule = dp.get("probe_stats_rule", {})
    if stats_rule.get("forbidden_source_splits") != ["final"]:
        report.block(
            "DQ-SCHEMA-CATALOG-001",
            "dataset_policy.probe_stats_rule 必须禁止 final 划分作为探针统计量来源",
            cfg.rel(path),
            "DQ-GATE-LEAK-001 的策略侧定义",
        )

    freeze = dp.get("freeze", {})
    manifest_rel = dp.get("manifest", {}).get("path", "")
    manifest = resolve_under(cfg, manifest_rel.replace("mypaper/", "", 1))

    if freeze.get("frozen_at"):
        if not manifest.is_file():
            report.block(
                "DQ-SCHEMA-DATASET-001",
                f"划分已声明冻结但清单缺失：{cfg.rel(manifest)}",
                cfg.rel(path),
            )
        else:
            actual = sha256_file(manifest)
            if actual != freeze.get("datasets_sha256"):
                report.block(
                    "DQ-SCHEMA-DATASET-001",
                    "划分冻结哈希与实际清单不一致",
                    cfg.rel(manifest),
                    "冻结后不得改动清单；新任务须新建划分版本",
                )
            else:
                report.note(f"dataset freeze ok: {actual}")
    else:
        report.advise(
            "DQ-SCHEMA-DATASET-001",
            "划分尚未冻结（dataset_policy.freeze.frozen_at=null）",
            "P1 规则调优前必须冻结；冻结须由 project_owner 签署",
        )
    report.note(f"dataset policy ok: {cfg.rel(path)}")


def _check_pricing(report: Report, cfg: Config) -> None:
    path = cfg.model_pricing
    if not path.is_file():
        raise ToolError("DQ-SCHEMA-CATALOG-001", f"model_pricing 缺失：{cfg.rel(path)}")
    mp = yaml.safe_load(path.read_text(encoding="utf-8"))

    if mp.get("frozen") is not True:
        report.advise(
            "DQ-GATE-PRICING-001",
            "model_pricing 未冻结（D-03 未裁决）",
            "所有 unit=usd 的 result 强制 claim_status=blocked，直到计价口径冻结",
        )
    else:
        if not mp.get("frozen_at") or not mp.get("frozen_by"):
            report.block(
                "DQ-SCHEMA-CATALOG-001",
                "model_pricing 已标记冻结但缺 frozen_at / frozen_by",
                cfg.rel(path),
                "冻结元数据须由人工签署填写",
            )
        for m in mp.get("models", []):
            pricing = m.get("pricing", {})
            for k in ("input_per_mtok_usd", "output_per_mtok_usd"):
                if pricing.get(k) is None:
                    report.block(
                        "DQ-SCHEMA-CATALOG-001",
                        f"已冻结但 {m.get('model_id')} 的 {k} 为空",
                        cfg.rel(path),
                    )
    report.note(f"model pricing ok: {cfg.rel(path)} (frozen={mp.get('frozen')})")


def _check_network_policy(report: Report, cfg: Config) -> None:
    rules = cfg.data.get("rules", {})
    if rules.get("network_access_in_default_validation") is not False:
        report.block(
            "DQ-SCHEMA-NET-001",
            "project-config.rules.network_access_in_default_validation 必须为 false",
            "mypaper/project-config.yaml",
            "D-05：默认校验禁止联网；镜像预取需 --explicit",
        )
    free = rules.get("network_free_commands") or []
    if not any(c.endswith("datactl all") for c in free):
        report.block(
            "DQ-SCHEMA-NET-001",
            "project-config 未把 `datactl all` 登记为 network_free_commands",
            "mypaper/project-config.yaml",
        )
    report.note("network policy ok: 默认校验不联网")


def _validate_contracts(
    report: Report,
    cfg: Config,
    schemas: dict[str, Any],
    paths: list[Path],
    code: str,
) -> int:
    """合同按 ``lifecycle`` 分流。

    ``frozen`` / ``superseded``：全字段强校验。
    ``draft``：只做 JSON 可解析性与通用字段检查，其余字段缺失列为
    **pending advisory** 而非 blocker——因为 draft 的定义就是
    「前置准备中，字段尚未齐备」。但它必须出现在报告里，
    绝不能因为不阻塞就在输出中消失。

    这样既不让「还没准备完」阻塞日常门禁（否则 make check 长期 BLOCKED
    就等于门禁失效），也不让它悄悄消失。
    """
    schema = schemas.get("experiment_contract.schema.json")
    validator = Draft202012Validator(schema) if schema else None
    if validator is None:
        report.block(code, "缺少 schema experiment_contract.schema.json，无法校验")
        return len(paths)

    for path in paths:
        location = cfg.rel(path)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            report.block(code, f"不是合法 JSON：{exc}", location)
            continue
        _check_generic_fields(report, doc, location)

        if doc.get("lifecycle") == "draft":
            missing = [
                k for k, v in (doc.get("images") or {}).items()
                if not (v or {}).get("digest")
            ]
            report.advise(
                "DQ-SCHEMA-CONTRACT-DRAFT",
                f"{path.name} 处于 draft：未冻结，不参与强校验"
                f"（images 覆盖 {len(doc.get('images') or {})} 项"
                + (f"，缺 digest {len(missing)} 项" if missing else "")
                + "）",
                "draft 合同不可用于启动 RUN；冻结前须 preflight 全门禁 exit 0",
            )
            continue

        for err in sorted(validator.iter_errors(doc), key=lambda e: list(e.path)):
            pointer = "/" + "/".join(str(p) for p in err.path) if err.path else ""
            report.block(code, f"schema 不匹配 {pointer}：{err.message}", location)

    return len(paths)


def _validate_instances(
    report: Report,
    cfg: Config,
    schemas: dict[str, Any],
    schema_name: str,
    paths: list[Path],
    code: str,
) -> int:
    schema = schemas.get(schema_name)
    validator = Draft202012Validator(schema) if schema else None
    if validator is None:
        report.block(code, f"缺少 schema {schema_name}，无法校验", cfg.rel(cfg.schema_dir))
        return len(paths)

    count = 0
    for path in paths:
        count += 1
        location = cfg.rel(path)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            report.block(code, f"不是合法 JSON：{exc}", location)
            continue
        if validator is not None:
            for err in sorted(validator.iter_errors(doc), key=lambda e: list(e.path)):
                pointer = "/" + "/".join(str(p) for p in err.path) if err.path else ""
                report.block(code, f"schema 不匹配 {pointer}：{err.message}", location)
        _check_generic_fields(report, doc, location)
    return count


def run(cfg: Config | None = None) -> Report:
    cfg = cfg or load()
    report = Report("schema validate")

    schemas = _validate_schemas_themselves(report, cfg)
    _check_policy_mirror(report, cfg)
    tier = _check_tier_consistency(report, cfg)
    _check_metric_catalog(report, cfg, tier)
    _check_dataset_policy(report, cfg)
    _check_pricing(report, cfg)
    _check_network_policy(report, cfg)

    n_contracts = _validate_contracts(
        report, cfg, schemas,
        sorted(cfg.contracts_dir.glob("EXP-*.json")) if cfg.contracts_dir.is_dir() else [],
        "DQ-SCHEMA-002",
    )
    n_sidecars = _validate_instances(
        report, cfg, schemas, "artifact_provenance.schema.json",
        sorted(cfg.figures_dir.glob("*_provenance.json")) if cfg.figures_dir.is_dir() else [],
        "DQ-SCHEMA-002",
    )

    report.stats.update({
        "schemas": len(schemas),
        "contracts": n_contracts,
        "provenance_sidecars": n_sidecars,
        "findings": len(report.findings),
    })
    return report
