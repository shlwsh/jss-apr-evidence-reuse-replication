"""执行配置的可追溯加载与失败关闭校验。

配置解析只处理项目内的版本化文件引用；密钥只允许由进程环境注入，
不会复制到配置快照或日志中。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import yaml

from experiments.runner.candidate_store import (
    CandidateStoreError,
    validate_candidate_archive_policy as _validate_candidate_archive_policy,
)


class ExecutionConfigError(ValueError):
    """配置缺失、漂移或不满足指定执行模式。"""

SOURCE_CONTEXT_FIXED_OVERHEAD_CHARS = 2048


def validate_source_context_budget(context: Mapping[str, Any]) -> None:
    window_limit = context.get("window_max_chars")
    context_limit = context.get("source_context_max_chars")
    if (isinstance(window_limit, bool) or not isinstance(window_limit, int)
            or isinstance(context_limit, bool) or not isinstance(context_limit, int)
            or context_limit < window_limit + SOURCE_CONTEXT_FIXED_OVERHEAD_CHARS):
        raise ExecutionConfigError(
            "context.source_context_max_chars 必须覆盖窗口及固定开销")


@dataclass(frozen=True)
class ResolvedReference:
    name: str
    path: str
    sha256: str


@dataclass(frozen=True)
class ExecutionConfig:
    project_root: Path
    source_path: Path
    document: Mapping[str, Any]
    source_sha256: str
    references: tuple[ResolvedReference, ...]

    @property
    def status(self) -> str:
        return str(self.document.get("status", "draft"))

    @property
    def executable(self) -> bool:
        return self.status == "frozen" and bool(self.document.get("execution_enabled"))

    def reference_path(self, name: str) -> Path:
        matches = [ref for ref in self.references if ref.name == name]
        if len(matches) != 1:
            raise ExecutionConfigError("引用名缺失或不唯一: {}".format(name))
        return _safe_project_path(self.project_root, matches[0].path)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_project_path(root: Path, value: str) -> Path:
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ExecutionConfigError("引用路径必须位于项目根内: {}".format(value)) from exc
    return candidate


def validate_candidate_archive_policy(document: Mapping[str, Any]) -> None:
    """验证候选归档配置，禁止写入正式 RUN/注册表或删除对象。"""
    candidate = document.get("candidate") if isinstance(document, Mapping) else None
    archive = candidate.get("archive") if isinstance(candidate, Mapping) else None
    try:
        _validate_candidate_archive_policy(archive)
    except CandidateStoreError as exc:
        raise ExecutionConfigError(str(exc)) from exc


def resolve_candidate_archive_policy(config: ExecutionConfig) -> Mapping[str, Any]:
    """返回已校验的内嵌归档策略；策略随执行配置 SHA 一同冻结。"""
    validate_candidate_archive_policy(config.document)
    return dict(config.document["candidate"]["archive"])


def validate_public_verification_policy(document: Mapping[str, Any]) -> None:
    """验证 W6 公开验证配置，不从代码默认值补齐缺失策略。"""
    verification = document.get("verification") if isinstance(document, Mapping) else None
    if not isinstance(verification, Mapping):
        raise ExecutionConfigError("verification 必须为映射")
    enabled = any(key in verification for key in (
        "public_signal_policy_ref", "result_sink_ref", "scope_preflight"))
    if not enabled:
        return
    required = {
        "command_ref", "parser_ref", "coverage_policy_ref",
        "public_signal_policy_ref", "result_sink_ref", "scope_preflight",
    }
    if not required.issubset(verification):
        raise ExecutionConfigError("W6 verification 配置字段不完整")
    scope = verification.get("scope_preflight")
    if not isinstance(scope, Mapping) or scope.get("mode") != "before_model_calls":
        raise ExecutionConfigError("scope_preflight.mode 只能为 before_model_calls")
    sink_dir = scope.get("sink_dir")
    max_labels_limit = scope.get("max_labels_limit")
    sink_path = PurePosixPath(sink_dir) if isinstance(sink_dir, str) else None
    if (sink_path is None or not sink_path.is_absolute()
            or ".." in sink_path.parts or len(sink_path.parts) < 2
            or str(sink_path) != sink_dir.rstrip("/")):
        raise ExecutionConfigError("scope_preflight.sink_dir 必须是安全的容器内绝对 POSIX 路径")
    if isinstance(max_labels_limit, bool) or not isinstance(max_labels_limit, int) or max_labels_limit <= 0:
        raise ExecutionConfigError("scope_preflight.max_labels_limit 必须为正整数")
    evidence_dir = scope.get("evidence_dir")
    output_root = document.get("diagnostic", {}).get("output_root")
    if not isinstance(evidence_dir, str) or not evidence_dir or not isinstance(output_root, str):
        raise ExecutionConfigError("scope_preflight.evidence_dir 缺失")
    normalized_evidence = Path(evidence_dir.replace("\\", "/"))
    normalized_output = Path(output_root.replace("\\", "/"))
    if normalized_evidence.is_absolute():
        try:
            normalized_evidence.relative_to(normalized_output)
        except ValueError as exc:
            raise ExecutionConfigError("scope_preflight.evidence_dir 必须位于 diagnostic.output_root 下") from exc
    elif ".." in normalized_evidence.parts:
        raise ExecutionConfigError("scope_preflight.evidence_dir 不能越出 diagnostic.output_root")
    lowered = evidence_dir.replace("\\", "/").lower()
    evidence_parts = tuple(part for part in lowered.split("/") if part)
    if any(tuple(evidence_parts[index:index + 2]) in {
            ("experiments", "runs"), ("experiments", "registry")
    } for index in range(max(0, len(evidence_parts) - 1))):
        raise ExecutionConfigError("scope_preflight.evidence_dir 不得写入正式 RUN 或注册表")


def resolve_public_verification_policy(config: ExecutionConfig) -> Mapping[str, Any]:
    """解析 SHA 锁定的公开信号策略与结果收集器。"""
    validate_public_verification_policy(config.document)
    verification = config.document.get("verification", {})
    if "public_signal_policy_ref" not in verification:
        raise ExecutionConfigError("执行配置缺少 public_signal_policy_ref")
    policy_path = config.reference_path(str(verification["public_signal_policy_ref"]))
    try:
        policy = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ExecutionConfigError("公开信号策略 YAML 无法解析") from exc
    if not isinstance(policy, Mapping):
        raise ExecutionConfigError("公开信号策略根节点必须为映射")
    schema_path = Path(__file__).resolve().parents[1] / "schemas" / "public_signal_policy.schema.json"
    if not schema_path.is_file():
        raise ExecutionConfigError("公开信号策略 Schema 不存在")
    try:
        import jsonschema
        jsonschema.validate(policy, json.loads(schema_path.read_text(encoding="utf-8")))
    except Exception as exc:
        raise ExecutionConfigError("公开信号策略 Schema 校验失败") from exc
    sink_path = config.reference_path(str(verification["result_sink_ref"]))
    sink_sha = _sha256(sink_path.read_bytes())
    if policy.get("result_sink_sha256") != sink_sha:
        raise ExecutionConfigError("结果收集器 SHA 与公开信号策略不一致")
    timeout = policy.get("scope_timeout_seconds")
    evaluator_timeout = config.document.get("diagnostic", {}).get("evaluator_timeout_seconds")
    if (isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0
            or not isinstance(evaluator_timeout, int) or timeout > evaluator_timeout):
        raise ExecutionConfigError("公开范围超时必须为正数且不超过冻结 evaluator 超时")
    max_labels = policy.get("max_scope_labels")
    max_labels_limit = verification["scope_preflight"]["max_labels_limit"]
    if (isinstance(max_labels, bool) or not isinstance(max_labels, int)
            or max_labels <= 0 or max_labels > max_labels_limit):
        raise ExecutionConfigError("max_scope_labels 必须为正整数且不超过 scope_preflight.max_labels_limit")
    return dict(policy)


def load_execution_config(
    project_root: Path | str,
    policy_ref: Path | str,
    contract: Mapping[str, Any] | None = None,
) -> ExecutionConfig:
    """读取 YAML 配置并校验其声明的所有不可变文件引用。

    ``contract`` 可传入已解析合同，用于确认配置声明的 phase/tier；此函数
    不冻结合同、不生成授权，也不访问网络。
    """
    root = Path(project_root).resolve()
    source = _safe_project_path(root, str(policy_ref))
    if not source.is_file():
        raise ExecutionConfigError("执行配置不存在: {}".format(policy_ref))
    payload = source.read_bytes()
    try:
        doc = yaml.safe_load(payload) or {}
    except yaml.YAMLError as exc:
        raise ExecutionConfigError("执行配置 YAML 无法解析") from exc
    if not isinstance(doc, dict):
        raise ExecutionConfigError("执行配置根节点必须为对象")

    refs: list[ResolvedReference] = []
    ref_names: set[str] = set()
    for item in doc.get("references", []):
        if not isinstance(item, dict) or set(item) != {"name", "path", "sha256"}:
            raise ExecutionConfigError("references 条目必须恰含 name/path/sha256")
        ref_path = _safe_project_path(root, str(item["path"]))
        if not ref_path.is_file():
            raise ExecutionConfigError("配置引用文件不存在: {}".format(item["path"]))
        actual = _sha256(ref_path.read_bytes())
        if actual != item["sha256"]:
            raise ExecutionConfigError("配置引用 SHA-256 不匹配: {}".format(item["path"]))
        if str(item["name"]) in ref_names:
            raise ExecutionConfigError("references name 重复: {}".format(item["name"]))
        ref_names.add(str(item["name"]))
        refs.append(ResolvedReference(str(item["name"]), str(item["path"]), actual))

    if contract is not None:
        declared = doc.get("contract") or {}
        for field in ("phase", "tier"):
            expected = contract.get(field)
            actual = declared.get(field)
            if expected is not None and actual is not None and expected != actual:
                raise ExecutionConfigError("配置 contract.{} 与合同不一致".format(field))
    return ExecutionConfig(root, source, doc, _sha256(payload), tuple(refs))


def validate_execution_config(
    config: ExecutionConfig, mode: str, arm: str | None = None
) -> None:
    """验证运行模式；草案只允许 synthetic 离线校验。"""
    if mode not in {"synthetic", "engineering", "formal"}:
        raise ExecutionConfigError("未知执行模式: {}".format(mode))
    if arm is not None and arm not in {"B4", "B5"}:
        raise ExecutionConfigError("执行臂必须为 B4 或 B5")
    if mode != "synthetic" and not config.executable:
        raise ExecutionConfigError("草案配置不能启动工程诊断或正式执行")
    if mode != "synthetic":
        doc = config.document
        required_values = {
            "assets": ("dataset_ref", "manifest_ref", "baseline_ref", "profile_ref", "p0_ref"),
            "model": ("alias", "model_id", "model_version", "temperature", "top_p", "seed", "thinking_mode", "response_format", "max_output_tokens", "expected_input_tokens", "timeout_seconds", "pricing_ref", "endpoint_ref"),
            "generation": ("action_schedule", "max_operations", "max_turns_per_state", "retry_policy_ref"),
            "context": ("window_max_chars", "source_context_max_chars", "window_count", "expansion_step"),
            "candidate": ("retry_base", "repeat_threshold", "archive"),
            "verification": ("command_ref", "parser_ref", "coverage_policy_ref"),
            "routing": ("router_policy_ref", "probe_stats_ref", "cost_model_ref"),
            "budget": ("max_calls", "max_output_tokens", "max_tool_seconds", "max_iterations", "token_soft_limit", "token_hard_limit"),
            "diagnostic": ("cohort_ref", "variant_ref", "output_root", "pause_after_unsuccessful_iterations", "evaluator_timeout_seconds", "agent_cpus", "agent_memory_mb", "agent_pids_limit", "agent_tmpfs_mb"),
        }
        missing = ["{}.{}".format(section, key) for section, keys in required_values.items()
                   for key in keys if doc.get(section, {}).get(key) in (None, "", [])]
        if missing:
            raise ExecutionConfigError("执行配置缺少冻结值: {}".format(", ".join(missing)))
        validate_source_context_budget(doc["context"])
        verification = doc.get("verification", {})
        if any(key in verification for key in (
                "public_signal_policy_ref", "result_sink_ref", "scope_preflight")):
            validate_public_verification_policy(doc)
            for key in ("public_signal_policy_ref", "result_sink_ref"):
                if verification.get(key) in (None, ""):
                    raise ExecutionConfigError("执行配置缺少冻结值: verification.{}".format(key))
            if doc.get("diagnostic", {}).get("evaluator_timeout_seconds"):
                # SHA checks occur during load; this checks policy semantics.
                resolve_public_verification_policy(config)
        validate_candidate_archive_policy(doc)
        if not doc.get("authorization_ref"):
            raise ExecutionConfigError("工程/正式模式缺少 owner 授权引用")
        if mode == "formal" and not doc.get("contract_ref"):
            raise ExecutionConfigError("正式模式缺少冻结合同引用")
        if mode == "formal" and (doc.get("budget", {}).get("max_usd") is None
                                  or doc.get("budget", {}).get("usd_soft_limit") is None):
            raise ExecutionConfigError("正式模式必须声明有限的美元预算")
        for field in ("max_usd", "usd_soft_limit"):
            value = doc.get("budget", {}).get(field)
            if value is not None and float(value) <= 0:
                raise ExecutionConfigError("budget.{} 必须为正数或显式 null".format(field))
        declared_names = {ref.name for ref in config.references}
        if not declared_names:
            raise ExecutionConfigError("执行模式至少需要一个 SHA 锁定引用")
        ref_fields = [
            (section, key, doc.get(section, {}).get(key))
            for section, keys in required_values.items() for key in keys
            if key.endswith("_ref")
        ] + [("root", "authorization_ref", doc.get("authorization_ref"))]
        if mode == "formal":
            ref_fields.append(("root", "contract_ref", doc.get("contract_ref")))
        unresolved = ["{}.{}={}".format(section, key, value)
                      for section, key, value in ref_fields if value not in declared_names]
        if unresolved:
            raise ExecutionConfigError("引用未绑定到 SHA 锁定 references: {}".format(", ".join(unresolved)))


def resolve_config_snapshot(config: ExecutionConfig) -> dict[str, Any]:
    """生成不含密钥的稳定快照，包含来源与 SHA 身份。"""
    clean = json.loads(json.dumps(config.document, ensure_ascii=False))
    secret_names = {"api_key", "token", "password", "secret", "authorization"}

    def redact(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: ("[REDACTED]" if str(key).lower() in secret_names else redact(child))
                for key, child in value.items()
            }
        if isinstance(value, list):
            return [redact(child) for child in value]
        return value

    clean = redact(clean)
    return {
        "status": config.status,
        "source": config.source_path.relative_to(config.project_root).as_posix(),
        "source_sha256": config.source_sha256,
        "references": [
            {"name": ref.name, "path": ref.path, "sha256": ref.sha256}
            for ref in config.references
        ],
        "resolved_config": clean,
    }
