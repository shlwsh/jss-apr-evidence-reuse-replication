"""唯一修复生成执行层：上游 Mini-SWE-agent 原生协议与隔离评估。"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import traceback
import uuid

import yaml
import jsonschema

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from experiments.runner.docker_env import Container, RUNTIME_ENV, TESTBED_BIN_DIR
from experiments.runner.task_assets import build_task_assets
from experiments.runner.evaluator import build_evaluator_image, remove_image, run_evaluation
from experiments.runner.native_session_log import NativeSessionLog, redact
from experiments.runner.native_session_summary import (
    llm_usage_rows, route_action_counts, route_audit_rows, summarize_session, tool_usage_rows)
from experiments.runner.native_assets import materialize_shallow_base, manifest_row, p0_record


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_snapshot(path: Path, text: str):
    """仅用于运行中的会话快照；写入失败时保留上一份完整快照。"""
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def scrub(value, secret: str):
    return redact(value, secret)


def is_transient_model_error(exc: BaseException) -> bool:
    """判断模型调用失败是否属于可重试的瞬时故障。

    只覆盖连接中断、超时、限流与服务端 5xx；认证、配额、请求格式等
    确定性失败不重试，避免把配置问题伪装成偶发噪声。
    """
    name = type(exc).__name__
    if name in {"AuthenticationError", "PermissionDeniedError", "UnprocessableEntityError",
                "BadRequestError", "NotFoundError", "ContextWindowExceededError"}:
        return False
    message = str(exc).lower()
    markers = ("peer closed connection", "incomplete chunked read", "connection reset",
               "connection aborted", "connection error", "apiconnectionerror", "timeout",
               "timed out", "temporarily unavailable", "rate limit", "too many requests",
               "internal server error", "bad gateway", "service unavailable",
               "gateway timeout", "overloaded")
    if any(marker in message for marker in markers):
        return True
    return name in {"InternalServerError", "Timeout", "RateLimitError", "ServiceUnavailableError",
                    "APIConnectionError", "APIError"}


def _public_reproduction_reason_codes(session_log) -> list[str]:
    """从已落盘事件中取出公开复现未通过时的显式原因码。

    只做采集层读取，不重新判定资格；原因码由生成阶段产生。
    """
    codes: list[str] = []
    for event in session_log.events():
        if event.get("kind") not in {"public_reproduction_baseline", "public_reproduction_rejected"}:
            continue
        data = event.get("data") or {}
        for code in data.get("reason_codes") or []:
            if code not in codes:
                codes.append(code)
    return codes


def active_config_version(config_dir: Path | None = None) -> str:
    """返回当前**可加载**的最高原生配置版本号。

    配置把实现文件字节锁进 references；一旦实现演进，旧版本会因引用漂移
    而不可加载。因此"活动版本"必须按能否加载判定，而不是按文件名上界判定。
    """
    directory = config_dir or (ROOT / "configs/execution")
    versions = []
    for path in directory.glob("native_b5_features_v*.yaml"):
        suffix = path.stem.rsplit("_v", 1)[-1]
        if suffix.isdigit():
            versions.append(int(suffix))
    for number in sorted(versions, reverse=True):
        try:
            load_config(directory / f"native_b5_features_v{number}.yaml")
        except Exception:
            continue
        return str(number)
    raise RuntimeError("no_loadable_native_config_version")



def _canonical_evidence_arm(arm: str) -> str:
    """将强对照/消融子臂映射到 evidence_record.schema.json 规范枚举 B0..B5。"""
    if arm in {"B0", "B1", "B2", "B3", "B4", "B5"}:
        return arm
    if arm.startswith("B3"):
        return "B3"
    return "B5"

def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    schema = json.loads((ROOT / "experiments/schemas/native_reference_config.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(config, schema)
    required = {"schema_version", "backend", "tier", "task_id", "references", "model", "runtime", "evaluate"}
    if not isinstance(config, dict) or not required <= set(config) or set(config) - required - {"features"} or config["tier"] != "exploratory":
        raise ValueError("native_reference_config_invalid")
    if config["references"]["runner_source"]["path"] != "mypaper/experiments/runner/native_execution.py":
        raise ValueError("native_backend_source_required")
    if config["references"]["source_helper"]["path"] != "mypaper/experiments/runner/native_assets.py":
        raise ValueError("native_assets_source_required")
    features = {"arm": "reference", "evidence_check": False, "cost_router": False,
                "routing_policy": "dynamic_cost",
                "supervisor": False, "probe_execution": False, "early_submit": False,
                "stagnation_control": "off"} | (config.get("features") or {})
    if features.get("routing_policy") not in {"dynamic_cost", "fixed_order", "cheapest_first", "reuse_only"}:
        raise ValueError("routing_policy_invalid")
    if features.get("stagnation_control") not in {"off", "shadow", "on"}:
        # 兼容旧配置把该键写成 False/True 的禁用路径
        if features.get("stagnation_control") is False:
            features["stagnation_control"] = "off"
        else:
            raise ValueError("stagnation_control_mode_invalid")
    config["features"] = features
    _ROUTER_ARMS = {"B5", "B3_fixed_order", "A_cheapest_first", "A_reuse_only", "A_no_stagnation", "A_no_early_submit"}
    if features.get("cost_router") and (features.get("arm") not in _ROUTER_ARMS or not features.get("evidence_check")):
        raise ValueError("cost_router_requires_b5_and_evidence")
    if (features["supervisor"] or features["probe_execution"]) and not features["evidence_check"]:
        raise ValueError("native_probe_features_require_evidence")
    if features.get("public_reproduction") and not (features["supervisor"] and features["probe_execution"]):
        raise ValueError("public_reproduction_requires_common_verification")
    if features["early_submit"] and not (features["supervisor"] and features["probe_execution"]
                                           and features.get("public_reproduction")):
        raise ValueError("early_submit_requires_public_reproduction_and_probe_execution")
    if features["stagnation_control"] != "off" and not features.get("cost_router"):
        raise ValueError("stagnation_control_requires_cost_router")
    if (features["evidence_check"] or features["cost_router"]) and not {"evidence_source", "evidence_schema", "router_source", "probe_stats"} <= set(config["references"]):
        raise ValueError("feature_sources_not_bound")
    if features["probe_execution"] and not {"native_evidence_source", "native_profile_source",
                                               "native_supervisor_source", "profile_source"} <= set(config["references"]):
        raise ValueError("native_execution_sources_not_bound")
    if features["cost_router"] and "native_router_source" not in config["references"]:
        raise ValueError("native_router_source_not_bound")
    implementation_refs = {"evaluator_implementation", "structured_tests_implementation", "public_result_sink_implementation",
                           "evaluation_adapter_implementation", "evaluation_verdict.schema_implementation", "native_lookup_implementation"}
    if features.get("public_reproduction"):
        implementation_refs |= {"native_public_validation_implementation", "public_verification_implementation"}
    if features["stagnation_control"] != "off":
        implementation_refs |= {"stagnation_control_implementation"}
    if not implementation_refs <= set(config["references"]):
        raise ValueError("native_implementation_sources_not_bound")
    for ref in config["references"].values():
        target = (WORKSPACE / ref["path"]).resolve()
        if not target.is_relative_to(WORKSPACE) or sha(target) != ref["sha256"]:
            raise ValueError("native_reference_input_drift")
    if config["model"]["api_base"] != "https://api.deepseek.com":
        raise ValueError("official_endpoint_required")
    if config["runtime"]["step_limit"] <= 0 or config["runtime"]["cost_limit"] <= 0:
        raise ValueError("native_reference_limits_invalid")
    return config


@dataclass
class ProbeBatchResult:
    status: bool | None
    records: list[dict]
    required_action_ids: list[str]
    state_stable: bool

    def __iter__(self):
        return iter((self.status, self.records))


def _run_terminal_profile_checks(*, container: Container, profile_manager, evidence_manager, supervisor,
                                 changed_files: list[str], arm: str, event, context: dict[str, Any] | None = None,
                                 expects: set[str] | None = None, probes_override=None) -> ProbeBatchResult:
    """运行两臂共同的候选后语法检查，并把原始输出交由会话证据管理器封存。

    此函数刻意位于 ``agent.run`` 之后：不会改变上游的模型提示、工具调用或
    提交协议。B5 路由是否能替代下一次模型调用必须等待有实测统计后另行验证。
    """
    from experiments.runner.native_supervisor import ActionStatus
    from experiments.runner.structured_tests import run_structured_tests, canonical_sha
    probes = probes_override if probes_override is not None else profile_manager.executable(
        context or {}, changed_files=changed_files, terminal_only=expects is None, expects=expects)
    snapshot = evidence_manager.capture()
    actions = supervisor.schedule_terminal(probes, snapshot,
        canonical_sha([list(probe.argv) for probe in probes]))
    action_ids = [action.action_id for action in actions]
    records: list[dict] = []
    for probe, action in zip(probes, actions):
        before = evidence_manager.capture()
        reusable = evidence_manager.reusable(fact_key=probe.fact_key, command=list(probe.argv),
                                              scope=probe.scope, snapshot=before)
        if reusable:
            if action.status == ActionStatus.PENDING:
                supervisor.settle(action.action_id, evidence_id=reusable["evidence_id"], passed=True, reused=True)
            event("evidence_reuse", {"probe_id": probe.probe_id, "evidence_id": reusable["evidence_id"],
                                     "omitted_action_id": action.action_id, "omission_basis": "exact_state_fact"})
            records.append(reusable)
            continue
        conflicts = evidence_manager.conflicts(command=list(probe.argv), scope=probe.scope, snapshot=before)
        if conflicts:
            event("evidence_conflict", {"probe_id": probe.probe_id,
                                         "evidence_ids": [record["evidence_id"] for record in conflicts]})
            if action.status == ActionStatus.PENDING:
                supervisor.settle(action.action_id, evidence_id=None, passed=False)
            continue
        if action.status != ActionStatus.PENDING:
            continue
        command = "cd /testbed && " + shlex.join(probe.argv)
        probe_started = time.monotonic()
        parsed_run = None
        if probe.expected_parser == "django_tests_v1":
            parsed_run = run_structured_tests(container, list(probe.argv), phase="public", timeout=probe.timeout_seconds)
            exit_code, stdout, stderr = parsed_run.exit_code, parsed_run.log, ""
        else:
            response = container.exec(command, timeout=probe.timeout_seconds)
            exit_code, stdout, stderr = response.exit_code, response.stdout, response.stderr
        after = evidence_manager.capture(refresh_environment=True)
        record = evidence_manager.record(probe_id=probe.probe_id, fact_key=probe.fact_key,
                                         expected_parser=probe.expected_parser, command=list(probe.argv),
                                         scope=probe.scope, exit_code=exit_code, stdout=stdout, stderr=stderr,
                                         before=before, after=after, arm=arm, parsed_run=parsed_run,
                                         duration_seconds=time.monotonic()-probe_started)
        supervisor.settle(action.action_id, evidence_id=record["evidence_id"], passed=record["status"] == "PASS")
        records.append(record)
    current = evidence_manager.capture()
    stable = snapshot.same_state(current)
    return ProbeBatchResult(supervisor.succeeded(action_ids, current) if probes else None, records, action_ids, stable)


def _build_route_context_payload(*, profile_manager, pyfiles: list[str], issue_text: str,
                                 public_inventory: dict[str, str], snapshot_h_patch: str,
                                 reproduction_artifact: dict | None, early_submit: bool,
                                 reproduction_checks: set[str]) -> tuple[dict, dict]:
    """构造 pre_model 路由上下文与公开测试计划（纯函数，便于离线单测覆盖）。"""
    plan = profile_manager.discover_public_plan(pyfiles, issue_text, public_inventory)
    context = {"changed_files": pyfiles, "state_hash": snapshot_h_patch, "public_plan": plan}
    if reproduction_artifact and early_submit and snapshot_h_patch not in reproduction_checks:
        obligation_probes = profile_manager.declared_obligation_probes({
            "changed_files": pyfiles, "public_plan": plan})
        declared_obligation_ids = {probe.probe_id for probe in profile_manager.probes
                                   if probe.expects in {"test_result", "regression_free"}}
        rendered_obligation_ids = {probe.probe_id for probe in obligation_probes}
        context["required_obligations_complete"] = bool(
            declared_obligation_ids and rendered_obligation_ids == declared_obligation_ids)
        context["required_public_check"] = bool(
            not plan["uncovered_paths"] and context["required_obligations_complete"])
        context["required_obligation_probe_ids"] = sorted(rendered_obligation_ids)
    else:
        context["required_obligations_complete"] = False
        context["required_public_check"] = False
        context["required_obligation_probe_ids"] = []
    return context, plan


def _resolve_deepseek_secret() -> str | None:
    """按优先顺序读取官方 DeepSeek 密钥（兼容原 Windows 与 Linux 环境）。"""
    from dotenv import dotenv_values
    for env_path in (WORKSPACE / "docs-md/llm/.env", ROOT / ".env"):
        if env_path.is_file():
            vals = dotenv_values(env_path)
            for key in ("DEEPSEEK_API_KEY", "DEEPSEEK_OFFICIAL_API_KEY"):
                if vals.get(key):
                    return str(vals[key])
    for key in ("DEEPSEEK_API_KEY", "DEEPSEEK_OFFICIAL_API_KEY"):
        if os.environ.get(key):
            return os.environ[key]
    return None


def _candidate_paths_allowed(paths: list[str]) -> bool:
    """候选仅可改生产源码，避免靠改测试或构建配置伪造修复。"""
    return bool(paths) and not any(
        re.search(r"(^|/)(tests?|test_)[^/]*", path, re.I) or path in {"setup.py", "pyproject.toml"}
        for path in paths
    )


def run(config_path: Path, output: Path, *, task_id: str | None = None,
        operation: str = "repair", shared_public_reproduction: dict | None = None) -> dict:
    config = load_config(config_path)
    if task_id:
        config["task_id"] = task_id
    features = config["features"]
    if operation not in {"repair", "public_reproduction"}:
        raise ValueError("invalid_native_operation")
    if (operation == "public_reproduction" or shared_public_reproduction) and not features.get("public_reproduction"):
        raise ValueError("public_reproduction_operation_requires_feature")
    output = output.resolve()
    if not output.is_relative_to((WORKSPACE / "docs-md/audit-evidence").resolve()):
        raise ValueError("output_outside_audit_root")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    refs = {k: WORKSPACE / v["path"] for k, v in config["references"].items()}
    secret = _resolve_deepseek_secret()
    if not secret:
        raise ValueError("official_key_missing")

    def write(name, value):
        write_snapshot(output / name, json.dumps(scrub(value, secret), ensure_ascii=False, indent=2))

    session_identity = output.relative_to(WORKSPACE / "docs-md/audit-evidence").as_posix()
    session_log = NativeSessionLog(output / "session_events.jsonl", session_identity, secret)
    def event(kind, data):
        session_log.append(kind, data)

    os.environ["DEEPSEEK_API_KEY"] = secret
    os.environ["HTTPS_PROXY"] = config["runtime"]["proxy"]
    os.environ["HTTP_PROXY"] = config["runtime"]["proxy"]
    os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(output / "empty-global-config")
    os.environ["MSWEA_SILENT_STARTUP"] = "1"
    os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = "1"
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["DO_NOT_TRACK"] = "1"
    logging.disable(logging.CRITICAL)
    import litellm
    from minisweagent import package_dir
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.docker import DockerEnvironment
    from minisweagent.models.litellm_model import LitellmModel
    if importlib.metadata.version("mini-swe-agent") != config["model"]["framework_version"]:
        raise ValueError("framework_version_drift")
    upstream_config = (package_dir / "config" / config["model"]["upstream_config"]).resolve()
    if not upstream_config.is_relative_to((package_dir / "config").resolve()):
        raise ValueError("upstream_config_outside_package")
    if sha(upstream_config) != config["model"]["upstream_config_sha256"]:
        raise ValueError("upstream_config_drift")
    upstream = yaml.safe_load(upstream_config.read_text(encoding="utf-8"))
    upstream_hashes = {p.relative_to(package_dir).as_posix(): sha(p)
                       for p in package_dir.rglob("*") if p.is_file() and p.suffix in {".py", ".yaml"}}
    pricing_doc = yaml.safe_load(refs["pricing"].read_text(encoding="utf-8"))
    model_id = config["model"]["catalog_id"]
    entry = next(m for m in pricing_doc["models"] if m["model_id"] == model_id)
    price = entry["pricing"]
    litellm.register_model({config["model"]["name"]: {
        "max_input_tokens": entry["capabilities"]["context_length"],
        "max_output_tokens": config["model"]["max_tokens"],
        "input_cost_per_token": price["input_per_mtok_usd"] / 1e6,
        "output_cost_per_token": price["output_per_mtok_usd"] / 1e6,
        "cache_read_input_token_cost": price["cached_input_per_mtok_usd"] / 1e6,
        "litellm_provider": "deepseek", "mode": "chat"}})
    write("configuration.json", config)
    write("upstream_source_hashes.json", upstream_hashes)
    (output / "upstream_recommended.yaml").write_bytes(upstream_config.read_bytes())
    registry = json.loads(refs["baseline_registry"].read_text(encoding="utf-8"))
    upstream_override = os.environ.get("P8_UPSTREAM_SWEBENCH_PATH")
    upstream_override_sha = os.environ.get("P8_UPSTREAM_SWEBENCH_SHA256")
    if upstream_override:
        upstream_data = Path(upstream_override)
        expected_sha = upstream_override_sha or registry["upstream_sha256"]
    else:
        upstream_data = Path(registry["upstream_path"])
        expected_sha = registry["upstream_sha256"]
    if sha(upstream_data) != expected_sha:
        raise ValueError("dataset_drift")
    assets = build_task_assets(upstream_data, [config["task_id"]])[config["task_id"]]
    task = assets.agent
    row = manifest_row(task.instance_id, refs["manifest"])
    p0, p0_run, p0_sha = p0_record(task.instance_id, refs["p0_evidence"])
    if task.base_commit != row["base_commit"] or task.base_commit != p0.get("base_commit"):
        raise ValueError("source_identity_mismatch")
    image = p0["image_ref"]
    if "@sha256:" not in image:
        raise ValueError("mutable_image_forbidden")
    inspect = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True, check=True)
    image_id = json.loads(inspect.stdout)[0]["Id"]
    write("agent_task.json", task.to_dict())
    result = {"schema_version": "2.0", "tier": "exploratory", "paper_evidence": False,
              "status": "started", "task_id": task.instance_id, "operation": operation,
              "cost_basis": "project_catalog_estimate_not_verified_bill",
              "model_requested": config["model"]["name"],
              "model_catalog_version": entry["model_version"], "model_version_independently_verified": False,
              "framework": "mini-swe-agent", "framework_version": config["model"]["framework_version"],
              "upstream_config_sha256": sha(upstream_config), "started_at": utc(),
              "p0": {"run_id": p0_run, "sha256": p0_sha}, "image_id": image_id,
              "evaluation": {"status": "not_started"}}
    result["features"] = features
    write("result.json", result)
    event("configuration", {"sha256": sha(config_path), "framework_config_sha256": sha(upstream_config)})
    last_usage = {}
    public_inventory = None
    negative_lookups = {}
    reproduction_artifact = None
    reproduction_checks = set()
    reproduction_passed = set()
    model_phase = "repair"
    repair_pending_commands: list[str] = []
    repair_stagnation = None
    if features.get("stagnation_control", "off") != "off":
        from src.stagnation_control import RepairStagnationController
        repair_stagnation = RepairStagnationController(
            mode=features["stagnation_control"],
            window_w=int(config["runtime"].get("repair_stagnation_window_w", 5)),
            hits_before_intervene_k=int(config["runtime"].get("repair_stagnation_hits_k", 2)),
        )

    # 上游工具协议、请求和解析逻辑原样使用；仅增加日志与 Windows 清理。
    class LoggedModel(LitellmModel):
        def _query(self, messages, **kwargs):
            from minisweagent.models.utils.actions_toolcall import BASH_TOOL
            call_id = "{}-M{:06d}".format(session_identity, getattr(self, "logged_calls", 0))
            self.logged_calls = getattr(self, "logged_calls", 0) + 1
            event("model_request", {"call_id": call_id, "phase": model_phase, "model": self.config.model_name, "messages": messages,
                                    "tools": [BASH_TOOL], "model_kwargs": self.config.model_kwargs})
            max_attempts = max(1, int(config["runtime"].get("model_max_attempts", 1)))
            backoff = float(config["runtime"].get("model_retry_backoff_seconds", 0))
            for attempt in range(1, max_attempts + 1):
                try:
                    response = super()._query(messages, **kwargs)
                    last_usage.clear()
                    last_usage.update(response.model_dump(mode="json").get("usage") or {})
                    event("model_response", {"call_id": call_id, "phase": model_phase, "attempt": attempt,
                                             "response": response.model_dump(mode="json")})
                    return response
                except Exception as exc:
                    transient = is_transient_model_error(exc)
                    event("model_error", {"call_id": call_id, "phase": model_phase, "attempt": attempt,
                                          "type": type(exc).__name__, "message": str(exc),
                                          "transient": transient, "retryable": transient and attempt < max_attempts})
                    if not (transient and attempt < max_attempts):
                        raise
                    if backoff:
                        time.sleep(backoff * attempt)
                    event("model_retry", {"call_id": call_id, "phase": model_phase, "next_attempt": attempt + 1,
                                          "type": type(exc).__name__})

    class LoggedEnvironment(DockerEnvironment):
        def execute(self, action, cwd="", *, timeout=None):
            event("tool_request", {"tool_call_id": action.get("tool_call_id"), "action": action,
                                    "cwd": cwd or self.config.cwd})
            try:
                command = str(action.get("command") or "")
                if model_phase == "repair" and repair_stagnation is not None:
                    repair_pending_commands.append(command)
                # Cache only an exact, read-only compileall argv; arbitrary shell text is never reused.
                simple = command.removeprefix("cd /testbed && ").strip()
                try:
                    argv = shlex.split(simple) if not any(ch in simple for ch in ";&|><\n") else []
                except ValueError:
                    argv = []
                compiler = (len(argv) >= 4 and argv[0] in {"python", "python3"}
                            and argv[1:3] == ["-m", "compileall"] and "-q" in argv
                            and (not cwd or cwd == "/testbed"))
                django_test_runner = (len(argv) >= 3 and argv[0] in {"python", "python3"}
                                      and argv[1] in {"tests/runtests.py", "./tests/runtests.py"}
                                      and (not cwd or cwd == "/testbed"))
                from experiments.runner.native_lookup import negative_lookup_patterns, is_negative_lookup_output, expand_negative_lookup
                lookup_patterns = negative_lookup_patterns(command)
                before = evidence_manager.capture() if (compiler or django_test_runner or lookup_patterns) and evidence_manager is not None else None
                lookup_key = (command, before.h_patch, before.h_env) if lookup_patterns and before else None
                if lookup_key in negative_lookups and features["cost_router"]:
                    memory = negative_lookups[lookup_key]
                    lookup_decision = native_router.decide([], context={"negative_lookup_patterns": lookup_patterns,
                        "state_hash": before.h_patch}, budget_remaining_usd=max(0, config["runtime"]["cost_limit"]
                        - (agent.cost if agent else 0) - (reproduction_agent.cost if reproduction_agent else 0)))
                    if lookup_decision["decision"]["action"] == "BLOCKED":
                        raise RuntimeError("native_router_budget_blocked")
                    if memory.get("expanded") is None:
                        pieces, evidence_ids = [], []
                        for lookup_argv, observed in expand_negative_lookup(container, lookup_patterns,
                                timeout=min(30, config["runtime"]["tool_timeout"])):
                            proof = evidence_manager.record(probe_id="repository_lookup", fact_key="repo_fact",
                                expected_parser="repo_lookup_v1", command=lookup_argv, scope="package:/testbed",
                                exit_code=observed.exit_code, stdout=observed.stdout, stderr=observed.stderr,
                                before=before, after=evidence_manager.capture(refresh_environment=True), arm=_canonical_evidence_arm(features["arm"]),
                                duration_seconds=observed.wall_seconds)
                            if proof["status"] == "PASS":
                                evidence_ids.append(proof["evidence_id"])
                                data = json.loads(observed.stdout)
                                pieces.append("Repository-wide literal lookup for " + repr(data["pattern"]) + ":\n"
                                              + (data["matches"] or "No tracked repository match."))
                        if len(evidence_ids) == len(lookup_patterns):
                            memory["expanded"] = {"output": memory["original"]["output"]
                                + "\n[Evidence router: repeated local lookup had no matches; repository-wide results follow.]\n"
                                + "\n".join(pieces)[:16000], "returncode": memory["original"]["returncode"], "exception_info": ""}
                            memory["evidence_ids"] = evidence_ids
                    if memory.get("expanded") is not None:
                        action_id = session_identity + "-TOOL-" + str(session_log.sequence)
                        event("cost_route", lookup_decision | {"evidence_ids": memory["evidence_ids"]})
                        event("evidence_reuse", {"omitted_action_id": action_id, "omission_basis": "negative_lookup_route",
                            "evidence_ids": memory["evidence_ids"], "state_hash": before.h_patch})
                        event("tool_response", {"tool_call_id": action.get("tool_call_id"), "result": memory["expanded"],
                            "execution_origin": "negative_lookup_route"})
                        return memory["expanded"]
                if before is not None and (compiler or django_test_runner) and features["cost_router"]:
                    cache_fact = "syntax_ok" if compiler else "test_result"
                    cache_probe = "native_compileall" if compiler else "native_runtests"
                    cached = evidence_manager.reusable(fact_key=cache_fact, command=argv,
                        scope="package:/testbed", snapshot=before)
                    if cached is not None:
                        raw = json.loads((output / cached["source"]["path"]).read_text(encoding="utf-8"))
                        answer = {"output": raw["stdout"] + raw["stderr"], "returncode": 0, "exception_info": ""}
                        action_id = str(action.get("tool_call_id") or uuid.uuid4().hex)
                        event("cost_route", {"decision_id": uuid.uuid4().hex, "state_hash": before.h_patch,
                            "decision": {"action": "REUSE_EVIDENCE", "chosen_probe": cache_probe},
                            "eligible_probes": [cache_probe], "evidence_id": cached["evidence_id"]})
                        event("evidence_reuse", {"evidence_id": cached["evidence_id"],
                            "omitted_action_id": action_id, "omission_basis": "exact_state_native_tool"})
                        event("tool_response", {"tool_call_id": action.get("tool_call_id"), "result": answer,
                            "execution_origin": "evidence_reuse"})
                        return answer
                answer = super().execute(action, cwd, timeout=timeout)
                if lookup_key and answer["returncode"] in {0, 1} and is_negative_lookup_output(answer.get("output", "")):
                    after = evidence_manager.capture(refresh_environment=True)
                    if before.same_state(after):
                        negative_lookups.setdefault(lookup_key, {"original": answer, "expanded": None})
                if before is not None and (compiler or django_test_runner):
                    after_tool = evidence_manager.capture(refresh_environment=True)
                    if before.same_state(after_tool):
                        evidence_manager.record(
                            probe_id="native_compileall" if compiler else "native_runtests",
                            fact_key="syntax_ok" if compiler else "test_result",
                            expected_parser="compileall_v1" if compiler else "django_tests_v1",
                            command=argv, scope="package:/testbed",
                            exit_code=answer["returncode"], stdout=answer.get("output", ""), stderr="",
                            before=before, after=after_tool, arm=_canonical_evidence_arm(features["arm"]))
                event("tool_response", {"tool_call_id": action.get("tool_call_id"), "result": answer})
                return answer
            except Exception as exc:
                event("tool_interrupt", {"tool_call_id": action.get("tool_call_id"),
                      "type": type(exc).__name__, "messages": getattr(exc, "messages", ())})
                raise

        def cleanup(self):
            cid = getattr(self, "container_id", None)
            if cid:
                removed = subprocess.run(["docker", "rm", "-f", cid], capture_output=True, text=True)
                absent = subprocess.run(["docker", "inspect", cid], capture_output=True).returncode != 0
                event("container_cleanup", {"container_id": cid, "exit_code": removed.returncode, "absent": absent})
                if not absent:
                    raise RuntimeError("agent_container_removal_unconfirmed")
                self.container_id = None

    class ReproductionEnvironment(LoggedEnvironment):
        def execute(self, action, cwd="", *, timeout=None):
            # 辅助容器不访问主修复容器的证据和路由；两臂辅助生成行为相同。
            event("tool_request", {"phase": "public_reproduction", "tool_call_id": action.get("tool_call_id"),
                                    "action": action, "cwd": cwd or self.config.cwd})
            try:
                answer = DockerEnvironment.execute(self, action, cwd, timeout=timeout)
                if features["supervisor"]:
                    from experiments.runner.native_public_validation import RepeatedObservationGuard
                    if not hasattr(self, "progress_guard"):
                        self.progress_guard = RepeatedObservationGuard(config["runtime"].get("reproduction_repeat_limit", 3))
                    source_hash = Container(self.container_id, image, image_id).worktree_hash()
                    self.progress_notice = self.progress_guard.observe(action.get("command"), answer, source_hash)
                event("tool_response", {"phase": "public_reproduction",
                      "tool_call_id": action.get("tool_call_id"), "result": answer})
                return answer
            except Exception as exc:
                event("tool_interrupt", {"phase": "public_reproduction", "tool_call_id": action.get("tool_call_id"),
                      "type": type(exc).__name__, "messages": getattr(exc, "messages", ())})
                raise

    class AuditedAgent(DefaultAgent):
        def step(self):
            if (model_phase == "public_reproduction" and features["supervisor"]
                    and self.n_calls >= config["runtime"].get("reproduction_exploration_steps", 8)
                    and not getattr(self, "authoring_notice_sent", False)):
                self.authoring_notice_sent = True
                self.add_messages(self.model.format_message(role="user", content=(
                    "Authoring phase: you have used {} model steps for investigation. Now write the requested "
                    "/tmp/p8_public_reproduction.py using the evidence collected. Run the script and submit it "
                    "using the specified native submission command. Further investigation should address an "
                    "observed test execution error rather than repeat reconnaissance."
                ).format(self.n_calls)))
                event("auxiliary_authoring_notice", {"model_steps": self.n_calls})
            notice = getattr(self.env, "progress_notice", None)
            if notice:
                self.env.progress_notice = None
                self.add_messages(self.model.format_message(role="user", content=(
                    "Execution supervisor: your last {repetitions} actions repeated exactly the same command "
                    "and observation with no repository changes. This is not new evidence. Choose a different "
                    "investigation or write the requested reproduction using what you have learned. "
                    "Do not repair production files. Remaining model steps: {remaining}."
                ).format(**notice, remaining=max(0, self.config.step_limit - self.n_calls))))
                event("auxiliary_stagnation_notice", notice)
                # 连续无进展且已过半预算时提前终止辅助会话，避免把剩余预算耗尽在无效调查上。
                if model_phase == "public_reproduction" and features["supervisor"]:
                    from experiments.runner.native_public_validation import PublicReproductionStagnation
                    abort_notices = int(config["runtime"].get("reproduction_stagnation_abort_notices", 2))
                    abort_fraction = float(config["runtime"].get("reproduction_stagnation_abort_min_step_fraction", .5))
                    if (int(notice.get("consecutive_notices", 0)) >= abort_notices
                            and self.n_calls >= max(1, int(self.config.step_limit * abort_fraction))):
                        event("auxiliary_stagnation_abort", {"model_steps": self.n_calls,
                            "consecutive_notices": notice.get("consecutive_notices"),
                            "step_limit": self.config.step_limit})
                        raise PublicReproductionStagnation(
                            "auxiliary_generation_stalled:{}".format(notice.get("consecutive_notices")))
            return super().step()

        def save(self, path, *extra_dicts):
            data = self.serialize(*extra_dicts)
            if path:
                write(Path(path).name, data)
            return data

    class LoggedAgent(AuditedAgent):
        def prepare_route_context(self):
            nonlocal public_inventory
            if profile_manager is None:
                return {"changed_files": [], "state_hash": None, "public_plan": {}}
            changed = container.exec("cd /testbed && git diff --name-only HEAD", timeout=30)
            paths = changed.stdout.splitlines()
            pyfiles = [path for path in paths if path.endswith(".py") and re.fullmatch(r"[A-Za-z0-9_./-]+", path)]
            if not _candidate_paths_allowed(paths) or not pyfiles:
                return {"changed_files": [], "state_hash": None, "public_plan": {}}
            if public_inventory is None:
                code = ("import json,pathlib,subprocess; "
                        "paths=subprocess.check_output(['git','ls-tree','-r','--name-only','HEAD','--','tests']).decode().splitlines(); "
                        "print(json.dumps({p:pathlib.Path(p).read_text(errors='replace') for p in paths if p.endswith('.py')}))")
                response = container.exec("cd /testbed && python -c " + shlex.quote(code), timeout=120)
                public_inventory = json.loads(response.stdout) if response.exit_code == 0 else {}
            snapshot = evidence_manager.capture()
            context, plan = _build_route_context_payload(
                profile_manager=profile_manager, pyfiles=pyfiles, issue_text=task.issue_text,
                public_inventory=public_inventory, snapshot_h_patch=snapshot.h_patch,
                reproduction_artifact=reproduction_artifact, early_submit=bool(features["early_submit"]),
                reproduction_checks=reproduction_checks)
            write("public_plan.json", plan)
            return context

        def execute_route(self, routing, probes, context):
            if routing["decision"]["action"] == "BLOCKED":
                raise RuntimeError("native_router_budget_blocked")
            if routing["decision"]["action"] == "RUN_PROBE":
                selected = [item for item in probes if list(item.argv) == routing.get("chosen_argv")]
                batch = _run_terminal_profile_checks(container=container, profile_manager=profile_manager,
                    evidence_manager=evidence_manager, supervisor=supervisor,
                    changed_files=context["changed_files"], arm=_canonical_evidence_arm(features["arm"]), event=event,
                    probes_override=selected)
                event("route_effect", {"decision_id": routing["decision_id"],
                    "action_ids": batch.required_action_ids, "evidence_ids": [r["evidence_id"] for r in batch.records],
                    "state_hash": context["state_hash"], "model_call_omitted": False})
            if routing["decision"]["action"] == "RUN_REQUIRED_PUBLIC_CHECK":
                from experiments.runner.native_public_validation import verify_public_reproduction
                reproduction_checks.add(context["state_hash"])
                before = evidence_manager.capture()
                batch = _run_terminal_profile_checks(container=container, profile_manager=profile_manager,
                    evidence_manager=evidence_manager, supervisor=supervisor, changed_files=context["changed_files"],
                    arm=_canonical_evidence_arm(features["arm"]), event=event, probes_override=probes)
                target = output / "reproduction_checks" / context["state_hash"]
                target.mkdir(parents=True, exist_ok=False)
                comparison = verify_public_reproduction(artifact=reproduction_artifact, container=container,
                    base_commit=task.base_commit, environment_sha256=before.h_env,
                    timeout=config["runtime"]["tool_timeout"], output_dir=target, emit=event)
                candidate_run = comparison.pop("_candidate_run")
                if candidate_run is None:
                    write("public_reproduction_comparison.json", comparison)
                    return False
                proof = evidence_manager.record(probe_id="public_reproduction", fact_key="test_result",
                    expected_parser="django_tests_v1", command=reproduction_artifact["argv"], scope="package:/testbed/public",
                    exit_code=candidate_run.exit_code, stdout=candidate_run.log, stderr="", before=before,
                    after=evidence_manager.capture(refresh_environment=True), arm=_canonical_evidence_arm(features["arm"]), parsed_run=candidate_run,
                    duration_seconds=candidate_run.wall_seconds)
                write("public_reproduction_comparison.json", comparison)
                if batch.status and proof["status"] == "PASS" and comparison["admitted"]:
                    reproduction_passed.add(context["state_hash"])
                    submitted = container.exec("cd /testbed && git diff --binary HEAD", timeout=120)
                    if submitted.exit_code == 0 and submitted.stdout.strip():
                        self.add_messages(self.model.format_message(role="exit", content="Public reproduction and regression obligations satisfied",
                            extra={"exit_status": "Submitted", "submission": submitted.stdout,
                                   "submission_origin": "evidence_router_public_reproduction"}))
                        event("route_effect", {"decision_id": routing["decision_id"],
                            "evidence_ids": [proof["evidence_id"]] + [r["evidence_id"] for r in batch.records],
                            "state_hash": context["state_hash"],
                            "model_call_omitted": True,
                            "omitted_model_call_index": self.n_calls,
                            "model_calls_used_at_submit": self.n_calls,
                            "omitted_action_id": session_identity + "-NEXT-MODEL-"+str(self.n_calls)})
                        return True
                else:
                    # 自动验证未通过时保持静默回退，不注入噪声提示干扰模型主修复轨迹。
                    timed_out = any(r.get("status") == "TIMEOUT" or r.get("exit_code") == 124 for r in batch.records)
                    ev_ids = [proof["evidence_id"]] + [r["evidence_id"] for r in batch.records]
                    event("route_effect", {"decision_id": routing["decision_id"],
                        "evidence_ids": ev_ids, "state_hash": context["state_hash"],
                        "model_call_omitted": False, "feedback_injected": False,
                        "verified": None if timed_out else False})
            return False

        def step(self):
            if time.monotonic() - started >= config["runtime"]["wall_time_limit_seconds"]:
                raise RuntimeError("native_route_wall_time_exceeded")
            force_public_check = False
            if repair_stagnation is not None and model_phase == "repair" and self.n_calls > 0:
                from src.stagnation_control import StepObservation, fingerprint_commands
                patch_fp = None
                empty_patch = True
                if evidence_manager is not None:
                    try:
                        snap = evidence_manager.capture()
                        patch_fp = snap.h_patch
                        empty_patch = not bool(patch_fp)
                    except Exception:
                        patch_fp = None
                        empty_patch = True
                # worktree 无变更时视为空补丁（与 T06 13158 口径一致）
                if empty_patch is False and patch_fp:
                    try:
                        diff = container.exec("cd /testbed && git diff --binary HEAD", timeout=30)
                        if diff.exit_code == 0 and not (diff.stdout or "").strip():
                            empty_patch = True
                            patch_fp = None
                    except Exception:
                        pass
                stagnant_decision = repair_stagnation.observe(StepObservation(
                    model_step_index=max(0, self.n_calls - 1),
                    action_fingerprint=fingerprint_commands(list(repair_pending_commands)),
                    patch_fingerprint=None if empty_patch else patch_fp,
                    empty_patch=empty_patch,
                ))
                repair_pending_commands.clear()
                event("repair_stagnation", stagnant_decision.as_audit_dict())
                action = stagnant_decision.chosen_action
                if features["stagnation_control"] == "on" and stagnant_decision.trigger:
                    if action == "force_public_check_for_early_submit":
                        force_public_check = True
                    elif action == "soft_replan_once":
                        self.add_messages(self.model.format_message(role="user", content=(
                            "Execution supervisor: the last several repair steps repeated the same tool "
                            "actions without changing the candidate patch. Choose a different investigation "
                            "or edit path. Do not repeat the identical command sequence."
                        )))
                    elif action == "budget_preserving_stop":
                        stagnation_ev_id = f"STAG-{session_identity}-{self.n_calls}"
                        event("route_effect", {
                            "decision_id": stagnation_ev_id,
                            "evidence_ids": [stagnation_ev_id],
                            "state_hash": patch_fp or "empty_patch",
                            "model_call_omitted": True,
                            "omission_basis": "stagnation_control_abort",
                            "saving_type": "model_call",
                            "omitted_model_call_index": self.n_calls,
                            "model_calls_used_at_submit": self.n_calls,
                            "omitted_action_id": f"{session_identity}-STAG-ABORT-{self.n_calls}",
                        })
                        raise RuntimeError("repair_stagnation_budget_preserving_stop")
            if features["cost_router"]:
                context = self.prepare_route_context()
                if force_public_check:
                    context = dict(context)
                    context["required_public_check"] = True
                probes = profile_manager.eligible_probes(context) if profile_manager is not None else []
                if isinstance(last_usage.get("prompt_tokens"), int) and isinstance(last_usage.get("completion_tokens"), int):
                    cached = min(last_usage["prompt_tokens"], max(0, int((last_usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)))
                    native_router.c_llm_usd = ((last_usage["prompt_tokens"]-cached) * price["input_per_mtok_usd"]
                        + cached * price["cached_input_per_mtok_usd"]
                        + last_usage["completion_tokens"] * price["output_per_mtok_usd"]) / 1e6
                decision = native_router.decide(probes, context=context,
                    budget_remaining_usd=max(0.0, config["runtime"]["cost_limit"] - self.cost))
                event("cost_route", decision | {"phase": "pre_model", "cost_basis": "last_observed_usage"})
                if self.execute_route(decision, probes, context):
                    return []
            return super().step()

        def save(self, path, *extra_dicts):
            data = self.serialize(*extra_dicts)
            if path:
                write(Path(path).name, data)
            return data

    env = None
    agent = None
    reproduction_agent = None
    reproduction_env = None
    shared_cost_allocation = 0.0
    evidence_manager = None
    profile_manager = None
    supervisor = None
    native_router = None
    patch_text = ""
    eval_tag = "p8-native-eval:" + uuid.uuid4().hex[:12]
    model_settings = dict(upstream["model"])
    model_settings["model_name"] = config["model"]["name"]
    model_settings["model_kwargs"] = dict(model_settings.get("model_kwargs") or {}) | {
        "api_base": config["model"]["api_base"], "temperature": config["model"]["temperature"],
        "max_tokens": config["model"]["max_tokens"], "timeout": config["runtime"]["model_timeout"],
        "num_retries": 0, "extra_body": {"thinking": {"type": config["model"]["thinking"]}}}
    agent_settings = {k: v for k, v in upstream["agent"].items() if k != "mode"}
    agent_settings.update(step_limit=config["runtime"]["step_limit"],
                          cost_limit=config["runtime"]["cost_limit"],
                          wall_time_limit_seconds=config["runtime"]["wall_time_limit_seconds"],
                          output_path=output / "trajectory.json")
    write("effective_framework_settings.json", {"model": model_settings, "agent": agent_settings,
                                               "prompt_override": False})
    try:
        environment_settings = dict(image=image, cwd="/testbed", interpreter=["bash", "-c"],
            env=dict(upstream.get("environment", {}).get("env", {})) | RUNTIME_ENV | {
                "PATH": TESTBED_BIN_DIR + ":/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"},
            run_args=["--rm", "--pull=never", "--network=none", "--cap-drop=ALL",
                      "--security-opt=no-new-privileges", "--pids-limit=256", "--cpus=2", "--memory=4g"],
            forward_env=[], timeout=config["runtime"]["tool_timeout"])
        env = LoggedEnvironment(**environment_settings)
        container = Container(env.container_id, image, image_id)
        container.exec("git config --global --add safe.directory /testbed", timeout=30)
        snapshot = materialize_shallow_base(container, task.base_commit)
        inspected = subprocess.run(["docker", "inspect", env.container_id], capture_output=True, text=True, check=True)
        sandbox = json.loads(inspected.stdout)[0]
        if sandbox["HostConfig"]["NetworkMode"] != "none" or sandbox["Mounts"]:
            raise RuntimeError("sandbox_isolation_invalid")
        write("environment.pre.json", {"at": utc(), "source": snapshot, "image_id": image_id,
            "network": "none", "host_mounts": [], "framework_python": sys.version})
        if features["evidence_check"] and features["probe_execution"]:
            from experiments.runner.native_evidence import NativeEvidenceManager
            from experiments.runner.native_profile import NativeProfileManager
            from experiments.runner.native_supervisor import NativeSupervisor
            profile_manager = NativeProfileManager(profile_path=refs["profile_source"], repo=task.repo,
                                                   task_id=task.instance_id)
            evidence_manager = NativeEvidenceManager(session_id=session_identity, task_id=task.instance_id,
                base_commit=task.base_commit, container=container, evidence_schema_path=refs["evidence_schema"],
                output_dir=output, emit=event)
            supervisor = NativeSupervisor(task.instance_id)
            write("profile_resolved.json", profile_manager.audit_view())
        if features["cost_router"]:
            from experiments.runner.native_router import NativeRouter
            native_router = NativeRouter(
                stats_path=refs["probe_stats"],
                c_llm_usd=None,
                routing_policy=features.get("routing_policy", "dynamic_cost"),
            )
        model = LoggedModel(**model_settings)
        if features.get("public_reproduction") and shared_public_reproduction is None:
            from experiments.runner.native_public_validation import (
                generate_public_reproduction, reproduction_agent_settings, install_public_reproduction)
            reproduction_settings = reproduction_agent_settings(agent_settings, config["runtime"],
                output / "public_reproduction_trajectory.json")
            write("public_reproduction_framework_settings.json", {"agent": reproduction_settings,
                "instance_template_sha256": hashlib.sha256(reproduction_settings["instance_template"].encode()).hexdigest(),
                "main_repair_prompt_override": False, "sandbox": "independent_base_container"})
            reproduction_env = ReproductionEnvironment(**environment_settings)
            reproduction_container = Container(reproduction_env.container_id, image, image_id)
            reproduction_container.exec("git config --global --add safe.directory /testbed", timeout=30)
            reproduction_snapshot = materialize_shallow_base(reproduction_container, task.base_commit)
            event("public_reproduction_sandbox", {"container_id": reproduction_env.container_id,
                "repair_container_id": env.container_id, "source": reproduction_snapshot, "image_id": image_id,
                "network": "none", "host_mounts": []})
            model_phase = "public_reproduction"
            try:
                reproduction_agent = AuditedAgent(model, reproduction_env, **reproduction_settings)
                reproduction_artifact = generate_public_reproduction(agent=reproduction_agent, container=reproduction_container,
                    issue_text=task.issue_text, output_dir=output, timeout=config["runtime"]["tool_timeout"], emit=event,
                    base_commit=task.base_commit, expected_import_root=task.repo.rsplit("/", 1)[-1].replace("-", "_"))
            finally:
                model_phase = "repair"
                reproduction_env.cleanup()
            if reproduction_artifact is not None:
                install_public_reproduction(reproduction_artifact, container)
                event("public_reproduction_transferred", {"source_sha256": reproduction_artifact["source_sha256"]})
            result["public_reproduction_qualified"] = reproduction_artifact is not None
            if reproduction_artifact is not None:
                result["public_reproduction_sha256"] = reproduction_artifact["source_sha256"]
            agent_settings["cost_limit"] = max(.000001, config["runtime"]["cost_limit"] - reproduction_agent.cost)
            agent_settings["step_limit"] = max(1, config["runtime"]["step_limit"] - reproduction_agent.n_calls)
        elif features.get("public_reproduction"):
            from experiments.runner.native_public_validation import load_shared_public_reproduction, install_public_reproduction
            reproduction_artifact, allocation = load_shared_public_reproduction(shared_public_reproduction,
                audit_root=WORKSPACE / "docs-md/audit-evidence", task_id=task.instance_id, base_commit=task.base_commit,
                image_id=image_id, issue_text=task.issue_text,
                expected_import_root=task.repo.rsplit("/", 1)[-1].replace("-", "_"))
            shared_cost_allocation = allocation["allocated_model_cost_usd"]
            result["shared_public_reproduction"] = allocation
            result["public_reproduction_qualified"] = reproduction_artifact is not None
            event("shared_public_reproduction", allocation)
            agent_settings["cost_limit"] = max(.000001, config["runtime"]["cost_limit"] - shared_cost_allocation)
            agent_settings["step_limit"] = max(1, config["runtime"]["step_limit"] - (allocation["physical_model_calls"] + 1) // 2)
            agent_settings["wall_time_limit_seconds"] = max(1,
                config["runtime"]["wall_time_limit_seconds"] - int(allocation["physical_wall_seconds"] / 2))
            if reproduction_artifact is not None:
                install_public_reproduction(reproduction_artifact, container)
                result["public_reproduction_sha256"] = reproduction_artifact["source_sha256"]
        if operation == "public_reproduction":
            result["status"] = "public_reproduction_ready" if reproduction_artifact else "public_reproduction_unavailable"
            result["public_reproduction_reason_codes"] = _public_reproduction_reason_codes(session_log)
            return result
        agent = LoggedAgent(model, env, **agent_settings)
        try:
            outcome = agent.run(task.issue_text)
        except RuntimeError as exc:
            if str(exc) != "repair_stagnation_budget_preserving_stop":
                raise
            event("repair_stagnation_stop", {
                "reason": "budget_preserving_stop",
                "no_progress_loop_count": getattr(repair_stagnation, "no_progress_loop_count", None),
                "model_calls": agent.n_calls,
            })
            outcome = {"exit_status": "LimitReached", "submission": "",
                       "extra": {"stagnation_stop": True}}
        result["agent_outcome"] = outcome
        result["agent_model_calls"] = agent.n_calls
        result["model_estimated_cost_usd"] = agent.cost
        result["cost_basis"] = "project_catalog_estimate_not_verified_bill"
        state = container.source_state()
        if state.get("container_head") != task.base_commit:
            raise RuntimeError("agent_changed_base_commit")
        # 仅交付已跟踪生产源码差异；另保留全工作区差异与新增文件作诊断。
        full_diff = container.worktree_diff()
        (output / "worktree_full.diff").write_bytes(full_diff.encode("utf-8"))
        tracked = container.exec("cd /testbed && git diff --binary HEAD", timeout=120)
        if tracked.exit_code:
            raise RuntimeError("cannot_export_candidate")
        native_submission = outcome.get("submission") or ""
        # SWE-bench 推荐配置通过原生 Submitted 消息交付补丁；若因 TimeExceeded/LimitsExceeded 退出且工作区已有非空跟踪补丁，两臂对称保底交付。
        salvaged = False
        if (config["model"]["submission_source"] == "native_submission"
                and not native_submission.strip()
                and outcome.get("exit_status") in {"TimeExceeded", "LimitsExceeded"}
                and tracked.stdout.strip()):
            patch_text = tracked.stdout
            salvaged = True
        else:
            patch_text = native_submission if config["model"]["submission_source"] == "native_submission" else tracked.stdout
        result["salvaged_from_limit_exit"] = salvaged
        if config["model"]["submission_source"] == "native_submission" and not salvaged and patch_text != tracked.stdout:
            result["submission_matches_tracked_diff"] = False
        else:
            result["submission_matches_tracked_diff"] = True
        (output / "candidate.patch").write_bytes(patch_text.encode("utf-8"))
        paths_out = container.exec("cd /testbed && git diff --name-only HEAD", timeout=30)
        paths = paths_out.stdout.splitlines()
        untracked = container.exec("cd /testbed && git ls-files --others --exclude-standard", timeout=30)
        result["untracked_files"] = untracked.stdout.splitlines()
        result["candidate_paths"] = paths
        result["candidate_sha256"] = hashlib.sha256(patch_text.encode()).hexdigest()
        result["candidate_bytes"] = len(patch_text.encode())
        allowed = bool(patch_text.strip()) and _candidate_paths_allowed(paths)
        diff_check = container.exec("cd /testbed && git diff --check HEAD", timeout=30)
        syntax = None
        if allowed:
            pyfiles = [p for p in paths if p.endswith(".py")]
            if pyfiles and all(re.fullmatch(r"[A-Za-z0-9_./-]+", p) for p in pyfiles):
                if evidence_manager is not None:
                    syntax, records = _run_terminal_profile_checks(container=container, profile_manager=profile_manager,
                        evidence_manager=evidence_manager, supervisor=supervisor, changed_files=pyfiles,
                        arm=_canonical_evidence_arm(features["arm"]), event=event)
                    evidence_manager.write_index()
                    write("supervisor.json", supervisor.to_json())
                    if records:
                        result["syntax_evidence_ids"] = [record["evidence_id"] for record in records]
                    result["syntax_evidence_reusable"] = any(action["status"] == "reused" for action in supervisor.to_json()["actions"])
                    if features["cost_router"]:
                        terminal = profile_manager.executable({}, changed_files=pyfiles, terminal_only=True)
                        routing = native_router.decide(terminal, budget_remaining_usd=max(0.0, config["runtime"]["cost_limit"] - agent.cost))
                        event("cost_route", routing | {"phase": "terminal_verification", "implemented_action": "shared_required_check"})
                        result["terminal_router_decision"] = routing
                else:
                    command = "cd /testbed && python -m compileall -q " + " ".join(pyfiles)
                    syntax = container.exec(command, timeout=120).exit_code == 0
        if syntax and reproduction_artifact is not None:
            from experiments.runner.native_public_validation import verify_public_reproduction
            snapshot = evidence_manager.capture()
            result["public_reproduction_admitted"] = snapshot.h_patch in reproduction_passed
            if snapshot.h_patch not in reproduction_passed:
                target = output / "reproduction_terminal"
                target.mkdir(exist_ok=False)
                comparison = verify_public_reproduction(artifact=reproduction_artifact, container=container,
                    base_commit=task.base_commit, environment_sha256=snapshot.h_env,
                    timeout=config["runtime"]["tool_timeout"], output_dir=target, emit=event)
                comparison.pop("_candidate_run")
                result["public_reproduction_admitted"] = comparison["admitted"]
                write("public_reproduction_terminal.json", comparison)
        result["patch_ready"] = bool(
            (outcome.get("exit_status") == "Submitted" or result.get("salvaged_from_limit_exit"))
            and allowed
            and diff_check.exit_code == 0 and syntax is True
            and result["submission_matches_tracked_diff"]
        )
        result["syntax_pass"] = syntax
        env.cleanup()
        result["agent_runtime_sealed"] = True
        write("result.json", result)
        if result["patch_ready"] and config["evaluate"]:
            # 隐藏测试只在代理容器消失后进入独立镜像，永不回传模型。
            evaluator = assets.evaluator
            eval_image = build_evaluator_image(base_image_ref=image, base_digest=p0["image_digest"],
                test_patch=evaluator.test_patch, tag=eval_tag, base_commit=task.base_commit)
            if eval_image.image_id == image_id:
                raise RuntimeError("evaluator_image_not_distinct")
            evaluation_id = "RUN-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
            baseline = run_evaluation(evaluator_image=eval_image, test_command=evaluator.test_command,
                model_patch="", fail_to_pass=evaluator.fail_to_pass, pass_to_pass=evaluator.pass_to_pass,
                instance_id=task.instance_id, run_id=evaluation_id + "-base", base_commit=task.base_commit,
                timeout=config["runtime"]["evaluator_timeout"], structured=True)
            candidate = run_evaluation(evaluator_image=eval_image, test_command=evaluator.test_command,
                model_patch=patch_text, fail_to_pass=evaluator.fail_to_pass, pass_to_pass=evaluator.pass_to_pass,
                instance_id=task.instance_id, run_id=evaluation_id, base_commit=task.base_commit,
                timeout=config["runtime"]["evaluator_timeout"], require_candidate=True, structured=True,
                baseline_run=baseline.structured_run)
            from src.evaluation_adapter import build_verdict
            verdict = build_verdict(candidate.outcome, agent_image_digest=image_id,
                                    runtime_sealed_before_evaluate=result["agent_runtime_sealed"])
            jsonschema.validate(verdict, json.loads((ROOT / "experiments/schemas/evaluation_verdict.schema.json").read_text(encoding="utf-8")))
            write("evaluation_verdict.json", verdict)
            for phase, evaluated in (("baseline", baseline), ("candidate", candidate)):
                write(phase + "_classification.json", evaluated.classification)
                write(phase + "_inventory.json", evaluated.structured_run.inventory)
                (output / (phase + ".ndjson")).write_bytes(evaluated.structured_run.raw.encode())
            write("baseline_outcome.json", asdict(baseline.outcome))
            write("candidate_outcome.json", asdict(candidate.outcome))
            (output / "evaluator_baseline.log").write_text(baseline.test_output, encoding="utf-8")
            (output / "evaluator_candidate.log").write_text(candidate.test_output, encoding="utf-8")
            result["evaluation"] = {"status": "completed", "baseline_resolved": baseline.outcome.resolved,
                "resolved": verdict["resolved"], "infrastructure_valid": candidate.outcome.infrastructure_valid,
                "execution_valid": candidate.outcome.execution_valid, "identity_valid": candidate.outcome.identity_valid,
                "repair_status": candidate.outcome.repair_status, "reason_codes": list(candidate.outcome.reason_codes),
                "baseline_qualified": candidate.classification["baseline_qualified"],
                "patch_applied": candidate.outcome.patch_applied,
                "expected_f2p": len(candidate.outcome.fail_to_pass), "expected_p2p": len(candidate.outcome.pass_to_pass),
                "missing": len(candidate.outcome.expected_missing), "skipped": len(candidate.outcome.expected_skipped),
                "duplicates": len(candidate.outcome.duplicate_output), "regressed": len(candidate.outcome.regressed_tests)}
        result["status"] = "resolved" if result["evaluation"].get("resolved") == 1 else "completed_not_resolved"
    except Exception as exc:
        event("runner_error", {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()})
        result.update(status="blocked", error_type=type(exc).__name__)
    finally:
        if evidence_manager is not None:
            evidence_manager.write_index()
        if supervisor is not None:
            write("supervisor.json", supervisor.to_json())
        if agent is not None:
            agent.save(output / "trajectory.json")
            result["agent_model_calls"] = agent.n_calls + (reproduction_agent.n_calls if reproduction_agent else 0)
            result["local_model_estimated_cost_usd"] = agent.cost + (reproduction_agent.cost if reproduction_agent else 0)
            result["model_estimated_cost_usd"] = result["local_model_estimated_cost_usd"] + shared_cost_allocation
        if reproduction_agent is not None:
            result["reproduction_model_calls"] = reproduction_agent.n_calls
            result["reproduction_model_cost_usd"] = reproduction_agent.cost
            if agent is None:
                result["agent_model_calls"] = reproduction_agent.n_calls
                result["model_estimated_cost_usd"] = reproduction_agent.cost
                result["local_model_estimated_cost_usd"] = reproduction_agent.cost
        if env is not None:
            env.cleanup()
            result["agent_runtime_sealed"] = env.container_id is None
        if reproduction_env is not None:
            reproduction_env.cleanup()
        remove_image(eval_tag)
        result["finished_at"] = utc()
        result["wall_seconds"] = round(time.monotonic()-started, 3)
        write("result.json", result)
        summary = summarize_session(output)
        write("session_summary.json", summary)
        # 采集层产物：逐次用量、逐次工具耗时、逐决策路由审计。
        events_for_audit = session_log.events()
        usage_rows = llm_usage_rows(events_for_audit)
        (output / "llm_usage.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in usage_rows), encoding="utf-8")
        tool_rows = tool_usage_rows(events_for_audit)
        (output / "tool_usage.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tool_rows), encoding="utf-8")
        audit_rows = route_audit_rows(events_for_audit)
        (output / "route_audit.json").write_text(json.dumps({
            "schema_version": "2.0", "session_id": session_identity, "arm": features["arm"],
            "route_actions": route_action_counts(audit_rows),
            "attributed_omitted_model_calls": summary["attributed_omitted_model_calls"],
            "attributed_omitted_tool_actions": summary["attributed_omitted_tool_actions"],
            "decisions": audit_rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        write("artifact_hashes.json", {p.relative_to(output).as_posix(): sha(p) for p in output.rglob("*") if p.is_file()})
        secret = ""
        os.environ.pop("DEEPSEEK_API_KEY", None)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    try:
        result = run((WORKSPACE / args.config).resolve(), Path(args.output))
    except Exception as exc:
        print(json.dumps({"status": "blocked", "error_type": type(exc).__name__}))
        return 2
    print(json.dumps({k: result.get(k) for k in ("status", "patch_ready", "candidate_bytes", "agent_model_calls", "evaluation", "error_type")}, ensure_ascii=False))
    return 0 if result.get("status") == "resolved" else 2


if __name__ == "__main__":
    raise SystemExit(main())
