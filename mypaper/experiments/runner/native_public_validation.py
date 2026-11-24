"""原生路径公开复现适配：复用公共验证语义，隐藏测试不参与发现或判断。"""
from __future__ import annotations
from dataclasses import asdict
import hashlib
from pathlib import Path
import uuid
import ast
import shlex
import re
import json
import math
import tempfile


REPRODUCTION_PATH = "/tmp/p8_public_reproduction.py"

# 只允许写模式的临时文件打开；读模式必须指向明确的仓库外绝对路径。
TEMP_PATH_PREFIXES = ("/tmp/", "/var/tmp/", "/dev/shm/", tempfile.gettempdir().rstrip("/") + "/")

# 公开复现基线的缺陷信号判定。
#
# 缺陷在基线上不一定表现为断言失败：很多真实缺陷直接抛出异常（例如 SQL 语法
# 错误、类型错误），此时 unittest 记为 ERROR。该 ERROR 仍然是被验证缺陷的
# 真实表现，不能因为「不是 AssertionError」就判定脚本无效。但环境级错误
# （缺模块、配置错误、注册表未就绪）不是缺陷表现，必须 fail-closed。
_PRODUCT_FRAME_MARKER = "/testbed/"
_ENVIRONMENT_ERROR_MARKERS = (
    "ModuleNotFoundError", "ImportError", "No module named", "ImproperlyConfigured",
    "AppRegistryNotReady", "django.core.exceptions.ImproperlyConfigured",
)


def unittest_sections(log: str) -> dict[str, str]:
    """把 unittest 输出拆成 ``ERROR:`` / ``FAIL:`` 段落。

    只做结构切分，不做语义判断；段落文本供缺陷信号归因使用。
    """
    sections: dict[str, str] = {}
    key = None
    buffer: list[str] = []
    for line in (log or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("ERROR: ") or stripped.startswith("FAIL: "):
            if key is not None:
                sections[key] = "\n".join(buffer)
            kind = "ERROR" if stripped.startswith("ERROR: ") else "FAIL"
            key = "{}:{}".format(kind, stripped.split(":", 1)[1].strip())
            buffer = [stripped]
            continue
        if key is None:
            continue
        if stripped.startswith("Ran ") and " test" in stripped:
            sections[key] = "\n".join(buffer)
            key = None
            buffer = []
            continue
        buffer.append(line)
    if key is not None:
        sections[key] = "\n".join(buffer)
    return sections


def error_is_product_origin(text: str) -> bool:
    """判断 ERROR 段落是否由产品代码触发（而非环境/导入/配置问题）。"""
    if not text:
        return False
    if any(marker in text for marker in _ENVIRONMENT_ERROR_MARKERS):
        return False
    return _PRODUCT_FRAME_MARKER in text


def classify_public_baseline(*, results: dict, log: str, reasons, exit_code: int,
                             source_unchanged: bool, script_unchanged: bool) -> dict:
    """判定公开复现基线是否构成合格的缺陷复现。

    合格条件（全部满足才合格）：

    1. 基线执行本身有效：无采集层理由码，且进程以失败码 1 结束；
    2. 基线期间受测源码与脚本字节均未改变；
    3. 至少一条缺陷信号（``FAILED`` 或产品代码引发的 ``ERROR``）；
    4. 至少一条 ``PASSED``，证明脚本同时固定了已有正确行为；
    5. 不含 ``UNKNOWN`` / ``SKIPPED`` 等未判定状态。

    返回显式拒绝码，供采集层记录失败原因；不把不合格原因折叠成单一布尔值。
    """
    parent = {key: value for key, value in (results or {}).items() if "#subtest:" not in key}
    values = list(parent.values())
    codes: list[str] = []
    if reasons:
        codes.append("baseline_execution_invalid")
    if exit_code != 1:
        codes.append("baseline_exit_code_not_failure")
    if not source_unchanged:
        codes.append("baseline_source_changed")
    if not script_unchanged:
        codes.append("baseline_script_changed")
    sections = unittest_sections(log)
    error_origins = {}
    for key, text in sections.items():
        if not key.startswith("ERROR:"):
            continue
        origin = error_is_product_origin(text)
        error_origins[key.split(":", 1)[1]] = "product_origin" if origin else "environment_or_unknown"
        if not origin:
            codes.append("baseline_error_not_product_origin")
    if not any(value in {"FAILED", "ERROR"} for value in values):
        codes.append("baseline_no_defect_signal")
    if "PASSED" not in values:
        codes.append("baseline_no_passing_assertion")
    if any(value in {"UNKNOWN", "SKIPPED", "XPASS", "XFAIL"} for value in values):
        codes.append("baseline_unsupported_status")
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return {"qualified": not codes, "reason_codes": codes, "status_counts": counts,
            "defect_signal": counts.get("FAILED", 0) + counts.get("ERROR", 0),
            "error_origins": error_origins}


class PublicReproductionStagnation(RuntimeError):
    """辅助生成在无进展状态下提前终止；不伪造脚本，也不伪装成提交失败。"""


class RepeatedObservationGuard:
    """仅提示已经实际发生的无进展重复；不伪造工具输出或省略调用。"""
    def __init__(self, repeat_limit):
        if repeat_limit < 2:
            raise ValueError("repeat_limit_must_be_at_least_two")
        self.repeat_limit = repeat_limit
        self.signature = None
        self.count = 0
        self.consecutive_notices = 0

    def observe(self, command, result, source_hash):
        observation = {key: result.get(key) for key in ("output", "returncode", "exception_info")}
        signature = canonical_sha({"command": command, "result": observation, "source_hash": source_hash})
        self.count = self.count + 1 if signature == self.signature else 1
        self.signature = signature
        if self.count == 1:
            self.consecutive_notices = 0
        elif self.count % self.repeat_limit == 0:
            self.consecutive_notices += 1
            return {"command": command, "repetitions": self.count, "source_hash": source_hash,
                    "observation_sha256": signature,
                    "consecutive_notices": self.consecutive_notices}
        return None


def overrides_reported_default(tree, issue_text):
    """拒绝在全局初始化中把待验证的默认配置固定成旧值；不依赖任务编号。"""
    if not re.search(r"\bdefault\b", issue_text, re.I):
        return False
    targets = set(re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", issue_text))
    functions = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    pending = [node for node in tree.body if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    visited = set()
    while pending:
        node = pending.pop()
        for part in ast.walk(node):
            if isinstance(part, ast.Call):
                if any(keyword.arg in targets for keyword in part.keywords):
                    return True
                if isinstance(part.func, ast.Name) and part.func.id in functions and part.func.id not in visited:
                    visited.add(part.func.id)
                    pending.append(functions[part.func.id])
            if isinstance(part, (ast.Assign, ast.AnnAssign)):
                assigned = part.targets if isinstance(part, ast.Assign) else [part.target]
                if any((target.id if isinstance(target, ast.Name) else target.attr
                        if isinstance(target, ast.Attribute) else None) in targets for target in assigned):
                    return True
    return False


def reproduction_agent_settings(agent_settings, runtime, output_path):
    """保留上游系统模板和原生工具协议，辅助任务只渲染测试编写说明。"""
    return dict(agent_settings, instance_template="{{task}}",
        step_limit=runtime.get("reproduction_step_limit", 20),
        cost_limit=min(.5, runtime["cost_limit"]),
        wall_time_limit_seconds=min(240, runtime["wall_time_limit_seconds"]), output_path=output_path)


def reproduction_sha256(container, target=REPRODUCTION_PATH):
    response = container.exec("sha256sum -- " + shlex.quote(target), timeout=30)
    digest = response.stdout.split()[0] if response.stdout.split() else ""
    return digest if response.exit_code == 0 and re.fullmatch(r"[0-9a-f]{64}", digest) else None


def install_public_reproduction(artifact, container):
    """只跨容器传递已经资格验证的脚本字节，不传递辅助工作区。"""
    response = container.exec("cat > " + shlex.quote(REPRODUCTION_PATH), timeout=30,
                              stdin_data=artifact["source"].encode("utf-8"))
    if response.exit_code or reproduction_sha256(container) != artifact["source_sha256"]:
        raise RuntimeError("public_reproduction_transfer_integrity_failed")

from experiments.runner.docker_env import Container
from experiments.runner.native_assets import materialize_shallow_base
from experiments.runner.structured_tests import run_structured_tests, canonical_sha, parse_structured_run
from experiments.runner.public_verification import (
    build_public_verification_plan, PublicBaseline, TestResultSet, compare_public_results,
)


def load_shared_public_reproduction(reference, *, audit_root, task_id, base_commit, image_id, issue_text,
                                    expected_import_root):
    """读取两臂之前封存的公开输入；不读取任何 B4 修复或模型轨迹。"""
    directory = Path(reference["path"]).resolve()
    if not directory.is_relative_to(audit_root.resolve()):
        raise ValueError("shared_public_fixture_outside_audit_root")
    manifest_path = directory / "artifact_hashes.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError("shared_public_fixture_manifest_changed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    def read(name):
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest.get(name):
            raise ValueError("shared_public_fixture_bytes_changed:" + name)
        return raw.decode("utf-8")
    result = json.loads(read("result.json"))
    task = json.loads(read("agent_task.json"))
    summary = json.loads(read("session_summary.json"))
    if (result["task_id"] != task_id or task["base_commit"] != base_commit or result["image_id"] != image_id
            or result.get("operation") != "public_reproduction" or result.get("agent_runtime_sealed") is not True):
        raise ValueError("shared_public_fixture_identity_invalid")
    cost = summary.get("estimated_model_cost_usd")
    if (not isinstance(cost, (int, float)) or isinstance(cost, bool) or not math.isfinite(cost) or cost < 0
            or summary["model_requests"] != summary["model_responses"]):
        raise ValueError("shared_public_fixture_cost_unknown")
    allocation = {"reference": reference, "physical_model_cost_usd": cost, "allocated_model_cost_usd": cost / 2,
                  "physical_model_calls": summary["model_requests"], "physical_wall_seconds": result["wall_seconds"],
                  "qualified": result.get("public_reproduction_qualified") is True,
                  "cost_allocation": "equal_half_to_each_of_two_arms"}
    if not allocation["qualified"]:
        return None, allocation
    source = read("public_reproduction.py")
    source_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    baseline_log = read("public_reproduction_baseline.log")
    baseline = parse_structured_run(read("public_reproduction_baseline.ndjson"), exit_code=1, log=baseline_log)
    # 复现脚本资格判定必须与生成阶段使用同一套规则，否则两臂会看到不同的资格结论。
    classification = classify_public_baseline(
        results=baseline.results, log=baseline.log, reasons=baseline.reasons, exit_code=baseline.exit_code,
        source_unchanged=True, script_unchanged=source_sha == result.get("public_reproduction_sha256"))
    if (source_sha != result["public_reproduction_sha256"] or not classification["qualified"]
            or not validate_reproduction_source(source, expected_import_root, issue_text)):
        raise ValueError("shared_public_fixture_qualification_invalid")
    return {"source": source, "source_sha256": source_sha, "baseline": baseline,
            "argv": ["python", REPRODUCTION_PATH], "baseline_classification": classification}, allocation


def compare_public_runs(baseline, candidate, *, command, base_commit, environment_sha256, reproduction_sha256):
    """原始代码实际失败、当前候选完整通过，才可能产生判别性信号。"""
    if not re.fullmatch(r"[0-9a-f]{64}", reproduction_sha256):
        return {"admitted": False, "reason_codes": ["public_reproduction_identity_missing"]}
    if baseline.reasons or candidate.reasons or baseline.inventory_sha256 != candidate.inventory_sha256:
        return {"admitted": False, "reason_codes": ["public_identity_or_inventory_invalid"]}
    source = Path(__file__).with_name("public_result_sink.py")
    sink_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    plan = build_public_verification_plan(
        {"public_command": list(command), "parser_ref": "sink_ndjson@"+sink_sha},
        {"environment_sha256": environment_sha256, "source_sha256": canonical_sha({
            "base_commit": base_commit, "public_reproduction_sha256": reproduction_sha256})},
        {"expected_test_ids": sorted(baseline.results), "scope": "package:/testbed/public"},
        identity_source="structured_sink", result_sink_sha256=sink_sha,
        signal_mode="baseline_failure_required", duplicate_policy="reject")
    def view(run):
        return TestResultSet(results=run.results, duplicates=tuple(run.duplicates), conflicts=tuple(run.conflicts),
            occurrences={key: 1 for key in run.results}, reported_tests_run=run.reported_tests_run,
            identity_source="structured_sink", reason_codes=tuple(run.reasons))
    public_baseline = PublicBaseline(plan=plan, result_set=view(baseline),
        public_f2p=tuple(key for key, value in baseline.results.items() if value in {"FAILED", "ERROR"}),
        public_p2p=tuple(key for key, value in baseline.results.items() if value == "PASSED"),
        signal_mode="baseline_failure_required")
    delta = compare_public_results(public_baseline, view(candidate))
    admitted = bool(candidate.exit_code == 0 and delta.coverage_complete and delta.has_discriminating_change
                    and delta.guard_status == "passed")
    return {"admitted": admitted, "reason_codes": list(delta.reason_codes), "plan": asdict(plan),
            "delta": asdict(delta), "baseline_inventory_sha256": baseline.inventory_sha256,
            "public_reproduction_sha256": reproduction_sha256}


def collect_public_baseline(*, image_ref, image_digest, base_commit, argv, timeout):
    """在同一 Agent 基础镜像的新容器执行公开套件；没有 evaluator/test_patch 输入。"""
    container = Container.start(image_ref=image_ref, image_digest=image_digest,
                                name="p8-public-base-" + uuid.uuid4().hex[:12])
    try:
        materialize_shallow_base(container, base_commit)
        return run_structured_tests(container, list(argv), phase="public_baseline", timeout=timeout)
    finally:
        container.remove()


def _open_mode(node) -> str:
    """取得 ``open`` 的打开模式；无法静态确定时按最严格的读模式处理。"""
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
        return node.args[1].value
    for keyword in node.keywords:
        if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
            return keyword.value.value
    return "r"


def _outside_repository_absolute(value: str) -> bool:
    return value.startswith(TEMP_PATH_PREFIXES)


def reproduction_source_rejection_codes(source: str, expected_import_root: str | None = None,
                                        issue_text: str = "") -> list[str]:
    """给出公开复现脚本的明确拒绝码；空列表表示通过行为复现资格检查。

    拒绝码取值：``syntax_error``、``missing_unittest_class``、``insufficient_assertions``、
    ``missing_main_entry``、``wrong_import_root``、``overrides_reported_default``、
    ``forbidden_dynamic_execution``、``forbidden_source_introspection``、
    ``forbidden_process_control``、``repo_source_read``。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ["syntax_error"]
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    names = [node.func.id if isinstance(node.func, ast.Name) else node.func.attr
             if isinstance(node.func, ast.Attribute) else "" for node in calls]
    assertions = [name for name in names if name.startswith("assert")]
    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    imports = {node.module.split(".")[0] for node in ast.walk(tree)
               if isinstance(node, ast.ImportFrom) and node.module}
    imports.update(alias.name.split(".")[0] for node in ast.walk(tree)
                   if isinstance(node, ast.Import) for alias in node.names)
    codes: list[str] = []
    if any(name in {"exec", "eval", "compile"} for name in names):
        codes.append("forbidden_dynamic_execution")
    if any(name in {"read_text", "read_bytes", "getsource"} for name in names):
        codes.append("forbidden_source_introspection")
    if any(name in {"system", "popen"} for name in names) or "subprocess" in imports:
        codes.append("forbidden_process_control")
    for node in calls:
        if not (isinstance(node.func, ast.Name) and node.func.id == "open"):
            continue
        mode = _open_mode(node)
        if "r" in mode:
            target = node.args[0] if node.args else None
            if isinstance(target, ast.Constant) and isinstance(target.value, str) \
                    and _outside_repository_absolute(target.value):
                continue
            codes.append("repo_source_read")
    if not classes:
        codes.append("missing_unittest_class")
    if len(assertions) < 2:
        codes.append("insufficient_assertions")
    if "main" not in names:
        codes.append("missing_main_entry")
    if expected_import_root is not None and expected_import_root not in imports:
        codes.append("wrong_import_root")
    if overrides_reported_default(tree, issue_text):
        codes.append("overrides_reported_default")
    return codes


def validate_reproduction_source(source: str, expected_import_root: str | None = None, issue_text: str = "") -> bool:
    """只接受含行为断言的原生 unittest，拒绝源码文本匹配型伪复现。"""
    return not reproduction_source_rejection_codes(source, expected_import_root, issue_text)


def generate_public_reproduction(*, agent, container, issue_text, output_dir, timeout, emit,
                                base_commit, expected_import_root=None):
    """仅用原生 Agent 编写独立公开复现；不能更改任何受测源码。"""
    target = REPRODUCTION_PATH
    task = (
        "Create a standalone public unittest reproduction for the issue below. This is a test-authoring task, "
        "not a source-code repair task. Read the repository at its current base commit; do NOT modify any "
        "tracked or untracked repository file. Write ONLY /tmp/p8_public_reproduction.py. "
        "Use unittest.TestCase and unittest.main(), behavioural assertions against the public repository APIs, "
        "and at least two tests: one showing the reported defect, and one related existing invariant that "
        "already passes. Use temporary or in-memory resources outside the repository. "
        "Use only dependencies already installed in the container. "
        "Exercise the actual installed defaults. Do not globally override a setting whose default is the "
        "subject of this issue, including in settings.configure() or a setup helper. "
        "Explicit-configuration invariants must be isolated inside their own tests. "
        "Avoid reading source text, checking source strings, inspecting source, shell commands, "
        "version checks, network requests, or implementing a repaired API in the test. "
        "STRICTLY NEVER call eval(), exec(), compile(), or subprocess — assert directly on return values "
        "or serialized strings. Include at least TWO self.assert* calls (one failing on the bug, one passing invariant). "
        "Keep reconnaissance brief and write and submit /tmp/p8_public_reproduction.py within your first 5-8 steps. "
        "Run the script with the testbed Python and confirm the issue is reproduced there: an assertion "
        "failure or an error raised by the product code are both acceptable, an import or configuration "
        "error is not. Do not weaken the reproduction to force one specific failure type. "
        "Finish using the normal submission tool protocol, "
        "using this exact bash command: echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && "
        "cat /tmp/p8_public_reproduction.py . Do not create or submit a git patch. "
        "Each response must include at least one native bash tool call.\n\nPUBLIC ISSUE:\n" + issue_text)
    before = container.worktree_hash()
    try:
        outcome = agent.run(task)
    except PublicReproductionStagnation as exc:
        emit("public_reproduction_rejected", {"reason": "auxiliary_stagnation_abort",
            "detail": str(exc), "script_present": False})
        return None
    unchanged = before == container.worktree_hash()
    response = container.exec("cat " + shlex.quote(target), timeout=min(timeout, 30))
    source = response.stdout
    if not unchanged:
        restored = materialize_shallow_base(container, base_commit)
        emit("public_reproduction_rejected", {"reason": "reproduction_agent_modified_repository",
            "restored_base_identity": restored})
        return None
    if outcome.get("exit_status") != "Submitted" or response.exit_code:
        emit("public_reproduction_rejected", {"reason": "native_submission_invalid",
            "reason_codes": ["native_submission_invalid"], "exit_status": outcome.get("exit_status"),
            "script_present": response.exit_code == 0})
        return None
    reason_codes = reproduction_source_rejection_codes(source, expected_import_root, issue_text)
    if reason_codes:
        emit("public_reproduction_rejected", {"reason": "script_rejected",
            "reason_codes": reason_codes, "script_present": True,
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()})
        return None
    source_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if reproduction_sha256(container) != source_sha:
        emit("public_reproduction_rejected", {"reason": "public_reproduction_source_identity_invalid"})
        return None
    # Validate real identities and baseline defect signal before the repair agent starts.
    baseline = run_structured_tests(container, ["python", target], phase="public_baseline", timeout=timeout)
    parent_results = {key: value for key, value in baseline.results.items() if "#subtest:" not in key}
    classification = classify_public_baseline(
        results=baseline.results, log=baseline.log, reasons=baseline.reasons, exit_code=baseline.exit_code,
        source_unchanged=before == container.worktree_hash(),
        script_unchanged=reproduction_sha256(container) == source_sha)
    qualified = bool(classification["qualified"])
    output_dir.joinpath("public_reproduction.py").write_bytes(source.encode())
    output_dir.joinpath("public_reproduction_baseline.ndjson").write_bytes(baseline.raw.encode())
    output_dir.joinpath("public_reproduction_baseline.log").write_bytes(baseline.log.encode())
    emit("public_reproduction_baseline", {"qualified": qualified,
        "reason_codes": classification["reason_codes"],
        "status_counts": classification["status_counts"],
        "defect_signal": classification["defect_signal"],
        "error_origins": classification["error_origins"],
        "source_sha256": source_sha,
        "inventory_sha256": baseline.inventory_sha256, "results": baseline.results})
    if not qualified:
        emit("public_reproduction_rejected", {"reason": "public_baseline_not_qualified",
            "reason_codes": classification["reason_codes"], "script_present": True,
            "status_counts": classification["status_counts"], "error_origins": classification["error_origins"]})
        return None
    return {"source": source, "source_sha256": source_sha,
            "baseline": baseline, "argv": ["python", target],
            "baseline_classification": classification}


def verify_public_reproduction(*, artifact, container, base_commit, environment_sha256, timeout, output_dir, emit):
    if (hashlib.sha256(artifact["source"].encode("utf-8")).hexdigest() != artifact["source_sha256"]
            or reproduction_sha256(container) != artifact["source_sha256"]):
        comparison = {"admitted": False, "reason_codes": ["public_reproduction_bytes_changed"], "_candidate_run": None}
        emit("public_reproduction_candidate", {key: value for key, value in comparison.items() if not key.startswith("_")})
        return comparison
    before = container.worktree_hash()
    candidate = run_structured_tests(container, artifact["argv"], phase="public_candidate", timeout=timeout)
    after = container.worktree_hash()
    comparison = compare_public_runs(artifact["baseline"], candidate, command=artifact["argv"],
        base_commit=base_commit, environment_sha256=environment_sha256,
        reproduction_sha256=artifact["source_sha256"])
    if reproduction_sha256(container) != artifact["source_sha256"]:
        comparison["admitted"] = False
        comparison["reason_codes"].append("public_reproduction_bytes_changed")
    if before != after:
        comparison["admitted"] = False
        comparison["reason_codes"].append("public_reproduction_changed_source")
    output_dir.joinpath("public_reproduction_candidate.ndjson").write_bytes(candidate.raw.encode())
    output_dir.joinpath("public_reproduction_candidate.log").write_bytes(candidate.log.encode())
    emit("public_reproduction_candidate", {"admitted": comparison["admitted"],
        "results": candidate.results, "reason_codes": comparison["reason_codes"], "h_patch": before})
    comparison["_candidate_run"] = candidate
    return comparison
