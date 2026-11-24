"""隔离评测器：``Y``（任务是否修复）的唯一合法来源。

隔离的物理保证
--------------
本模块是**唯一**能读到 test patch 与 F2P/P2P 清单的代码路径。隔离不靠
「约定不许看」，而靠**镜像层的事实**：

* Agent 侧容器跑**基础镜像**（不含 test patch）；
* 评测侧容器跑**派生镜像**（基础镜像 + test patch 烘焙层），
  其镜像 ID 必然不同于基础镜像的 digest。

因此 ``DQ-GATE-EVAL-001`` 要求的「评测镜像 digest ≠ Agent 侧 digest」
不是声明出来的，而是镜像层的直接后果。

评测顺序
--------
1. **封印**：Agent 侧容器在补丁导出后立即销毁，其运行时文件系统视图
   不再存在；封印标记的哈希写入 verdict；
2. **构建派生镜像**：``FROM 基础镜像@digest`` + 烘焙 test patch；
3. **应用模型补丁**：在派生镜像的容器里 ``git apply -p1``；
4. **跑测试**：用官方 ``eval_script`` 抽出的测试命令；
5. **判定**：F2P 全通过且 P2P 无回归 → ``resolved=1``。

与官方 harness 的两处刻意差异
------------------------------
差异一：**模型补丁在 test patch 之后应用**。官方 harness 先应用模型补丁、
再 ``git checkout`` 重置测试文件，等于**静默丢弃**模型对测试文件的修改。
本项目选择「模型补丁与已烘焙的 test patch 冲突即判定失败」：
让违规显式失败，比静默丢弃更可审计。

差异二：**不执行 ``pip install -e .``**。评测容器 ``--network none``，
而基础镜像已预装好依赖，重装既无必要又要求联网。若模型改了
``setup.py``，本项目同样判失败（依赖变更不在本任务允许范围内）。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import shlex
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from experiments.runner.docker_env import Container, CommandResult
from src.evaluation_adapter import EvaluationOutcome

#: Django ``unittest`` 详细输出的行格式：
#: ``test_method (module.Class) ... ok``
_DJANGO_LINE_RE = re.compile(
    r"^(?P<name>\S+ \([^)]+\))\s+\.\.\.\s+(?P<status>.+?)\s*$")

# Some Django doctest-derived tests are rendered by unittest as a description
# without the usual ``method (module.Class)`` suffix. Their IDs can still be
# matched exactly against the evaluator-only F2P/P2P manifest. Recognized
# result tokens also let us retain unexpected rows so qualification can fail
# closed instead of silently dropping them.
_DJANGO_FALLBACK_LINE_RE = re.compile(
    r"^(?P<name>.+?)\s+\.\.\.\s+(?P<status>.*?)\s*$")
_DJANGO_RESULT_TOKENS = (
    "ok", "FAIL", "ERROR", "skipped", "expected failure",
    "unexpected success",
)

#: Django 结尾的 ``Ran N tests`` 行。
_RAN_RE = re.compile(r"^Ran\s+(?P<n>\d+)\s+tests?\b", re.MULTILINE)

#: 明确的「环境坏了」信号。出现即判定基础设施无效。
_ENV_ERROR_MARKERS = (
    "ModuleNotFoundError",
    "No module named",
    "ImportError",
    "command not found",
    "Permission denied",
    "cannot open shared object file",
    "Killed",
)


class EvaluatorError(RuntimeError):
    """评测流程失败。"""


@dataclass
class EvaluatorImage:
    """派生评测镜像的标识。"""

    tag: str
    image_id: str
    base_image_ref: str
    base_digest: str
    dockerfile: str
    test_patch_sha256: str
    base_commit: str = ""
    build_log_tail: str = ""
    built_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "image_id": self.image_id,
            "base_image_ref": self.base_image_ref,
            "base_digest": self.base_digest,
            "dockerfile": self.dockerfile,
            "test_patch_sha256": self.test_patch_sha256,
            "base_commit": self.base_commit,
            "build_log_tail": self.build_log_tail,
            "built_at": self.built_at,
        }


@dataclass
class EvaluationResult:
    """一次评测的原始产出（尚未套用隔离断言）。"""

    outcome: EvaluationOutcome
    test_output: str = ""
    parsed_tests: dict[str, str] = field(default_factory=dict)
    infrastructure_valid: bool = True
    infra_reason: str = ""
    evaluator_image: dict[str, Any] = field(default_factory=dict)
    structured_run: Any = None
    classification: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 日志解析
# ---------------------------------------------------------------------------

def _django_result_match(
    line: str, expected_test_ids: set[str] | frozenset[str]
) -> re.Match[str] | None:
    match = _DJANGO_LINE_RE.match(line)
    if match is not None:
        return match
    match = _DJANGO_FALLBACK_LINE_RE.match(line)
    if match is None:
        return None
    status = match.group("status").strip()
    if match.group("name") in expected_test_ids or any(
        status == token or status.startswith(token + " ")
        for token in _DJANGO_RESULT_TOKENS
    ):
        return match
    return None


def parse_django_log(
    log: str, expected_test_ids: Sequence[str] = ()
) -> dict[str, str]:
    """解析 Django 详细输出，返回 ``测试名 -> 状态``。

    状态取值与 SWE-bench 的 ``parse_log_django`` 对齐：
    ``PASSED`` / ``FAILED`` / ``SKIPPED`` / ``XFAIL`` / ``XPASS``。

    未能识别的状态一律记 ``FAILED``：把未知当通过，是本项目最危险的
    解析错误 —— 它会直接伪造 ``Y=1``。
    """
    out: dict[str, str] = {}
    expected = set(expected_test_ids)
    for raw in (log or "").splitlines():
        line = raw.strip()
        if not line or line.startswith(("FAIL:", "ERROR:")):
            continue
        match = _django_result_match(line, expected)
        if match is None:
            continue
        name = match.group("name")
        status = match.group("status").strip()
        if status == "ok":
            out[name] = "PASSED"
        elif status in ("FAIL", "ERROR"):
            out[name] = "FAILED"
        elif status.startswith("skipped"):
            out[name] = "SKIPPED"
        elif status.startswith("expected failure"):
            out[name] = "XFAIL"
        elif status.startswith("unexpected success"):
            out[name] = "XPASS"
        else:
            out[name] = "FAILED"
    return out


def _duplicate_test_names(
    log: str, expected_test_ids: Sequence[str] = ()
) -> set[str]:
    """返回本次日志中重复出现的测试名；重复结果不具备唯一解释。"""
    seen: set[str] = set()
    duplicates: set[str] = set()
    expected = set(expected_test_ids)
    for raw in (log or "").splitlines():
        match = _django_result_match(raw.strip(), expected)
        if match is None:
            continue
        name = match.group("name")
        if name in seen:
            duplicates.add(name)
        seen.add(name)
    return duplicates


def classify_infrastructure(log: str, exit_code: int, timed_out: bool) -> tuple[bool, str]:
    """判定本次测试运行是否反映「环境健康」。

    规则：**收集数为 0、运行器没启动、或出现环境级错误**时，
    基础设施无效。无效时 ``resolved`` 必为 0 —— 环境坏了不是算法失败，
    混进分母会让修复率被环境问题污染。
    """
    if timed_out:
        return False, "测试运行超时"
    if exit_code in (125, 126, 127):
        return False, "测试进程未能启动（exit={}）".format(exit_code)
    ran = _RAN_RE.search(log or "")
    if ran is None:
        return False, "输出中没有 unittest 摘要行（测试进程未正常结束）"
    collected = int(ran.group("n"))
    if collected <= 0:
        return False, "测试收集数为 0（R05）"
    for marker in _ENV_ERROR_MARKERS:
        if marker in (log or ""):
            return False, "检测到环境级错误：{}".format(marker)
    return True, ""


# ---------------------------------------------------------------------------
# 派生镜像构建
# ---------------------------------------------------------------------------

_DOCKERFILE_TEMPLATE = """\
# 评测派生镜像（由 experiments/runner/evaluator.py 生成）
# 基础镜像来自合同 images[].digest，test patch 由构建上下文提供。
FROM {base_image}
{materialize_source}
COPY test_patch.diff /tmp/mypaper_test_patch.diff
RUN cd /testbed \\
    && git config --global --add safe.directory /testbed \\
    && git apply -v /tmp/mypaper_test_patch.diff \\
    && rm -f /tmp/mypaper_test_patch.diff
ENV LC_ALL=C.UTF-8 LANG=C.UTF-8 TZ=UTC PYTHONHASHSEED=0
"""


def build_evaluator_image(
    *,
    base_image_ref: str,
    base_digest: str,
    test_patch: str,
    tag: str,
    base_commit: str = "",
    timeout: int = 900,
) -> EvaluatorImage:
    """构建「基础镜像 + test patch」的派生镜像。

    构建上下文建在**临时目录**并在构建后删除：test patch 是隐藏测试，
    不应留在磁盘上、更不应进 RUN bundle。bundle 里只记录补丁的
    SHA-256 与 Dockerfile 文本。
    """
    context = Path(tempfile.mkdtemp(prefix="mypaper-eval-ctx-"))
    try:
        patch_path = context / "test_patch.diff"
        # Hidden test patches are line-sensitive. ``Path.write_text`` uses
        # the host platform's default newline translation, so on Windows it
        # silently converts the upstream LF diff to CRLF and ``git apply``
        # rejects otherwise-valid context lines. Preserve the exact UTF-8
        # bytes used for the recorded patch hash.
        patch_path.write_bytes(test_patch.encode("utf-8"))
        if base_commit and not re.fullmatch(r"[0-9a-f]{40}", base_commit):
            raise EvaluatorError("base_commit must be a full lowercase SHA-1")
        materialize_source = ""
        if base_commit:
            materialize_source = (
                "RUN git config --global --add safe.directory /testbed \\\n"
                "    && git init -q /tmp/base-snapshot \\\n"
                "    && git -C /tmp/base-snapshot -c protocol.file.allow=always fetch --depth=1 /testbed {} \\\n"
                "    && git -C /tmp/base-snapshot checkout --detach -q FETCH_HEAD \\\n"
                "    && rm -rf /testbed \\\n"
                "    && mv /tmp/base-snapshot /testbed"
            ).format(base_commit)
        dockerfile = _DOCKERFILE_TEMPLATE.format(
            base_image=base_image_ref, materialize_source=materialize_source)
        (context / "Dockerfile").write_text(dockerfile, encoding="utf-8")

        started = time.time()
        build_env = dict(os.environ)
        build_env["DOCKER_BUILDKIT"] = "0"
        proc = subprocess.run(
            ["docker", "build", "--network=none", "--pull=false", "-t", tag, "."],
            cwd=context, capture_output=True, text=True, timeout=timeout, env=build_env,
        )
        log = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            raise EvaluatorError(
                "派生镜像构建失败（exit={}）；构建日志已隔离，未写入隐藏测试内容。"
                .format(proc.returncode))
        image_id = _image_id(tag)
        if not image_id:
            raise EvaluatorError("构建成功但读不到镜像 ID：{}".format(tag))
        from datetime import datetime, timezone

        return EvaluatorImage(
            tag=tag,
            image_id=image_id,
            base_image_ref=base_image_ref,
            base_digest=base_digest,
            dockerfile=dockerfile,
            test_patch_sha256=hashlib.sha256(
                test_patch.encode("utf-8")).hexdigest(),
            base_commit=base_commit,
            build_log_tail=log[-2000:],
            built_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
    finally:
        shutil.rmtree(context, ignore_errors=True)


def _image_id(tag: str) -> str:
    """取本地镜像 ID（``sha256:...``）。"""
    proc = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
        capture_output=True, text=True)
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def remove_image(tag: str) -> None:
    """删除派生镜像（评测结束后回收磁盘）。"""
    subprocess.run(["docker", "image", "rm", "-f", tag],
                   capture_output=True, text=True)


# ---------------------------------------------------------------------------
# 评测
# ---------------------------------------------------------------------------

_LOCALE_PRELUDE = (
    "if locale -a 2>/dev/null | grep -qi 'en_US.utf8'; then "
    "export LANG=en_US.UTF-8 LANGUAGE=en_US:en LC_ALL=en_US.UTF-8; "
    "else export LANG=C.UTF-8 LC_ALL=C.UTF-8; fi; "
)


def run_evaluation(
    *,
    evaluator_image: EvaluatorImage,
    test_command: str,
    model_patch: str,
    fail_to_pass: Sequence[str],
    pass_to_pass: Sequence[str],
    instance_id: str,
    run_id: str,
    base_commit: str = "",
    timeout: int = 2400,
    container_name: str = "",
    require_candidate: bool = False,
    structured: bool = False,
    baseline_run: Any = None,
) -> EvaluationResult:
    """在派生镜像的容器里跑一次评测。"""
    if require_candidate and not model_patch.strip():
        raise EvaluatorError("NOT_EVALUATED_NO_CANDIDATE")
    name = container_name or "mypaper-eval-{}".format(
        hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:10] + "-" + uuid.uuid4().hex[:8])
    container = Container.start(
        image_ref=evaluator_image.tag,
        image_digest=evaluator_image.image_id,
        name=name,
    )
    try:
        if base_commit:
            source = container.exec(
                "cd /testbed && git rev-parse HEAD && "
                "git rev-parse --is-shallow-repository && "
                "git log --all --format=%H | wc -l",
                timeout=60,
            )
            source_lines = source.stdout.splitlines()
            if (source.exit_code != 0 or len(source_lines) < 3
                    or source_lines[0].strip() != base_commit
                    or source_lines[1].strip() != "true"
                    or source_lines[2].strip() != "1"):
                raise EvaluatorError(
                    "评测容器未能证明处于锁定的浅层 base_commit 源码"
                )
        applied = True
        apply_note = ""
        if model_patch.strip():
            apply_result = container.apply_patch(model_patch, timeout=180)
            applied = apply_result.exit_code == 0
            apply_note = apply_result.truncated(600)
        if structured:
            from experiments.runner.structured_tests import run_structured_tests, classify_test_execution
            run = run_structured_tests(container, shlex.split(test_command), phase="evaluation", timeout=timeout)
            if not applied:
                run.reasons.append("PATCH_APPLICATION_FAILED")
            judged = classify_test_execution(list(fail_to_pass), list(pass_to_pass), run, baseline_run)
            f2p, p2p = judged["f2p"], judged["p2p"]
            infra_ok = bool(judged["execution_valid"] and run.reported_tests_run and applied)
            outcome = EvaluationOutcome(
                task_id=instance_id, run_id=run_id, base_commit=base_commit,
                resolved=judged["resolved"], fail_to_pass=tuple(f2p), pass_to_pass=tuple(p2p),
                resolved_tests=tuple(key for key in f2p if run.results.get(key) == "PASSED"),
                passed_tests=tuple(key for key in f2p + p2p if run.results.get(key) == "PASSED"),
                regressed_tests=tuple(key for key in p2p if run.results.get(key) != "PASSED"),
                evaluator_image_digest=evaluator_image.image_id, evaluated_at=_utc_now(),
                evaluator_version="mypaper-evaluator/2.0-structured", infrastructure_valid=infra_ok,
                patch_applied=applied, patch_sha256=hashlib.sha256(model_patch.encode()).hexdigest(),
                expected_missing=tuple(judged["missing"]), expected_skipped=tuple(judged["skipped"]),
                duplicate_output=tuple(run.duplicates), execution_valid=judged["execution_valid"],
                identity_valid=judged["identity_valid"], reason_codes=tuple(judged["reason_codes"]),
                observed_count=judged["observed_count"], extra_results=judged["extras"],
                inventory_sha256=judged["inventory_sha256"], repair_status=judged["repair_status"],
                notes="structured canonical IDs; baseline_qualified={}".format(judged["baseline_qualified"]))
            return EvaluationResult(outcome=outcome, test_output=run.log, parsed_tests=run.results,
                infrastructure_valid=infra_ok, infra_reason=";".join(run.reasons),
                evaluator_image=evaluator_image.to_dict(), structured_run=run, classification=judged)
        command = (
            "cd /testbed && "
            "git config --global --add safe.directory /testbed; "
            + _LOCALE_PRELUDE
            + "{cmd}"
        ).format(cmd=test_command)
        result = container.exec(command, timeout=timeout)
        log = (result.stdout or "") + (result.stderr or "")
        f2p = list(fail_to_pass or [])
        p2p = list(pass_to_pass or [])
        expected = f2p + p2p
        parsed = parse_django_log(log, expected)
        duplicate_output = _duplicate_test_names(log, expected)
        infra_ok, infra_reason = classify_infrastructure(
            log, result.exit_code, result.timed_out)
        if not applied:
            infra_ok = False
            infra_reason = "模型补丁应用失败：{}".format(apply_note)

        expected_unique = len(expected) == len(set(expected))
        passed_tests = [t for t in expected if parsed.get(t) == "PASSED"]
        resolved_tests = [t for t in f2p if parsed.get(t) == "PASSED"]
        f2p_failed = [t for t in f2p if parsed.get(t) not in (None, "PASSED")]
        regressed = [t for t in p2p if parsed.get(t) == "FAILED"]
        missing = [t for t in expected if t not in parsed]
        skipped = [t for t in expected if parsed.get(t) == "SKIPPED"]
        duplicate_expected = sorted({test_id for test_id in expected if expected.count(test_id) > 1})
        duplicate_expected_output = sorted(duplicate_output.intersection(expected))
        incomplete = bool(missing or skipped or f2p_failed or regressed)

        resolved = int(
            bool(f2p)
            and expected_unique
            and set(passed_tests) == set(expected)
            and not incomplete
            and set(parsed) == set(expected)
            and not duplicate_output.intersection(expected)
            and not skipped
            and infra_ok
        )

        outcome = EvaluationOutcome(
            task_id=instance_id,
            run_id=run_id,
            base_commit=base_commit,
            resolved=resolved,
            fail_to_pass=tuple(f2p),
            pass_to_pass=tuple(p2p),
            resolved_tests=tuple(resolved_tests),
            passed_tests=tuple(passed_tests),
            regressed_tests=tuple(regressed),
            evaluator_image_digest=evaluator_image.image_id,
            evaluated_at=_utc_now(),
            evaluator_version="mypaper-evaluator/1.0",
            infrastructure_valid=infra_ok,
            patch_applied=applied,
            patch_sha256=hashlib.sha256(
                model_patch.encode("utf-8")).hexdigest(),
            expected_missing=tuple(missing),
            expected_skipped=tuple(skipped),
            duplicate_expected=tuple(duplicate_expected),
            duplicate_output=tuple(duplicate_expected_output),
            notes=(
                "expected_missing={} f2p_failed={} p2p_regressed={} "
                "duplicate_expected={} duplicate_output={} test_exit={}".format(
                    len(missing), len(f2p_failed), len(regressed),
                    not expected_unique,
                    len(duplicate_output.intersection(expected)), result.exit_code)),
        )
        return EvaluationResult(
            outcome=outcome,
            test_output=log,
            parsed_tests=parsed,
            infrastructure_valid=infra_ok,
            infra_reason=infra_reason,
            evaluator_image=evaluator_image.to_dict(),
        )
    finally:
        container.remove()


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sealed_marker_sha256(
    *,
    patch: str,
    agent_container: str,
    agent_image_digest: str,
) -> str:
    """封印标记的哈希。

    封印的含义是：Agent 的运行时文件系统视图已经不存在，隐藏测试
    从此只能在评测容器里出现。标记把这三件事绑定成一个可校验的指纹。
    """
    payload = json.dumps(
        {
            "patch_sha256": hashlib.sha256(patch.encode("utf-8")).hexdigest(),
            "agent_container": agent_container,
            "agent_image_digest": agent_image_digest,
            "sealed_at": _utc_now(),
        },
        ensure_ascii=False, sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "EvaluationResult",
    "EvaluatorError",
    "EvaluatorImage",
    "build_evaluator_image",
    "classify_infrastructure",
    "parse_django_log",
    "remove_image",
    "run_evaluation",
    "sealed_marker_sha256",
]
