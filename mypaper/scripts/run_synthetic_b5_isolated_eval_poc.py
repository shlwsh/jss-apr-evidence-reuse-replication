"""Independently evaluate a physical-model B5 candidate in a sealed Docker flow.

This consumes an earlier exploratory synthetic POC artifact. It reconstructs
the synthetic task base in a disposable local image, bakes additional tests into
an evaluator-only derived image, removes the original agent container, then
runs the candidate patch and evaluation adapter. It never creates a formal RUN
bundle or paper evidence.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.runner.docker_env import Container
from experiments.runner.evaluator import (
    build_evaluator_image,
    classify_infrastructure,
    parse_django_log,
    remove_image,
    run_evaluation,
    sealed_marker_sha256,
)
from src.evaluation_adapter import build_verdict


MODULE_TEXT = (
    '"""Synthetic percentage helper for an isolated engineering smoke."""\n\n'
    "def add_rate(base, rate_percent):\n"
    '    """Return base with rate_percent added."""\n'
    "    return base - (base * rate_percent / 100)\n"
)
VISIBLE_TEST_TEXT = (
    "import unittest\n\n"
    "from math_utils import add_rate\n\n\n"
    "class AddRateTests(unittest.TestCase):\n"
    "    def test_adds_positive_rate(self):\n"
    "        self.assertEqual(add_rate(100, 10), 110)\n\n"
    "    def test_zero_rate_is_unchanged(self):\n"
    "        self.assertEqual(add_rate(100, 0), 100)\n\n"
    "    def test_negative_rate_reduces_value(self):\n"
    "        self.assertEqual(add_rate(100, -10), 90)\n\n\n"
    "if __name__ == '__main__':\n"
    "    unittest.main()\n"
)
HIDDEN_TEST_TEXT = (
    "import unittest\n\n"
    "from math_utils import add_rate\n\n\n"
    "class HiddenAddRateTests(unittest.TestCase):\n"
    "    def test_positive_integer_rate(self):\n"
    "        self.assertEqual(add_rate(100, 10), 110)\n\n"
    "    def test_positive_fractional_rate(self):\n"
    "        self.assertEqual(add_rate(80, 12.5), 90)\n\n"
    "    def test_zero_rate_is_identity(self):\n"
    "        self.assertEqual(add_rate(100, 0), 100)\n\n"
    "    def test_negative_rate_reduces_value(self):\n"
    "        self.assertEqual(add_rate(100, -10), 90)\n\n\n"
    "if __name__ == '__main__':\n"
    "    unittest.main()\n"
)


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, check=False
    )


def _new_file_patch(path: str, content: str) -> str:
    lines = content.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    body = difflib.unified_diff(
        [], lines, fromfile="/dev/null", tofile="b/" + path, n=3
    )
    return "diff --git a/{0} b/{0}\nnew file mode 100644\n".format(path) + "".join(body)


def _write_in_container(container: Container, path: str, content: str) -> None:
    result = container.exec(
        "cat > /testbed/{}".format(path),
        stdin_data=content.encode("utf-8"),
        timeout=30,
    )
    if result.exit_code != 0:
        raise RuntimeError("合成任务文件写入失败：{}".format(path))


def _container_absent(name: str) -> bool:
    return _docker("container", "inspect", name).returncode != 0


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_validation(candidate_path: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError("拒绝覆盖已有工程诊断：{}".format(output))
    candidate_bytes = candidate_path.read_bytes()
    candidate = json.loads(candidate_bytes.decode("utf-8"))
    acceptance = candidate.get("acceptance") or {}
    if acceptance.get("candidate_engineering_validation_passed") is not True:
        raise ValueError("输入 POC 没有通过候选工程验证")
    if candidate.get("paper_evidence") is not False or candidate.get("run_bundle") is not False:
        raise ValueError("输入记录未声明 exploratory 边界")

    run_id = str(candidate.get("run_id") or "")
    stamp_match = re.search(r"(\d{8}T\d{6}Z)$", run_id)
    if not stamp_match:
        raise ValueError("候选 POC run_id 缺少可核验的诊断时间后缀")
    agent_container_name = "p8-b5-poc-{}".format(stamp_match.group(1).lower())
    if not candidate.get("container_removed") or not _container_absent(agent_container_name):
        raise RuntimeError("原 Agent 容器尚未封印或无法核验已销毁")
    candidate_payload = json.dumps(candidate, ensure_ascii=False)
    if "test_hidden_math_utils.py" in candidate_payload:
        raise RuntimeError("隐藏测试标识已出现在 Agent 候选记录中，拒绝评测")

    image_ref = str(candidate.get("docker_image_ref") or "")
    agent_image_id = str(candidate.get("docker_image_id") or "")
    image_check = _docker("image", "inspect", "--format", "{{.Id}}", image_ref)
    if image_check.returncode != 0 or image_check.stdout.strip() != agent_image_id:
        raise RuntimeError("候选记录中的本机镜像已变化或不可用，停止重建评测环境")

    token = re.sub(r"[^a-z0-9]", "", stamp_match.group(1).lower())[-16:]
    base_tag = "p8-b5-synthetic-base:{}".format(token)
    evaluator_tag = "p8-b5-synthetic-eval:{}".format(token)
    setup_name = "p8-b5-setup-{}".format(token)
    baseline_name = "p8-b5-baseline-{}".format(token)
    evaluation_name = "p8-b5-evaluation-{}".format(token)
    setup_container: Container | None = None
    baseline_container: Container | None = None
    evaluator_image = None
    base_image_id = ""
    base_commit = ""
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "synthetic_b5_isolated_evaluation_poc",
        "stage": "EXPLORATORY_INDEPENDENT_EVALUATION",
        "tier": "exploratory",
        "paper_evidence": False,
        "run_bundle": False,
        "checked_at": _utc_now(),
        "candidate_poc": str(candidate_path.resolve()),
        "candidate_poc_sha256": hashlib.sha256(candidate_bytes).hexdigest(),
        "candidate_run_id": run_id,
        "agent_container": agent_container_name,
        "agent_container_absent_before_evaluation": True,
        "agent_image_digest": agent_image_id,
        "hidden_test_source_exposed_to_agent": False,
    }
    try:
        created = _docker(
            "run", "--detach", "--pull=never", "--name", setup_name,
            "--network", "none", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--workdir", "/tmp",
            image_ref, "sleep", "infinity",
        )
        if created.returncode != 0:
            raise RuntimeError("本地合成评测基线容器启动失败：{}".format(created.stderr.strip()[:300]))
        setup_container = Container(setup_name, image_ref, agent_image_id)
        initialized = setup_container.exec(
            "if [ -d /testbed ]; then mv /testbed /tmp/original-testbed; fi; "
            "rm -rf /tmp/original-testbed; mkdir -p /testbed && cd /testbed && "
            "git init -q && git config user.name 'P8 exploratory diagnostic' && "
            "git config user.email 'p8-exploratory@example.invalid'",
            timeout=60,
        )
        if initialized.exit_code != 0:
            raise RuntimeError("隔离评测基线仓库初始化失败")
        _write_in_container(setup_container, ".gitignore", "__pycache__/\n*.py[cod]\n")
        _write_in_container(setup_container, "math_utils.py", MODULE_TEXT)
        _write_in_container(setup_container, "test_math_utils.py", VISIBLE_TEST_TEXT)
        committed = setup_container.exec(
            "cd /testbed && git add . && git commit -m 'synthetic baseline' -q && git rev-parse HEAD",
            timeout=60,
        )
        if committed.exit_code != 0:
            raise RuntimeError("合成基线提交失败")
        base_commit = committed.stdout.strip()
        image_commit = _docker("commit", setup_name, base_tag)
        if image_commit.returncode != 0:
            raise RuntimeError("合成基线镜像封装失败：{}".format(image_commit.stderr.strip()[:300]))
        base_image_id = _docker("image", "inspect", "--format", "{{.Id}}", base_tag).stdout.strip()
        if not base_image_id.startswith("sha256:"):
            raise RuntimeError("无法读取合成基线镜像 digest")
        setup_container.remove()
        setup_container = None
        if not _container_absent(setup_name):
            raise RuntimeError("合成基线容器未能清理")

        test_patch = _new_file_patch("test_hidden_math_utils.py", HIDDEN_TEST_TEXT)
        evaluator_image = build_evaluator_image(
            base_image_ref=base_tag,
            base_digest=base_image_id,
            test_patch=test_patch,
            tag=evaluator_tag,
        )
        if evaluator_image.image_id == agent_image_id or evaluator_image.image_id == base_image_id:
            raise RuntimeError("评测镜像未形成与 Agent 不同的镜像层")

        baseline_container = Container.start(
            image_ref=evaluator_image.tag,
            image_digest=evaluator_image.image_id,
            name=baseline_name,
            workdir="/testbed",
        )
        baseline = baseline_container.exec(
            "cd /testbed && PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_hidden_math_utils",
            timeout=120,
        )
        baseline_log = baseline.output
        baseline_infra_ok, baseline_infra_reason = classify_infrastructure(
            baseline_log, baseline.exit_code, baseline.timed_out
        )
        baseline_tests = parse_django_log(baseline_log)
        fail_to_pass = sorted(name for name, status in baseline_tests.items() if status == "FAILED")
        pass_to_pass = sorted(name for name, status in baseline_tests.items() if status == "PASSED")
        if not baseline_infra_ok or not fail_to_pass or not pass_to_pass:
            raise RuntimeError(
                "隐藏测试基线未形成有效 F2P/P2P 区分：{}".format(
                    baseline_infra_reason or "F2P/P2P 为空"
                )
            )
        baseline_container.remove()
        baseline_container = None
        if not _container_absent(baseline_name):
            raise RuntimeError("隐藏测试基线容器未能清理")

        patch = str(candidate.get("patch") or "")
        if not patch.strip():
            raise ValueError("候选记录缺少模型补丁")
        evaluation = run_evaluation(
            evaluator_image=evaluator_image,
            test_command=(
                "PYTHONDONTWRITEBYTECODE=1 "
                "python -m unittest -v test_hidden_math_utils"
            ),
            model_patch=patch,
            fail_to_pass=fail_to_pass,
            pass_to_pass=pass_to_pass,
            instance_id=str(candidate.get("task_id") or "SYNTH-ADD-RATE-001"),
            run_id=run_id,
            base_commit=base_commit,
            container_name=evaluation_name,
        )
        evaluation_container_absent = _container_absent(evaluation_name)
        marker = sealed_marker_sha256(
            patch=patch,
            agent_container=agent_container_name,
            agent_image_digest=agent_image_id,
        )
        outcome = replace(
            evaluation.outcome,
            sealed_marker_sha256=marker,
        )
        verdict = build_verdict(
            outcome,
            agent_image_digest=agent_image_id,
            runtime_sealed_before_evaluate=(
                result["agent_container_absent_before_evaluation"]
            ),
            agent_visible_test_patch=False,
        )
        if not evaluation_container_absent:
            raise RuntimeError("独立评测容器未能清理")

        schema_path = PROJECT_ROOT / "experiments" / "schemas" / "evaluation_verdict.schema.json"
        diagnostic_schema = json.loads(schema_path.read_text(encoding="utf-8"))
        diagnostic_schema["properties"]["run_id"]["pattern"] = r"^ENG-MODEL-[A-Za-z0-9-]+$"
        jsonschema.validate(verdict, diagnostic_schema)
        result.update({
            "base_image": {
                "tag": base_tag,
                "image_id": base_image_id,
                "base_commit": base_commit,
                "source_sha256": hashlib.sha256(MODULE_TEXT.encode("utf-8")).hexdigest(),
                "task_tree_sha256": hashlib.sha256(
                    (MODULE_TEXT + VISIBLE_TEST_TEXT).encode("utf-8")
                ).hexdigest(),
            },
            "evaluator_image": evaluator_image.to_dict(),
            "hidden_test_baseline": {
                "exit_code": baseline.exit_code,
                "infrastructure_valid": baseline_infra_ok,
                "parsed_tests": baseline_tests,
                "fail_to_pass": fail_to_pass,
                "pass_to_pass": pass_to_pass,
                "collected": len(baseline_tests),
            },
            "evaluation": {
                "infrastructure_valid": evaluation.infrastructure_valid,
                "infra_reason": evaluation.infra_reason,
                "parsed_tests": evaluation.parsed_tests,
                "test_output": evaluation.test_output[-4000:],
                "outcome": {
                    "resolved": outcome.resolved,
                    "fail_to_pass": list(outcome.fail_to_pass),
                    "pass_to_pass": list(outcome.pass_to_pass),
                    "resolved_tests": list(outcome.resolved_tests),
                    "passed_tests": list(outcome.passed_tests),
                    "regressed_tests": list(outcome.regressed_tests),
                    "evaluator_image_digest": outcome.evaluator_image_digest,
                    "patch_sha256": outcome.patch_sha256,
                    "infrastructure_valid": outcome.infrastructure_valid,
                    "patch_applied": outcome.patch_applied,
                },
                "verdict": verdict,
            },
            "isolation": {
                "agent_container_absent_before_evaluation": result[
                    "agent_container_absent_before_evaluation"
                ],
                "hidden_test_source_exposed_to_agent": False,
                "separate_evaluator_container": True,
                "evaluator_container_absent_after_run": evaluation_container_absent,
                "agent_image_digest": agent_image_id,
                "evaluator_image_digest": evaluator_image.image_id,
                "image_digests_distinct": evaluator_image.image_id != agent_image_id,
                "sealed_marker_sha256": marker,
            },
            "schema_validation": {
                "valid": True,
                "source_schema": str(schema_path.relative_to(WORKSPACE_ROOT)),
                "override": "仅把 formal RUN id 正则扩展为 ENG-MODEL 诊断 ID；其余字段、类型和条件按同一 Schema 校验。",
            },
            "acceptance": {
                "hidden_tests_discriminate_baseline": bool(fail_to_pass and pass_to_pass),
                "candidate_patch_applied": outcome.patch_applied,
                "all_f2p_and_p2p_passed": outcome.resolved == 1,
                "independent_verdict_resolved": verdict["resolved"] == 1,
                "agent_loop_r11_block_remains_governance_correct": (
                    str((candidate.get("agent_result") or {}).get("blocked_reason", "")).startswith("R11：")
                ),
            },
        })
    except Exception as exc:  # noqa: BLE001 - preserve exploratory failures as diagnostics.
        result["failure"] = {
            "exception_type": type(exc).__name__,
            "message": str(exc)[:1200],
        }
    finally:
        if setup_container is not None:
            setup_container.remove()
        if baseline_container is not None:
            baseline_container.remove()
        result["cleanup"] = {
            "setup_container_removed": _container_absent(setup_name),
            "baseline_container_removed": _container_absent(baseline_name),
            "evaluation_container_removed": _container_absent(evaluation_name),
        }
        if evaluator_image is not None:
            remove_image(evaluator_tag)
            result["cleanup"]["evaluator_image_removed"] = (
                _docker("image", "inspect", evaluator_tag).returncode != 0
            )
        else:
            result["cleanup"]["evaluator_image_removed"] = True
        _docker("image", "rm", "-f", base_tag)
        result["cleanup"]["synthetic_base_image_removed"] = (
            _docker("image", "inspect", base_tag).returncode != 0
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-poc", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = run_validation(Path(args.candidate_poc), Path(args.out))
    accepted = bool((result.get("acceptance") or {}).get("independent_verdict_resolved"))
    print(
        "B5 独立评测：resolved={} f2p={} p2p={} isolated={} failure={}".format(
            (result.get("evaluation") or {}).get("verdict", {}).get("resolved", "n/a"),
            len((result.get("hidden_test_baseline") or {}).get("fail_to_pass", [])),
            len((result.get("hidden_test_baseline") or {}).get("pass_to_pass", [])),
            (result.get("isolation") or {}).get("image_digests_distinct", False),
            (result.get("failure") or {}).get("exception_type", "none"),
        )
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
