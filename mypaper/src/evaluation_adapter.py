"""隔离评测器适配层（Evaluation Adapter）——``Y`` 的唯一合法来源。

为什么单独一个模块
------------------
``Y_j``（任务是否修复）是本研究全部主张的依赖变量。如果它由 Agent 侧
自己判定，那么「Agent 认为修好了」和「任务真的修好了」就是同一件事，
实验结论会随 Agent 的自我评价漂移。

因此本模块只做一件事：**把隔离评测器的输出封装成 ``evaluation/verdict.json``**，
并在此处强制三条隔离断言：

1. 运行期在评测前已封印（``runtime_sealed_before_evaluate == true``）；
2. 评测在独立容器中执行（``separate_container == true``）；
3. 评测镜像 digest 与 Agent 侧镜像 digest 不同（``distinct_image_digest == true``）。

这三条不是形式。``DQ-GATE-EVAL-001`` 正是靠比对
``evaluator_image_digest`` 与 Agent 侧 ``environment.pre.json`` 中的镜像
digest 来判定隔离是否真实发生——若两者相同，说明评测根本不在独立环境中
进行，隐藏测试对 Agent 是可见的。

模块边界
--------
本模块**不执行**评测。它只接受评测器已经产出的结果并校验、封装。
执行评测是容器脚本的职责（``experiments/runner/``），二者分开是为了让
「Agent 侧代码」与「能看到 test patch 的代码」在物理上不属于同一路径。
若把执行逻辑放进本模块，任何能 import 本模块的 Agent 侧代码都会顺带
获得构造 ``Y`` 的能力，隔离就名存实亡。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

#: ``evaluation_verdict.schema.json`` 的 ``resolved`` 取值域。
RESOLVED = 1
NOT_RESOLVED = 0


class EvaluationError(RuntimeError):
    """评测结果不合法或隔离断言不成立。"""


class IsolationViolation(EvaluationError):
    """隔离断言不成立 —— 评测结果不可采信。"""


@dataclass(frozen=True)
class EvaluationOutcome:
    """评测器的原始输出。"""

    task_id: str
    run_id: str
    base_commit: str
    resolved: int
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    resolved_tests: tuple[str, ...]
    passed_tests: tuple[str, ...]
    regressed_tests: tuple[str, ...]
    evaluator_image_digest: str
    evaluated_at: str
    evaluator_version: str
    infrastructure_valid: bool
    patch_applied: bool
    patch_sha256: str | None = None
    sealed_marker_sha256: str | None = None
    notes: str = ""
    expected_missing: tuple[str, ...] = ()
    expected_skipped: tuple[str, ...] = ()
    duplicate_expected: tuple[str, ...] = ()
    duplicate_output: tuple[str, ...] = ()
    execution_valid: bool | None = None
    identity_valid: bool | None = None
    reason_codes: tuple[str, ...] = ()
    observed_count: int | None = None
    extra_results: dict[str, str] | None = None
    inventory_sha256: str | None = None
    repair_status: str | None = None

    @classmethod
    def from_document(cls, doc: dict[str, Any]) -> "EvaluationOutcome":
        """从评测器产出的 JSON 构造。"""
        required = (
            "task_id", "run_id", "resolved", "evaluator_image_digest",
            "evaluated_at",
        )
        missing = [k for k in required if k not in doc]
        if missing:
            raise EvaluationError(
                "评测结果缺字段：{}".format(", ".join(missing))
            )
        resolved = doc.get("resolved")
        if resolved not in (0, 1):
            raise EvaluationError(
                "resolved 必须是 0 或 1：{!r}".format(resolved)
            )
        return cls(
            task_id=str(doc["task_id"]),
            run_id=str(doc["run_id"]),
            base_commit=str(doc.get("base_commit") or ""),
            resolved=int(resolved),
            fail_to_pass=tuple(doc.get("fail_to_pass") or ()),
            pass_to_pass=tuple(doc.get("pass_to_pass") or ()),
            resolved_tests=tuple(doc.get("resolved_tests") or ()),
            passed_tests=tuple(doc.get("passed_tests") or ()),
            regressed_tests=tuple(doc.get("regressed_tests") or ()),
            evaluator_image_digest=str(doc["evaluator_image_digest"]),
            evaluated_at=str(doc["evaluated_at"]),
            evaluator_version=str(doc.get("evaluator_version") or ""),
            infrastructure_valid=bool(doc.get("infrastructure_valid", True)),
            patch_applied=bool(doc.get("patch_applied", False)),
            patch_sha256=doc.get("patch_sha256"),
            sealed_marker_sha256=doc.get("sealed_marker_sha256"),
            notes=str(doc.get("notes") or ""),
            expected_missing=tuple(doc.get("expected_missing") or ()),
            expected_skipped=tuple(doc.get("expected_skipped") or ()),
            duplicate_expected=tuple(doc.get("duplicate_expected") or ()),
            duplicate_output=tuple(doc.get("duplicate_output") or ()),
            execution_valid=doc.get("execution_valid"), identity_valid=doc.get("identity_valid"),
            reason_codes=tuple(doc.get("reason_codes") or ()), observed_count=doc.get("observed_count"),
            extra_results=doc.get("extra_results"), inventory_sha256=doc.get("inventory_sha256"),
            repair_status=doc.get("repair_status"),
        )


def assert_isolation(
    outcome: EvaluationOutcome,
    agent_image_digest: str | None,
    runtime_sealed_before_evaluate: bool,
    agent_visible_test_patch: bool = False,
) -> None:
    """执行三条隔离断言。

    任一不成立即抛 :class:`IsolationViolation`——**不降级、不放行**。
    降级成「标为 blocked 继续跑」在这里是危险的：被污染的评测结果一旦
    写进 RUN bundle，下游就无法再区分它与干净结果。宁可让这一轮作废。
    """
    if not runtime_sealed_before_evaluate:
        raise IsolationViolation(
            "运行期未在评测前封印（DQ-GATE-EVAL-001）："
            "Agent 侧文件系统视图可能已含隐藏测试"
        )
    if agent_visible_test_patch:
        raise IsolationViolation(
            "Agent 运行期可见 test_patch：隐藏测试已泄漏，评测结果不可采信"
        )
    if not agent_image_digest:
        raise IsolationViolation(
            "缺 Agent 侧镜像 digest：无法判定评测是否在独立环境进行"
        )
    if outcome.evaluator_image_digest == agent_image_digest:
        raise IsolationViolation(
            "评测镜像与 Agent 侧镜像 digest 相同："
            "评测未在独立环境进行，隐藏测试对 Agent 可见"
        )


def build_verdict(
    outcome: EvaluationOutcome,
    *,
    agent_image_digest: str | None,
    runtime_sealed_before_evaluate: bool,
    agent_visible_test_patch: bool = False,
) -> dict[str, Any]:
    """生成 ``evaluation/verdict.json`` 的内容。

    顺序刻意是「先查隔离，再算 resolved」：隔离不成立时，
    ``resolved`` 本身就没有意义——用被污染环境算出的 1 去支撑论文主张，
    比没有结果更坏。

    另有一条来自 schema 的硬约束：有回归用例则 ``resolved`` 必须为 0。
    这条在此处再实现一次（schema 里也有），因为它是**语义**约束而非
    形状约束：schema 校验的是字段形状，此处校验的是「判定逻辑没写反」。
    """
    assert_isolation(
        outcome,
        agent_image_digest=agent_image_digest,
        runtime_sealed_before_evaluate=runtime_sealed_before_evaluate,
        agent_visible_test_patch=agent_visible_test_patch,
    )

    resolved = outcome.resolved
    expected_f2p = set(outcome.fail_to_pass)
    expected_p2p = set(outcome.pass_to_pass)
    passed = set(outcome.passed_tests)
    if len(outcome.fail_to_pass) != len(expected_f2p):
        resolved = NOT_RESOLVED
    if len(outcome.pass_to_pass) != len(expected_p2p):
        resolved = NOT_RESOLVED
    if len(outcome.passed_tests) != len(passed):
        resolved = NOT_RESOLVED
    if len(outcome.resolved_tests) != len(set(outcome.resolved_tests)):
        resolved = NOT_RESOLVED
    if not expected_f2p or not expected_f2p.issubset(passed):
        resolved = NOT_RESOLVED
    if not expected_p2p.issubset(passed):
        resolved = NOT_RESOLVED
    if not set(outcome.resolved_tests) == expected_f2p:
        resolved = NOT_RESOLVED
    if outcome.regressed_tests:
        resolved = NOT_RESOLVED
    if (outcome.expected_missing or outcome.expected_skipped
            or outcome.duplicate_expected or outcome.duplicate_output):
        resolved = NOT_RESOLVED
    if not outcome.infrastructure_valid:
        resolved = NOT_RESOLVED
    if outcome.execution_valid is False or outcome.identity_valid is False:
        resolved = NOT_RESOLVED
    if resolved == RESOLVED and not outcome.resolved_tests:
        raise EvaluationError(
            "resolved=1 但 resolved_tests 为空：无法说明哪些用例通过"
        )
    if resolved == RESOLVED and not outcome.patch_applied:
        raise EvaluationError(
            "resolved=1 但补丁未应用：判定与事实矛盾"
        )

    verdict: dict[str, Any] = {
        "schema_version": "2.0",
        "run_id": outcome.run_id,
        "task_id": outcome.task_id,
        "resolved": resolved,
        "fail_to_pass": list(outcome.fail_to_pass),
        "pass_to_pass": list(outcome.pass_to_pass),
        "resolved_tests": list(outcome.resolved_tests),
        "passed_tests": list(outcome.passed_tests),
        "regressed_tests": list(outcome.regressed_tests),
        "evaluator_image_digest": outcome.evaluator_image_digest,
        "evaluated_at": outcome.evaluated_at,
        "evaluator_version": outcome.evaluator_version,
        "isolation": {
            "runtime_sealed_before_evaluate": True,
            "separate_container": True,
            "distinct_image_digest": True,
            "agent_visible_test_patch": False,
        },
        "infrastructure_valid": outcome.infrastructure_valid,
        "patch_applied": outcome.patch_applied,
        "expected_missing": list(outcome.expected_missing),
        "expected_skipped": list(outcome.expected_skipped),
        "duplicate_expected": list(outcome.duplicate_expected),
        "duplicate_output": list(outcome.duplicate_output),
    }
    if outcome.base_commit:
        verdict["base_commit"] = outcome.base_commit
    if outcome.patch_sha256:
        verdict["patch_sha256"] = outcome.patch_sha256
    if outcome.sealed_marker_sha256:
        verdict["isolation"]["sealed_marker_sha256"] = outcome.sealed_marker_sha256
    if outcome.notes:
        verdict["notes"] = outcome.notes
    if outcome.execution_valid is not None:
        verdict.update(execution_valid=outcome.execution_valid, identity_valid=outcome.identity_valid,
            reason_codes=list(outcome.reason_codes), observed_count=outcome.observed_count,
            extra_results=outcome.extra_results, inventory_sha256=outcome.inventory_sha256,
            repair_status=outcome.repair_status)
    return verdict


def write_verdict(verdict: dict[str, Any], bundle_dir: Path) -> Path:
    """把判定写入 RUN bundle 的 ``evaluation/verdict.json``。"""
    path = bundle_dir / "evaluation" / "verdict.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def read_agent_image_digest(environment_pre: dict[str, Any]) -> str | None:
    """从 Agent 侧 ``environment.pre.json`` 取镜像 digest。

    环境快照的镜像字段在不同版本里叫 ``image_digest`` 或
    ``images.<name>.digest``，两种都读。取不到就返回 None——
    调用方据此判定「无法确认隔离」，而不是假定隔离成立。
    """
    digest = environment_pre.get("image_digest")
    if isinstance(digest, str) and digest:
        return digest
    images = environment_pre.get("images")
    if isinstance(images, dict):
        for value in images.values():
            if isinstance(value, dict):
                d = value.get("digest")
                if isinstance(d, str) and d:
                    return d
            elif isinstance(value, str) and value.startswith("sha256:"):
                return value
    return None


def agent_outcome_is_forbidden(bundle_dir: Path) -> bool:
    """检查 Agent 侧是否私自产出了验收结果。

    ``DQ-GATE-EVAL-001`` 要求 ``Y`` 只来自 ``evaluation/verdict.json``。
    若 Agent 侧还写了 ``raw/task_outcome.json``，则验收来源不唯一，
    门禁必须阻塞——因为无法判断下游读的是哪一份。
    """
    return (bundle_dir / "raw" / "task_outcome.json").is_file()


def summarize(verdicts: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """汇总一批判定，用于派生层。

    分母口径与 P0 一致：``infra_valid`` 为假的任务不计入分母
    （环境坏了不是算法失败）。
    """
    total = 0
    resolved = 0
    infra_invalid = 0
    for verdict in verdicts:
        if not verdict.get("infrastructure_valid", True):
            infra_invalid += 1
            continue
        total += 1
        resolved += 1 if int(verdict.get("resolved") or 0) == 1 else 0
    return {
        "n_scored": total,
        "n_resolved": resolved,
        "n_infra_invalid": infra_invalid,
        "resolved_rate": (resolved / total) if total else None,
    }


__all__ = [
    "EvaluationOutcome",
    "EvaluationError",
    "IsolationViolation",
    "assert_isolation",
    "build_verdict",
    "write_verdict",
    "read_agent_image_digest",
    "agent_outcome_is_forbidden",
    "summarize",
    "RESOLVED",
    "NOT_RESOLVED",
]
