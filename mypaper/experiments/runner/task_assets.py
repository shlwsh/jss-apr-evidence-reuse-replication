"""P1 任务资产：把上游 SWE-bench 记录拆成「Agent 可见」与「评测器专属」两半。

为什么要拆
----------
SWE-bench 的上游记录里同时装着两样东西：

* **公开 issue 文本** —— 任务给 Agent 看的全部输入；
* **隐藏测试** —— test patch（新增/修改的测试代码）与
  ``FAIL_TO_PASS`` / ``PASS_TO_PASS`` 清单。

把它们混在一份文件里交给 Agent 侧代码，等于把「隐藏测试」放在
Agent 伸手可及的地方。本模块用**物理分家**来消除这个风险：

* Agent 侧只拿到 :class:`AgentTask` —— 实例元数据 + issue 文本；
* 评测器侧才拿到 :class:`EvaluatorTask` —— test patch、测试命令、
  F2P/P2P 清单。

上游文件位于仓库之外（``E:/cactus-data/...``），只在**评测阶段**由
评测器读取；Agent 运行期间不打开它。这与 P0 的基线注册表是同一套
治理手法：仓库内只留可哈希、可复算的派生物，原始数据留在仓库外并记录
其 SHA-256。

为什么解析 ``eval_script`` 而不是自己拼测试命令
----------------------------------------------
上游记录的 ``eval_script`` 是官方 harness 实际执行的脚本，里面嵌着：

1. ``git checkout <base_commit> <测试文件>`` —— 把测试文件恢复到基线；
2. ``git apply -v - <<'EOF_xxx' ... EOF_xxx`` —— 贴入 test patch；
3. ``./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 <模块>``
   —— 跑测试。

自己拼命令会与官方口径漂移（比如漏掉 ``--settings=test_sqlite``，
Django 就会因为数据库配置缺失而大面积报错）。**从脚本里抽**，
等于把官方的口径原样搬过来。

不做什么
--------
* 不读取、不写入 gold patch（本项目全程不查询 gold patch 内容）；
* 不修改上游数据，只读取；
* 不在 Agent 侧暴露任何 test patch 片段。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: ``git apply -v - <<'EOF_<digits>'`` 的开始标记。
_APPLY_BEGIN_RE = re.compile(r"git apply\s+(?:-v\s+)?-?\s*<<'?(EOF_[0-9]+)'?")
#: heredoc 结束标记。
_APPLY_END_RE = re.compile(r"^(EOF_[0-9]+)\s*$", re.MULTILINE)
#: ``git checkout <base> <paths...>`` 行。
_CHECKOUT_RE = re.compile(r"^git checkout\s+([0-9a-f]{40})\s+(.+)$", re.MULTILINE)
#: 测试输出区间标记。
_START_MARK_RE = re.compile(r"^:\s*'>>>>>\s*Start Test Output'\s*$", re.MULTILINE)

#: 容器内 testbed 环境的 bin 目录。
TESTBED_BIN_DIR = "/opt/miniconda3/envs/testbed/bin"


class TaskAssetError(RuntimeError):
    """任务资产不完整或格式不符。"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return [value]
        value = parsed
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


@dataclass(frozen=True)
class AgentTask:
    """Agent 可见的任务输入。

    这里**没有** test patch、没有 F2P/P2P 清单、没有 gold patch。
    字段集合就是 Agent 在运行期能知道的一切。
    """

    instance_id: str
    repo: str
    base_commit: str
    split: str
    image_repository: str
    issue_text: str
    difficulty: str = ""
    version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "repo": self.repo,
            "base_commit": self.base_commit,
            "split": self.split,
            "image_repository": self.image_repository,
            "issue_text": self.issue_text,
            "difficulty": self.difficulty,
            "version": self.version,
        }


@dataclass(frozen=True)
class EvaluatorTask:
    """评测器专属的任务事实。**Agent 侧不得读取。**"""

    instance_id: str
    repo: str
    base_commit: str
    test_files: tuple[str, ...]
    test_patch: str
    test_command: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    log_parser: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "repo": self.repo,
            "base_commit": self.base_commit,
            "test_files": list(self.test_files),
            "test_patch_sha256": hashlib.sha256(
                self.test_patch.encode("utf-8")).hexdigest(),
            "test_patch_bytes": len(self.test_patch.encode("utf-8")),
            "test_command": self.test_command,
            "fail_to_pass": list(self.fail_to_pass),
            "pass_to_pass": list(self.pass_to_pass),
            "log_parser": self.log_parser,
        }


@dataclass
class TaskAssets:
    """一个任务实例的完整资产（Agent 半 + 评测器半）。"""

    agent: AgentTask
    evaluator: EvaluatorTask
    upstream_path: str = ""
    upstream_sha256: str = ""

    @property
    def instance_id(self) -> str:
        return self.agent.instance_id


# ---------------------------------------------------------------------------
# eval_script 解析
# ---------------------------------------------------------------------------

def parse_eval_script(script: str) -> dict[str, Any]:
    """从官方 ``eval_script`` 中抽出测试文件、test patch 与测试命令。

    三段分别对应官方 harness 的三个动作：恢复测试文件 → 贴入 test patch →
    跑测试。任一段缺失都视为资产不完整 —— 宁可报错，也不能用半份口径
    去评测，那会让 ``Y`` 失去意义。
    """
    test_files: list[str] = []
    for _base, paths in _CHECKOUT_RE.findall(script):
        for path in paths.split():
            if path not in test_files:
                test_files.append(path)

    patch_blocks: list[str] = []
    for match in _APPLY_BEGIN_RE.finditer(script):
        tag = match.group(1)
        end = _APPLY_END_RE.search(script, match.end())
        if end is None:
            continue
        body = script[match.end():end.start()]
        # heredoc 内容以 diff 头开始；之前若有说明行一律丢弃。
        lines = [ln for ln in body.splitlines()]
        start = 0
        for i, ln in enumerate(lines):
            if ln.startswith("diff --git"):
                start = i
                break
        block = "\n".join(lines[start:]).strip("\n")
        if block:
            patch_blocks.append(block + "\n")
    test_patch = "\n".join(patch_blocks)

    test_command = ""
    start_match = _START_MARK_RE.search(script)
    if start_match:
        tail = script[start_match.end():]
        for line in tail.splitlines():
            candidate = line.strip()
            if not candidate or candidate.startswith(":"):
                continue
            test_command = candidate
            break

    if not test_files:
        raise TaskAssetError("eval_script 中没有找到 git checkout 的测试文件")
    if not test_patch.strip():
        raise TaskAssetError("eval_script 中没有找到 test patch")
    if not test_command:
        raise TaskAssetError("eval_script 中没有找到测试命令")

    return {
        "test_files": tuple(test_files),
        "test_patch": test_patch,
        "test_command": test_command,
    }


# ---------------------------------------------------------------------------
# 上游数据集读取
# ---------------------------------------------------------------------------

def load_upstream(path: Path) -> dict[str, dict[str, Any]]:
    """读取上游 jsonl，按 instance_id 索引。"""
    if not path.is_file():
        raise TaskAssetError("上游数据集不存在：{}".format(path))
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            iid = obj.get("instance_id") or obj.get("task_id")
            if iid:
                out[str(iid)] = obj
    return out


def build_task_assets(
    upstream_path: Path,
    instance_ids: list[str] | None = None,
) -> dict[str, TaskAssets]:
    """构造任务资产映射。

    ``instance_ids`` 为空表示取全部实例；否则只取指定实例。
    """
    records = load_upstream(upstream_path)
    upstream_sha = sha256_file(upstream_path)
    wanted = set(instance_ids) if instance_ids else None

    assets: dict[str, TaskAssets] = {}
    missing: list[str] = []
    for iid in sorted(records):
        if wanted is not None and iid not in wanted:
            continue
        rec = records[iid]
        try:
            parsed = parse_eval_script(str(rec.get("eval_script") or ""))
        except TaskAssetError as exc:
            missing.append("{}: {}".format(iid, exc))
            continue
        agent = AgentTask(
            instance_id=iid,
            repo=str(rec.get("repo") or ""),
            base_commit=str(rec.get("base_commit") or ""),
            split=str(rec.get("split") or ""),
            image_repository=str(rec.get("image") or ""),
            issue_text=str(rec.get("issue_text") or ""),
            difficulty=str((rec.get("source_fields") or {}).get("difficulty") or ""),
            version=str(rec.get("version") or ""),
        )
        evaluator = EvaluatorTask(
            instance_id=iid,
            repo=agent.repo,
            base_commit=agent.base_commit,
            test_files=parsed["test_files"],
            test_patch=parsed["test_patch"],
            test_command=parsed["test_command"],
            fail_to_pass=tuple(sorted(set(_as_list(rec.get("FAIL_TO_PASS"))))),
            pass_to_pass=tuple(sorted(set(_as_list(rec.get("PASS_TO_PASS"))))),
            log_parser=str(rec.get("log_parser") or ""),
        )
        assets[iid] = TaskAssets(
            agent=agent,
            evaluator=evaluator,
            upstream_path=upstream_path.as_posix(),
            upstream_sha256=upstream_sha,
        )

    if missing:
        raise TaskAssetError(
            "{} 个实例的资产不完整：{}".format(len(missing), "; ".join(missing[:5]))
        )
    if wanted is not None:
        absent = sorted(wanted - set(assets))
        if absent:
            raise TaskAssetError("上游数据集缺实例：{}".format(absent[:10]))
    return assets


# ---------------------------------------------------------------------------
# Agent 侧任务包（仓库内制品）
# ---------------------------------------------------------------------------

def build_agent_task_document(
    assets: dict[str, TaskAssets],
    *,
    upstream_path: Path,
    source_commit: str,
    generated_at: str,
) -> dict[str, Any]:
    """构造仓库内的 Agent 任务包（只含 Agent 可见事实）。

    这个文件是 Agent 侧**唯一**允许读取的任务数据源。它不含 test patch，
    也不含 F2P/P2P 清单，因此即使 Agent 侧代码被审阅，也不会接触到隐藏测试。
    """
    return {
        "schema_version": "2.0",
        "kind": "agent_task_bundle",
        "purpose": "P1 执行期的 Agent 可见任务输入",
        "isolation_note": (
            "本文件只含公开 issue 文本与实例元数据。test patch 与 "
            "FAIL_TO_PASS/PASS_TO_PASS 清单不在此文件中，且不写入仓库；"
            "它们只在隔离评测阶段由评测器从上游数据集读取。"
        ),
        "source_dataset": "swe-bench-verified",
        "source_commit": source_commit,
        "upstream_path": upstream_path.as_posix(),
        "upstream_sha256": sha256_file(upstream_path),
        "instance_count": len(assets),
        "generated_at": generated_at,
        "instances": {
            iid: assets[iid].agent.to_dict() for iid in sorted(assets)
        },
    }


__all__ = [
    "AgentTask",
    "EvaluatorTask",
    "TaskAssets",
    "TaskAssetError",
    "TESTBED_BIN_DIR",
    "build_agent_task_document",
    "build_task_assets",
    "load_upstream",
    "parse_eval_script",
    "sha256_file",
]
