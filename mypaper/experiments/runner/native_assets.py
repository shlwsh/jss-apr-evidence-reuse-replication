"""原生执行所需的冻结数据读取和隔离源码准备，不包含生成逻辑。"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re

from experiments.runner.bundle import verify_checksums
from experiments.runner.docker_env import Container


def materialize_shallow_base(container: Container, base_commit: str) -> dict:
    """在隔离容器中只暴露精确 base commit，切断未来 Git 历史。"""
    if not re.fullmatch(r"[0-9a-f]{40}", base_commit):
        raise RuntimeError("base_commit 必须是 40 位小写 SHA-1")
    command = (
        "cd / && git init -q /tmp/p8-base-snapshot && "
        "git -C /tmp/p8-base-snapshot -c protocol.file.allow=always "
        "fetch --depth=1 /testbed {} && "
        "git -C /tmp/p8-base-snapshot checkout --detach -q FETCH_HEAD && "
        "rm -rf /testbed && mv /tmp/p8-base-snapshot /testbed && "
        "git -C /testbed config --global --add safe.directory /testbed"
    ).format(base_commit)
    result = container.exec(command, timeout=300)
    if result.exit_code != 0:
        raise RuntimeError("无法在隔离 Agent 容器内构建精确浅层源码快照")
    proof = container.exec(
        "cd /testbed && printf 'HEAD=' && git rev-parse HEAD && "
        "printf 'TREE=' && git rev-parse 'HEAD^{tree}' && "
        "printf 'SHALLOW=' && git rev-parse --is-shallow-repository && "
        "printf 'VISIBLE_LOG=' && git log --all --format=%H | wc -l && "
        "printf 'WORKTREE=' && git status --porcelain | wc -l", timeout=60)
    values = dict(line.split("=", 1) for line in proof.stdout.splitlines() if "=" in line)
    if (proof.exit_code != 0 or values.get("HEAD") != base_commit
            or not re.fullmatch(r"[0-9a-f]{40}", values.get("TREE", ""))
            or values.get("SHALLOW") != "true" or values.get("VISIBLE_LOG") != "1"
            or values.get("WORKTREE") != "0"):
        raise RuntimeError("隔离 Agent 源码浅层快照证明失败")
    return {"base_commit": values["HEAD"], "tree_sha1": values["TREE"], "is_shallow": True,
            "visible_commit_count": int(values["VISIBLE_LOG"]),
            "worktree_change_count": int(values["WORKTREE"]), "future_history_materialized": False}


def p0_record(task_id: str, raw_path: Path) -> tuple[dict, str, str]:
    raw_path = raw_path.resolve()
    candidates = [raw_path]
    runs_root = raw_path.parent.parent.parent
    if runs_root.is_dir():
        for extra in sorted(runs_root.glob("RUN-*/raw/p0_env_verification.json"), reverse=True):
            resolved = extra.resolve()
            if resolved != raw_path:
                candidates.append(resolved)
    for candidate in candidates:
        bundle = candidate.parent.parent
        errors = verify_checksums(bundle)
        if errors:
            if candidate == raw_path:
                raise RuntimeError("目标 P0 RUN checksum 未通过：{}".format(errors[:5]))
            continue
        payload = candidate.read_bytes()
        raw = json.loads(payload)
        records = [r for r in raw.get("records", []) if r.get("instance_id") == task_id]
        if len(records) == 1 and records[0].get("infra_valid") == "valid":
            return records[0], bundle.name, hashlib.sha256(payload).hexdigest()
    raise RuntimeError("目标实例缺少唯一有效 P0 观测：{}".format(task_id))


def manifest_row(task_id: str, path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r.get("instance_id") == task_id]
    if len(rows) != 1:
        raise RuntimeError("目标实例在冻结清单中不唯一：{}".format(task_id))
    layer_id = rows[0].get("layer_id")
    split = rows[0].get("split")
    valid_d1 = layer_id == "D1" and split in {"train", "dev"}
    valid_d3 = layer_id == "D3" and split == "final"
    if not (valid_d1 or valid_d3):
        raise RuntimeError("目标实例不在允许的 D1 train/dev 或 D3 final 冻结清单中：{}".format(task_id))
    return rows[0]
