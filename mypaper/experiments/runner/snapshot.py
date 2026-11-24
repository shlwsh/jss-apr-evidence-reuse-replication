"""环境快照采集（PRE / POST）——P0 与 P1 共用的**唯一**实现。

为什么单独成文件
----------------
快照有三条硬性要求，它们只有在**同一份代码**里才能同时成立：

1. ``capture_mode=observed`` 的 PRE 快照必须在 EXECUTE **之前**落盘；
2. 快照里只允许出现**白名单内的**环境变量 —— 整份 ``os.environ``
   会把路径、临时目录、CI 标记全卷进来，既不可复现又扩大泄密面；
3. 主机事实（git commit、dirty paths、docker 版本）必须与运行时
   **同一时刻**取到，不能从别处抄。

P0 原先把这段逻辑写在 ``experiments/scripts/run_p0_formal.py`` 里。
P1 需要同样的快照，若各写一份，两边迟早漂移 —— 漂移的后果不是「少一个
字段」，而是「PRE 与 POST 用了不同口径」，于是「执行期间环境是否变化」
这个问题永远无法回答。因此本模块成为唯一实现，P0 改为从这里取。

``images`` 字段的语义
---------------------
本模块**不**决定 ``images`` 里放什么，由调用方显式传入。原因是两阶段的
需求不同：

* P0 一次 RUN 跑多个实例，关心「本合同钉住的镜像集合」；
* P1 一次 RUN 只跑一个实例，关心「Agent 实际运行在哪个镜像上」。

P1 传的是**本地 image ID**（``docker image inspect`` 的 ``Id``）而不是
registry 的 index digest：``DQ-GATE-EVAL-001`` 要比对的是「Agent 侧镜像」
与「评测器侧镜像」是否**同一份镜像**，只有本地 image ID 能回答这个问题
——index digest 是索引的哈希，同一索引下的平台镜像共享它，比对它无法
区分「基础镜像」与「基础镜像 + test patch 烘焙层」。
"""

from __future__ import annotations

import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

#: 只采集这几项环境变量进快照。
SNAPSHOT_ENV_KEYS = (
    "TZ",
    "LANG",
    "LC_ALL",
    "PYTHONHASHSEED",
    "PYTHONDONTWRITEBYTECODE",
    "MYPAPER_HOST_PROFILE",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(workspace_root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True, cwd=workspace_root,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "git rev-parse HEAD 失败：{}".format((proc.stderr or "").strip()[:200]))
    return (proc.stdout or "").strip()


def git_dirty_paths(workspace_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        capture_output=True, text=True, cwd=workspace_root,
    )
    if proc.returncode != 0:
        return []
    return [
        line[3:].strip().strip('"')
        for line in (proc.stdout or "").splitlines()
        if line
    ]


def docker_server_version() -> str:
    proc = subprocess.run(
        ["docker", "version", "--format", "{{.Server.Version}}"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return "unknown"
    return (proc.stdout or "").strip() or "unknown"


def docker_image_id(image_ref: str) -> str:
    """取本地镜像 ID（``sha256:...``）。

    取不到时返回空串：调用方据此判定「无法确认 Agent 侧镜像」，
    而**不是**假定隔离成立。
    """
    proc = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image_ref],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return ""
    return (proc.stdout or "").strip()


def capture_snapshot(
    phase: str,
    run_id: str,
    *,
    host_profile: str,
    images: Mapping[str, str] | None = None,
    image_digests_resolved: Mapping[str, str] | None = None,
    workspace_root: Path,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """采集一份环境快照。

    参数
    ----
    phase
        ``pre`` / ``post``。
    images
        ``镜像名 -> sha256``。语义由调用方定义（见模块文档）。
    image_digests_resolved
        ``镜像名 -> 钉住的 digest``。用于回指「本次执行的镜像是按哪个
        digest 钉住的」，与 ``images`` 的本地视角互补。
    extra_env
        额外要写入 ``environment_variables`` 的键值（已由调用方脱敏）。
    """
    uname = platform.uname()
    snapshot: dict[str, Any] = {
        "schema_version": "2.0",
        "phase": phase,
        "capture_mode": "observed",
        "captured_at": utc_now(),
        "run_id": run_id,
        "host": {
            "host_id": host_profile or os.environ.get(
                "MYPAPER_HOST_PROFILE", "UNRESOLVED"),
            "os_family": (
                "windows" if platform.system().lower().startswith("win")
                else "darwin" if platform.system().lower() == "darwin"
                else "linux"
            ),
            "os_release": platform.platform(),
            "kernel_version": uname.version,
            "cpu_model": platform.processor() or "unknown",
            "cpu_count": os.cpu_count() or 1,
            "container_runtime": "docker {}".format(docker_server_version()),
        },
        "runtime": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "locale": os.environ.get("LANG") or os.environ.get("LC_ALL") or "",
            "timezone": os.environ.get("TZ", ""),
        },
        "environment_variables": {
            k: os.environ[k] for k in SNAPSHOT_ENV_KEYS if k in os.environ
        },
        "git": {
            "commit": git_head(workspace_root),
            "clean_tree": not git_dirty_paths(workspace_root),
            "dirty_paths": git_dirty_paths(workspace_root),
        },
        "redaction": {"redacted_key_count": 0},
    }
    if extra_env:
        snapshot["environment_variables"].update(dict(extra_env))
    if images:
        snapshot["images"] = dict(images)
    if image_digests_resolved:
        snapshot["image_digests_resolved"] = dict(image_digests_resolved)
    return snapshot


def write_snapshot(snapshot: Mapping[str, Any], path: Path) -> Path:
    """写快照（JSON，2 空格缩进，行尾换行）。"""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(snapshot), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


__all__ = [
    "SNAPSHOT_ENV_KEYS",
    "capture_snapshot",
    "docker_image_id",
    "docker_server_version",
    "git_dirty_paths",
    "git_head",
    "sha256_file",
    "utc_now",
    "write_snapshot",
]
