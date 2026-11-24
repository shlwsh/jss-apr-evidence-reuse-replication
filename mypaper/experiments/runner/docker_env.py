"""容器执行层：容器生命周期、命令执行、工作树与环境指纹。

三个职责
--------

1. **容器生命周期**：用固定 digest 的镜像起一个**无网络**容器，
   Agent 的每一条命令都在其中执行；
2. **命令执行**：统一超时、统一截断、统一记录退出码与墙钟时间；
3. **指纹计算**：``h_patch``（工作树指纹）与 ``h_env``（环境指纹），
   供 EES 的证据有效性判定使用。

无网络是硬要求
--------------
Agent 容器一律 ``--network none``。理由不是省流量，而是**排除泄漏通道**：
若容器能出网，它就可以自行下载答案（甚至访问 SWE-bench 的公开 PR），
此时 ``Y`` 与「模型能力」之间的因果链就断了。模型推理请求由**宿主侧**
发往本地网关（``172.19.50.70:4000``），容器本身不参与网络。

指纹的定义
----------
``h_patch``
    工作树指纹 = ``git diff``（含新增文件）的 SHA-256。代码、配置、
    生成文件的任何改动都会改变它 —— 这正是 R03（证据跨补丁失效）
    得以成立的前提。
``h_env``
    环境指纹 = 镜像 digest + 解释器版本 + 锁定依赖（``pip freeze``）
    + 仓库 HEAD + 关键环境变量（TZ/LC_ALL）的 SHA-256。

``h_env`` 在容器启动时算一次并缓存：镜像内环境在一次 RUN 内不变，
重复计算只是浪费墙钟时间（``pip freeze`` 每次约 2 秒）。
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Any

#: 容器内 testbed 环境的 bin 目录，必须前置到 PATH，
#: 否则 ``python`` 会落到 base python（无 Django，测试会静默"跑过了"）。
TESTBED_BIN_DIR = "/opt/miniconda3/envs/testbed/bin"

#: 与 P0 保持一致的环境变量：locale/TZ 会直接影响测试结果。
RUNTIME_ENV = {
    "TZ": "UTC",
    "LC_ALL": "C.UTF-8",
    "LANG": "C.UTF-8",
    "PYTHONHASHSEED": "0",
    "PYTHONDONTWRITEBYTECODE": "1",
}

#: 单条命令的输出截断长度（字符）。超长输出会让模型上下文爆炸，
#: 而模型真正需要的通常是末尾的报错信息。
MAX_OUTPUT_CHARS = 8000


class DockerError(RuntimeError):
    """Docker 调用失败。"""


@dataclass
class CommandResult:
    """一次容器内命令的执行结果。"""

    command: str
    exit_code: int
    stdout: str
    stderr: str
    wall_seconds: float
    timed_out: bool = False

    @property
    def output(self) -> str:
        return (self.stdout or "") + ("\n" if self.stdout and self.stderr else "") + (self.stderr or "")

    def truncated(self, limit: int = MAX_OUTPUT_CHARS) -> str:
        text = self.output
        if len(text) <= limit:
            return text
        head = text[: limit // 3]
        tail = text[-(limit - len(head)):]
        return "{}\n... [中间 {} 字符被截断] ...\n{}".format(
            head, len(text) - limit, tail)


def docker_version() -> str:
    proc = subprocess.run(
        ["docker", "version", "--format", "{{.Server.Version}}"],
        capture_output=True, text=True)
    if proc.returncode != 0:
        return "unknown"
    return proc.stdout.strip() or "unknown"


class Container:
    """一个已启动的容器。"""

    def __init__(self, name: str, image_ref: str, image_digest: str) -> None:
        self.name = name
        self.image_ref = image_ref
        self.image_digest = image_digest
        self._env_hash: str | None = None

    # -- 生命周期 ----------------------------------------------------------

    @classmethod
    def start(
        cls,
        image_ref: str,
        image_digest: str,
        name: str,
        workdir: str = "/testbed",
    ) -> "Container":
        cmd = [
            "docker", "run", "-d",
            "--name", name,
            "--network", "none",
            "-w", workdir,
        ]
        for k, v in RUNTIME_ENV.items():
            cmd += ["-e", "{}={}".format(k, v)]
        cmd += [image_ref, "sleep", "infinity"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise DockerError(
                "容器启动失败（exit={}）：{}".format(proc.returncode, proc.stderr.strip()[:400]))
        return cls(name=name, image_ref=image_ref, image_digest=image_digest)

    def remove(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.name],
                       capture_output=True, text=True)

    # -- 命令执行 ----------------------------------------------------------

    def exec(
        self,
        command: str,
        timeout: int = 600,
        stdin_data: bytes | None = None,
    ) -> CommandResult:
        """在容器内执行一条 shell 命令。

        PATH 前置在 shell 内部完成（``export PATH=...``）而不是用 ``-e`` 覆盖：
        覆盖会连 ``/bin``、``/usr/bin`` 一起丢掉，连 ``sh`` 自身都找不到。
        """
        shell_cmd = "export PATH={bin}:$PATH; {cmd}".format(
            bin=TESTBED_BIN_DIR, cmd=command)
        args = ["docker", "exec"]
        if stdin_data is not None:
            args.append("-i")
        args += [self.name, "sh", "-lc", shell_cmd]

        started = time.time()
        try:
            proc = subprocess.run(
                args,
                input=stdin_data,
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(
                command=command,
                exit_code=124,
                stdout="",
                stderr="timeout after {}s".format(timeout),
                wall_seconds=round(time.time() - started, 3),
                timed_out=True,
            )
        return CommandResult(
            command=command,
            exit_code=proc.returncode,
            stdout=proc.stdout.decode("utf-8", errors="replace"),
            stderr=proc.stderr.decode("utf-8", errors="replace"),
            wall_seconds=round(time.time() - started, 3),
        )

    # -- 工作树 ------------------------------------------------------------

    def worktree_diff(self) -> str:
        """返回工作树相对 HEAD 的完整 diff（含新增文件）。

        用独立的 ``GIT_INDEX_FILE`` 而不是改仓库自身的 index：
        评测阶段还要在同一个工作树上应用模型补丁，索引被污染会让
        「Agent 改了什么」与「评测时改了什么」纠缠在一起。
        """
        cmd = (
            "cd /testbed && "
            "export GIT_INDEX_FILE=/tmp/mypaper_worktree_idx && "
            "git read-tree HEAD && git add -A . && "
            "git diff --cached --binary"
        )
        res = self.exec(cmd, timeout=120)
        return res.stdout or ""

    def changed_files(self) -> list[str]:
        cmd = (
            "cd /testbed && "
            "export GIT_INDEX_FILE=/tmp/mypaper_worktree_idx && "
            "git read-tree HEAD && git add -A . && "
            "git diff --cached --name-only"
        )
        res = self.exec(cmd, timeout=120)
        return [ln for ln in (res.stdout or "").splitlines() if ln.strip()]

    def worktree_hash(self) -> str:
        """``h_patch``：工作树指纹。"""
        diff = self.worktree_diff()
        return hashlib.sha256(diff.encode("utf-8")).hexdigest()

    def reset_worktree(self) -> None:
        """把工作树恢复到 HEAD（评测前的清场，保证只评估模型补丁）。"""
        self.exec("cd /testbed && git checkout -- . && git clean -fdq", timeout=120)

    def apply_patch(self, patch_text: str, timeout: int = 120) -> CommandResult:
        """在工作树上应用补丁（评测阶段用）。"""
        if not patch_text.strip():
            return CommandResult(
                command="git apply -", exit_code=0, stdout="", stderr="",
                wall_seconds=0.0)
        return self.exec(
            "cd /testbed && git apply -p1 -",
            timeout=timeout,
            stdin_data=patch_text.encode("utf-8"),
        )

    # -- 环境指纹 ----------------------------------------------------------

    def env_hash(self) -> str:
        """``h_env``：环境指纹（容器生命周期内只算一次）。"""
        if self._env_hash is not None:
            return self._env_hash
        probe = (
            "cd /testbed && "
            "python -V 2>&1; "
            "pip freeze 2>/dev/null | LC_ALL=C sort; "
            "git rev-parse HEAD; "
            "echo TZ=$TZ LC_ALL=$LC_ALL LANG=$LANG PYTHONHASHSEED=$PYTHONHASHSEED"
        )
        res = self.exec(probe, timeout=180)
        payload = "\n".join([
            "image_digest=" + self.image_digest,
            "workdir=/testbed",
            res.stdout or "",
        ])
        self._env_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self._env_hash

    def source_state(self) -> dict[str, Any]:
        """核对容器内源码是否仍处于 base_commit 语义下（P0 的信任前提）。

        判定的是**内容**是否等价，不是文件清单：SWE-bench 镜像的 HEAD
        通常是 base_commit 之上的一个空提交，且存在大量 chmod 造成的
        权限位差异。只看 ``--name-only`` 会把健康环境误判为漂移。
        """
        probe = (
            "cd /testbed && "
            "echo __HEAD__=$(git rev-parse HEAD) && "
            "echo __CONTENT_CHANGED__=$(git status --porcelain | wc -l)"
        )
        res = self.exec(probe, timeout=60)
        out = res.stdout or ""
        head = ""
        changed = ""
        for line in out.splitlines():
            if line.startswith("__HEAD__="):
                head = line.split("=", 1)[1].strip()
            elif line.startswith("__CONTENT_CHANGED__="):
                changed = line.split("=", 1)[1].strip()
        return {
            "container_head": head,
            "content_changed_file_count": int(changed) if changed.isdigit() else None,
        }


__all__ = [
    "Container",
    "CommandResult",
    "DockerError",
    "MAX_OUTPUT_CHARS",
    "RUNTIME_ENV",
    "TESTBED_BIN_DIR",
    "docker_version",
]
