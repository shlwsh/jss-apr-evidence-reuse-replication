"""P0 环境核验（容器模式）—— 逐实例在 SWE-bench 镜像内判定 ``infra_valid``。

为什么要有容器模式
------------------
宿主机模式（``p0_env_verification.py``）要求在宿主上逐实例建工作区并
``pip install -e .``。本机宿主是 Windows + POSIX locale，实测退化严重：
12873 个用例里 8 failures + 36 errors，失败原因多为宿主环境属性而非仓库缺陷。

容器模式下每个实例的测试栈跑在镜像自带的 conda 环境 ``testbed`` 内，
宿主环境差异被完全隔离。

信任基础（已实测，不得跳过）
----------------------------
镜像内 ``/testbed`` 的 HEAD **不是** manifest 里的 ``base_commit``，
而是一个名为 ``SWE-bench`` 的空提交。这一点必须逐实例核实，否则
「容器内跑测试」跑的就不是该实例的代码状态。实测::

    git diff --name-only <base_commit> <HEAD>  ->  0 行
    git merge-base --is-ancestor <base_commit> HEAD ->  yes

判定口径（与 ``dataset_policy.yaml#infra_invalid_criteria`` 一一对应）
------------------------------------------------------------------
``valid``
    环境可用：容器可启动、源码状态等于 base_commit、测试栈执行成功、
    收集到 ``> 0`` 个用例、且**官方 PASS_TO_PASS 基线内的用例全部通过**。
``infra_invalid``
    触发以下任一条：
      * 容器启动失败
      * 镜像 digest 缺失 / 不可用
      * 源码状态不等于 base_commit（``container_source_not_at_base_commit``）
      * 测试未收集（collected == 0，R05）
      * 收集数无法解析（``undetermined``，不可默认成 0）
      * **PASS_TO_PASS 基线内的用例失败** —— 官方 harness 下这些用例必须通过，
        它们失败说明本环境确实坏了

为什么 P0 不把「有用例失败」直接记成 invalid_fix
------------------------------------------------
P0 阶段**不施加任何补丁**，仓库停在 base_commit。此时失败用例是**预期之内**的：
SWE-bench 实例的 FAIL_TO_PASS 用例在修复前本来就失败，把它们记成
"算法失败（invalid_fix）"是把不存在的算法失败凭空造出来。

P0 的问题只有一个：**测试栈能不能跑起来**。所以失败用例一律归入
``baseline_failures`` 并完整记录在 raw 里，不影响 infra_valid 判定 ——
除非它落在官方 PASS_TO_PASS 列表内。

基线数据
--------
``--baseline`` 指向 SWE-bench Verified 数据集（本地缓存）。
交叉核对用：该实例 PASS_TO_PASS 列表内的用例名若出现在本次失败清单中，
即判定环境不可用。

不做什么
--------
* 不联网。``--network none``。
* 不施加 gold patch / test patch（D1 治理约束：不查询 patch 内容）。
* 不写 ``datasets_manifest.csv`` 的 ``infra_valid`` 列 —— 按治理规则该列
  须人工在核验通过后回填。

输出
----
``--out`` 指向的 JSON：逐实例结论 + 汇总计数 + 运行时元数据。

用法
----
    python -m experiments.scripts.p0_env_verification_container \
        --profile django \
        --contract experiments/contracts/EXP-ENV-P0-DJANGO-V3.json \
        --baseline E:/cactus-data/swebench/verified/78f471bf.../cactus_tasks_eval_augmented.jsonl \
        --out experiments/runs/RUN-.../raw/p0_env_verification.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROFILES_DIR = Path("profiles")
MANIFEST = Path("datasets/manifests/datasets_manifest.csv")

EXIT_OK = 0
EXIT_INFRA_INVALID = 2
EXIT_USAGE = 4

# 镜像内 testbed 环境的 bin 目录。把它前置到 PATH 后，画像里写的
# ``python tests/runtests.py`` 原样即可执行 —— 该字符串是被合同
# ``workload.sha256`` 哈希锁定的证据，改写它等于让实测命令与合同声明脱节。
# 前置 PATH 同时保证 ``python`` 解析到带 Django 的解释器，
# 而不是回退到 base python（无 Django，会静默变成「跑过了」）。
TESTBED_BIN_DIR = "/opt/miniconda3/envs/testbed/bin"

# compose（experiments/compose/p0_envcheck.compose.yaml）声明的环境变量。
# locale / TZ 会直接影响测试结果（排序、日期序列化），不能省。
RUNTIME_ENV = {
    "TZ": "UTC",
    "LC_ALL": "C.UTF-8",
    "LANG": "C.UTF-8",
    "PYTHONHASHSEED": "0",
    "PYTHONDONTWRITEBYTECODE": "1",
    # 避免 qemu/仿真下 stdout 全缓冲导致超时前零输出、误判 test_timeout。
    "PYTHONUNBUFFERED": "1",
}


def docker_platform_args(image_platform: str | None = "linux/amd64") -> list[str]:
    """在非 amd64 宿主上强制 ``--platform``，避免无输出挂死。

    本仓库 SWE-bench Django 评测镜像均为 ``linux/amd64``。宿主机若为
    aarch64，省略 ``--platform`` 时 Docker 仅告警仍可启动，但完整
    ``runtests.py`` 实测会出现 1800s 内 stdout 为空的挂死（T08 V12）。
    显式声明平台后串行跑可在数秒内产出 Importing 日志。
    """
    if not image_platform:
        return []
    try:
        host = subprocess.check_output(["uname", "-m"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        host = ""
    if host in {"x86_64", "amd64"}:
        return []
    return ["--platform", image_platform]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_collected(stdout: str, stderr: str = "") -> int | None:
    """从 runtests.py 输出里解析测试收集数。

    必须同时读 stdout 与 stderr
    --------------------------
    ``unittest.TextTestRunner`` 的摘要（``Ran N tests`` / ``OK`` /
    ``FAILED (...)``）走 ``sys.stderr``，逐用例明细 ``test_x ... ok`` 才走
    ``sys.stdout``。只读 stdout 时，一个跑了 12873 个用例、其中 6 个失败的
    健康实例会被记成 ``undetermined``。

    两种摘要行都要认得：Django 自研 runner 输出 ``Found N test(s).``，
    unittest 输出 ``Ran N tests in Xs``。

    解析不到返回 None（"无法判定"），**不返回 0**（"确实没收集到"）——
    这是两种不同结论，混为一谈会直接翻转 infra_valid 判定。
    """
    blob = "{}\n{}".format(stdout, stderr)

    hits = re.findall(r"Found\s+(\d+)\s+tests?\b", blob)
    if hits:
        return int(hits[-1])

    hits = re.findall(r"Ran\s+(\d+)\s+tests?\b", blob)
    if hits:
        return int(hits[-1])

    return None


def parse_failures(stdout: str, stderr: str) -> list[dict]:
    """提取失败/错误用例，保留完整限定名。

    必须保留完整限定名（``module.Class.method``）而不是只用方法名：
    不同模块可以有同名方法（实测 ``inspectdb`` 与 ``admin_docs`` 都有
    ``test_custom_fields``），只留方法名会与 PASS_TO_PASS 交叉核对时误配。
    """
    blob = "{}\n{}".format(stdout, stderr)
    out: list[dict] = []
    for line in blob.splitlines():
        if not line.startswith(("FAIL: ", "ERROR: ")):
            continue
        rest = line.split(":", 1)[1].strip()
        # 形式: ``test_x (module.Class)`` —— 括号里是限定路径
        m = re.match(r"^(\S+)\s+\(([^)]+)\)\s*$", rest)
        if m:
            method, qual = m.group(1), m.group(2)
            # 完整限定名永远是 限定路径 + 方法名。
            # 不能因为限定路径里含 '.' 就只保留限定路径 —— 那会丢掉方法名，
            # 并让同名用例（三个 timezones 用例都叫不同方法但同属一个类）
            # 在记录里退化成无法区分的重复项。
            qualified = "{}.{}".format(qual, method)
        else:
            method = rest
            qualified = rest
        out.append({
            "qualified_name": qualified,
            "method": method,
            "kind": "FAIL" if line.startswith("FAIL: ") else "ERROR",
        })
    return out


def collect_manifest(instances: list[str] | None, split: str | None) -> list[dict]:
    with MANIFEST.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if split:
        rows = [r for r in rows if r["split"] == split]
    if instances:
        keep = set(instances)
        rows = [r for r in rows if r["instance_id"] in keep]
    return rows


def load_baseline(path: Path) -> dict:
    """加载仓库内的 SWE-bench 基线注册表。

    格式见 ``datasets/baselines/swe-bench-verified_baseline.json``：
    顶层 ``instances`` 映射 instance_id -> {pass_to_pass, fail_to_pass, ...}。

    为什么不直接读上游 jsonl：上游文件在仓库外，而门禁的 ``resolve_under``
    禁止绝对路径与逃出 code_root 的路径，基线无法被 G1 做实质核对。
    注册表是提取后的仓库内制品，哈希可被 G1 重算比对。
    """
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    instances = doc.get("instances")
    if not isinstance(instances, dict):
        raise ValueError(
            "基线文件格式不符：顶层缺少 instances 映射（{}）".format(path))
    return instances


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return [value]
    if isinstance(value, list):
        return value
    return [value]


def baseline_failures_match(baseline_rec: dict | None, failures: list[dict]) -> list[str]:
    """返回落在官方 PASS_TO_PASS 内的失败用例名。

    官方 PASS_TO_PASS 条目的形式是 ``test_x (module.Class)``（Django
    log_parser 的格式），所以比较时统一拆成「方法名 + 限定前缀」，
    再与实测的限定名比对。

    刻意**不做**子串匹配：实测中 ``inspectdb`` 与 ``admin_docs`` 各有一个
    ``test_custom_fields``，子串匹配会把不相干的用例判成基线内失败。
    """
    if not baseline_rec:
        return []
    p2p = _as_list(baseline_rec.get("pass_to_pass")
                   or baseline_rec.get("PASS_TO_PASS"))
    p2p_norm = set()
    p2p_bare = set()
    for entry in p2p:
        text = str(entry).strip()
        m = re.match(r"^(\S+)\s+\(([^)]+)\)\s*$", text)
        if m:
            method, qual = m.group(1), m.group(2)
            p2p_norm.add("{}.{}".format(qual, method))
        elif "." in text:
            p2p_norm.add(text)
        else:
            # 官方条目只给了方法名（无括号、无限定路径）。单独收在一处，
            # 只在实测也拿不到限定路径时才允许按方法名比对。
            p2p_bare.add(text)

    hits = []
    for f in failures:
        qn = f["qualified_name"]
        if qn in p2p_norm:
            hits.append(qn)
            continue
        if "." not in qn and qn in p2p_bare:
            hits.append(qn)
    return hits


def source_state_verdict(content_changed: str | None,
                         ancestor: str | None) -> str | None:
    """探针标记 -> 源码状态是否可用。

    返回 ``None`` 表示可用，否则返回 ``reason_code``。

    判据只有两条，且都必须实测：

    * ``__CONTENT_CHANGED__ == "0"`` —— base_commit 与 HEAD 之间无内容差异。
      仅 chmod 造成的权限位差异不算差异（见 ``verify_instance`` 里的说明）。
    * ``__ANCESTOR__ == "yes"`` —— base_commit 是 HEAD 的祖先，
      排除镜像里根本没有该实例基线的情况。

    标记取不到（``None``）一律判为不可用：探针没跑出结果就放行，
    等于把"没验"当成"验过了"。
    """
    if content_changed != "0" or ancestor != "yes":
        return "container_source_not_at_base_commit"
    return None


def build_docker_cmd(image_ref: str, bin_dir: str, test_command: str) -> list[str]:
    cmd = ["docker", "run", "--rm", "--network", "none", "-w", "/testbed"]
    cmd += docker_platform_args()
    for k, v in RUNTIME_ENV.items():
        cmd += ["-e", "{}={}".format(k, v)]
    cmd.append(image_ref)
    # PATH 在 shell 内前置，而不是用 -e 覆盖：覆盖会连 /bin、/usr/bin 一起丢掉，
    # 连 sh 本身都找不到（exec: "sh": executable file not found in $PATH）。
    # $PATH 必须由 shell 自己展开，所以只能写在命令串里。
    shell_cmd = "export PATH={bin}:$PATH; {cmd}".format(
        bin=bin_dir, cmd=test_command)
    cmd += ["sh", "-lc", shell_cmd]
    return cmd


def runner_parallel_args(parallel: str) -> str:
    """把 ``--parallel`` 渲染成 Django 自研 runner 认得的参数串。

    为什么默认串行（``--parallel 1``）
    ----------------------------------
    该 Django 版本（2.2.dev20180625180104）的并行 runner 在容器内会崩溃：
    ``multiprocessing.pool`` 的 worker 抛出

        _pickle.PicklingError: Can't pickle <function static ...>:
        it's not the same object as
        django.contrib.admin.templatetags.admin_static.static

    该异常经 ``django.test.runner.check_picklable`` 冒泡后，
    unittest 摘要行（``Ran N tests``）**从未输出**，收集数因而无法解析，
    实例被记为 ``undetermined``。实测 django__django-10097：
    并行下 collected=None，串行下 collected=12311 且官方 PASS_TO_PASS
    基线内零失败（即环境健康）。台账见 ``regression_ledger.yaml`` G-7。

    并行不是「更快所以更好」：它在这里牺牲了判定确定性。
    拿不到收集数就无法回答 P0 的唯一问题（测试栈能否跑起来），
    而拿不到确定结论的加速没有价值。P0 的目的不是压时间，
    所以默认串行；要并行必须显式传 ``--parallel`` 并承担上述风险。
    """
    return "" if parallel == "auto" else "--parallel {}".format(parallel)


def run_step(cmd: list[str], timeout_s: int, label: str) -> dict:
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        # 保留已产出的部分日志，便于区分「真挂死」与「仅超时」。
        # 并尽力杀掉可能残留的 docker 容器（SIGKILL docker-cli 时偶发孤儿）。
        partial_out = (exc.stdout or b"") if isinstance(exc.stdout, (bytes, bytearray)) else (exc.stdout or "")
        partial_err = (exc.stderr or b"") if isinstance(exc.stderr, (bytes, bytearray)) else (exc.stderr or "")
        if isinstance(partial_out, (bytes, bytearray)):
            partial_out = partial_out.decode("utf-8", errors="replace")
        if isinstance(partial_err, (bytes, bytearray)):
            partial_err = partial_err.decode("utf-8", errors="replace")
        if cmd and cmd[0] == "docker" and "run" in cmd:
            try:
                # 从 image ref 粗杀同镜像残留（best-effort，不阻塞主路径）
                img = next((a for a in cmd if a.startswith("swebench/") or "@sha256:" in a), "")
                if img:
                    subprocess.run(
                        ["bash", "-lc",
                         "docker ps -q --filter ancestor=%s | xargs -r docker kill" % img.split("@")[0]],
                        capture_output=True, timeout=30)
            except Exception:
                pass
        return {
            "step": label,
            "command": " ".join(cmd),
            "exit_code": None,
            "timed_out": True,
            "wall_time_s": round(time.time() - started, 3),
            "stdout": partial_out,
            "stderr": (partial_err + "\ntimeout after {}s".format(timeout_s)).strip(),
        }
    return {
        "step": label,
        "command": " ".join(cmd),
        "exit_code": proc.returncode,
        "timed_out": False,
        "wall_time_s": round(time.time() - started, 3),
        "stdout": proc.stdout or "",
        "stderr": proc.stderr or "",
    }


def _extract_marker(text: str, marker: str) -> str:
    m = re.search(r"^{}=(\S*)$".format(re.escape(marker)), text, re.MULTILINE)
    return m.group(1) if m else ""


def verify_instance(
    row: dict,
    profile: dict,
    image_spec: dict,
    timeout_s: int,
    bin_dir: str,
    baseline_rec: dict | None,
    parallel: str = "1",
) -> dict:
    instance_id = row["instance_id"]
    base_commit = row["base_commit"]
    image_ref = "{}@{}".format(image_spec["repository"], image_spec["digest"])

    env = profile.get("environment", {})
    test_command = env.get("setup", {}).get("test_command", "python tests/runtests.py")

    # 每次进容器先核对源码状态。这是本脚本存在的信任前提，
    # 不能只在报告里声称，必须逐实例实测并留证。
    #
    # 判定的是**内容**是否等价，不是文件清单是否一致
    # ----------------------------------------------------
    # SWE-bench 镜像的 HEAD 通常不是 base_commit 本身，而是其上再叠一个
    # "SWE-bench" 环境准备提交（conda 装包后统一提交）。实测 10 个镜像中
    # 有 2 个（django-10914 / 11179）HEAD 比 base_commit 多出 6042 / 6060
    # 个文件差异，但 ``git diff --shortstat`` 显示
    # ``0 insertions(+), 0 deletions(-)`` —— 全部是 chmod 造成的权限位差异。
    #
    # 只看 ``git diff --name-only`` 会把这些权限位变化算成源码漂移，
    # 把健康环境误判为 infra_invalid。所以这里用 ``git diff --raw``：
    # 该格式里每行是 ``:<oldmode> <newmode> <old_sha> <new_sha> M\t<path>``，
    # 只有 ``old_sha != new_sha`` 才是内容真的变了（对二进制文件同样成立，
    # 而 --numstat / --shortstat 对二进制会显示成 0，不可信）。
    probe_script = (
        "cd /testbed && "
        "echo __HEAD__=$(git rev-parse HEAD) && "
        "echo __FILE_COUNT__=$(git diff --name-only {base} HEAD | wc -l) && "
        "echo __CONTENT_CHANGED__=$(git diff --raw {base} HEAD "
        "| awk '$3 != $4' | wc -l) && "
        "echo __ANCESTOR__=$(git merge-base --is-ancestor {base} HEAD && echo yes || echo no)"
    ).format(base=base_commit)

    record: dict = {
        "instance_id": instance_id,
        "repo": row["repo"],
        "base_commit": base_commit,
        "split": row["split"],
        "layer_id": row.get("layer_id"),
        "image_ref": image_ref,
        "image_digest": image_spec["digest"],
        "infra_valid": "pending",
        "reason_code": None,
        "steps": {},
    }

    probe_cmd = (
        ["docker", "run", "--rm", "--network", "none", "-w", "/testbed"]
        + docker_platform_args()
        + [image_ref, "sh", "-lc", probe_script]
    )
    probe = run_step(probe_cmd, timeout_s, "probe")
    record["steps"]["probe"] = probe

    head = _extract_marker(probe.get("stdout", ""), "__HEAD__")
    file_count = _extract_marker(probe.get("stdout", ""), "__FILE_COUNT__")
    content_changed = _extract_marker(probe.get("stdout", ""), "__CONTENT_CHANGED__")
    ancestor = _extract_marker(probe.get("stdout", ""), "__ANCESTOR__")

    record["source_state"] = {
        "container_head": head,
        "base_commit": base_commit,
        "head_equals_base_commit": head == base_commit,
        "diff_file_count_vs_base": int(file_count) if (file_count or "").isdigit() else None,
        "content_changed_file_count": (
            int(content_changed) if (content_changed or "").isdigit() else None),
        "base_is_ancestor_of_head": ancestor == "yes",
    }

    if probe.get("exit_code") != 0:
        record["infra_valid"] = "infra_invalid"
        record["reason_code"] = "container_start_failed"
        return record

    # base_commit 与容器内 HEAD 之间存在**内容**差异，
    # 或 base_commit 根本不是 HEAD 的祖先 —— 环境前提不成立，
    # 不能拿这个环境测出来的任何数字当该实例的结论。
    # 仅权限位差异（file_count != 0 但 content_changed == 0）不算漂移。
    bad = source_state_verdict(content_changed, ancestor)
    if bad:
        record["infra_valid"] = "infra_invalid"
        record["reason_code"] = bad
        return record

    parallel_arg = runner_parallel_args(parallel)
    test_cmdline = " ".join(
        p for p in (test_command, "--verbosity 2", parallel_arg) if p)
    cmd = build_docker_cmd(image_ref, bin_dir, test_cmdline)
    test = run_step(cmd, timeout_s, "test")
    record["steps"]["test"] = test
    # 实测命令原样留证：并行度直接改变能否拿到收集数，
    # 事后只看 infra_valid 无法判断当时跑的是串行还是并行。
    record["runner_parallel"] = parallel

    collected = parse_collected(test.get("stdout", ""), test.get("stderr", ""))
    failures = parse_failures(test.get("stdout", ""), test.get("stderr", ""))
    record["collected"] = collected
    record["failed_count"] = len(failures)
    record["failed_tests"] = [f["qualified_name"] for f in failures]

    if test.get("timed_out"):
        record["infra_valid"] = "infra_invalid"
        record["reason_code"] = "test_timeout"
        return record

    if collected is None:
        record["infra_valid"] = "undetermined"
        record["reason_code"] = "collected_count_unparseable"
        return record

    if collected == 0:
        # R05：收集数为 0。这是环境坏掉，绝不能因为退出码看起来正常就放行。
        record["infra_valid"] = "infra_invalid"
        record["reason_code"] = "zero_tests_collected"
        return record

    # 基线交叉核对：官方 PASS_TO_PASS 内的用例失败 => 环境确实坏了。
    p2p_hits = baseline_failures_match(baseline_rec, failures)
    record["baseline_crosscheck"] = {
        "pass_to_pass_size": len(_as_list((baseline_rec or {}).get("pass_to_pass")
                                          or (baseline_rec or {}).get("PASS_TO_PASS"))),
        "fail_to_pass_size": len(_as_list((baseline_rec or {}).get("fail_to_pass")
                                          or (baseline_rec or {}).get("FAIL_TO_PASS"))),
        "failures_inside_pass_to_pass": p2p_hits,
        "baseline_available": baseline_rec is not None,
    }
    if p2p_hits:
        record["infra_valid"] = "infra_invalid"
        record["reason_code"] = "pass_to_pass_baseline_broken"
        return record

    # 其余失败：P0 未施加补丁，仓库停在 base_commit，失败是预期之内的基线现象。
    # 记入 baseline_failures，不影响 infra_valid。
    record["baseline_failures"] = [f["qualified_name"] for f in failures]
    record["infra_valid"] = "valid"
    record["reason_code"] = "tests_passed" if not failures else \
        "env_healthy_with_baseline_failures"
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="P0 环境核验（容器模式）：逐实例判定 infra_valid",
    )
    ap.add_argument("--profile", required=True, help="画像名，如 django")
    ap.add_argument("--contract", required=True, help="合同路径（提供镜像 digest）")
    ap.add_argument("--baseline", required=True,
                    help="SWE-bench Verified 数据集 jsonl（提供 PASS_TO_PASS 基线）")
    ap.add_argument("--instances", nargs="*", default=None, help="显式实例列表")
    ap.add_argument("--split", default=None, choices=["train", "dev", "final"])
    ap.add_argument("--limit", type=int, default=None, help="只核验前 N 个")
    ap.add_argument("--out", required=True, help="输出 JSON 路径")
    ap.add_argument("--timeout", type=int, default=1800, help="单实例超时秒数")
    ap.add_argument(
        "--bin-dir",
        default=TESTBED_BIN_DIR,
        help="容器内 testbed 环境 bin 目录（前置到 PATH）",
    )
    ap.add_argument(
        "--log-dir",
        default=None,
        help="可选：把逐实例 stdout/stderr 落盘到此目录（进 raw/ 证据链）",
    )
    ap.add_argument(
        "--parallel",
        default="1",
        help="Django runner 并行度。默认 1（串行）：该版本并行 runner 会因 "
             "PicklingError 崩溃并使收集数无法解析（台账 G-7）。"
             "传 auto 使用 runner 自带的并行默认值。",
    )
    args = ap.parse_args(argv)

    profile_path = PROFILES_DIR / "{}.yaml".format(args.profile)
    if not profile_path.is_file():
        print("error: 画像不存在 {}".format(profile_path), file=sys.stderr)
        return EXIT_USAGE
    contract_path = Path(args.contract)
    if not contract_path.is_file():
        print("error: 合同不存在 {}".format(contract_path), file=sys.stderr)
        return EXIT_USAGE
    baseline_path = Path(args.baseline)
    if not baseline_path.is_file():
        print("error: 基线数据集不存在 {}".format(baseline_path), file=sys.stderr)
        return EXIT_USAGE

    import yaml

    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    images = contract.get("images") or {}
    baseline = load_baseline(baseline_path)

    rows = collect_manifest(args.instances, args.split)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("error: 没有匹配到任何实例", file=sys.stderr)
        return EXIT_USAGE

    log_dir = Path(args.log_dir) if args.log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    started = time.time()
    for idx, row in enumerate(rows, 1):
        iid = row["instance_id"]
        spec = images.get(iid)
        if not spec:
            records.append({
                "instance_id": iid,
                "base_commit": row["base_commit"],
                "split": row["split"],
                "infra_valid": "infra_invalid",
                "reason_code": "image_digest_missing_in_contract",
                "steps": {},
            })
            continue
        print("[{}/{}] {}".format(idx, len(rows), iid), flush=True)
        rec = verify_instance(row, profile, spec, args.timeout, args.bin_dir,
                              baseline.get(iid), args.parallel)

        if log_dir:
            t = rec["steps"].get("test", {})
            (log_dir / "{}.stdout.log".format(iid)).write_text(
                t.get("stdout", ""), encoding="utf-8")
            (log_dir / "{}.stderr.log".format(iid)).write_text(
                t.get("stderr", ""), encoding="utf-8")

        print("      infra_valid={} collected={} failed={} baseline_fail={} ({:.1f}s)".format(
            rec["infra_valid"], rec.get("collected"), rec.get("failed_count"),
            len(rec.get("baseline_failures", []) or []),
            rec["steps"].get("test", {}).get("wall_time_s", 0.0)), flush=True)
        records.append(rec)

    summary: dict = {}
    for r in records:
        summary[r["infra_valid"]] = summary.get(r["infra_valid"], 0) + 1

    report = {
        "schema_version": "2.0",
        "stage": "P0_ENV_VERIFICATION",
        "execution_mode": "container",
        "tier": "exploratory",
        "claim_cap": "context_only",
        "profile": args.profile,
        "profile_version": profile.get("profile_version"),
        "profile_source_commit": (profile.get("source") or {}).get("commit"),
        "contract": {
            "path": contract_path.as_posix(),
            "experiment_id": contract.get("experiment_id"),
            "sha256": _sha256_file(contract_path),
        },
        "baseline": {
            "path": baseline_path.as_posix(),
            "sha256": _sha256_file(baseline_path),
            "source_commit": (contract.get("baseline") or {}).get("source_commit"),
            "instances_available": len(baseline),
        },
        "instances": len(records),
        "summary": summary,
        "runtime_metadata": {
            "bin_dir": args.bin_dir,
            # 并行度与判定确定性直接相关（台账 G-7），必须进运行时元数据：
            # 只看 infra_valid 无法区分当时跑的是串行还是并行。
            "runner_parallel": args.parallel,
            "runtime_env": RUNTIME_ENV,
            "network": "none",
            "timeout_s": args.timeout,
            "total_wall_time_s": round(time.time() - started, 3),
            "host_platform": sys.platform,
        },
        "source_state_check": (
            "逐实例实测 git diff --name-only <base_commit> <container HEAD> 与 "
            "merge-base --is-ancestor，两者均通过才采信该实例的收集数；"
            "见每条记录的 source_state 字段。"
        ),
        "baseline_failure_note": (
            "P0 不施加任何补丁，仓库停在 base_commit。此时失败用例是预期之内的"
            "（SWE-bench 的 FAIL_TO_PASS 用例在修复前本就失败），故记入 "
            "baseline_failures 而非 invalid_fix。只有落在官方 PASS_TO_PASS "
            "内的失败才判定环境不可用（reason_code=pass_to_pass_baseline_broken）。"
        ),
        "manifest_writeback": False,
        "manifest_writeback_note": (
            "本脚本不写 datasets_manifest.csv 的 infra_valid 列；"
            "真实取值须由人工在核验通过后回填。"
        ),
        "generated_at": _utc_now(),
        "records": records,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print()
    print("== P0 env verification (container / {}) ==".format(args.profile))
    print("instances : {}".format(len(records)))
    for k, v in sorted(summary.items()):
        print("  {:<16} {}".format(k, v))
    print("written   : {}".format(out.as_posix()))
    print("note      : manifest 的 infra_valid 未回填（需人工确认）")

    if summary.get("infra_invalid"):
        return EXIT_INFRA_INVALID
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())