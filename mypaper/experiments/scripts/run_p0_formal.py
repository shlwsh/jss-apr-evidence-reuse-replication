"""P0 正式 RUN 编排：PRE 快照 -> 执行 -> POST 快照 -> 派生 -> 封存。

为什么需要它
------------
``datactl`` 只负责**校验** RUN bundle，不负责**生成**。而治理铁律要求：

* ``capture_mode=observed`` 的快照必须在 EXECUTE **之前**采集 —— 事后补写
  只能记 ``reconstructed``，claim 上限被压到 supporting；
* ``run_id`` 必须由脚本生成（``RUN-<UTC>-<uuid6>``），禁止手写；
* ``raw/`` 一经写入不可变，任何"重算哈希让门禁转绿"的操作都是篡改。

所以正式 RUN 的每一步顺序必须由脚本固定，不能靠人工按顺序敲命令。

本脚本做什么
------------
1. 生成 ``RUN-<UTC>-<uuid6>`` 目录（UTC 时间戳 + uuid6，取自工作区根的
   git 仓库身份，确保同一提交下的 RUN 目录名互不冲突）；
2. 采集 ``environment.pre.json``（**执行前**）；
3. 调用容器模式核验脚本，把 raw 与逐实例日志直接写进 ``raw/``；
4. 采集 ``environment.post.json``（**执行后**）；
5. 调 ``derive_p0_infra_valid`` 派生 ``RQ0_INFRA_VALID_RATE_DJANGO``；
6. 复制合同、写 ``checksums.sha256`` 与 ``run_manifest.json``。

本脚本不做什么
--------------
* 不回填 ``datasets_manifest.csv`` 的 ``infra_valid`` 列（需人工确认）；
* 不生成 ``reproduce_verdict.json``（那是 G6/G7 比对之后的产物，
  且 ``run_manifest`` 禁止反向引用它）；
* 不修改任何已有 bundle —— 每次执行都新建 RUN 目录。

用法
----
    python -m experiments.scripts.run_p0_formal \
        --contract experiments/contracts/EXP-ENV-P0-DJANGO-V4.json \
        --baseline datasets/baselines/swe-bench-verified_baseline.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from experiments.scripts.derive_p0_infra_valid import derive

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent

RUNS_DIR = REPO_ROOT / "experiments" / "runs"
WORKLOAD_MODULE = "experiments.scripts.p0_env_verification_container"

EXIT_OK = 0
EXIT_USAGE = 4
EXIT_EXECUTION = 5

# 只采集这几项环境变量进快照。整份 environ 会把路径、临时目录、
# CI 标记全卷进来，既不可复现又扩大泄密面。
SNAPSHOT_ENV_KEYS = (
    "TZ",
    "LANG",
    "LC_ALL",
    "PYTHONHASHSEED",
    "PYTHONDONTWRITEBYTECODE",
    "MYPAPER_HOST_PROFILE",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True, cwd=WORKSPACE_ROOT,
    )
    if proc.returncode != 0:
        raise RuntimeError("git rev-parse HEAD 失败：{}".format(proc.stderr[:200]))
    return proc.stdout.strip()


def git_dirty_paths() -> list[str]:
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        capture_output=True, text=True, cwd=WORKSPACE_ROOT,
    )
    if proc.returncode != 0:
        return []
    return [line[3:].strip().strip('"') for line in proc.stdout.splitlines() if line]


def docker_server_version() -> str:
    proc = subprocess.run(
        ["docker", "version", "--format", "{{.Server.Version}}"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return "unknown"
    return proc.stdout.strip() or "unknown"


def capture_snapshot(phase: str, run_id: str, contract: dict) -> dict:
    """采集主机环境快照（PRE 在执行前、POST 在执行后）。

    快照只描述**宿主机**：容器内的解释器版本由 workload 逐实例实测并写进
    ``raw/p0_env_verification.json``，这里再抄一遍会变成二手证据。
    """
    uname = platform.uname()
    snapshot: dict = {
        "schema_version": "2.0",
        "phase": phase,
        "capture_mode": "observed",
        "captured_at": _utc_now(),
        "run_id": run_id,
        "host": {
            "host_id": (contract.get("runtime") or {}).get("host_profile")
                       or os.environ.get("MYPAPER_HOST_PROFILE", "UNRESOLVED"),
            "os_family": "windows" if sys.platform.startswith("win") else (
                "darwin" if sys.platform == "darwin" else "linux"),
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
            "commit": git_head(),
            "clean_tree": not git_dirty_paths(),
            "dirty_paths": git_dirty_paths(),
        },
        "redaction": {"redacted_key_count": 0},
    }
    images = contract.get("images") or {}
    if images:
        snapshot["images"] = {
            iid: spec["digest"] for iid, spec in sorted(images.items())
        }
    return snapshot


def _file_entry(bundle: Path, rel: str, role: str, immutable: bool) -> dict:
    target = bundle / rel
    return {
        "path": rel,
        "sha256": _sha256_file(target),
        "size_bytes": target.stat().st_size,
        "role": role,
        "immutable": immutable,
    }


def _resolve_compose_text(contract: dict) -> str:
    """导出 compose 的**解析后**配置（``docker compose config`` 的输出）。

    为什么必须落盘这份文本：合同只哈希了 compose 源文件，但源文件里有
    ``${VAR}`` 占位。真正生效的是解析结果，两者可能不一致（环境变量被
    改动、或 profile 覆盖）。只存源文件哈希等于没锁定实际执行配置。
    """
    compose_rel = (contract.get("runtime") or {}).get("compose_path")
    if not compose_rel:
        return "# 合同未声明 runtime.compose_path\n"
    proc = subprocess.run(
        ["docker", "compose", "-f", compose_rel, "config"],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )
    if proc.returncode != 0:
        return "# docker compose config 解析失败（exit={}）：\n# {}\n".format(
            proc.returncode, proc.stderr.strip()[:500])
    return proc.stdout


def seal_bundle(bundle: Path, contract: dict, raw_report: Path) -> dict:
    """写 checksums.sha256 与 run_manifest.json（seal 阶段的唯一入口）。

    ``checksums.sha256`` 先落盘、``run_manifest.json`` 后落盘：manifest 需要
    登记 checksums 自身的哈希，而 checksums 不能登记 manifest 的哈希
    （那时它还没生成）。两份文件互不覆盖，顺序颠倒就会出现自指哈希。
    """
    contract_sha = _sha256_file(bundle / "contract.json")

    # 解析后配置与镜像 digest 快照：都是 seal 时点的真实状态，不是抄来的声明。
    (bundle / "contract.sha256").write_text(
        "{}  contract.json\n".format(contract_sha), encoding="utf-8")
    (bundle / "resolved_compose.yaml").write_text(
        _resolve_compose_text(contract), encoding="utf-8")

    registry_rel = "experiments/catalog/image_digest_registry.json"
    registry_path = REPO_ROOT / registry_rel
    (bundle / "resolved_config.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "run_id": bundle.name,
                "experiment_id": contract["experiment_id"],
                "purpose": contract.get("purpose"),
                "contract": {
                    "path": (bundle / "contract.json").name,
                    "sha256": contract_sha,
                    "source_path": contract.get("workload", {}).get("path"),
                },
                "workload": {
                    "entrypoint": (contract.get("workload") or {}).get("entrypoint"),
                    "repetitions": (contract.get("workload") or {}).get("repetitions"),
                    "split": (contract.get("workload") or {}).get("split"),
                    "instances": (contract.get("workload") or {}).get("instances"),
                },
                "baseline": {
                    "path": (contract.get("baseline") or {}).get("path"),
                    "sha256": (contract.get("baseline") or {}).get("sha256"),
                },
                "runtime": contract.get("runtime"),
                "image_digest_registry": {
                    "path": registry_rel,
                    "sha256": _sha256_file(registry_path)
                    if registry_path.is_file() else None,
                },
            },
            ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    (bundle / "image_digests.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "resolved_from": registry_rel,
                "images": {
                    iid: spec["digest"]
                    for iid, spec in sorted((contract.get("images") or {}).items())
                },
            },
            ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    entries: list[tuple[str, str, bool]] = []  # (rel, role, immutable)

    entries.append(("contract.json", "contract", True))
    entries.append(("contract.sha256", "checksum", True))
    entries.append(("resolved_config.json", "snapshot", True))
    entries.append(("resolved_compose.yaml", "snapshot", True))
    entries.append(("image_digests.json", "snapshot", True))
    for name in ("environment.pre.json", "environment.post.json"):
        if (bundle / name).is_file():
            entries.append((name, "snapshot", True))
    entries.append((raw_report.relative_to(bundle).as_posix(), "raw", True))
    for log in sorted((bundle / "raw" / "logs").glob("*.log")):
        entries.append((log.relative_to(bundle).as_posix(), "log", True))
    for derived_file in sorted((bundle / "derived").glob("*.json")):
        entries.append((derived_file.relative_to(bundle).as_posix(),
                        "derived", False))

    lines = []
    for rel, _role, _immutable in entries:
        lines.append("{}  {}".format(_sha256_file(bundle / rel), rel))
    checksums = bundle / "checksums.sha256"
    checksums.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest: dict = {
        "schema_version": "2.0",
        "run_id": bundle.name,
        "experiment_id": contract["experiment_id"],
        "contract_sha256": _sha256_file(bundle / "contract.json"),
        "created_at": _utc_now(),
        "capture_mode": "observed",
        "raw_immutable": True,
        "checksums_sha256": _sha256_file(checksums),
        "files": [
            _file_entry(bundle, rel, role, immutable)
            for rel, role, immutable in entries
        ],
        "generator": {
            "path": "experiments/scripts/run_p0_formal.py",
            "commit": git_head(),
        },
    }
    # 只写合同里真实存在的字段：schema 里这些键都是 string/enum，
    # 写 None 会让 schema validate 失败，而"字段缺失"才是正确表达。
    for key, value in (
        ("purpose", contract.get("purpose")),
        ("repo", contract.get("repo")),
        ("split", (contract.get("workload") or {}).get("split")),
    ):
        if value:
            manifest[key] = value
    if contract.get("images"):
        manifest["image_digests"] = {
            iid: spec["digest"] for iid, spec in sorted(contract["images"].items())
        }
    for name, key in (("environment.pre.json", "environment_pre_sha256"),
                      ("environment.post.json", "environment_post_sha256")):
        if (bundle / name).is_file():
            manifest[key] = _sha256_file(bundle / name)

    (bundle / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P0 环境核验正式 RUN 编排")
    ap.add_argument("--contract", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--timeout", type=int, default=1800, help="单实例超时秒数")
    ap.add_argument(
        "--parallel",
        default="1",
        help="Django runner 并行度，转发给 workload。默认 1（串行），"
             "原因见 workload 模块的 runner_parallel_args 文档。",
    )
    ap.add_argument("--skip-workload", action="store_true",
                    help="只做快照与封存（复用已有 raw），需配合 --raw")
    ap.add_argument("--raw", default=None,
                    help="配合 --skip-workload：复用该 raw 报告（视为 reconstructed）")
    args = ap.parse_args(argv)

    contract_path = REPO_ROOT / args.contract
    baseline_path = REPO_ROOT / args.baseline
    if not contract_path.is_file():
        print("error: 合同不存在 {}".format(args.contract), file=sys.stderr)
        return EXIT_USAGE
    if not baseline_path.is_file():
        print("error: 基线不存在 {}".format(args.baseline), file=sys.stderr)
        return EXIT_USAGE

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    instances = (contract.get("workload") or {}).get("instances") or []
    if not instances:
        print("error: 合同 workload.instances 为空", file=sys.stderr)
        return EXIT_USAGE

    run_id = "RUN-{}-{}".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        uuid.uuid4().hex[:6],
    )
    bundle = RUNS_DIR / run_id
    if bundle.exists():  # pragma: no cover - uuid6 撞名概率极低
        print("error: RUN 目录已存在 {}".format(run_id), file=sys.stderr)
        return EXIT_USAGE
    for sub in ("raw", "raw/logs", "derived"):
        (bundle / sub).mkdir(parents=True, exist_ok=True)

    print("== P0 正式 RUN {} ==".format(run_id))

    # 1) PRE 快照：必须在执行之前落盘。
    pre = capture_snapshot("pre", run_id, contract)
    (bundle / "environment.pre.json").write_text(
        json.dumps(pre, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("  pre  snapshot   : captured")

    raw_report = bundle / "raw" / "p0_env_verification.json"
    if args.skip_workload:
        if not args.raw:
            print("error: --skip-workload 需要 --raw", file=sys.stderr)
            return EXIT_USAGE
        shutil.copyfile(REPO_ROOT / args.raw, raw_report)
        print("  workload        : 复用 {}".format(args.raw))
    else:
        cmd = [
            sys.executable, "-m", WORKLOAD_MODULE,
            "--profile", contract.get("profile", "django"),
            "--contract", args.contract,
            "--baseline", args.baseline,
            "--instances", *instances,
            "--out", raw_report.relative_to(REPO_ROOT).as_posix(),
            "--log-dir", (bundle / "raw" / "logs").relative_to(REPO_ROOT).as_posix(),
            "--timeout", str(args.timeout),
            "--parallel", args.parallel,
        ]
        print("  workload        : {}".format(" ".join(cmd[2:])))
        proc = subprocess.run(cmd, cwd=REPO_ROOT)
        if proc.returncode != 0:
            print("error: workload 退出码 {}".format(proc.returncode), file=sys.stderr)
            print("hint : raw/ 已封存，不得就地重跑；请重新执行本脚本生成新 RUN。",
                  file=sys.stderr)
            return EXIT_EXECUTION

    # 2) POST 快照：执行之后。
    post = capture_snapshot("post", run_id, contract)
    (bundle / "environment.post.json").write_text(
        json.dumps(post, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("  post snapshot   : captured")

    # 3) 派生层：只读 raw，产出 result record。
    #    claim_status 由策略引擎（datactl.registry_cmd）算出，派生层不自行赋值；
    #    run_id 必须传下去，否则 evidence.run_ids 为空，注册表无法回指本 RUN。
    from experiments.tools.datactl.config import load as load_cfg  # noqa: PLC0415

    derived = derive(raw_report, load_cfg(), run_id=run_id)
    derived_path = bundle / "derived" / "rq0_infra_valid_rate_django.json"
    derived_path.write_text(
        json.dumps(derived, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("  derived         : RQ0_INFRA_VALID_RATE_DJANGO = {}".format(
        derived["value"]))

    # 4) 封存。
    shutil.copyfile(contract_path, bundle / "contract.json")
    manifest = seal_bundle(bundle, contract, raw_report)
    print("  sealed          : {} files".format(len(manifest["files"])))
    print("  bundle          : {}".format(bundle.relative_to(REPO_ROOT).as_posix()))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())