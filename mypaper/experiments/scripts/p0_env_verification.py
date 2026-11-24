"""P0 环境核验 —— 在容器内逐实例判定 ``infra_valid``。

这一步只回答一个问题：**环境的测试栈能不能跑起来**。
它不产生任何论文主张，因此 tier 为 ``exploratory``，claim 上限 ``context_only``。

判定口径（与 ``dataset_policy.yaml#infra_invalid_criteria`` 一一对应）
------------------------------------------------------------------
``valid``
    依赖安装成功，且目标测试模块收集到 ``> 0`` 个测试。
``infra_invalid``
    下列任一成立即判无效，并记录触发条件：
      * 依赖安装失败
      * ``runtests.py`` 退出码 0 但 ``collected == 0``（R05，
        与「通过」严格区分——这是最容易被误判成成功的情形）
      * 容器启动失败
      * 镜像 digest 不存在且禁止联网拉取
``invalid_fix``
    环境健康但测试仍失败。**不是** infra_invalid，必须与前者分开记，
    否则会把自己的算法失败洗成「环境问题」（R05）。

不做什么
--------
* 不查询 Gold Patch，不查询 test patch 的内容（``dataset_policy`` D1 治理约束）。
* 不写 ``manifest`` 的 ``infra_valid`` 列 —— 真实取值只能由 P0 实际执行得出，
  由人工在核验通过后回填；本脚本只输出候选结论。
* 不联网（除 P0 PROVISION 阶段的显式依赖安装外）。

输出
----
``<out_dir>/p0_env_verification.json``
    逐实例结论 + 汇总计数 + 运行时元数据（compose digest / host profile / 时间戳）。
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

PROFILES_DIR = Path("profiles")
MANIFEST = Path("datasets/manifests/datasets_manifest.csv")

EXIT_OK = 0
EXIT_INFRA_INVALID = 2
EXIT_USAGE = 4


def _load_profile(profile_path: Path) -> dict:
    import yaml

    return yaml.safe_load(profile_path.read_text(encoding="utf-8"))


def _collect_manifest(instances: list[str] | None, split: str | None) -> list[dict]:
    with MANIFEST.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if split:
        rows = [r for r in rows if r["split"] == split]
    if instances:
        keep = set(instances)
        rows = [r for r in rows if r["instance_id"] in keep]
    return rows


def _run(cmd: str, cwd: Path, timeout_s: int) -> dict:
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "command": cmd,
            "exit_code": None,
            "timed_out": True,
            "wall_time_s": round(time.time() - started, 3),
            "stdout_tail": "",
            "stderr_tail": f"timeout after {timeout_s}s",
        }
    return {
        "command": cmd,
        "exit_code": proc.returncode,
        "timed_out": False,
        "wall_time_s": round(time.time() - started, 3),
        "stdout_tail": (proc.stdout or "")[-2000:],
        "stderr_tail": (proc.stderr or "")[-2000:],
    }


def _parse_collected(stdout: str, stderr: str = "") -> int | None:
    """从 runtests.py 输出里解析测试收集数。

    必须同时认得两种摘要行，因为真正跑起来的 Django 版本只会输出其中一种：

    1. Django 自研 runner 的收集行::

           Found 42 test(s).

    2. unittest（Python 3.x 标准库）的执行摘要行::

           Ran 42 tests in 1.234s

    必须同时读 stdout 与 stderr
    --------------------------
    ``unittest.TextTestRunner`` 的摘要输出（``Ran N tests`` / ``OK`` /
    ``FAILED (...)``）走的是 ``sys.stderr``，而逐个用例的 ``test_x ... ok``
    明细走 ``sys.stdout``。只读 stdout 时，一个跑了 12873 个用例、耗时
    414 秒、其中 11 个失败的健康实例会被记成 ``undetermined``
    （实测 django@14d026ccb + CPython 3.11.9，2026-10-23）。
    更糟的是 stdout 尾部的 ``System check identified no issues`` 会让人
    误以为栈已跑通 —— 判定必须基于 stderr 的摘要行。

    解析不到时返回 None —— **不得默认 0**，因为 None 表示「无法判定」，
    与 0 表示「确实没收集到」是两种不同结论。
    """
    import re

    blob = f"{stdout}\n{stderr}"

    # 优先用语义上更贴切的「收集数」，回退到 unittest 的执行数。
    hits = re.findall(r"Found\s+(\d+)\s+tests?\b", blob)
    if hits:
        return int(hits[-1])

    hits = re.findall(r"Ran\s+(\d+)\s+tests?\b", blob)
    if hits:
        return int(hits[-1])

    return None


def verify_instance(row: dict, profile: dict, repo_root: Path, timeout_s: int) -> dict:
    """在 ``repo_root``（已检出到 base_commit 的工作区）内判定单个实例。"""
    env = profile.get("environment", {})
    setup_cmd = env.get("setup", {}).get("install_command", "pip install -e .")
    test_cmd = env.get("setup", {}).get("test_command", "python tests/runtests.py")

    record: dict = {
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "base_commit": row["base_commit"],
        "split": row["split"],
        "layer_id": row.get("layer_id"),
        "infra_valid": "pending",
        "reason_code": None,
        "steps": {},
    }

    install = _run(setup_cmd, repo_root, timeout_s)
    record["steps"]["install"] = install
    if install["exit_code"] != 0:
        record["infra_valid"] = "infra_invalid"
        record["reason_code"] = "dependency_install_failed"
        return record

    test = _run(f"{test_cmd} --verbosity 2", repo_root, timeout_s)
    record["steps"]["test"] = test
    collected = _parse_collected(test["stdout_tail"], test["stderr_tail"])

    if test["exit_code"] == 0 and collected == 0:
        # R05：exit 0 但一个测试都没收集到。这是环境坏掉，不是通过。
        record["infra_valid"] = "infra_invalid"
        record["reason_code"] = "zero_tests_collected"
        record["collected"] = 0
        return record

    if test["exit_code"] == None or test["timed_out"]:
        record["infra_valid"] = "infra_invalid"
        record["reason_code"] = "test_timeout"
        record["collected"] = collected
        return record

    if collected is None:
        record["infra_valid"] = "undetermined"
        record["reason_code"] = "collected_count_unparseable"
        record["collected"] = None
        return record

    record["collected"] = collected
    if test["exit_code"] == 0:
        record["infra_valid"] = "valid"
        record["reason_code"] = "tests_passed"
    else:
        # 环境健康但测试失败：算法问题，不是环境问题。必须分开记。
        record["infra_valid"] = "invalid_fix"
        record["reason_code"] = "tests_failed_env_healthy"
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="P0 环境核验：逐实例判定 infra_valid（不产生论文主张）",
    )
    ap.add_argument("--profile", required=True, help="画像名，如 django")
    ap.add_argument("--instances", nargs="*", default=None, help="显式实例列表")
    ap.add_argument("--split", default=None, choices=["train", "dev", "final"])
    ap.add_argument("--limit", type=int, default=None, help="只核验前 N 个")
    ap.add_argument(
        "--repo-root",
        required=True,
        help="已检出到对应 base_commit 的工作区根目录（逐实例子目录名 = instance_id）",
    )
    ap.add_argument("--out", required=True, help="输出 JSON 路径")
    ap.add_argument("--timeout", type=int, default=1800, help="单步超时秒数")
    args = ap.parse_args(argv)

    if not args.repo_root or not args.out:
        print("usage error: --repo-root 与 --out 必填", file=sys.stderr)
        return EXIT_USAGE

    profile_path = PROFILES_DIR / f"{args.profile}.yaml"
    if not profile_path.is_file():
        print(f"error: 画像不存在 {profile_path}", file=sys.stderr)
        return EXIT_USAGE
    profile = _load_profile(profile_path)

    rows = _collect_manifest(args.instances, args.split)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("error: 没有匹配到任何实例", file=sys.stderr)
        return EXIT_USAGE

    repo_root = Path(args.repo_root)
    records: list[dict] = []
    for row in rows:
        work = repo_root / row["instance_id"]
        if not work.is_dir():
            records.append(
                {
                    "instance_id": row["instance_id"],
                    "base_commit": row["base_commit"],
                    "split": row["split"],
                    "infra_valid": "infra_invalid",
                    "reason_code": "worktree_missing",
                    "steps": {},
                }
            )
            continue
        records.append(verify_instance(row, profile, work, args.timeout))

    summary: dict[str, int] = {}
    for r in records:
        summary[r["infra_valid"]] = summary.get(r["infra_valid"], 0) + 1

    report = {
        "schema_version": "2.0",
        "stage": "P0_ENV_VERIFICATION",
        "tier": "exploratory",
        "claim_cap": "context_only",
        "profile": args.profile,
        "profile_version": profile.get("profile_version"),
        "profile_source_commit": (profile.get("source") or {}).get("commit"),
        "instances": len(records),
        "summary": summary,
        "manifest_writeback": False,
        "manifest_writeback_note": (
            "本脚本不写 datasets_manifest.csv 的 infra_valid 列；"
            "真实取值须由人工在核验通过后回填。"
        ),
        "records": records,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"== P0 env verification ({args.profile}) ==")
    print(f"instances : {len(records)}")
    for k, v in sorted(summary.items()):
        print(f"  {k:<16} {v}")
    print(f"written   : {out.as_posix()}")
    print(f"note      : manifest 的 infra_valid 未回填（需人工确认）")

    if summary.get("infra_invalid"):
        return EXIT_INFRA_INVALID
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())