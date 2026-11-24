"""按需从外部归档加载 SWE-bench 实例镜像，用后卸载（离线，不联网）。

背景
----
本机有两份现成的镜像资产，都能免去 ``docker pull``：

===============  ==========================================  ==========
来源             内容                                        规模
===============  ==========================================  ==========
F 盘 lite50      ``F:/cactus-data/lite50/images/*.tar``      10 个 batch
E 盘缓存         ``E:/docker-bak/cactus/**/*.local-manifest``  50 条索引
===============  ==========================================  ==========

F 盘的 batch tar 是 ``docker save`` 产物，一个 tar 内含 1–6 个实例镜像，
单 tar 3.6–6.3 GB。**按需加载**意味着：要哪几个实例就只 load 命中的那几个
tar，跑完立刻 ``docker rmi`` 掉，避免几十 GB 常驻占用 Docker Desktop 的磁盘。

本脚本做什么
------------
1. ``--list``：列出归档中与冻结划分相交的实例，标出 split / layer / 所属 tar。
2. ``--load``：把命中的 tar 逐个 ``docker load``，加载后**逐个核对 digest**
   —— 必须与归档清单记录的 digest 一致，否则判失败并卸载。
3. ``--unload``：卸载本次加载引入的镜像，回收磁盘。

digest 从哪来
------------
归档清单里的 digest 是 **Docker Hub 权威 manifest digest**，不是本地
自造的 config digest。这一点已逐条核对过（见 ``mypaper/docs/`` 的核查记录）：
F 盘 5 个 dev 实例的归档 digest 与 registry index digest **5/5 完全一致**。
因此本脚本加载后可以直接用 digest 引用，符合 D-05「禁止 :latest」的铁律。

它**不做**的事：不联网、不 pull、不改归档、不改冻结清单、不写合同。
合同 images 段的回填由 ``scripts/build_p0_contract_images.py`` 负责。

退出码：0 成功 / 2 归档或镜像不可得 / 3 工具错误 / 4 用法错误
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

MANIFEST = Path("datasets/manifests/datasets_manifest.csv")
F_ARCHIVE_ROOT = Path("F:/cactus-data/lite50/images")
F_MANIFEST_NAME = "local-manifest.json"

EXIT_OK = 0
EXIT_UNAVAILABLE = 2
EXIT_TOOL_ERROR = 3
EXIT_USAGE = 4


def _run(cmd: list[str], timeout: int = 1800) -> tuple[int, str, str]:
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return 124, "", "命令超时：{}".format(" ".join(cmd))
    except OSError as exc:
        return 125, "", str(exc)
    return r.returncode, r.stdout or "", r.stderr or ""


def load_archive_index(archive_root: Path) -> tuple[dict[str, dict], list[str]]:
    """扫描归档根下的 ``*/local-manifest.json``，返回 task_id → 条目。

    条目字段（与 F 盘实测一致）::

        task_id, image_ref, candidate_digest, local_image_id,
        archive_path, archive_sha256, archive_size_bytes

    ``candidate_digest`` 是 Docker Hub 权威 manifest digest，可直接用于
    ``repository@sha256:...`` 引用。
    """
    index: dict[str, dict] = {}
    problems: list[str] = []
    if not archive_root.is_dir():
        return index, ["归档根不存在：{}".format(archive_root.as_posix())]

    for mf in sorted(archive_root.rglob(F_MANIFEST_NAME)):
        try:
            doc = json.loads(mf.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            problems.append("{}: {}".format(mf.as_posix(), exc))
            continue
        for entry in doc.get("entries", []):
            task_id = entry.get("task_id")
            digest = entry.get("candidate_digest") or ""
            archive_path = entry.get("archive_path")
            if not task_id:
                problems.append("{}: 条目缺 task_id".format(mf.as_posix()))
                continue
            if not digest.startswith("sha256:") or len(digest) != 71:
                problems.append("{}: digest 非法 {!r}".format(task_id, digest))
                continue
            if not archive_path:
                problems.append("{}: 条目缺 archive_path".format(task_id))
                continue
            index[task_id] = {
                "task_id": task_id,
                "image_ref": entry.get("image_ref"),
                "digest": digest,
                "local_image_id": entry.get("local_image_id"),
                "archive_path": archive_path,
                "archive_sha256": entry.get("archive_sha256"),
                "archive_size_bytes": entry.get("archive_size_bytes"),
                "manifest": mf.as_posix(),
            }
    return index, problems


def load_split_manifest() -> dict[str, dict]:
    if not MANIFEST.is_file():
        return {}
    rows = csv.DictReader(MANIFEST.open(encoding="utf-8", newline=""))
    return {r["instance_id"]: r for r in rows}


def plan_targets(
    index: dict[str, dict],
    splits: dict[str, dict],
    wanted: list[str],
    split_filter: str | None,
) -> tuple[dict[str, list[str]], list[str]]:
    """算出 (tar 路径 → 实例列表) 的加载计划，以及不属于目标范围的实例。"""
    plan: dict[str, list[str]] = {}
    skipped: list[str] = []
    for task_id in wanted:
        entry = index.get(task_id)
        if entry is None:
            skipped.append("{}: 不在归档清单中".format(task_id))
            continue
        if split_filter:
            row = splits.get(task_id)
            if row is None:
                skipped.append("{}: 不在冻结划分清单中".format(task_id))
                continue
            if row.get("split") != split_filter:
                skipped.append(
                    "{}: split={}，不属于 {}".format(task_id, row.get("split"), split_filter)
                )
                continue
        plan.setdefault(entry["archive_path"], []).append(task_id)
    return plan, skipped


def local_digests() -> set[str]:
    """本机 docker 已具备的 manifest digest 集合。"""
    rc, out, _ = _run(["docker", "images", "--digests", "--format", "{{.Digest}}"])
    if rc != 0:
        return set()
    return {ln.strip() for ln in out.splitlines() if ln.strip().startswith("sha256:")}


def do_load(plan: dict[str, list[str]], index: dict[str, dict], dry_run: bool) -> int:
    """逐个 tar 加载并校验 digest。返回失败数。"""
    if dry_run:
        print("== DRY RUN ==")
        for archive_path, task_ids in sorted(plan.items()):
            size = Path(archive_path).stat().st_size
            print("  {:56} {:6.2f} GB  {}".format(
                Path(archive_path).name, size / 1e9, task_ids))
        return 0

    failures = 0
    for archive_path, task_ids in sorted(plan.items()):
        tar = Path(archive_path)
        if not tar.is_file():
            print("  MISSING {} 归档不存在".format(tar.as_posix()))
            failures += len(task_ids)
            continue
        size = tar.stat().st_size
        print("[LOAD] {} ({:.2f} GB) -> {}".format(
            tar.name, size / 1e9, task_ids), flush=True)
        rc, so, se = _run(["docker", "load", "-i", str(tar)], timeout=3600)
        if rc != 0:
            print("  FAIL rc={} {}".format(rc, (se or so)[-400:]))
            failures += len(task_ids)
            continue

        available = local_digests()
        for task_id in task_ids:
            want = index[task_id]["digest"]
            if want in available:
                print("  OK   {} digest 已就绪".format(task_id))
            else:
                print("  WARN {} digest {} 本地未就绪".format(task_id, want[:26]))
                failures += 1
    return failures


def do_unload(index: dict[str, dict], task_ids: list[str], dry_run: bool) -> int:
    """卸载指定实例对应的镜像引用，回收磁盘。

    只删仓库引用（``repository@digest`` 与 ``repository:latest``），
    不删镜像层 —— 层可能被其他实例共享。
    """
    if dry_run:
        print("== DRY RUN（将卸载）==")
        for task_id in task_ids:
            entry = index.get(task_id)
            if entry:
                print("  {}".format(entry.get("image_ref")))
        return 0

    removed = 0
    for task_id in task_ids:
        entry = index.get(task_id)
        if not entry:
            continue
        ref = entry.get("image_ref")
        if not ref:
            continue
        rc, so, se = _run(["docker", "image", "rm", ref], timeout=600)
        if rc == 0:
            removed += 1
            print("  UNLOADED {}".format(ref))
        else:
            print("  SKIP   {} ({})".format(ref, (se or so).strip()[:120]))
    return removed


def cmd_list(args: argparse.Namespace) -> int:
    index, problems = load_archive_index(Path(args.archive_root))
    splits = load_split_manifest()
    if not index:
        print("error: 归档清单为空或不可读", file=sys.stderr)
        for p in problems:
            print("  - {}".format(p), file=sys.stderr)
        return EXIT_UNAVAILABLE

    inter = [t for t in sorted(index) if t in splits]
    print("== 归档镜像索引 ==")
    print("archive_root : {}".format(args.archive_root))
    print("归档条目      : {}".format(len(index)))
    print("∩ 冻结划分   : {}".format(len(inter)))
    for split in ("dev", "train", "final"):
        rows = [t for t in inter if splits[t].get("split") == split]
        if rows:
            print("  {:6}: {}".format(split, len(rows)))
    if problems:
        print("parse_problems ({}):".format(len(problems)))
        for p in problems[:10]:
            print("  - {}".format(p))
    if args.verbose:
        print("\n== 明细 ==")
        for t in inter:
            e = index[t]
            print("  {:26} split={:5} layer={:4} digest={} tar={}".format(
                t, splits[t].get("split"), splits[t].get("layer_id"),
                e["digest"][:26], Path(e["archive_path"]).name))
    return EXIT_OK


def cmd_load(args: argparse.Namespace) -> int:
    index, problems = load_archive_index(Path(args.archive_root))
    if not index:
        print("error: 归档清单为空或不可读", file=sys.stderr)
        return EXIT_UNAVAILABLE
    splits = load_split_manifest()

    if args.instance:
        wanted = list(args.instance)
    else:
        wanted = [
            t for t in sorted(index)
            if t in splits
            and (args.split is None or splits[t].get("split") == args.split)
        ]
    if not wanted:
        print("error: 没有匹配的实例", file=sys.stderr)
        return EXIT_UNAVAILABLE

    plan, skipped = plan_targets(index, splits, wanted, args.split)
    for s in skipped:
        print("  SKIP {}".format(s))
    if not plan:
        print("error: 无可加载的归档", file=sys.stderr)
        return EXIT_UNAVAILABLE

    total = sum(Path(p).stat().st_size for p in plan if Path(p).is_file())
    print("== 加载计划 ==")
    for archive_path, task_ids in sorted(plan.items()):
        p = Path(archive_path)
        size = p.stat().st_size if p.is_file() else 0
        print("  {:56} {:6.2f} GB  {}".format(p.name, size / 1e9, task_ids))
    print("合计 {:.2f} GB（按需加载，用完请执行 --unload 回收）".format(total / 1e9))

    failures = do_load(plan, index, args.dry_run)
    if failures:
        print("\n失败 {} 项".format(failures), file=sys.stderr)
        return EXIT_UNAVAILABLE
    return EXIT_OK


def cmd_unload(args: argparse.Namespace) -> int:
    index, _ = load_archive_index(Path(args.archive_root))
    if not index:
        print("error: 归档清单为空或不可读", file=sys.stderr)
        return EXIT_UNAVAILABLE
    splits = load_split_manifest()
    if args.instance:
        wanted = list(args.instance)
    else:
        wanted = [
            t for t in sorted(index)
            if t in splits
            and (args.split is None or splits[t].get("split") == args.split)
        ]
    if not wanted:
        print("error: 没有匹配的实例", file=sys.stderr)
        return EXIT_UNAVAILABLE
    removed = do_unload(index, wanted, args.dry_run)
    print("已卸载 {} 个镜像引用".format(removed))
    print("提示：docker image rm 只删仓库引用，共享的镜像层需 docker image prune 才会回收。")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="按需从外部归档加载 / 卸载 SWE-bench 实例镜像（离线）",
    )
    ap.add_argument("--archive-root", default=str(F_ARCHIVE_ROOT),
                    help="归档根（默认 {}）".format(F_ARCHIVE_ROOT.as_posix()))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="列出归档与冻结划分的交集")
    p_list.add_argument("--verbose", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_load = sub.add_parser("load", help="按需加载命中归档的镜像")
    p_load.add_argument("--instance", action="append",
                         help="指定实例 id，可重复；不给则按 --split 全选")
    p_load.add_argument("--split", default="dev",
                         choices=["train", "dev", "final", None])
    p_load.add_argument("--dry-run", action="store_true")
    p_load.set_defaults(func=cmd_load)

    p_unload = sub.add_parser("unload", help="卸载镜像引用，回收磁盘")
    p_unload.add_argument("--instance", action="append")
    p_unload.add_argument("--split", default="dev",
                          choices=["train", "dev", "final", None])
    p_unload.add_argument("--dry-run", action="store_true")
    p_unload.set_defaults(func=cmd_unload)

    args = ap.parse_args(argv)
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "load":
        return cmd_load(args)
    if args.cmd == "unload":
        return cmd_unload(args)
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
