"""校验仓库画像（profiles/*.yaml）的 source.commit 是否为所有 base_commit 的祖先。

背景
----
画像的 source.commit 决定「在仓库什么状态下读规则、抽事实」。
若 source.commit 晚于某个任务的 base_commit，就等于用「已经修好」的仓库状态
去理解「还没修好」的任务 —— 这是事实层面的未来泄漏（DQ-GATE-PROFILE-001）。

本脚本只读，不修改任何数据：

* 读 ``datasets/manifests/datasets_manifest.csv`` 取 instance → base_commit；
* 读 ``profiles/<name>.yaml`` 声明的 source.commit；
* 对 repo-cache 里的 Git bare 镜像逐个跑 ``git merge-base --is-ancestor``；
* 输出 JSON 报告，退出码 0 = 全部祖先成立。

用法
----
    python scripts/verify_profile_ancestry.py --profile django
    python scripts/verify_profile_ancestry.py --profile django --json

退出码：0 全部成立 / 2 存在违例 / 3 工具或环境错误 / 4 用法错误
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
MANIFEST = PROJECT_ROOT / "datasets" / "manifests" / "datasets_manifest.csv"
PROFILES_DIR = PROJECT_ROOT / "profiles"
REPO_CACHE_DEFAULT = "E:/cactus-data/repo-cache"

EXIT_OK = 0
EXIT_VIOLATION = 2
EXIT_TOOL_ERROR = 3
EXIT_USAGE = 4


def _die(code: int, message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def _git_bare_for(repo: str, cache: Path) -> Path | None:
    """``django/django`` -> ``<cache>/django__django.git``。"""
    name = repo.replace("/", "__") + ".git"
    for candidate in (cache / name, cache / (repo.replace("/", "_") + ".git")):
        if candidate.exists():
            return candidate
    return None


def _is_ancestor(bare: Path, ancestor: str, descendant: str) -> tuple[bool, str]:
    proc = subprocess.run(
        ["git", "-C", str(bare), "merge-base", "--is-ancestor", ancestor, descendant],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode == 0:
        return True, ""
    detail = (proc.stderr or "").strip()
    if proc.returncode == 1:
        return False, "非祖先"
    return False, f"git 返回 {proc.returncode}: {detail[:160]}"


def verify(profile_name: str, cache_root: Path) -> dict:
    profile_path = PROFILES_DIR / f"{profile_name}.yaml"
    if not profile_path.is_file():
        raise FileNotFoundError(f"画像不存在：{profile_path}")

    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    source_commit = ((profile.get("source") or {}).get("commit") or "").strip()
    if len(source_commit) != 40:
        raise ValueError(f"source.commit 不是 40 位 hex：{source_commit!r}")

    if not MANIFEST.is_file():
        raise FileNotFoundError(f"划分清单缺失：{MANIFEST}")
    with MANIFEST.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    targets = [r for r in rows if r["repo"] == profile.get("repo")]
    if not targets:
        raise ValueError(f"清单中没有 repo={profile.get('repo')} 的实例")

    repos: dict[str, list[dict]] = {}
    for r in targets:
        repos.setdefault(r["repo"], []).append(r)

    results: list[dict] = []
    violations: list[dict] = []
    errors: list[dict] = []
    checked = 0

    for repo, items in sorted(repos.items()):
        bare = _git_bare_for(repo, cache_root)
        if bare is None:
            errors.append(
                {
                    "repo": repo,
                    "reason": f"repo-cache 中找不到 {repo} 的 bare 镜像（已查 {cache_root}）",
                }
            )
            continue
        for item in items:
            ok, detail = _is_ancestor(bare, source_commit, item["base_commit"])
            checked += 1
            row = {
                "instance_id": item["instance_id"],
                "base_commit": item["base_commit"],
                "split": item["split"],
                "is_ancestor": ok,
            }
            if not ok:
                row["detail"] = detail
                violations.append(row)
            results.append(row)

    return {
        "profile": profile_name,
        "profile_id": profile.get("profile_id"),
        "repo": profile.get("repo"),
        "source_commit": source_commit,
        "repo_cache": str(cache_root),
        "instances_checked": checked,
        "violations": violations,
        "errors": errors,
        "verdict": "PASS" if checked and not violations and not errors else "BLOCKED",
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="校验仓库画像 source.commit 对所有 base_commit 的祖先关系（只读）",
    )
    ap.add_argument("--profile", required=True, help="画像名（profiles/<name>.yaml）")
    ap.add_argument(
        "--repo-cache",
        default=REPO_CACHE_DEFAULT,
        help=f"Git bare 镜像缓存根（默认 {REPO_CACHE_DEFAULT}）",
    )
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = ap.parse_args(argv)

    try:
        report = verify(args.profile, Path(args.repo_cache))
    except FileNotFoundError as exc:
        return _die(EXIT_TOOL_ERROR, str(exc))
    except ValueError as exc:
        return _die(EXIT_TOOL_ERROR, str(exc))
    except OSError as exc:
        return _die(EXIT_TOOL_ERROR, f"读取失败：{exc}")

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"== profile ancestry: {report['profile']} ==")
        print(f"repo           : {report['repo']}")
        print(f"source_commit  : {report['source_commit']}")
        print(f"repo_cache     : {report['repo_cache']}")
        print(f"instances      : {report['instances_checked']}")
        for err in report["errors"]:
            print(f"  [ERROR] {err['repo']}: {err['reason']}")
        if report["violations"]:
            print(f"violations ({len(report['violations'])}):")
            for v in report["violations"][:20]:
                print(f"  [DQ-GATE-PROFILE-001] {v['instance_id']} {v['detail']}")
            if len(report["violations"]) > 20:
                print(f"  ... 共 {len(report['violations'])} 条")
        print(f"status: {report['verdict']}")

    return EXIT_OK if report["verdict"] == "PASS" else EXIT_VIOLATION


if __name__ == "__main__":
    sys.exit(main())