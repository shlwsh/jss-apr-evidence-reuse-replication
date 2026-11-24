#!/usr/bin/env python3
"""由已冻结的 B5 工程执行配置派生下一版本，并重新绑定源码 SHA-256。

背景：执行配置通过 ``references`` 把算法源码、策略、授权记录按 SHA-256 锁定，
源码一旦变化，旧配置按设计 fail-closed。本工具只做"派生新版本"，不修改任何
旧版本文件：新增 manifest / variant / config 三个文件，版本号自动递增。

边界（与 AGENTS.md、experiment-data-governance 一致）：
- 绝不覆盖已存在文件；目标已存在即报错退出。
- 只重算 *算法源码清单*（manifest.algorithm_artifacts）中文件的哈希；其余引用
  （数据集、基线、P0 证据、定价、策略等）必须与原哈希一致，否则报错，由人工
  显式处理，避免不可变输入被静默改写。
- 不写 ``manual_decisions.yaml``、不触碰 RUN bundle、不联网、不调用模型。
- 产物仍是 ``exploratory`` 工程配置，不构成正式合同。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.runner.execution_config import (  # noqa: E402
    load_execution_config,
    validate_execution_config,
)

CONFIG_DIR = PROJECT_ROOT / "configs" / "execution"
REF_DIR = CONFIG_DIR / "references"
_CONFIG_RE = re.compile(r"^b5_engineering_v(\d+)\.yaml$")
_MANIFEST_RE = re.compile(r"^b5_engineering_source_manifest_v(\d+)\.json$")
_VARIANT_RE = re.compile(r"^b5_engineering_variant_v(\d+)\.yaml$")


class RebindError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    return path.resolve().relative_to(WORKSPACE_ROOT).as_posix()


def _abs(rel_path: str) -> Path:
    path = (WORKSPACE_ROOT / rel_path).resolve()
    try:
        path.relative_to(WORKSPACE_ROOT)
    except ValueError as exc:
        raise RebindError("路径越出工作区: {}".format(rel_path)) from exc
    return path


def _next_version(directory: Path, pattern: re.Pattern[str]) -> int:
    versions = [int(m.group(1)) for p in directory.iterdir()
                if (m := pattern.match(p.name))]
    return (max(versions) if versions else 0) + 1


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=WORKSPACE_ROOT, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RebindError("git {} 失败: {}".format(" ".join(args), result.stderr.strip()))
    return result.stdout.strip()


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise RebindError("拒绝覆盖已存在文件: {}".format(_rel(path)))
    path.write_text(text, encoding="utf-8", newline="\n")


def _dump_yaml(doc: Any) -> str:
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def rebind(args: argparse.Namespace) -> dict[str, Any]:
    source_rel = args.source_config
    source_cfg_path = _abs(source_rel)
    if not source_cfg_path.is_file():
        raise RebindError("源配置不存在: {}".format(source_rel))
    config = yaml.safe_load(source_cfg_path.read_text(encoding="utf-8"))
    refs: list[dict[str, str]] = config["references"]
    by_name = {ref["name"]: ref for ref in refs}

    # ---- 1. 版本号与目标路径 ----
    cfg_ver = _next_version(CONFIG_DIR, _CONFIG_RE)
    man_ver = _next_version(REF_DIR, _MANIFEST_RE)
    var_ver = _next_version(REF_DIR, _VARIANT_RE)
    new_cfg_path = CONFIG_DIR / "b5_engineering_v{}.yaml".format(cfg_ver)
    new_manifest_path = REF_DIR / "b5_engineering_source_manifest_v{}.json".format(man_ver)
    new_variant_path = REF_DIR / "b5_engineering_variant_v{}.yaml".format(var_ver)

    # ---- 2. 授权记录与 --repoint ----
    authorization_path = _abs(args.authorization)
    if not authorization_path.is_file():
        raise RebindError("授权记录不存在: {}".format(args.authorization))
    repoints: dict[str, Path] = {}
    for item in args.repoint or []:
        name, _, rel_path = item.partition("=")
        if name not in by_name or not rel_path:
            raise RebindError("--repoint 格式应为 NAME=PATH，且 NAME 必须已存在: {}".format(item))
        target = _abs(rel_path)
        if not target.is_file():
            raise RebindError("--repoint 目标不存在: {}".format(rel_path))
        repoints[name] = target

    # ---- 3. 新 manifest：重算算法源码哈希 ----
    source_manifest_ref = by_name["source_manifest"]
    old_manifest = json.loads(_abs(source_manifest_ref["path"]).read_text(encoding="utf-8"))
    artifacts: dict[str, str] = {}
    for item in old_manifest["algorithm_artifacts"]:
        path = _abs(item["path"])
        if not path.is_file():
            raise RebindError("清单中的源码文件不存在: {}".format(item["path"]))
        artifacts[item["path"]] = _sha256_file(path)
    added: list[str] = []
    for rel_path in args.add_artifact or []:
        target = _abs(rel_path)
        if not target.is_file():
            raise RebindError("--add-artifact 文件不存在: {}".format(rel_path))
        key = _rel(target)
        if key not in artifacts:
            added.append(key)
        artifacts[key] = _sha256_file(target)
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    new_manifest = {
        "schema_version": old_manifest["schema_version"],
        "kind": old_manifest["kind"],
        "source_commit": _git("rev-parse", "HEAD"),
        "dirty_worktree": dirty,
        "algorithm_artifacts": [
            {"path": path, "sha256": digest} for path, digest in sorted(artifacts.items())
        ],
    }
    manifest_text = json.dumps(new_manifest, ensure_ascii=False, indent=2) + "\n"

    # ---- 4. 新 variant ----
    variant = yaml.safe_load(_abs(by_name["variant"]["path"]).read_text(encoding="utf-8"))
    variant["variant_id"] = args.variant_id
    variant["iteration"] = args.iteration
    if args.algorithm_plan:
        variant["algorithm_plan"] = args.algorithm_plan
    variant["algorithm_revision"] = args.algorithm_revision
    variant["source_manifest"] = {
        "path": _rel(new_manifest_path),
        "sha256": hashlib.sha256(manifest_text.encode("utf-8")).hexdigest(),
    }
    variant_text = _dump_yaml(variant)

    # ---- 5. 新 config：逐引用处理 ----
    changed: list[str] = []
    new_refs: list[dict[str, str]] = []
    for ref in refs:
        name, path = ref["name"], ref["path"]
        entry = dict(ref)
        if name == "source_manifest":
            entry["path"] = _rel(new_manifest_path)
            entry["sha256"] = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
        elif name == "variant":
            entry["path"] = _rel(new_variant_path)
            entry["sha256"] = hashlib.sha256(variant_text.encode("utf-8")).hexdigest()
        elif name == args.authorization_ref_name or name == config.get("authorization_ref"):
            entry["name"] = args.authorization_ref_name
            entry["path"] = _rel(authorization_path)
            entry["sha256"] = _sha256_file(authorization_path)
        elif name in repoints:
            entry["path"] = _rel(repoints[name])
            entry["sha256"] = _sha256_file(repoints[name])
        elif path in artifacts:
            entry["sha256"] = artifacts[path]
        else:
            actual = _sha256_file(_abs(path))
            if actual != ref["sha256"]:
                raise RebindError(
                    "不可变引用已漂移且不在算法清单内（需人工处理）: {} ({})".format(name, path))
        if entry["sha256"] != ref["sha256"] or entry["path"] != ref["path"]:
            changed.append(name)
        new_refs.append(entry)
    known_paths = {ref["path"] for ref in new_refs}
    next_index = 1 + max(
        (int(m.group(1)) for ref in new_refs
         if (m := re.fullmatch(r"algorithm_code_(\d+)", ref["name"]))), default=0)
    for rel_path in added:
        if rel_path in known_paths:
            continue
        new_refs.append({
            "name": "algorithm_code_{:02d}".format(next_index),
            "path": rel_path,
            "sha256": artifacts[rel_path],
        })
        changed.append("algorithm_code_{:02d}(new)".format(next_index))
        next_index += 1

    config["config_id"] = args.config_id
    if args.source_context_max_chars is not None:
        config["context"]["source_context_max_chars"] = args.source_context_max_chars
    config["references"] = new_refs
    config["authorization_ref"] = args.authorization_ref_name
    config_text = _dump_yaml(config)

    plan = {
        "source_config": source_rel,
        "new_config": _rel(new_cfg_path),
        "new_manifest": _rel(new_manifest_path),
        "new_variant": _rel(new_variant_path),
        "source_commit": new_manifest["source_commit"],
        "dirty_worktree": dirty,
        "changed_references": changed,
        "added_artifacts": added,
    }
    if args.dry_run:
        plan["dry_run"] = True
        return plan

    # ---- 6. 落盘并自检（先清单、再 variant、最后 config） ----
    _write_new(new_manifest_path, manifest_text)
    _write_new(new_variant_path, variant_text)
    _write_new(new_cfg_path, config_text)
    loaded = load_execution_config(WORKSPACE_ROOT, _rel(new_cfg_path))
    validate_execution_config(loaded, mode="engineering", arm="B5")
    plan["verified"] = True
    return plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-config", required=True,
                    help="作为派生基线的已冻结配置（相对工作区根）")
    ap.add_argument("--config-id", required=True)
    ap.add_argument("--variant-id", required=True)
    ap.add_argument("--iteration", type=int, required=True,
                    help="优化序列标记；不得据此重置或扩大迭代计数")
    ap.add_argument("--algorithm-revision", required=True)
    ap.add_argument("--source-context-max-chars", type=int, default=None,
                    help="新配置的源码上下文字符上限")
    ap.add_argument("--algorithm-plan", default=None,
                    help="variant.algorithm_plan 的新值（相对工作区根）")
    ap.add_argument("--authorization", required=True,
                    help="授权记录路径（相对工作区根）")
    ap.add_argument("--authorization-ref-name", required=True,
                    help="授权引用名，同时写入 authorization_ref")
    ap.add_argument("--repoint", action="append", metavar="NAME=PATH",
                    help="把已有引用改指向新文件并重算哈希（如计划书、SOP）")
    ap.add_argument("--add-artifact", action="append", metavar="PATH",
                    help="把新增源码/测试文件纳入清单与引用")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    try:
        plan = rebind(args)
    except (RebindError, KeyError) as exc:
        print(json.dumps({"status": "error", "detail": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps({"status": "ok", **plan}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
