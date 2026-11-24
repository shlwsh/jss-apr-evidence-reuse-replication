"""从本地镜像缓存索引中查找冻结清单实例对应的镜像 digest（只读，不拉取）。

背景
----
D-05 要求默认校验路径禁止联网，镜像缺失应由 G3 门禁阻塞而不是自动 ``docker pull``。
但本机有一份外部镜像缓存（``E:/docker-bak/cactus``），里面记录了每个镜像的
``candidate_digest``。本脚本把这份缓存与 ``datasets_manifest.csv`` 对齐，
让 P0 阶段能知道「哪些实例的镜像已经现成、哪些必须显式预取」。

它**不做**的事：不 docker pull、不 docker load、不修改任何缓存文件。
只输出 JSON 报告。

用法
----
    python scripts/resolve_cached_images.py --split dev
    python scripts/resolve_cached_images.py --split dev --json

退出码：0 全部命中或如实报告缺口 / 3 缓存缺失或格式非法
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

MANIFEST = Path("datasets/manifests/datasets_manifest.csv")
CACHE_ROOT_DEFAULT = "E:/docker-bak/cactus"

EXIT_OK = 0
EXIT_TOOL_ERROR = 3

# 缓存里 repository 末段形如 django_1776_django-10554 / sympy_1776_sympy-11618
_INSTANCE = re.compile(
    r"^(?P<org>[a-z0-9\-]+)_(?P<ver>\d+)_(?P<owner>[A-Za-z0-9\-]+?)-(?P<num>\d+)$"
)


def index_cache(cache_root: Path) -> tuple[dict[str, dict], list[str]]:
    """扫描 ``<cache_root>/*/local-manifest.json``，返回 instance_id → 条目。"""
    index: dict[str, dict] = {}
    unparsed: list[str] = []
    if not cache_root.is_dir():
        return index, [f"cache_root 不存在：{cache_root}"]

    for mf in sorted(cache_root.rglob("local-manifest.json")):
        try:
            doc = json.loads(mf.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            unparsed.append(f"{mf.as_posix()}: {exc}")
            continue
        for entry in doc.get("entries", []):
            repo = entry.get("repository", "")
            m = _INSTANCE.match(repo.split(".")[-1])
            if not m:
                unparsed.append(f"{mf.parent.name}/{repo}: repository 末段无法解析")
                continue
            iid = f"{m.group('org')}__{m.group('owner')}-{m.group('num')}"
            digest = entry.get("candidate_digest") or ""
            if not digest.startswith("sha256:") or len(digest) != 71:
                unparsed.append(f"{iid}: digest 非法 {digest!r}")
                continue
            index[iid] = {
                "instance_id": iid,
                "repository": repo,
                "digest": digest,
                "local_image_id": entry.get("local_image_id"),
                "cached_at": entry.get("cached_at"),
                "cache_source": entry.get("cache_source"),
                "manifest": mf.as_posix(),
            }
    return index, unparsed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="把本地镜像缓存与冻结清单对齐，报告每个实例的 digest 可得性",
    )
    ap.add_argument(
        "--cache-root",
        default=CACHE_ROOT_DEFAULT,
        help=f"镜像缓存根（默认 {CACHE_ROOT_DEFAULT}）",
    )
    ap.add_argument("--split", default=None, choices=["train", "dev", "final"])
    ap.add_argument("--layer", default=None, help="按 layer_id 过滤，如 D1 / D3")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if not MANIFEST.is_file():
        print(f"error: 划分清单缺失 {MANIFEST}", file=sys.stderr)
        return EXIT_TOOL_ERROR

    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8", newline="")))
    if args.split:
        rows = [r for r in rows if r["split"] == args.split]
    if args.layer:
        rows = [r for r in rows if r.get("layer_id") == args.layer]

    index, unparsed = index_cache(Path(args.cache_root))

    resolved, missing = [], []
    for r in rows:
        iid = r["instance_id"]
        hit = index.get(iid)
        if hit:
            resolved.append({**hit, "split": r["split"], "layer_id": r.get("layer_id")})
        else:
            missing.append(
                {
                    "instance_id": iid,
                    "split": r["split"],
                    "layer_id": r.get("layer_id"),
                    "reason": "本地缓存无该实例的镜像记录",
                }
            )

    report = {
        "cache_root": args.cache_root,
        "filters": {"split": args.split, "layer": args.layer},
        "instances_queried": len(rows),
        "cache_entries_parsed": len(index),
        "resolved": len(resolved),
        "missing": len(missing),
        "coverage": (
            round(len(resolved) / len(rows), 4) if rows else 0.0
        ),
        "parse_problems": unparsed,
        "resolved_entries": resolved,
        "missing_entries": missing,
        "note": (
            "命中缓存不等于镜像已在本机 docker 中；G3 门禁仍以 "
            "`docker images --digests` 的本地状态为准。"
            "本脚本不 pull、不 load。"
        ),
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        f = args.filters_text = (
            f"split={args.split or 'all'} layer={args.layer or 'all'}"
        )
        print(f"== cached image resolution [{f}] ==")
        print(f"cache_root      : {args.cache_root}")
        print(f"instances       : {report['instances_queried']}")
        print(f"resolved(digest): {report['resolved']}")
        print(f"missing         : {report['missing']}")
        print(f"coverage        : {report['coverage'] * 100:.1f}%")
        for e in resolved:
            print(f"  OK      {e['instance_id']:28s} {e['digest']}")
        for m in missing[:20]:
            print(f"  MISSING {m['instance_id']:28s} split={m['split']}")
        if len(missing) > 20:
            print(f"  ... 共 {len(missing)} 条")
        if unparsed:
            print(f"parse_problems ({len(unparsed)}):")
            for u in unparsed[:10]:
                print(f"  - {u}")
        print(f"note: {report['note']}")

    if not (Path(args.cache_root)).is_dir():
        return EXIT_TOOL_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())