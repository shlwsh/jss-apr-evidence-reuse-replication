"""生成 P0 合同的镜像段（从机器可核验来源解析真实 digest，不手写）。

**禁止**手写 digest：手写等于凭记忆冻结凭据，本项目 K-1（依赖漂移）
与 REPRO-G1-004 都要求 digest 必须来自机器可核验的来源。

解析来源（按优先级，冲突即失败，不做猜测）：

1. **registry 目录** ``experiments/catalog/image_digest_registry.json``
   —— 由 ``scripts/resolve_registry_image_digests.py --explicit`` 从 Docker Hub
   manifest 接口取得，并已确认本地 docker 可按 ``repository@digest`` 解析。
2. **本地镜像缓存索引** ``E:/docker-bak/cactus``（``scripts/resolve_cached_images.py``）
   —— 外部归档记录的历史 digest。

同一实例若在两个来源里 digest 不一致，脚本判失败并如实报出，不做取舍。

用法：
    python scripts/build_p0_contract_images.py \
        --contract experiments/contracts/EXP-ENV-P0-DJANGO.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.resolve_cached_images import index_cache  # noqa: E402

DEFAULT_CACHE = "E:/docker-bak/cactus"
DEFAULT_REGISTRY_CATALOG = "experiments/catalog/image_digest_registry.json"


def load_registry_catalog(path: Path) -> tuple[dict[str, dict], list[str]]:
    """读取 registry digest 目录，返回 instance_id → 条目。"""
    if not path.is_file():
        return {}, ["registry digest 目录不存在：{}".format(path.as_posix())]
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {}, ["registry digest 目录解析失败：{}".format(exc)]
    entries = doc.get("instances") or {}
    problems: list[str] = []
    out: dict[str, dict] = {}
    for iid, body in entries.items():
        digest = body.get("digest") or ""
        if not digest.startswith("sha256:") or len(digest) != 71:
            problems.append("{}: registry digest 非法 {!r}".format(iid, digest))
            continue
        out[iid] = {
            "instance_id": iid,
            "repository": body.get("repository", ""),
            "digest": digest,
            "source": "registry_catalog",
        }
    return out, problems


def local_digests() -> set[str]:
    """本机 docker daemon 已具备的 manifest digest 集合（离线查询）。"""
    import subprocess

    try:
        proc = subprocess.run(
            ["docker", "images", "--digests", "--format", "{{.Digest}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if proc.returncode != 0:
        return set()
    return {ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("sha256:")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="从机器可核验来源解析 digest 并回填合同 images 段")
    ap.add_argument("--contract", required=True)
    ap.add_argument("--cache-root", default=DEFAULT_CACHE)
    ap.add_argument("--registry-catalog", default=DEFAULT_REGISTRY_CATALOG)
    ap.add_argument("--skip-local-check", action="store_true",
                    help="跳过本地 docker 就绪核对（仅用于无 docker 的环境自检）")
    ap.add_argument("--dry-run", action="store_true", help="只打印不写回合同")
    args = ap.parse_args(argv)

    contract_path = Path(args.contract)
    if not contract_path.is_file():
        print(f"error: 合同不存在 {contract_path}", file=sys.stderr)
        return 2

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    instances = (contract.get("workload") or {}).get("instances") or []

    cache_index, cache_problems = index_cache(Path(args.cache_root))
    registry_index, registry_problems = load_registry_catalog(
        Path(args.registry_catalog)
    )

    available = set() if args.skip_local_check else local_digests()

    images: dict[str, dict] = {}
    unresolved: list[str] = []
    conflicts: list[str] = []
    not_local: list[str] = []

    for iid in instances:
        reg = registry_index.get(iid)
        cache = cache_index.get(iid)
        chosen = reg or cache
        if reg and cache and reg["digest"] != cache["digest"]:
            conflicts.append(
                "{}: registry={} cache={}".format(
                    iid, reg["digest"][:19], cache["digest"][:19]
                )
            )
            continue
        if not chosen:
            unresolved.append(iid)
            continue
        if available and chosen["digest"] not in available:
            not_local.append(iid)
            continue
        images[iid] = {
            "digest": chosen["digest"],
            "repository": chosen["repository"],
            "platform": "linux/amd64",
        }

    print(f"合同        : {contract_path.as_posix()}")
    print(f"实例总数    : {len(instances)}")
    print(f"已解析      : {len(images)}")
    print(f"待预取      : {len(unresolved)}")
    for iid in unresolved:
        print(f"  - {iid}")
    if conflicts:
        print(f"来源冲突    : {len(conflicts)}")
        for c in conflicts:
            print(f"  ! {c}")
    if not_local:
        print(f"本地未就绪  : {len(not_local)}")
        for iid in not_local:
            print(f"  - {iid}")
    problems = cache_problems + registry_problems
    if problems:
        print(f"解析告警    : {len(problems)}")

    if args.dry_run:
        return 0

    if conflicts:
        print("\n来源冲突：同一实例的 digest 在不同来源不一致，禁止自行取舍。",
              file=sys.stderr)
        return 2
    if unresolved or not_local:
        print(
            "\n未全部解析：合同 images 段要求每个实例都有 digest。\n"
            "缺失来源：\n"
            "  - registry 目录缺条目 → 运行 "
            "scripts/resolve_registry_image_digests.py --explicit 生成\n"
            "  - 本地未就绪 → 执行 scripts/fetch_images.sh --explicit 预取\n"
            "重跑本脚本后再冻结合同。",
            file=sys.stderr,
        )
        return 2

    contract["images"] = images
    contract_path.write_text(
        json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n已回填 {len(images)} 个镜像 digest -> {contract_path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
