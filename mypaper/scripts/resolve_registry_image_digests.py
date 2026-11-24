"""解析 SWE-bench 实例镜像的权威 manifest digest，并写入版本化目录。

背景
----
P0 合同的 ``images`` 段必须按 digest 引用镜像，禁止 ``:latest``（REPRO-G1-004）。
手写 digest 等于凭记忆冻结凭据，必须来自**机器可核验**的来源。本脚本把
「实例 → registry repository → registry index digest」这条链路做成可复算流程：

1. 从本机 docker daemon 的仓库名反推实例对应的 registry repository
   （``swebench/sweb.eval.<arch>_<dataset>_<owner>-<num>``），并与合同里的
   ``instance_id`` 交叉验证，避免张冠李戴。
2. 向 Docker Hub registry 的 manifest 接口查询该 repository 的 ``latest``
   manifest，取响应头 ``Docker-Content-Digest`` 作为 **index digest**，
   同时取 ``linux/amd64`` 子 manifest 的 digest 备用。
3. 交叉核对：本地 docker 必须能按 ``repository@index_digest`` 解析，
   否则该 digest 不写入目录（不允许写「理论存在但本地不可用」的条目）。
4. 写入 ``experiments/catalog/image_digest_registry.json``，记录来源、
   查询时刻与每个实例的 repository / digest / 平台信息。

铁律
----
* **本脚本会联网**，因此必须显式加 ``--explicit``；默认校验路径不调用它
  （与 ``scripts/fetch_images.sh`` 同一约定）。
* 不拉镜像层（只取 manifest），不写合同（合同由
  ``scripts/create_p0_contract.py`` 回填），不改冻结清单。
* 全部实例解析成功才写目录：宁可整份不写，也不留半份目录冒充权威。

退出码：0 全部解析成功 / 2 有实例不可解析 / 3 工具错误 / 4 用法错误
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = Path("experiments/contracts/EXP-ENV-P0-DJANGO.json")
DEFAULT_OUTPUT = Path("experiments/catalog/image_digest_registry.json")

REGISTRY = "https://registry-1.docker.io"
AUTH = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
ACCEPT = ", ".join(
    [
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
    ]
)

# 仓库末段形如 django_1776_django-10554 / sympy_1776_sympy-11618
# （<数据集仓库>_<数据集版本>_<owner>-<编号>）
_REPO_TAIL = re.compile(
    r"^(?P<org>[a-z0-9\-]+)_(?P<ver>\d+)_(?P<owner>[A-Za-z0-9\-]+?)-(?P<num>\d+)$"
)
# instance_id 形如 django__django-10554
_INSTANCE = re.compile(r"^(?P<org>[a-z0-9\-]+)__(?P<owner>[A-Za-z0-9\-]+?)-(?P<num>\d+)$")

EXIT_OK = 0
EXIT_UNAVAILABLE = 2
EXIT_TOOL_ERROR = 3
EXIT_USAGE = 4


def _run(cmd: list[str], timeout: int = 120) -> tuple[int, str, str]:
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


def _opener() -> urllib.request.OpenerDirector:
    """按环境变量里的代理设置构造 opener（默认直连）。"""
    handlers = []
    http_proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    https_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if http_proxy or https_proxy:
        handlers.append(
            urllib.request.ProxyHandler({"http": http_proxy, "https": https_proxy})
        )
    return urllib.request.build_opener(*handlers)


def local_repositories() -> list[str]:
    """本机 docker daemon 里的全部仓库名（去重、已排序）。"""
    rc, out, err = _run(["docker", "images", "--format", "{{.Repository}}"])
    if rc != 0:
        raise RuntimeError("docker images 失败：{}".format(err.strip()[:200]))
    return sorted({ln.strip() for ln in out.splitlines() if ln.strip()})


def candidate_repositories(
    instance_id: str, repositories: list[str]
) -> tuple[list[str], list[str]]:
    """按 instance_id 在本机仓库名里找候选 registry repository。

    返回 ``(candidates, problems)``：候选多于一个说明存在多版本数据集镜像，
    必须由人显式消歧，脚本不猜。
    """
    m = _INSTANCE.match(instance_id)
    if not m:
        return [], ["{}: instance_id 格式非法".format(instance_id)]
    owner, num = m.group("owner"), m.group("num")
    hits = []
    for repo in repositories:
        tail = _REPO_TAIL.match(repo.split("/")[-1].split(".")[-1])
        if tail and tail.group("owner") == owner and tail.group("num") == num:
            hits.append(repo)
    if not hits:
        return [], ["{}: 本机 docker 无匹配的仓库名（无法反推 repository）".format(instance_id)]
    if len(hits) > 1:
        return hits, ["{}: 命中多个候选 repository，需人工消歧：{}".format(instance_id, hits)]
    return hits, []


def fetch_manifest(
    repo: str, opener: urllib.request.OpenerDirector, retries: int = 8
) -> dict:
    """查询 registry 上该 repository 的 latest manifest（带退避重试）。

    代理出口偶发 TLS EOF / 连接重置，属于可重试的瞬时故障；重试仍失败
    才判为不可解析，并如实记录错误，不做降级猜测。
    """
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with opener.open(AUTH.format(repo=repo), timeout=60) as r:
                token = json.loads(r.read().decode("utf-8"))["token"]
            req = urllib.request.Request(
                "{}/v2/{}/manifests/latest".format(REGISTRY, repo),
                headers={"Authorization": "Bearer " + token, "Accept": ACCEPT},
            )
            with opener.open(req, timeout=90) as r:
                body = r.read()
                digest = r.headers.get("Docker-Content-Digest")
                content_type = r.headers.get("Content-Type")
            break
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            last = exc
            if attempt == retries:
                raise
            time.sleep(min(3 * attempt, 15))
    doc = json.loads(body.decode("utf-8"))
    platform_digest = None
    for entry in doc.get("manifests") or []:
        plat = entry.get("platform") or {}
        if plat.get("os") == "linux" and plat.get("architecture") == "amd64":
            platform_digest = entry.get("digest")
            break
    return {
        "index_digest": digest,
        "content_type": content_type,
        "platform_digest": platform_digest,
        "manifest_count": len(doc.get("manifests") or []),
    }


def local_has_digest(repo: str, digest: str) -> bool:
    """本地 docker 是否能按 repository@digest 解析该镜像。"""
    rc, _, _ = _run(["docker", "image", "inspect", "{}@{}".format(repo, digest)])
    return rc == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="解析实例镜像的 registry index digest 并写入版本化目录",
    )
    ap.add_argument("--contract", default=str(DEFAULT_CONTRACT),
                    help="提供实例列表的合同（相对 mypaper/）")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT),
                    help="输出目录文件（相对 mypaper/）")
    ap.add_argument("--explicit", action="store_true",
                    help="显式允许联网（必须）")
    ap.add_argument("--instances-from", default=None,
                    help="实例清单 CSV（含 instance_id 列），优先于合同的 "
                         "workload.instances。用于「队列已由 "
                         "scripts/build_p1_cohort.py 派生、但合同尚未生成」的中间步骤。")
    args = ap.parse_args(argv)

    if not args.explicit:
        print(
            "拒绝执行：解析 registry digest 需要联网，必须显式加 --explicit。",
            file=sys.stderr,
        )
        return EXIT_USAGE

    contract_path = REPO_ROOT / args.contract
    instances: list[str] = []
    if args.instances_from:
        cohort_path = REPO_ROOT / args.instances_from
        if not cohort_path.is_file():
            print("error: 队列清单不存在 {}".format(args.instances_from), file=sys.stderr)
            return EXIT_UNAVAILABLE
        with cohort_path.open(encoding="utf-8", newline="") as fh:
            instances = [row["instance_id"] for row in csv.DictReader(fh)
                         if row.get("instance_id")]
    else:
        if not contract_path.is_file():
            print("error: 合同不存在 {}".format(args.contract), file=sys.stderr)
            return EXIT_TOOL_ERROR
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        instances = (contract.get("workload") or {}).get("instances") or []
    if not instances:
        print("error: 实例列表为空", file=sys.stderr)
        return EXIT_TOOL_ERROR

    try:
        repositories = local_repositories()
    except RuntimeError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return EXIT_TOOL_ERROR

    opener = _opener()
    entries: dict[str, dict] = {}
    problems: list[str] = []
    for iid in instances:
        cands, probs = candidate_repositories(iid, repositories)
        problems.extend(probs)
        if len(cands) != 1:
            continue
        repo = cands[0]
        try:
            info = fetch_manifest(repo, opener)
        except (urllib.error.URLError, KeyError, ValueError, OSError) as exc:
            problems.append("{}: registry 查询失败 {}".format(iid, exc))
            continue
        digest = info["index_digest"]
        if not digest or not digest.startswith("sha256:"):
            problems.append("{}: registry 未返回合法 index digest".format(iid))
            continue
        if not local_has_digest(repo, digest):
            problems.append(
                "{}: 本地 docker 无法按 {}@{} 解析（需先显式预取）".format(iid, repo, digest)
            )
            continue
        entries[iid] = {
            "repository": repo,
            "digest": digest,
            "content_type": info["content_type"],
            "platform_digest": info["platform_digest"],
            "platform": "linux/amd64",
            "locally_resolved": True,
        }
        print("OK   {:26} {} {}".format(iid, digest[:26], repo))

    print("\n解析成功 {} / {}".format(len(entries), len(instances)))
    if problems:
        print("问题 {} 条：".format(len(problems)))
        for p in problems:
            print("  - {}".format(p))

    if len(entries) != len(instances):
        print("\n未全部解析，不写目录（避免半份目录被当作权威）。", file=sys.stderr)
        return EXIT_UNAVAILABLE

    doc = {
        "schema_version": "2.0",
        "catalog_id": "image-digest-registry",
        "source": "docker-hub registry manifest API (manifests/latest)",
        "note": (
            "digest 为 registry index digest，可用 repository@digest 直接引用；"
            "本文件由 scripts/resolve_registry_image_digests.py --explicit 生成，"
            "禁止手写。"
        ),
        "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "instances": entries,
    }
    out_path = REPO_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("已写 {}".format(out_path.relative_to(REPO_ROOT).as_posix()))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
