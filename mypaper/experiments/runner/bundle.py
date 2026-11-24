"""RUN bundle 封存：文件清单 + 校验和。

为什么封存要单独成模块
----------------------
「一个 RUN 到底包含哪些文件、每个文件当时的哈希是多少」是**事实**，
而「这次跑出来的数字是多少」是**结论**。事实必须先被钉死，结论才有
依附对象。若封存逻辑散落在各阶段的脚本里，会出现三类问题：

1. 漏登记 —— 某个 ``raw/`` 文件写出来了却没进清单，它就成了「不在证据
   链上的数据」，下游无法判断它可不可信；
2. 重复登记 —— 同一份文件登记两次，清单与磁盘不一致；
3. 自指 —— manifest 登记了 manifest 自己的哈希，或 checksums 登记了
   自己的哈希，形成循环依赖。

因此本模块只做一件事：**按固定顺序把目录变成可校验的事实**。

顺序为什么是「先 checksums，后 manifest」
----------------------------------------
``run_manifest.json`` 需要登记 ``checksums.sha256`` 的哈希（schema 的
``checksums_sha256`` 字段），而 ``checksums.sha256`` 不登记
``run_manifest.json``。若反过来做，checksums 在写 manifest 时根本不知道
manifest 的哈希。两份文件互不覆盖，顺序颠倒就会出现自指哈希。

角色（role）的划分
-------------------
``role`` 不是装饰，它是 ``datactl`` 判定文件性质的依据：

* ``raw`` —— 一次写入即不可变的事实（事件、token 用量、补丁、测试日志）；
* ``evaluation`` —— 隔离评测器的判定（``Y`` 的唯一来源）；
* ``derived`` —— 从 raw 派生的结论，可重算；
* ``snapshot`` / ``log`` / ``contract`` / ``checksum`` —— 各自对应一类
  证据载体。

``raw/`` 下的文件一律标 ``immutable=true``：schema 对此有硬约束
（"raw/ 内文件必须全部标 immutable"），因为「重算哈希让门禁转绿」正是
治理铁律禁止的篡改方式。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

#: ``run_manifest.schema.json`` 允许的角色取值。
ROLES = frozenset({
    "contract",
    "snapshot",
    "raw",
    "derived",
    "comparison",
    "evaluation",
    "log",
    "manifest",
    "checksum",
})

#: RUN bundle 的目录骨架。
BUNDLE_DIRS = ("raw", "raw/logs", "derived", "evaluation")


class BundleError(RuntimeError):
    """bundle 结构或封存内容不合法。"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    """生成 ``RUN-<UTC>-<uuid6>``。

    时间戳取 UTC，uuid6 保证同一秒内的多次执行不撞名。
    ``runs verify`` 的 ``RUN_ID_RE`` 会校验这个格式 —— 手写目录名
    一律会被拦下。
    """
    return "RUN-{}-{}".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        uuid.uuid4().hex[:6],
    )


def create_bundle(runs_dir: Path, run_id: str) -> Path:
    """创建 bundle 目录骨架。已存在即报错（不覆盖既有 RUN）。"""
    if not run_id.startswith("RUN-"):
        raise BundleError("run_id 非法：{!r}".format(run_id))
    bundle = Path(runs_dir) / run_id
    if bundle.exists():
        raise BundleError("RUN 目录已存在，禁止覆盖：{}".format(bundle))
    for sub in BUNDLE_DIRS:
        (bundle / sub).mkdir(parents=True, exist_ok=True)
    return bundle


def classify(rel: str) -> tuple[str, bool]:
    """按路径推断 ``(role, immutable)``。

    规则是**约定**而非配置：约定让「同一类文件在不同 RUN 里被一致登记」，
    也让 ``datactl`` 的门禁不必理解每个阶段的目录布局。
    """
    if rel == "contract.json":
        return "contract", True
    if rel == "contract.sha256":
        return "checksum", True
    if rel == "checksums.sha256":
        return "checksum", True
    if rel.startswith("environment."):
        return "snapshot", True
    if rel.startswith("evaluation/"):
        return "evaluation", True
    if rel.startswith("derived/"):
        return "derived", False
    if rel.startswith("raw/logs/"):
        return "log", True
    if rel.startswith("raw/"):
        return "raw", True
    if rel.startswith("comparison/"):
        return "comparison", False
    return "manifest", True


def collect_files(bundle: Path) -> list[tuple[str, str, bool]]:
    """枚举 bundle 内应登记的文件。

    ``run_manifest.json`` 与 ``checksums.sha256`` **不**出现在这里：
    前者由封存流程最后写、后者由本函数的结果生成，二者都登记自己会
    形成自指。它们各自的哈希通过 ``contract_sha256`` 与
    ``checksums_sha256`` 字段体现。
    """
    entries: list[tuple[str, str, bool]] = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(bundle).as_posix()
        if rel in ("run_manifest.json", "checksums.sha256"):
            continue
        role, immutable = classify(rel)
        if role not in ROLES:  # pragma: no cover - classify 已穷举
            raise BundleError("未登记的文件角色：{}".format(role))
        entries.append((rel, role, immutable))
    return entries


def file_entry(bundle: Path, rel: str, role: str, immutable: bool) -> dict[str, Any]:
    target = bundle / rel
    return {
        "path": rel,
        "sha256": sha256_file(target),
        "size_bytes": target.stat().st_size,
        "role": role,
        "immutable": immutable,
    }


def seal_bundle(
    bundle: Path,
    contract: Mapping[str, Any],
    *,
    arm: str = "",
    instance_id: str = "",
    base_commit: str = "",
    split: str = "",
    repo: str = "",
    image_digests: Mapping[str, str] | None = None,
    generator: Mapping[str, Any] | None = None,
    capture_mode: str = "observed",
    extra_files: Iterable[str] = (),
) -> dict[str, Any]:
    """封存 bundle，写 ``checksums.sha256`` 与 ``run_manifest.json``。

    顺序固定：**先 checksums，后 manifest**（见模块文档）。
    """
    bundle = Path(bundle)
    contract_path = bundle / "contract.json"
    if not contract_path.is_file():
        raise BundleError("bundle 缺 contract.json，无法封存")

    entries = collect_files(bundle)
    known = {rel for rel, _role, _immutable in entries}
    for rel in extra_files:
        if rel not in known:
            raise BundleError("extra_files 指向不存在的文件：{}".format(rel))

    # checksums 先落盘：它只登记除自己与 manifest 之外的全部文件。
    lines = ["{}  {}".format(sha256_file(bundle / rel), rel)
             for rel, _role, _immutable in entries]
    checksums_path = bundle / "checksums.sha256"
    checksums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema_version": "2.0",
        "run_id": bundle.name,
        "experiment_id": contract.get("experiment_id"),
        "contract_sha256": sha256_file(contract_path),
        "created_at": utc_now(),
        "capture_mode": capture_mode,
        "raw_immutable": True,
        "checksums_sha256": sha256_file(checksums_path),
        "files": [
            file_entry(bundle, rel, role, immutable)
            for rel, role, immutable in entries
        ],
    }
    # 只写合同里真实存在的字段：schema 里这些键都是 string/enum，
    # 写 None 会让 schema validate 失败，而「字段缺失」才是正确表达。
    optional = (
        ("purpose", contract.get("purpose")),
        ("arm", arm),
        ("instance_id", instance_id),
        ("base_commit", base_commit),
        ("split", split),
        ("repo", repo),
    )
    for key, value in optional:
        if value:
            manifest[key] = value
    if image_digests:
        manifest["image_digests"] = dict(image_digests)
    for name, key in (
        ("environment.pre.json", "environment_pre_sha256"),
        ("environment.post.json", "environment_post_sha256"),
    ):
        target = bundle / name
        if target.is_file():
            manifest[key] = sha256_file(target)
    if generator:
        manifest["generator"] = dict(generator)

    (bundle / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_checksums(bundle: Path) -> list[str]:
    """逐条比对 ``checksums.sha256``，返回失配的文件列表。

    供单测与 ``runs verify`` 之外的本地自查使用；正式门禁以
    ``datactl runs verify`` 为准。
    """
    bundle = Path(bundle)
    checksums = bundle / "checksums.sha256"
    if not checksums.is_file():
        return ["<缺 checksums.sha256>"]
    mismatched: list[str] = []
    for line in checksums.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            mismatched.append(line)
            continue
        digest, rel = parts[0], parts[1].strip()
        target = bundle / rel
        if not target.is_file():
            mismatched.append(rel)
            continue
        if sha256_file(target) != digest:
            mismatched.append(rel)
    return mismatched


__all__ = [
    "BUNDLE_DIRS",
    "BundleError",
    "ROLES",
    "classify",
    "collect_files",
    "create_bundle",
    "file_entry",
    "new_run_id",
    "seal_bundle",
    "sha256_file",
    "utc_now",
    "verify_checksums",
]
