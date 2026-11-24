"""构建仓库内的 SWE-bench 基线注册表（PASS_TO_PASS / FAIL_TO_PASS）。

为什么需要它
------------
P0 判定「环境是否可用」需要一个外部基准：官方 harness 的 PASS_TO_PASS
列表 —— 落在该列表里的用例失败，说明本环境确实坏了；落在列表外的失败，
在 P0（不施加补丁、仓库停在 base_commit）阶段属预期现象。

上游基线数据在本机缓存里（7 MB jsonl），不在仓库内。而门禁的
``resolve_under`` 禁止绝对路径与逃出 code_root 的路径，所以不能直接引用。

解决方式：把**本项目用到的 306 个实例**的基线提取成一份紧凑、可审查、
可哈希的注册表放进仓库，并在文件里记录上游文件的路径与 SHA-256。
这样：
* G1 能对基线做**实质核对**（重算哈希比对），而不是「字段存在」式检查；
* 基线来源可追溯到具体的上游文件状态；
* 提取是确定性的：同输入必得同输出，可由第三方复算复核。

它不做什么
----------
* 不修改上游数据，只读取。
* 不施加任何补丁，不查询 gold patch / test patch 内容。
* 不写 ``datasets_manifest.csv``。

用法
----
    python scripts/build_baseline_registry.py \
        --upstream "E:/cactus-data/swebench/verified/78f471bf.../cactus_tasks_eval_augmented.jsonl" \
        --output datasets/baselines/swe-bench-verified_baseline.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

MANIFEST = Path("datasets/manifests/datasets_manifest.csv")
EXIT_OK = 0
EXIT_UNAVAILABLE = 2
EXIT_USAGE = 4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return [value]
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def load_upstream(path: Path) -> dict:
    out: dict = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            iid = obj.get("instance_id") or obj.get("task_id")
            if iid:
                out[iid] = obj
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="构建 SWE-bench 基线注册表")
    ap.add_argument("--upstream", required=True, help="上游 jsonl 路径")
    ap.add_argument("--output", required=True, help="输出 JSON 路径")
    ap.add_argument("--source-commit", required=True,
                    help="上游数据集版本 commit（须与 manifest#source_commit 一致）")
    args = ap.parse_args(argv)

    upstream = Path(args.upstream)
    if not upstream.is_file():
        print("error: 上游文件不存在 {}".format(upstream), file=sys.stderr)
        return EXIT_UNAVAILABLE
    if not MANIFEST.is_file():
        print("error: manifest 不存在 {}".format(MANIFEST), file=sys.stderr)
        return EXIT_USAGE

    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8", newline="")))
    upstream_records = load_upstream(upstream)

    instances: dict = {}
    missing: list[str] = []
    for row in sorted(rows, key=lambda r: r["instance_id"]):
        iid = row["instance_id"]
        rec = upstream_records.get(iid)
        if rec is None:
            missing.append(iid)
            continue
        # 列表排序：让本注册表的哈希只依赖**集合内容**，不依赖上游的排列顺序。
        # 否则上游一次无意义的顺序调整就会让我们的哈希变化，
        # 而内容其实完全相同 —— 那会让 G1 的核对变成噪音。
        instances[iid] = {
            "repo": row["repo"],
            "split": row["split"],
            "layer_id": row["layer_id"],
            "base_commit": row["base_commit"],
            "pass_to_pass": sorted(set(_as_list(rec.get("PASS_TO_PASS")))),
            "fail_to_pass": sorted(set(_as_list(rec.get("FAIL_TO_PASS")))),
        }

    if missing:
        print("error: {} 个实例在上游数据集中缺基线：{}".format(
            len(missing), missing[:10]), file=sys.stderr)
        print("       基线不全会让 infra_valid 判定失去比较基准，不得静默跳过。",
              file=sys.stderr)
        return EXIT_UNAVAILABLE

    doc = {
        "schema_version": "2.0",
        "kind": "swebench_baseline_registry",
        "source_dataset": "swe-bench-verified",
        "source_commit": args.source_commit,
        "upstream_path": upstream.as_posix(),
        "upstream_sha256": sha256_file(upstream),
        "extraction_note": (
            "从上游 SWE-bench Verified jsonl 提取本项目 306 个实例的 "
            "PASS_TO_PASS / FAIL_TO_PASS 列表。列表已去重排序，"
            "使本文件哈希只依赖集合内容。提取是确定性的，可复算复核。"
        ),
        "instance_count": len(instances),
        "instances": instances,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by": "scripts/build_baseline_registry.py",
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8")

    print("已生成 {}".format(out))
    print("  实例数        = {}".format(len(instances)))
    print("  source_commit = {}".format(args.source_commit))
    print("  upstream      = {}".format(upstream.as_posix()))
    print("  upstream_sha  = {}".format(doc["upstream_sha256"]))
    print("  本文件 sha256 = {}".format(sha256_file(out)))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())