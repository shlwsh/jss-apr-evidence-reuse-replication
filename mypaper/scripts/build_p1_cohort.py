"""从冻结数据集清单确定性派生 P1 实验队列。

为什么要有这个脚本
------------------
P1 要跑哪 30 个实例，是一次**不可事后更改的选择**：先看结果再挑实例，
等于用结果反向选样本。因此队列必须由规则算出来，而不是人工敲名单。

选择规则（写死在代码里，不接受命令行覆盖）
------------------------------------------
1. D1 ``dev`` 划分按 ``instance_id`` 升序取前 10 个；
2. D1 ``train`` 划分按 ``instance_id`` 升序取前 20 个；
3. 合计 30 个，顺序为 dev 在前、train 在后，各自保持升序。

为什么 dev 取前 10：P0 已核验的 10 个实例恰好就是 dev 划分的升序前 10，
队列必须复用它们，否则「P0 已知 infra 状态」与「P1 实际执行对象」会错位。

为什么 train 取 20：train 是规则开发与探针统计量拟合的划分（见
``dataset_policy.probe_stats_rule``），P1 的路由器需要在这 20 个实例上先跑出
``probe_stats``，才能进入 P2 的 B5 臂。

铁律
----
* 输入必须是**冻结**清单：先校验
  ``dataset_policy.yaml`` 的 ``freeze.datasets_sha256`` 与 manifest 实际
  哈希一致，不一致即退出（说明有人动过划分，队列必须重算）。
* 输出写入 ``datasets/manifests/p1_cohort.csv``，并打印其 SHA-256，
  由调用方登记进 RUN bundle。
* 本脚本**不改** ``datasets_manifest.csv``，也不改 ``dataset_policy.yaml``。

退出码：0 成功 / 2 输入不合规（哈希失配、划分缺失、数量不足）/ 3 工具错误 / 4 用法错误
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_REL = Path("datasets/manifests/datasets_manifest.csv")
POLICY_REL = Path("experiments/catalog/dataset_policy.yaml")
DEFAULT_OUTPUT = Path("datasets/manifests/p1_cohort.csv")

#: 队列规模。这两个数字属于实验设计的**预先登记**，改它们等于改设计。
DEV_TAKE = 10
TRAIN_TAKE = 20

EXIT_OK = 0
EXIT_INVALID = 2
EXIT_TOOL_ERROR = 3
EXIT_USAGE = 4

OUTPUT_COLUMNS = (
    "cohort_order",
    "instance_id",
    "repo",
    "base_commit",
    "split",
    "layer_id",
    "profile_version",
    "source_commit",
    "cohort_role",
    "selection_rule",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_manifest() -> list[dict[str, str]]:
    """校验冻结哈希后读取清单行。"""
    manifest = REPO_ROOT / MANIFEST_REL
    policy_path = REPO_ROOT / POLICY_REL
    if not manifest.is_file():
        print("error: 清单不存在 {}".format(MANIFEST_REL.as_posix()), file=sys.stderr)
        raise SystemExit(EXIT_INVALID)
    if not policy_path.is_file():
        print("error: 划分策略不存在 {}".format(POLICY_REL.as_posix()), file=sys.stderr)
        raise SystemExit(EXIT_INVALID)

    policy = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
    freeze = policy.get("freeze") or {}
    expected = str(freeze.get("datasets_sha256") or "")
    actual = sha256_file(manifest)
    if not expected:
        print("error: dataset_policy 未登记 freeze.datasets_sha256", file=sys.stderr)
        raise SystemExit(EXIT_INVALID)
    if expected != actual:
        print(
            "error: DQ-SCHEMA-DATASET-001 冻结哈希失配：\n"
            "  policy  = {}\n  manifest= {}".format(expected, actual),
            file=sys.stderr,
        )
        print("hint : 划分被改动过，必须由 owner 重新签署划分版本后再派生队列。",
              file=sys.stderr)
        raise SystemExit(EXIT_INVALID)

    with manifest.open(encoding="utf-8", newline="") as fh:
        rows = [row for row in csv.DictReader(fh) if row.get("instance_id")]
    if not rows:
        print("error: 清单为空", file=sys.stderr)
        raise SystemExit(EXIT_INVALID)
    return rows


def select_cohort(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """按冻结规则选出队列。"""
    dev_pool = sorted(
        (r for r in rows if r["layer_id"] == "D1" and r["split"] == "dev"),
        key=lambda r: r["instance_id"],
    )
    train_pool = sorted(
        (r for r in rows if r["layer_id"] == "D1" and r["split"] == "train"),
        key=lambda r: r["instance_id"],
    )
    if len(dev_pool) < DEV_TAKE:
        print("error: D1/dev 只有 {} 个实例，不足 {}".format(
            len(dev_pool), DEV_TAKE), file=sys.stderr)
        raise SystemExit(EXIT_INVALID)
    if len(train_pool) < TRAIN_TAKE:
        print("error: D1/train 只有 {} 个实例，不足 {}".format(
            len(train_pool), TRAIN_TAKE), file=sys.stderr)
        raise SystemExit(EXIT_INVALID)

    picked: list[dict[str, str]] = []
    for role, pool, take in (
        ("p0_verified_dev", dev_pool[:DEV_TAKE], DEV_TAKE),
        ("p1_train_probe", train_pool[:TRAIN_TAKE], TRAIN_TAKE),
    ):
        for row in pool:
            picked.append({**row, "cohort_role": role,
                           "selection_rule": "D1/{}_first_{}_by_instance_id".format(
                               row["split"], take)})
    return picked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="确定性派生 P1 实验队列")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT),
                    help="输出 CSV（相对 mypaper/）")
    ap.add_argument("--check", action="store_true",
                    help="只校验既有队列是否与当前冻结划分一致，不写盘")
    args = ap.parse_args(argv)

    rows = load_frozen_manifest()
    cohort = select_cohort(rows)

    out_path = REPO_ROOT / args.output
    out_rel = Path(args.output).as_posix()
    if args.check:
        if not out_path.is_file():
            print("error: --check 需要既有队列文件 {}".format(out_rel), file=sys.stderr)
            return EXIT_USAGE
        with out_path.open(encoding="utf-8", newline="") as fh:
            existing = [row["instance_id"] for row in csv.DictReader(fh)]
        expected_ids = [r["instance_id"] for r in cohort]
        if existing != expected_ids:
            print("error: 既有队列与冻结划分不一致", file=sys.stderr)
            for i, (a, b) in enumerate(zip(existing + [None] * len(expected_ids),
                                          expected_ids + [None] * len(existing))):
                if a != b:
                    print("  第 {} 位: 文件={} 规则={}".format(i + 1, a, b),
                          file=sys.stderr)
                    break
            return EXIT_INVALID
        print("队列与冻结划分一致（{} 个实例）".format(len(existing)))
        print("sha256  {}".format(sha256_file(out_path)))
        return EXIT_OK

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(OUTPUT_COLUMNS))
        writer.writeheader()
        for index, row in enumerate(cohort, start=1):
            writer.writerow({
                "cohort_order": index,
                "instance_id": row["instance_id"],
                "repo": row["repo"],
                "base_commit": row["base_commit"],
                "split": row["split"],
                "layer_id": row["layer_id"],
                "profile_version": row.get("profile_version", ""),
                "source_commit": row.get("source_commit", ""),
                "cohort_role": row["cohort_role"],
                "selection_rule": row["selection_rule"],
            })

    print("已写 {}（{} 个实例）".format(out_rel, len(cohort)))
    for role in ("p0_verified_dev", "p1_train_probe"):
        ids = [r["instance_id"] for r in cohort if r["cohort_role"] == role]
        print("  {:16} {} 个：{}".format(role, len(ids), ", ".join(ids)))
    print("sha256  {}".format(sha256_file(out_path)))
    return EXIT_OK


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OSError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        raise SystemExit(EXIT_TOOL_ERROR)