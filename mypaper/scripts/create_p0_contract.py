"""基于既有合同派生新合同（哈希全部机器计算，禁止手写）。

为什么需要它
------------
G0 要求合同声明的 ``git_commit`` 与 HEAD 精确一致，G1 要求
``workload.sha256`` / ``derivation.sha256`` / ``compose_sha256`` 与文件内容
一致。因此**代码一旦修订，原合同必然失配**，而门禁明文禁止「就地改哈希让
门禁对上」（那等于让旧实验悄悄换证据）。唯一合规路径是新建合同。

本脚本做这件事，且保证：
* ``git_commit`` 取自 ``git rev-parse HEAD``；
* 三处 sha256 全部按文件内容现算；
* ``images`` 段取自 ``experiments/catalog/image_digest_registry.json``
  （由 ``scripts/resolve_registry_image_digests.py --explicit`` 生成），
  解析不到就失败退出，不写半份合同；
* ``rule_catalog_sha256`` / ``dataset_policy_sha256`` 按现状现算，
  不沿用旧合同里的历史值。

用法
----
    python scripts/create_p0_contract.py \
        --template experiments/contracts/EXP-ENV-P0-DJANGO.json \
        --experiment-id EXP-ENV-P0-DJANGO-V2 \
        --output experiments/contracts/EXP-ENV-P0-DJANGO-V2.json

    # P1 队列按划分拆成两份 P0 合同（workload.split 是单值枚举）
    python scripts/create_p0_contract.py \
        --template experiments/contracts/EXP-ENV-P0-DJANGO-V6.json \
        --experiment-id EXP-ENV-P0-DJANGO-V7 \
        --output experiments/contracts/EXP-ENV-P0-DJANGO-V7.json \
        --instances-from datasets/manifests/p1_cohort.csv \
        --split train --title "P0 Django 环境核验（20 个 train 实例）"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
REGISTRY_CATALOG = Path("experiments/catalog/image_digest_registry.json")

EXIT_OK = 0
EXIT_UNAVAILABLE = 2
EXIT_TOOL_ERROR = 3
EXIT_USAGE = 4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=WORKSPACE_ROOT,
    )
    if proc.returncode != 0:
        raise RuntimeError("git rev-parse HEAD 失败：{}".format(proc.stderr.strip()[:200]))
    head = proc.stdout.strip()
    if len(head) != 40:
        raise RuntimeError("HEAD 不是 40 位十六进制：{}".format(head))
    return head


def rule_catalog_sha256(rules_dir: Path) -> str:
    """与 ``datactl.config.Config.rule_catalog_sha256`` 保持同一算法。"""
    h = hashlib.sha256()
    for path in sorted(rules_dir.glob("*.yaml")):
        h.update(f"{path.name}:{sha256_file(path)}\n".encode("utf-8"))
    return h.hexdigest()


def load_images(instances: list[str]) -> dict[str, dict]:
    catalog = json.loads(
        (REPO_ROOT / REGISTRY_CATALOG).read_text(encoding="utf-8")
    )["instances"]
    missing = [i for i in instances if i not in catalog]
    if missing:
        raise RuntimeError(
            "registry digest 目录缺条目：{}；先运行 "
            "scripts/resolve_registry_image_digests.py --explicit".format(missing)
        )
    return {
        i: {
            "digest": catalog[i]["digest"],
            "repository": catalog[i]["repository"],
            "platform": catalog[i].get("platform", "linux/amd64"),
        }
        for i in instances
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="派生新合同（哈希全部机器计算）")
    ap.add_argument("--template", required=True, help="作为字段蓝本的既有合同")
    ap.add_argument("--experiment-id", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--supersede", action="store_true",
                    help="同时把蓝本合同标记为 superseded")
    ap.add_argument("--instances-from", default=None,
                    help="实例清单 CSV（含 instance_id 列），优先于蓝本合同的 "
                         "workload.instances。P1 队列由 scripts/build_p1_cohort.py "
                         "确定性派生，不手写名单。")
    ap.add_argument("--title", default=None, help="覆盖合同 title")
    ap.add_argument("--description", default=None, help="覆盖合同 description")
    ap.add_argument("--split", default=None,
                    help="与 --instances-from 连用：只取队列中该 split 的实例。"
                         "workload.split 是 train|dev|final 单值枚举，跨划分的"
                         "队列必须按划分拆成多个合同，不得塞进同一份。")
    ap.add_argument("--created-by", default="ai_agent",
                    help="created_by 字段取值（记录实际落盘者）")
    args = ap.parse_args(argv)

    template_path = REPO_ROOT / args.template
    if not template_path.is_file():
        print("error: 蓝本合同不存在 {}".format(args.template), file=sys.stderr)
        return EXIT_UNAVAILABLE

    doc = json.loads(template_path.read_text(encoding="utf-8"))
    if args.instances_from:
        cohort_path = REPO_ROOT / args.instances_from
        if not cohort_path.is_file():
            print("error: 队列清单不存在 {}".format(args.instances_from), file=sys.stderr)
            return EXIT_UNAVAILABLE
        with cohort_path.open(encoding="utf-8", newline="") as fh:
            rows = [row for row in csv.DictReader(fh) if row.get("instance_id")]
        if args.split:
            rows = [row for row in rows if row.get("split") == args.split]
        instances = [row["instance_id"] for row in rows]
        if not instances:
            print("error: 队列清单在 split={} 下为空".format(args.split), file=sys.stderr)
            return EXIT_UNAVAILABLE
        doc.setdefault("workload", {})["instances"] = instances
        if args.split:
            doc["workload"]["split"] = args.split
    else:
        instances = (doc.get("workload") or {}).get("instances") or []

    if args.title:
        doc["title"] = args.title
    if args.description:
        doc["description"] = args.description

    try:
        head = git_head()
        images = load_images(instances)
    except (RuntimeError, KeyError, OSError, json.JSONDecodeError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return EXIT_TOOL_ERROR

    doc["experiment_id"] = args.experiment_id
    doc["lifecycle"] = "draft"
    doc["source"]["git_commit"] = head
    doc["images"] = images

    for section in ("workload", "derivation"):
        body = doc.get(section) or {}
        target = body.get("path")
        if not target:
            print("error: 蓝本合同缺 {}.path".format(section), file=sys.stderr)
            return EXIT_TOOL_ERROR
        path = REPO_ROOT / target
        if not path.is_file():
            print("error: {}.path 指向的文件不存在 {}".format(section, target),
                  file=sys.stderr)
            return EXIT_UNAVAILABLE
        body["sha256"] = sha256_file(path)

    compose_path = (doc.get("runtime") or {}).get("compose_path")
    if compose_path:
        doc["runtime"]["compose_sha256"] = sha256_file(REPO_ROOT / compose_path)

    # baseline 段：外部基准数据集的引用。哈希按文件内容现算。
    # 路径必须在 code_root 内（resolve_under 禁止绝对路径），所以基线本体
    # 是仓库内的注册表制品，其上游来源记录在 upstream_path / upstream_sha256。
    baseline = doc.get("baseline") or {}
    if baseline:
        baseline_path = baseline.get("path")
        if not baseline_path:
            raise RuntimeError("蓝本合同缺 baseline.path")
        target = REPO_ROOT / baseline_path
        if not target.is_file():
            raise RuntimeError("baseline.path 指向的文件不存在 {}".format(baseline_path))
        baseline["sha256"] = sha256_file(target)
        doc["baseline"] = baseline

    doc["rule_catalog_sha256"] = rule_catalog_sha256(REPO_ROOT / "rules")
    dataset_policy = REPO_ROOT / "experiments" / "catalog" / "dataset_policy.yaml"
    if dataset_policy.is_file():
        doc["dataset_policy_sha256"] = sha256_file(dataset_policy)

    doc["created_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc["created_by"] = args.created_by

    out_path = REPO_ROOT / args.output
    if out_path.exists():
        print("error: 目标合同已存在，不覆盖：{}".format(args.output), file=sys.stderr)
        return EXIT_UNAVAILABLE
    out_path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.supersede:
        template_doc = json.loads(template_path.read_text(encoding="utf-8"))
        template_doc["lifecycle"] = "superseded"
        template_doc["description"] = (
            template_doc.get("description", "")
            + " [已作废：后续代码修订使本合同的 workload/derivation 哈希失配，"
              "改由 {} 承接。]".format(args.experiment_id)
        ).strip()
        template_path.write_text(
            json.dumps(template_doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print("已生成 {}".format(args.output))
    print("  git_commit        = {}".format(head))
    print("  workload.sha256   = {}".format(doc["workload"]["sha256"]))
    print("  derivation.sha256 = {}".format(doc["derivation"]["sha256"]))
    print("  compose_sha256    = {}".format(doc["runtime"].get("compose_sha256")))
    if doc.get("baseline"):
        print("  baseline.sha256   = {}".format(doc["baseline"]["sha256"]))
    print("  rule_catalog      = {}".format(doc["rule_catalog_sha256"]))
    print("  images            = {} 个".format(len(images)))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())