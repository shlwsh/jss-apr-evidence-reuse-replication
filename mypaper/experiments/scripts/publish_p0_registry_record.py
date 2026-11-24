"""把 P0 RUN bundle 的派生结果发布到 ``experiments/derived/*.jsonl``。

为什么需要这一步
----------------
``datactl registry build`` **只**扫描 ``experiments/derived/*.jsonl``：

    >>> for path in sorted(derived.glob("*.jsonl")):

RUN bundle 内部的 ``derived/*.json`` 因此永远不会进入注册表。没有这一步，
P0 跑完了、RUN 校验也 PASS，注册表仍然是空的 —— 而 ``datactl`` 自己会就
这一点给出 ``DQ-REG-EMPTY-001``（空转通过不构成证据）。

本脚本是 RUN 派生层与注册表之间**唯一**的通道，只搬运、不重新计算：
数值全部来自 ``derive_p0_infra_valid.derive()``，claim_status 由策略引擎算，
本脚本不赋值。它也不碰 RUN bundle 内的任何文件（``raw/`` 与 ``derived/``
均已封存于 ``checksums.sha256``）。

输出 ``experiments/derived/p0_infra_valid.jsonl``（JSONL，一行一条 record）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.scripts.derive_p0_infra_valid import derive  # noqa: E402
from experiments.tools.datactl.config import load  # noqa: E402

EXIT_OK = 0
EXIT_USAGE = 4

DEFAULT_OUT = REPO_ROOT / "experiments" / "derived" / "p0_infra_valid.jsonl"


def publish(run_dir: Path, out: Path) -> dict:
    cfg = load()
    run_dir = run_dir.resolve()

    raw = run_dir / "raw" / "p0_env_verification.json"
    if not raw.is_file():
        raise FileNotFoundError(f"RUN 内缺 raw/p0_env_verification.json：{raw}")

    manifest = json.loads(
        (run_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    record = derive(raw, cfg, run_id=manifest["run_id"])

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="发布 P0 派生记录到 experiments/derived/*.jsonl",
    )
    ap.add_argument("--run", required=True, help="RUN bundle 目录")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出 JSONL 路径")
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    if not run_dir.is_dir():
        print(f"error: RUN 目录不存在 {run_dir}", file=sys.stderr)
        return EXIT_USAGE

    try:
        record = publish(run_dir, Path(args.out))
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    src = record["claim_status_source"]
    print(f"published     : {record['result_id']}")
    print(f"value         : {record['value']}  (n={record['stats']['n']})")
    print(f"claim_status  : {record['claim_status']} (rule {src['matched_rule_id']})")
    print(f"run_ids       : {record['evidence']['run_ids']}")
    print(f"written       : {args.out}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())