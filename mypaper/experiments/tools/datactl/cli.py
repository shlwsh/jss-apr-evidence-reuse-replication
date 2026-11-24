"""datactl CLI —— 子命令路由与退出码。

设计约束：

1. **真实退出码**：每个分支返回 :mod:`exitcodes` 中的常量，不吞异常。
2. **不静默通过**：未实现的子命令返回 3（工具错误）而不是 0。
   W2 阶段 ``all`` 只聚合已实现的子命令，并显式列出 pending 项。
3. **默认不联网**：任何子命令都不做网络调用；镜像预取是独立脚本 + ``--explicit``。
"""

from __future__ import annotations

import argparse
import json
import sys

from . import (
    audit_cmd,
    gate_cmd,
    governance_cmd,
    provenance_cmd,
    publication_cmd,
    registry_cmd,
    runs_cmd,
    schema_cmd,
    stress_cmd,
)
from .config import load
from .exitcodes import (
    EXIT_OK,
    EXIT_TOOL_ERROR,
    EXIT_USAGE,
    ToolError,
    UsageError,
)
from .preflight_cmd import ALL_GATES
from .report import Aggregate, Report

# 计划中（尚未落地）。返回 3 而不是 0，避免「命令存在但什么都没查」的假绿。
PLANNED: dict[str, str] = {}


def _schema(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("schema", help="schema 校验")
    p.add_argument("action", choices=["validate"])
    p.add_argument("--json", action="store_true", help="输出机器可读 JSON")


def _runs(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("runs", help="RUN bundle 完整性")
    p.add_argument("action", choices=["verify"])
    p.add_argument("--json", action="store_true")


def _registry(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("registry", help="注册表生成")
    p.add_argument("action", choices=["build", "export-csv"])
    p.add_argument("--json", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="只校验不写盘")


def _gate(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("gate", help="硬门禁检查")
    p.add_argument("action", choices=["check", "scan-latex", "stress"])
    p.add_argument("--json", action="store_true")


def _provenance(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("provenance", help="产物 provenance sidecar 校验")
    p.add_argument("action", choices=["verify"])
    p.add_argument("--json", action="store_true")


def _data_gates(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("data-gates", help="本论文特有硬门禁（含 RUN 级）")
    p.add_argument("--json", action="store_true")


def _preflight(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("preflight", help="正式 RUN 前的分级门禁")
    p.add_argument("--contract", required=True, help="合同相对路径（相对 code_root=mypaper）")
    p.add_argument(
        "--gates",
        default="G0",
        help=f"逗号分隔，可选 {','.join(ALL_GATES)}（默认 G0）",
    )
    p.add_argument(
        "--diagnostic",
        action="store_true",
        help="只做离线准备诊断；draft 合同仍不能执行",
    )
    p.add_argument("--json", action="store_true")


def _planned(sub: argparse._SubParsersAction, name: str, help_text: str) -> None:
    p = sub.add_parser(name, help=help_text)
    p.add_argument("action", nargs="?", default="")
    p.add_argument("--json", action="store_true")


def _audit(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("audit", help="五消费者对账")
    p.add_argument("action", choices=["value-matrix"])
    p.add_argument("--json", action="store_true")


def _governance(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("governance", help="根因台账统计")
    p.add_argument("action", choices=["ledger-stats"])
    p.add_argument("--json", action="store_true")


def _publication(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("publication", help="论文可发表性总览")
    p.add_argument("action", choices=["status"])
    p.add_argument("--json", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.tools.datactl",
        description="mypaper 实验治理单一生产 CLI（默认不联网）",
    )
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("all", help="一键全量校验（默认不联网）")
    _schema(sub)
    _runs(sub)
    _registry(sub)
    _gate(sub)
    _provenance(sub)
    _data_gates(sub)
    _preflight(sub)
    _audit(sub)
    _governance(sub)
    _publication(sub)
    for name, when in PLANNED.items():
        _planned(sub, name, f"{name} 子命令（计划中：{when}）")
    return parser


def _dispatch(args: argparse.Namespace) -> Report:
    from . import preflight_cmd

    cmd, action = args.command, getattr(args, "action", "")

    if cmd == "schema" and action == "validate":
        return schema_cmd.run()
    if cmd == "runs" and action == "verify":
        return runs_cmd.run()
    if cmd == "registry" and action == "build":
        return registry_cmd.build(write=not getattr(args, "dry_run", False))
    if cmd == "registry" and action == "export-csv":
        return registry_cmd.run_export_csv()
    if cmd == "gate" and action == "check":
        return gate_cmd.run()
    if cmd == "provenance" and action == "verify":
        return provenance_cmd.run()
    if cmd == "data-gates":
        return gate_cmd.run_data_gates()
    if cmd == "preflight":
        return preflight_cmd.run(
            contract=args.contract, gates=args.gates,
            execution=not args.diagnostic,
        )
    if cmd == "gate" and action == "stress":
        return stress_cmd.run()
    if cmd == "audit" and action == "value-matrix":
        return audit_cmd.run()
    if cmd == "governance" and action == "ledger-stats":
        return governance_cmd.run()
    if cmd == "publication" and action == "status":
        return publication_cmd.run()

    raise ToolError(
        "DQ-TOOL-NOIMPL-001",
        f"子命令 `{cmd} {action}`.strip() 尚未实现：{PLANNED.get(cmd, '未知子命令')}",
    )


def run_all() -> Aggregate:
    """``datactl all``：聚合所有已实现的子命令（全部离线）。

    未实现的子命令以 pending 形式显式列出，不计入通过项，也不静默吞掉。
    """
    cfg = load()
    agg = Aggregate()
    agg.add(schema_cmd.run(cfg))
    agg.add(runs_cmd.run(cfg))
    agg.add(registry_cmd.build(cfg))
    agg.add(registry_cmd.run_export_csv(cfg))
    agg.add(gate_cmd.run(cfg))
    agg.add(gate_cmd.run_data_gates(cfg))
    agg.add(stress_cmd.run(cfg))
    agg.add(audit_cmd.run(cfg))
    agg.add(governance_cmd.run(cfg))
    agg.add(provenance_cmd.run(cfg))
    # publication status 不进入 all：它判定的是「能不能投稿」，在论文与
    # 结果尚未成型的阶段必然为红，混进日常自检只会让门禁失去信号。
    agg.pending = [f"{k}: {v}" for k, v in PLANNED.items()]
    return agg


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command is None:
            parser.print_help()
            return EXIT_USAGE

        if args.command == "all":
            agg = run_all()
            print(agg.render())
            pending = getattr(agg, "pending", [])
            if pending:
                print("\n未实现子命令（W3+ 落地，未计入本次通过项）:")
                for p in pending:
                    print(f"  - {p}")
            return agg.exit_code

        report = _dispatch(args)
        if args.json:
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(report.render())
        return report.exit_code

    except UsageError as exc:
        print(f"usage error: {exc.message}", file=sys.stderr)
        return EXIT_USAGE
    except ToolError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return EXIT_TOOL_ERROR
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_TOOL_ERROR
    except Exception as exc:  # noqa: BLE001 - 顶层兜底，保留真实失败而非静默通过
        print(f"[DQ-TOOL-INTERNAL-001] 未预期异常：{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_TOOL_ERROR


__all__ = ["main", "build_parser", "run_all", "EXIT_OK", "EXIT_TOOL_ERROR", "EXIT_USAGE"]
