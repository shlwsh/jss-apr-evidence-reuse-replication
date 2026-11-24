"""``datactl runs verify``。

检查不可变 RUN bundle 的完整性与篡改。

错误码：

==================== ==================================================
 DQ-RUN-001           bundle 缺失或目录结构不完整
 DQ-RUN-002           checksums.sha256 与实际文件不符（篡改）
 DQ-RUN-CONFIG-002    run_manifest 声明的 experiment_id 无对应合同
 DQ-RUN-OUT-002       contract_sha256 与实际合同哈希不符
 DQ-RUN-SENSITIVE-001 快照中残留未脱敏密钥
==================== ==================================================

raw/ 目录内的文件只读不改：任何不一致一律报错，不提供「重算并覆盖」的修复路径。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from .config import Config, load, sha256_file
from .exitcodes import ToolError
from .report import Report

RUN_ID_RE = re.compile(r"^RUN-\d{8}T\d{6}Z-[0-9a-f]{6}$")
REQUIRED_FILES = ("run_manifest.json", "checksums.sha256", "contract.json")
REQUIRED_DIRS = ("raw",)

PLAINTEXT_SECRET_RE = re.compile(
    r"(?i)(Bearer\s+[A-Za-z0-9._\-]{12,}|gh[pousr]_[A-Za-z0-9]{16,}"
    r"|sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})"
)


def _parse_checksums(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ToolError("DQ-RUN-002", f"checksums.sha256 行格式非法：{line!r}")
        digest, name = parts
        entries.append((digest.strip().lstrip("*"), name.strip()))
    return entries


def _scan_sensitive(report: Report, bundle: Path, cfg: Config) -> None:
    for name in ("environment.pre.json", "environment.post.json"):
        target = bundle / name
        if not target.is_file():
            continue
        text = target.read_text(encoding="utf-8", errors="replace")
        if PLAINTEXT_SECRET_RE.search(text):
            report.block(
                "DQ-RUN-SENSITIVE-001",
                f"{name} 残留未脱敏的密钥形态串",
                cfg.rel(target),
                "重新采集快照（redaction_policy 会先脱敏再写盘）；禁止手工编辑已封存文件",
            )


def _verify_one(report: Report, cfg: Config, bundle: Path) -> None:
    rel = cfg.rel(bundle)
    run_id = bundle.name

    if not RUN_ID_RE.match(run_id):
        report.block(
            "DQ-RUN-001",
            f"RUN 目录名不符合 RUN-<UTC>-<UUID6> 规范：{run_id}",
            rel,
            "run_id 必须由脚本生成，禁止手写",
        )
        return

    for name in REQUIRED_FILES:
        if not (bundle / name).is_file():
            report.block("DQ-RUN-001", f"缺少必需文件 {name}", rel)
    for name in REQUIRED_DIRS:
        if not (bundle / name).is_dir():
            report.block("DQ-RUN-001", f"缺少必需目录 {name}/", rel)

    manifest_path = bundle / "run_manifest.json"
    if not manifest_path.is_file():
        return

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        report.block("DQ-RUN-001", f"run_manifest.json 不是合法 JSON：{exc}", rel)
        return

    if manifest.get("run_id") != run_id:
        report.block(
            "DQ-RUN-001",
            f"run_manifest.run_id={manifest.get('run_id')!r} 与目录名 {run_id} 不一致",
            rel,
            "禁止复制/改名 RUN 目录；新一次执行必须新建 RUN",
        )

    # 循环引用检查：run_manifest 不得引用 reproduce_verdict.json
    for entry in manifest.get("files", []):
        if str(entry.get("path", "")).endswith("reproduce_verdict.json"):
            report.block(
                "DQ-RUN-001",
                "run_manifest 引用了 reproduce_verdict.json，构成循环引用",
                rel,
                "manifest 只登记文件清单与哈希，verdict 单向引用 manifest",
            )

    # 实验合同存在性
    exp_id = manifest.get("experiment_id")
    contract_path = cfg.contracts_dir / f"{exp_id}.json"
    if not contract_path.is_file():
        report.block(
            "DQ-RUN-CONFIG-002",
            f"RUN 引用的合同不存在：{exp_id}",
            rel,
            "先建合同再执行 RUN；DQ-GATE-RUN-001",
        )
    elif manifest.get("contract_sha256"):
        actual = sha256_file(contract_path)
        if actual != manifest["contract_sha256"]:
            report.block(
                "DQ-RUN-OUT-002",
                f"contract_sha256 与实际不符：manifest={manifest['contract_sha256'][:12]}… "
                f"actual={actual[:12]}…",
                rel,
                "禁止事后重算让门禁转绿；新一次执行必须新建 RUN",
            )

    # checksums 逐文件比对
    checksums_path = bundle / "checksums.sha256"
    if checksums_path.is_file():
        try:
            entries = _parse_checksums(checksums_path)
        except ToolError as exc:
            report.block(exc.code, exc.message, rel)
            entries = []
        for digest, name in entries:
            target = (bundle / name).resolve()
            try:
                target.relative_to(bundle.resolve())
            except ValueError:
                report.block(
                    "DQ-RUN-002",
                    f"checksums.sha256 含越界路径：{name}",
                    rel,
                    "只允许 bundle 内的相对路径",
                )
                continue
            if not target.is_file():
                report.block("DQ-RUN-002", f"checksums 登记的文件缺失：{name}", rel)
                continue
            actual = sha256_file(target)
            if actual != digest:
                report.block(
                    "DQ-RUN-002",
                    f"文件被篡改：{name}（登记 {digest[:12]}… 实际 {actual[:12]}…）",
                    rel,
                    "raw/ 目录一经写入不可变；修正只能新建 RUN",
                )

    _scan_sensitive(report, bundle, cfg)
    report.note(f"run ok: {rel}")


def run(cfg: Config | None = None) -> Report:
    cfg = cfg or load()
    report = Report("runs verify")

    runs_dir = cfg.runs_dir
    if not runs_dir.is_dir():
        report.note(f"尚无 RUN 目录：{cfg.rel(runs_dir)}")
        report.stats.update({"runs": 0, "findings": 0})
        return report

    bundles = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    for bundle in bundles:
        _verify_one(report, cfg, bundle)

    report.stats.update({"runs": len(bundles), "findings": len(report.findings)})
    return report