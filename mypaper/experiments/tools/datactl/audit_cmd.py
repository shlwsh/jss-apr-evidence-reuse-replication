"""``datactl audit value-matrix`` —— 五消费者对账（方案 §3.4 / D11）。

五个消费者：**abstract / results / conclusion / figure / table**。
对账要回答一个问题：论文里出现的每一个数字，能不能追回到注册表里的
唯一一条记录。

口径（四条，全部为阻塞级）：

1. ``DQ-VM-UNKNOWN-001`` —— 论文里引用的 result_id 不在注册表中。
   这就是「凭空数字」，是论文数据治理最严重的失败模式。
2. ``DQ-VM-BLOCKED-001`` —— 引用了 ``claim_status=blocked`` 的结果。
   被策略判为 blocked 的结果不得进入论文正文。
3. ``DQ-VM-ABSTRACT-001`` —— abstract 里出现的 result_id 必须在 results
   里也出现。摘要与结果不一致是最容易被外审抓到的问题。
4. ``DQ-VM-RESULTS-001`` —— conclusion 里出现的 result_id 必须在 results
   里也出现。结论不得引入正文没有的证据。

图形与表格消费者额外检查 provenance sidecar 的 ``inputs[].result_id``。

本模块**只读**：不改注册表、不改论文、不生成任何数字。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .config import Config, load
from .report import Report

#: 论文里取数的宏。数值必须通过这两个宏产生。
MACRO_RE = re.compile(r"\\(?:ResultRval|ResultRfull)\{([^}]+)\}")

#: 消费者分类：目录名或文件名命中即归入该消费者。
CONSUMER_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("abstract", ("abstract",)),
    ("conclusion", ("conclusion",)),
    ("results", ("results", "experiment", "evaluation")),
    ("figure", ("figures", "fig")),
    ("table", ("tables", "tab")),
)


@dataclass
class ConsumerUse:
    """一个消费者文件里引用的 result_id。"""

    consumer: str
    path: Path
    result_ids: list[str] = field(default_factory=list)


def classify(path: Path, paper_root: Path) -> str | None:
    """判定一个 ``.tex`` 文件属于哪个消费者；不属于任何消费者则返回 None。"""
    try:
        rel = path.relative_to(paper_root)
    except ValueError:
        rel = path
    parts = [p.lower() for p in rel.parts]
    stem = path.stem.lower()
    for consumer, keys in CONSUMER_PATTERNS:
        if any(part.startswith(key) for part in parts[:-1] for key in keys):
            return consumer
        if any(stem.startswith(key) for key in keys):
            return consumer
    return None


def collect_consumers(paper_root: Path) -> list[ConsumerUse]:
    """扫描论文目录，收集各消费者引用的 result_id。"""
    out: list[ConsumerUse] = []
    if not paper_root.is_dir():
        return out
    for path in sorted(paper_root.rglob("*.tex")):
        consumer = classify(path, paper_root)
        if consumer is None:
            continue
        text = path.read_text(encoding="utf-8")
        ids = []
        for rid in MACRO_RE.findall(text):
            if rid not in ids:
                ids.append(rid)
        out.append(ConsumerUse(consumer=consumer, path=path, result_ids=ids))
    return out


def collect_sidecar_inputs(figures_dir: Path) -> list[tuple[Path, str]]:
    """返回 ``(sidecar 路径, result_id)`` 列表。

    sidecar 缺失不在这里判定——那是 ``provenance verify`` 的职责；
    这里只检查「已存在的 sidecar 里的 result_id 是否在注册表中」。
    """
    out: list[tuple[Path, str]] = []
    if not figures_dir.is_dir():
        return out
    for path in sorted(figures_dir.glob("*_provenance.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for item in doc.get("inputs") or []:
            rid = item.get("result_id")
            if rid:
                out.append((path, str(rid)))
    return out


def _loc(cfg: Config, path: Path) -> str:
    """报告里的位置字符串。

    ``Config.rel`` 只接受工作区内的路径（绝对路径不得出现在产物中）。
    测试注入的临时目录在工作区之外，此时退化为文件名——这只是为了不
    让「报告位置」这条辅助信息把整条门禁炸掉，不能反过来阻塞判定。
    """
    try:
        return cfg.rel(path)
    except ValueError:
        return path.name


def run(
    cfg: Config | None = None,
    paper_root: Path | None = None,
    registry_path: Path | None = None,
) -> Report:
    """执行五消费者对账。

    ``paper_root`` / ``registry_path`` 可覆盖默认值，供测试注入临时目录；
    生产路径不传这两个参数。
    """
    cfg = cfg or load()
    report = Report("audit value-matrix")

    paper_root = paper_root or cfg.paper_root
    registry_path = registry_path or cfg.registry_path

    registry: dict[str, dict[str, Any]] = {}
    if registry_path.is_file():
        for line in registry_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            registry[str(rec.get("result_id"))] = rec

    consumers = collect_consumers(paper_root)
    if not consumers:
        report.advise(
            "DQ-VM-EMPTY-001",
            f"{_loc(cfg, paper_root)} 下没有可识别的论文消费者（.tex）",
            "论文尚未起草，本次未判定；不得据此认为对账已通过",
        )
        report.stats.update({"consumers": 0, "referenced_ids": 0, "registry_records": len(registry)})
        return report

    by_consumer: dict[str, set[str]] = {}
    referenced: set[str] = set()

    for use in consumers:
        for rid in use.result_ids:
            referenced.add(rid)
            if rid not in registry:
                report.block(
                    "DQ-VM-UNKNOWN-001",
                    f"{_loc(cfg, use.path)} 引用了注册表中不存在的 result_id：{rid}",
                    _loc(cfg, use.path),
                    "论文数字必须来自 result_registry.jsonl；禁止手写数字",
                )
                continue
            if registry[rid].get("claim_status") == "blocked":
                report.block(
                    "DQ-VM-BLOCKED-001",
                    f"{_loc(cfg, use.path)} 引用了 claim_status=blocked 的结果：{rid}",
                    _loc(cfg, use.path),
                    "被策略阻塞的结果不得出现在论文正文",
                )

    for use in consumers:
        by_consumer.setdefault(use.consumer, set()).update(use.result_ids)

    results_ids = by_consumer.get("results", set())
    for consumer in ("abstract", "conclusion"):
        extra = by_consumer.get(consumer, set()) - results_ids
        if extra:
            report.block(
                "DQ-VM-ABSTRACT-001" if consumer == "abstract" else "DQ-VM-RESULTS-001",
                f"{consumer} 引用了 results 未出现的 result_id：{sorted(extra)}",
                _loc(cfg, paper_root),
                "摘要与结论的每个数字都必须在结果章节出现同一来源",
            )

    for sidecar, rid in collect_sidecar_inputs(paper_root / "figures"):
        if rid not in registry:
            report.block(
                "DQ-VM-FIGURE-001",
                f"{_loc(cfg, sidecar)} 的 inputs 引用了注册表中不存在的 result_id：{rid}",
                _loc(cfg, sidecar),
                "图表数据的来源必须是注册表记录",
            )

    report.note(f"consumers scanned: {len(consumers)} 个 .tex")
    report.stats.update({
        "consumers": len(consumers),
        "consumers_by_kind": {k: len(v) for k, v in sorted(by_consumer.items())},
        "referenced_ids": len(referenced),
        "registry_records": len(registry),
    })
    return report


__all__ = ["run", "collect_consumers", "classify", "MACRO_RE", "CONSUMER_PATTERNS"]

