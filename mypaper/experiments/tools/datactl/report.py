"""门禁报告的结构化表示。

「不留 WARNING 出口」的落地方式：报告有 findings 列表，每个 finding 携带
code / severity / message / location。severity 只有 BLOCKER 与 INFO 两级——
没有 WARN，因为 WARN 会变成「有条件通过」的灰色地带。WARN 只作为
``advisories`` 字段存在，仅写入报告，不影响退出码。

统计口径的例外：``advisories`` 中记录 ``stats_incomplete`` 这类「本次数据量
不足，claim 自动降级」的提示。它不改退出码，但必须被 ``publication status``
读走，不能悄悄消失。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any

from .exitcodes import EXIT_BLOCKED, EXIT_OK


@dataclass
class Finding:
    code: str
    message: str
    location: str | None = None
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}


@dataclass
class Advisory:
    """仅写入报告、不改退出码的提示。"""

    code: str
    message: str
    effect: str | None = None


@dataclass
class Report:
    command: str
    findings: list[Finding] = field(default_factory=list)
    advisories: list[Advisory] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def block(self, code: str, message: str, location: str | None = None,
              remediation: str | None = None) -> None:
        self.findings.append(Finding(code, message, location, remediation))

    def advise(self, code: str, message: str, effect: str | None = None) -> None:
        self.advisories.append(Advisory(code, message, effect))

    def note(self, item: str) -> None:
        self.checked.append(item)

    @property
    def blocked(self) -> bool:
        return bool(self.findings)

    @property
    def exit_code(self) -> int:
        return EXIT_BLOCKED if self.blocked else EXIT_OK

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "status": "BLOCKED" if self.blocked else "PASS",
            "exit_code": self.exit_code,
            "checked": self.checked,
            "findings": [f.to_dict() for f in self.findings],
            "advisories": [
                {k: v for k, v in asdict(a).items() if v is not None} for a in self.advisories
            ],
            "stats": self.stats,
        }

    def render(self) -> str:
        out = [f"== {self.command} ==", f"status: {self.to_dict()['status']}"]
        if self.checked:
            out.append("checked:")
            out.extend(f"  - {c}" for c in self.checked)
        if self.findings:
            out.append(f"findings ({len(self.findings)}):")
            for f in self.findings:
                loc = f" @ {f.location}" if f.location else ""
                out.append(f"  [{f.code}]{loc} {f.message}")
                if f.remediation:
                    out.append(f"      -> {f.remediation}")
        if self.advisories:
            out.append(f"advisories ({len(self.advisories)}, 不影响退出码):")
            for a in self.advisories:
                eff = f" (影响: {a.effect})" if a.effect else ""
                out.append(f"  [{a.code}] {a.message}{eff}")
        if self.stats:
            out.append("stats: " + json.dumps(self.stats, ensure_ascii=False, sort_keys=True))
        return "\n".join(out)


class Aggregate:
    """``all`` 子命令的聚合报告。"""

    def __init__(self) -> None:
        self.reports: list[Report] = []
        self.pending: list[str] = []

    def add(self, report: Report) -> None:
        self.reports.append(report)

    @property
    def exit_code(self) -> int:
        return EXIT_BLOCKED if any(r.blocked for r in self.reports) else EXIT_OK

    def render(self) -> str:
        parts = [r.render() for r in self.reports]
        blocked = [r.command for r in self.reports if r.blocked]
        summary = ["== all summary =="]
        summary.append(f"status: {'BLOCKED' if blocked else 'PASS'}")
        for r in self.reports:
            summary.append(f"  {'BLOCK' if r.blocked else 'PASS'}  {r.command}")
        if blocked:
            summary.append(f"blocked: {', '.join(blocked)}")
        parts.append("\n".join(summary))
        return "\n\n".join(parts)