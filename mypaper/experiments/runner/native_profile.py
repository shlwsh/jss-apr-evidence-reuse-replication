"""将冻结仓库画像转换为可执行、可审计的原生探针。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import re

from src.fact_probes import Probe, ProbeError, load_profile, probes_from_profile


@dataclass(frozen=True)
class ExecutableProbe:
    """一个已经填充 argv 的画像探针；argv 永远不是 shell 字符串。"""

    probe: Probe
    argv: tuple[str, ...]
    scope: str
    timeout_seconds: int

    @property
    def probe_id(self) -> str:
        return self.probe.probe_id

    @property
    def fact_key(self) -> str:
        return self.probe.fact_key or self.probe.expects

    @property
    def expected_parser(self) -> str:
        return self.probe.expected_parser or "compileall_v1"


class NativeProfileManager:
    """基于 ``src.fact_probes`` 的适配层，不重复定义画像语义。"""

    def __init__(self, *, profile_path: Path, repo: str, task_id: str):
        self.profile_path = profile_path
        self.task_id = task_id
        self.profile = load_profile(repo, profile_path=profile_path)
        if self.profile.repo != repo:
            raise ProbeError("profile_repo_mismatch")
        self.probes = tuple(probes_from_profile(self.profile))
        if not self.probes:
            raise ProbeError("profile_has_no_probes")

    def executable(self, context: Mapping[str, Any], *, changed_files: list[str], terminal_only: bool = False,
                   expects: set[str] | None = None) -> list[ExecutableProbe]:
        """返回当前上下文可渲染的探针；缺少输入的探针如实保留为不可用而不猜测。"""
        supplied = dict(context)
        supplied["changed_files"] = tuple(changed_files)
        result: list[ExecutableProbe] = []
        for probe in self.probes:
            if terminal_only and (probe.expects != "syntax_ok" or probe.kind != "static"):
                continue
            if expects is not None and probe.expects not in expects:
                continue
            argv = probe.render(supplied)
            if not argv:
                continue
            if any("\x00" in part for part in argv):
                raise ProbeError("probe_argv_contains_nul")
            result.append(ExecutableProbe(probe, tuple(argv), probe.scope or "package:/testbed",
                                          int((self.profile.raw.get("probe_runtime") or {}).get("timeout_seconds", 120))))
        return result

    def public_test_context(self, changed_files: list[str]) -> dict[str, str] | None:
        """从画像的源文件→公开测试映射中取得一个可复核测试标签。"""
        mapping = ((self.profile.raw.get("test_discovery") or {}).get("related_test_labels_by_source_path") or {})
        labels: list[str] = []
        for path in changed_files:
            labels.extend(str(item) for item in (mapping.get(path) or []))
        return {"module": " ".join(sorted(set(labels)))} if labels else None

    def discover_public_plan(self, changed_files: list[str], issue_text: str,
                             public_inventory: Mapping[str, str]) -> dict[str, Any]:
        """只从 base 测试源码/画像提取关联，不访问评测清单或任务特例。"""
        mapping = ((self.profile.raw.get("test_discovery") or {}).get("related_test_labels_by_source_path") or {})
        labels: set[str] = set()
        coverage = {}
        for path in changed_files:
            related = set(mapping.get(path) or [])
            module = path.removesuffix(".py").replace("/", ".")
            for test_path, source in public_inventory.items():
                if not test_path.startswith("tests/") or not test_path.endswith(".py"):
                    continue
                modules = {module}
                public_symbols = re.findall(r"\b(?:[A-Z][A-Z0-9_]{3,}|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b", issue_text)
                if any(re.search(r"\b" + re.escape(symbol) + r"\b", source) for symbol in public_symbols):
                    modules.add(module.rpartition(".")[0])
                if any(re.search(r"(?:from|import)\s+" + re.escape(name) + r"(?:\s|\.|$)", source)
                       for name in modules):
                    related.add(test_path.split("/")[1].removesuffix(".py"))
            coverage[path] = sorted(related)
            labels.update(related)
        payload = {"labels": sorted(labels), "coverage": coverage,
                   "uncovered_paths": [path for path, values in coverage.items() if not values],
                   "source": "base_public_tests_and_profile", "issue_text_used": True}
        from experiments.runner.structured_tests import canonical_sha
        payload["plan_sha256"] = canonical_sha(payload)
        return payload

    @staticmethod
    def _rank_labels(labels: list[str], changed_files: list[str]) -> list[str]:
        """按与变更路径的包/模块名相关性排序，优先保留最相关的测试标签。"""
        tokens = set()
        for path in changed_files:
            for part in path.removesuffix(".py").split("/"):
                if part and part not in {"django", "db", "contrib", "__init__"}:
                    tokens.add(part.lower())
        def score(label: str) -> tuple[int, str]:
            low = label.lower()
            hits = sum(1 for tok in tokens if tok in low or low in tok)
            return (-hits, label)
        return sorted(set(labels), key=score)

    def declared_obligation_probes(self, context: Mapping[str, Any]) -> list[ExecutableProbe]:
        """返回画像声明的动态验证义务；无法渲染的义务不得早提交。"""
        changed = list(context.get("changed_files") or [])
        if not changed:
            return []
        result: list[ExecutableProbe] = []
        raw_labels = list((context.get("public_plan") or {}).get("labels", []))
        ranked = self._rank_labels(raw_labels, changed)
        primary_labels = ranked[:1]
        regression_labels = ranked[1:2] if len(ranked) > 1 else ranked[:1]
        for label in primary_labels:
            result.extend(self.executable({"module": label}, changed_files=changed, expects={"test_result"}))
        if regression_labels:
            result.extend(self.executable({"module": tuple(regression_labels)}, changed_files=changed, expects={"regression_free"}))
        return result

    def eligible_probes(self, context: Mapping[str, Any]) -> list[ExecutableProbe]:
        changed = list(context.get("changed_files") or [])
        if not changed:
            return []
        result = self.executable({}, changed_files=changed, expects={"syntax_ok"})
        result.extend(self.declared_obligation_probes(context))
        return result

    def audit_view(self) -> dict[str, Any]:
        return {"profile_id": self.profile.profile_id, "profile_version": self.profile.version,
                "repo": self.profile.repo, "task_id": self.task_id,
                "probes": [probe.to_dict() for probe in self.probes]}
