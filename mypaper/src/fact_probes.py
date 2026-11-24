"""探针生成（Fact Probes）——从仓库画像产出**合法**的候选检查。

一个探针是一次确定性检查的封装：给定任务上下文，它知道自己要跑什么命令、
覆盖什么范围、期望得到什么结论、成本大约多少。成本路由器（CAR）只在
这些探针里挑。

三类探针
--------
``CHECK``
    对补丁本身的静态检查：能否套用（``git apply --check``）、语法是否正确
    （``compileall``）、路径是否存在。不碰测试栈，秒级返回。
``TEST``
    执行目标测试或回归子集。昂贵但能给出真正的断言事实。
``LOOKUP``
    只读的仓库事实检索（``git log`` / ``git blame`` / 符号搜索）。
    它的作用是把「模型去猜仓库历史」换成「一条命令读出来」。

为什么探针必须**显式生成**而不是让模型临场决定
----------------------------------------------
若允许模型临场构造命令，那么「这一步到底花了什么、覆盖了什么」就无法回溯，
成本口径 ``C_tool`` 也就无从计算。更严重的是，模型可以用「多跑几个测试」
来掩盖「不知道该跑哪个测试」，成本节省的结论会被这类行为吃掉。

因此本模块的输出是**封闭集合**：给定画像与任务上下文，候选探针完全由
画像决定，且每条探针的命令模板、作用范围、期望结论都写在画像里。

合法性
------
一条探针进入候选集必须同时满足：

1. ``kind`` 属于 ``static`` / ``dynamic``（画像声明的合法取值域）；
2. 命令模板能在给定上下文里**填出实际 argv**（填不出说明缺上下文，
   不是这条探针该出现的时候）；
3. 其适用范围覆盖当前任务（仓库一致）；
4. 成本可估或明确标记为待实测——**不得**因为成本未知就把它排除，
   那会让「成本未测量的探针」永远不出现在实验里，从而被悄悄跳过。

第 4 条尤其重要。把成本未知的探针排除掉，等于让实验结果对「我们没测过
成本的那部分」保持沉默，而论文要报的恰恰是端到端成本。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

try:  # PyYAML 是方案允许的唯二第三方依赖之一
    import yaml
except ImportError as exc:  # pragma: no cover - 环境问题
    raise RuntimeError("fact_probes 需要 PyYAML") from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = REPO_ROOT / "profiles"

#: 探针族。命名与上游规划 §4.3 的 CHECK / TEST / LOOKUP 一致。
FAMILY_CHECK = "CHECK"
FAMILY_TEST = "TEST"
FAMILY_LOOKUP = "LOOKUP"

FAMILIES = (FAMILY_CHECK, FAMILY_TEST, FAMILY_LOOKUP)

#: 画像里合法的 ``kind`` 取值域。
KIND_STATIC = "static"
KIND_DYNAMIC = "dynamic"
KINDS = (KIND_STATIC, KIND_DYNAMIC)

#: 探针命令模板中允许出现的占位符。
#:
#: 用白名单而不是「任意 format」：``str.format`` 允许 ``{0.__class__}`` 这类
#: 属性访问，画像一旦被污染就能把 Python 对象图翻出来。探针命令最终会进
#: ``evidence_record.command`` 并参与哈希，被审查者逐条核对，因此模板
#: 必须是**可肉眼判定安全**的。
TEMPLATE_FIELDS = (
    "module",
    "test_class",
    "test_name",
    "changed_files",
    "repo",
    "symbol",
)

_TEMPLATE_RE = re.compile(r"\{([a-z_]+)\}")


class ProbeError(RuntimeError):
    """探针定义本身不合法（画像缺字段、模板占位符非法等）。"""


@dataclass(frozen=True)
class Probe:
    """一条候选探针。"""

    probe_id: str
    family: str
    kind: str
    description: str
    expects: str
    command_template: str
    rule: str | None = None
    estimated_cost_usd: float | None = None
    cost_measured: bool = False
    repo: str = "*"
    scope: str | None = None
    requires: tuple[str, ...] = ()
    fact_key: str | None = None
    expected_parser: str | None = None

    @property
    def is_static(self) -> bool:
        return self.kind == KIND_STATIC

    def template_fields(self) -> tuple[str, ...]:
        """模板里用到的占位符名（去重、保序）。"""
        seen: list[str] = []
        for name in _TEMPLATE_RE.findall(self.command_template):
            if name not in seen:
                seen.append(name)
        return tuple(seen)

    def render(self, context: Mapping[str, Any]) -> list[str]:
        """把模板填成实际 argv。

        填不出的探针**不报错**，而是返回空列表由调用方过滤。理由：
        「这条探针在当前上下文不适用」是正常的路由输入，不是异常；
        把它做成异常会让上层被迫 catch 一个根本不需要区分的情况。
        """
        fields = self.template_fields()
        missing = [f for f in fields if not context.get(f)]
        if missing:
            return []
        args: list[str] = []
        for chunk in self.command_template.split():
            name = _TEMPLATE_RE.fullmatch(chunk)
            if name:
                value = context.get(name.group(1))
                if isinstance(value, (list, tuple)):
                    args.extend(str(v) for v in value)
                else:
                    args.append(str(value))
            else:
                args.append(chunk)
        return args

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "family": self.family,
            "kind": self.kind,
            "description": self.description,
            "expects": self.expects,
            "command_template": self.command_template,
            "rule": self.rule,
            "estimated_cost_usd": self.estimated_cost_usd,
            "cost_measured": self.cost_measured,
            "repo": self.repo,
            "scope": self.scope,
            "requires": list(self.requires),
            "fact_key": self.fact_key or self.expects,
            "expected_parser": self.expected_parser,
        }


@dataclass(frozen=True)
class Profile:
    """仓库画像的运行时视图（``profiles/<repo>.yaml``）。"""

    profile_id: str
    repo: str
    version: str
    source_commit: str
    commit_verified: bool
    expects_tests: bool
    test_command: str | None
    test_command_form: str | None
    compile_command: str | None
    deterministic_checks: tuple[dict[str, Any], ...] = ()
    declared_probes: tuple[dict[str, Any], ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def probe_costs(self) -> dict[str, float | None]:
        """画像声明的探针成本表（``probe_id -> usd``）。"""
        out: dict[str, float | None] = {}
        for p in self.declared_probes:
            pid = str(p.get("probe_id") or "")
            if pid:
                out[pid] = p.get("estimated_cost_usd")
        return out


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_profile(
    repo: str,
    profiles_dir: Path | None = None,
    profile_path: Path | str | None = None,
) -> Profile:
    """按仓库名加载画像。

    ``repo`` 接受 ``django``（画像 ID）与 ``django/django``（仓库全名）两种
    写法。前者是本项目的习惯叫法，后者是 SWE-bench 的实例命名，
    两者都常见，因此都支持。
    """
    base = Path(profiles_dir) if profiles_dir is not None else PROFILES_DIR
    if profile_path is not None:
        path = Path(profile_path)
        if not path.is_file():
            raise ProbeError("画像不存在：{}".format(path))
        return _parse_profile(_load_yaml(path), path)
    candidates = [
        base / "{}.yaml".format(repo),
        base / "{}.yaml".format(repo.split("/")[-1]),
    ]
    for path in candidates:
        if path.is_file():
            doc = _load_yaml(path)
            return _parse_profile(doc, path)
    raise ProbeError(
        "画像不存在：{}（候选：{}）".format(
            repo, ", ".join(p.name for p in candidates)
        )
    )


def _parse_profile(doc: dict[str, Any], path: Path) -> Profile:
    source = doc.get("source") or {}
    env = doc.get("environment") or {}
    setup = env.get("setup") or {}
    discovery = doc.get("test_discovery") or {}

    profile_id = str(doc.get("profile_id") or path.stem)
    repo = str(doc.get("repo") or "*")

    return Profile(
        profile_id=profile_id,
        repo=repo,
        version=str(doc.get("profile_version") or ""),
        source_commit=str(source.get("commit") or ""),
        commit_verified=bool(source.get("commit_verified", False)),
        expects_tests=bool(discovery.get("zero_collected_is_failure", True)),
        # Repository profiles keep build and test commands under
        # environment.setup. Accept the older flat form as a fallback so
        # existing profile files continue to load without migration.
        test_command=setup.get("test_command") or env.get("test_command"),
        test_command_form=(
            setup.get("test_command_form") or env.get("test_command_form")
        ),
        compile_command=setup.get("compile_command") or env.get("compile_command"),
        deterministic_checks=tuple(doc.get("deterministic_checks") or ()),
        declared_probes=tuple(doc.get("probes") or ()),
        raw=doc,
    )


# ---------------------------------------------------------------------------
# 探针生成
# ---------------------------------------------------------------------------

#: ``expects`` -> 探针族。画像用「期望得到什么」描述探针，族是它的归类。
_EXPECTS_FAMILY = {
    "patch_applies": FAMILY_CHECK,
    "syntax_ok": FAMILY_CHECK,
    "path_exists": FAMILY_CHECK,
    "test_result": FAMILY_TEST,
    "regression_free": FAMILY_TEST,
    "repo_fact": FAMILY_LOOKUP,
}

#: ``kind`` 与族的相容性。静态探针不可能给出测试结论，
#: 动态探针也不该被当成「看一眼就成」的检查。
_FAMILY_KINDS = {
    FAMILY_CHECK: (KIND_STATIC,),
    FAMILY_LOOKUP: (KIND_STATIC,),
    FAMILY_TEST: (KIND_DYNAMIC,),
}


def _family_for(expects: str, kind: str) -> str:
    family = _EXPECTS_FAMILY.get(expects)
    if family is None:
        raise ProbeError(
            "未登记的 expects：{!r}；请在 src/fact_probes.py 的 _EXPECTS_FAMILY 登记".format(
                expects
            )
        )
    if kind not in _FAMILY_KINDS[family]:
        raise ProbeError(
            "探针族 {} 不接受 kind={!r}（合法：{}）".format(
                family, kind, ", ".join(_FAMILY_KINDS[family])
            )
        )
    return family


def _check_template(template: str, source: str) -> None:
    for name in _TEMPLATE_RE.findall(template):
        if name not in TEMPLATE_FIELDS:
            raise ProbeError(
                "命令模板使用未登记的占位符 {{{}}}（来自 {}）；"
                "合法占位符：{}".format(name, source, ", ".join(TEMPLATE_FIELDS))
            )


def probes_from_profile(profile: Profile) -> list[Probe]:
    """由画像生成候选探针全集。

    探针有两个来源：

    * ``deterministic_checks`` —— 画像显式声明的确定性检查（R10 的依据）；
    * ``probes`` —— 画像声明的探针目录（含成本与期望结论）。

    两处声明的 ``check_id`` / ``probe_id`` 若冲突，前者胜出并给出明确
    的报错提示，而不是「两个都生成」——重复 ID 会让 ``probe_stats`` 的
    统计量归属变得不确定。
    """
    probes: list[Probe] = []
    seen: dict[str, str] = {}

    costs = profile.probe_costs()

    for check in profile.deterministic_checks:
        cid = str(check.get("check_id") or "")
        if not cid:
            raise ProbeError("deterministic_checks 条目缺 check_id")
        template = str(check.get("command_template") or check.get("command") or "")
        if not template:
            raise ProbeError("确定性检查 {} 缺命令".format(cid))
        _check_template(template, cid)
        kind = KIND_STATIC
        family = FAMILY_CHECK
        probe = Probe(
            probe_id=cid,
            family=family,
            kind=kind,
            description=str(check.get("description") or cid),
            expects=str(check.get("expects") or "patch_applies"),
            command_template=template,
            rule=check.get("rule"),
            estimated_cost_usd=costs.get(cid, 0.0),
            cost_measured=costs.get(cid) is not None,
            repo=profile.repo,
            scope=check.get("scope"),
            fact_key=str(check.get("fact_key") or check.get("expects") or "patch_applies"),
            expected_parser=str(check.get("expected_parser") or _parser_for_expects(str(check.get("expects") or "patch_applies"))),
        )
        probes.append(probe)
        seen[cid] = "deterministic_checks"

    for entry in profile.declared_probes:
        pid = str(entry.get("probe_id") or "")
        if not pid:
            raise ProbeError("probes 条目缺 probe_id")
        if pid in seen:
            raise ProbeError(
                "探针 ID 重复：{}（已在 {} 声明）".format(pid, seen[pid])
            )
        kind = str(entry.get("kind") or "")
        if kind not in KINDS:
            raise ProbeError(
                "非法 probe kind：{!r}（探针 {}，合法：{}）".format(
                    kind, pid, ", ".join(KINDS)
                )
            )
        expects = str(entry.get("expects") or "")
        family = _family_for(expects, kind)
        template = str(
            entry.get("command_template")
            or entry.get("command")
            or _default_template(family, expects)
        )
        _check_template(template, pid)
        cost = entry.get("estimated_cost_usd")
        probes.append(
            Probe(
                probe_id=pid,
                family=family,
                kind=kind,
                description=str(entry.get("description") or pid),
                expects=expects,
                command_template=template,
                rule=entry.get("rule"),
                estimated_cost_usd=cost,
                cost_measured=cost is not None,
                repo=profile.repo,
                scope=entry.get("scope"),
                requires=tuple(entry.get("requires") or ()),
                fact_key=str(entry.get("fact_key") or expects),
                expected_parser=str(entry.get("expected_parser") or _parser_for_expects(expects)),
            )
        )
        seen[pid] = "probes"

    return probes


def _default_template(family: str, expects: str) -> str:
    """画像未给命令模板时的兜底。

    兜底只覆盖「期望结论本身就唯一确定命令」的情形。若某类探针的命令
    无法由族与 expects 唯一确定，就让生成失败——宁可少一条探针，
    也不产出「看起来合法但不知道跑什么」的探针。
    """
    if expects == "patch_applies":
        return "git apply --check"
    if expects == "syntax_ok":
        return "python -m compileall -q {changed_files}"
    if expects == "test_result":
        return "python -m pytest -q {module}::{test_class}::{test_name}"
    if expects == "repo_fact":
        return "git log --oneline -S {symbol}"
    raise ProbeError(
        "无法为 expects={!r}（族 {}）生成命令模板；请在画像中显式声明".format(
            expects, family
        )
    )


def _parser_for_expects(expects: str) -> str:
    """为已登记事实类型选择固定解析器；未知类型不能由 exit code 猜测。"""
    parsers = {
        "patch_applies": "git_apply_check_v1",
        "syntax_ok": "compileall_v1",
        "test_result": "django_tests_v1",
        "regression_free": "django_tests_v1",
        "repo_fact": "repo_lookup_v1",
    }
    try:
        return parsers[expects]
    except KeyError as exc:
        raise ProbeError("expects 没有固定解析器: {!r}".format(expects)) from exc


def legal_candidates(
    probes: Iterable[Probe],
    context: Mapping[str, Any],
    repo: str | None = None,
) -> list[Probe]:
    """筛出本次可用的候选探针。

    过滤条件：

    1. 仓库匹配（画像声明的 ``repo`` 与当前任务一致，或为通配 ``*``）；
    2. 命令能填出实际 argv（上下文缺失的探针本次不适用）。

    注意**不**过滤「成本未测量」的探针——理由见模块文档第 4 条。
    """
    out: list[Probe] = []
    for probe in probes:
        if repo is not None and probe.repo not in ("*", "", repo):
            continue
        if not probe.render(context):
            continue
        out.append(probe)
    return out


def probe_by_id(probes: Iterable[Probe], probe_id: str) -> Probe | None:
    for probe in probes:
        if probe.probe_id == probe_id:
            return probe
    return None


__all__ = [
    "Probe",
    "Profile",
    "ProbeError",
    "FAMILIES",
    "FAMILY_CHECK",
    "FAMILY_TEST",
    "FAMILY_LOOKUP",
    "KINDS",
    "KIND_STATIC",
    "KIND_DYNAMIC",
    "TEMPLATE_FIELDS",
    "load_profile",
    "probes_from_profile",
    "legal_candidates",
    "probe_by_id",
]
