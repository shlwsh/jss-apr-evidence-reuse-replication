"""实验臂（B0–B5）的能力开关与提示词片段。

臂是本研究的自变量
------------------
论文的核心主张是「证据感知 + 成本感知路由」能在**不牺牲修复率**的前提下
降低端到端成本。这个主张只有靠**逐层叠加**的臂对比才能成立：

======== ======================================================== ==========
臂       配置                                                   tier
======== ======================================================== ==========
B0       基础 Agent（单轮提示，不加载 Skill）                   exploratory
B1       B0 + 文本 Skill（把方法写进提示词）                     paper_supporting
B2       B1 + 固定状态机（强制 INIT→…→FINALIZE 流程）            paper_supporting
B3       B2 + 固定专家规则（规则引擎常驻，命中即短路）            paper_supporting
B4       B3 + 证据有效性检查（证据过期/冲突则拒绝复用）           paper_primary
B5       B4 + 成本感知动态路由（探针 vs 模型，预算与弃权）        paper_primary
======== ======================================================== ==========

因此「臂」必须表达为**能力开关的组合**，而不是各写一份独立流程：
臂间若共用同一份主循环，只在开关处分叉，B4 与 B5 的差异才可能被
精确定位到「多了成本路由」这一项。若为每个臂复制一份流程，
B5 的任何改动都会同时改动 B4，臂间对比立刻失去意义。

四条不可违反的约束
------------------
1. **B0 不加载任何 Skill**。B0 是「什么都不给」的基线；若 B0 也带上
   Skill 提示，B1 与 B0 的差就不可能是「文本 Skill 的收益」。
2. **B2 之后不允许「跳过状态机」**。B2 的价值就在于强制流程，
   任何状态都必须经由 ESM 转移，Agent 不能自行宣布完成。
3. **B3 的规则短路优先于模型调用**。B3 是「规则命中就不用问模型」，
   若规则命中后仍调模型，B3 与 B1 的差就不是「规则代码化收益」。
4. **B4 的证据检查只能「拒绝」，不能「修复」**。B4 发现证据过期时
   的正确行为是拒绝复用并重新采集，不是替模型改写结论。
   把「拒绝」做成「修正」会让 B4 变成 B5，B4/B5 的增益归因失效。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: 全部臂。
ALL_ARMS = ("B0", "B1", "B2", "B3", "B4", "B5")

#: 臂的 tier 归属（方案 §5.1）。
ARM_TIER = {
    "B0": "exploratory",
    "B1": "paper_supporting",
    "B2": "paper_supporting",
    "B3": "paper_supporting",
    "B4": "paper_primary",
    "B5": "paper_primary",
}

#: 臂的语义标签，写进 RUN bundle 与论文表注。
ARM_LABEL = {
    "B0": "基础 Agent（无 Skill）",
    "B1": "基础 Agent + 文本 Skill",
    "B2": "固定状态机",
    "B3": "固定状态机 + 固定专家规则",
    "B4": "B3 + 证据有效性检查",
    "B5": "B4 + 成本感知动态路由",
}


class ArmConfigError(ValueError):
    """臂配置不合法。"""


@dataclass(frozen=True)
class ArmConfig:
    """一个臂的能力开关。

    字段全部是布尔开关，**没有**任何「行为细节」字段。理由是：
    当前原生工程入口为 :mod:`experiments.runner.native_execution`；
    本表是完整研究臂的设计定义，状态机和规则尚待接入原生路径。
    行为差异必须集中在同一执行层，
    并由这里的开关决定走哪条路径；若把提示词或命令模板塞进本类，
    同一处行为就会有两个来源，臂间差异无法被单独归因。
    """

    arm: str

    #: 是否加载文本 Skill（B1 起）。
    use_text_skill: bool = False
    #: 是否强制走 ESM 状态机（B2 起）。B0/B1 是自由对话。
    use_state_machine: bool = False
    #: 是否常驻规则引擎（B3 起）。命中规则即短路模型调用。
    use_rule_engine: bool = False
    #: 是否做证据有效性检查（B4 起）。过期证据拒绝复用。
    check_evidence_validity: bool = False
    #: 是否启用成本感知路由（B5 独有）。
    use_cost_router: bool = False

    #: 允许的最大轮数。None 表示由合同 ``runtime.max_turns`` 决定。
    max_turns: int | None = None
    #: 单轮内允许的最大工具调用次数。
    max_tool_calls_per_turn: int = 6

    #: 供派生层与事件记录使用的额外说明。
    notes: tuple[str, ...] = ()

    @property
    def tier(self) -> str:
        return ARM_TIER[self.arm]

    @property
    def label(self) -> str:
        return ARM_LABEL[self.arm]

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "label": self.label,
            "tier": self.tier,
            "use_text_skill": self.use_text_skill,
            "use_state_machine": self.use_state_machine,
            "use_rule_engine": self.use_rule_engine,
            "check_evidence_validity": self.check_evidence_validity,
            "use_cost_router": self.use_cost_router,
            "max_turns": self.max_turns,
            "max_tool_calls_per_turn": self.max_tool_calls_per_turn,
            "notes": list(self.notes),
        }


#: 各臂的开关组合。**只在这里**定义，别的模块一律通过
#: :func:`arm_config` 取值，不允许就地拼装。
_ARM_TABLE: dict[str, ArmConfig] = {
    "B0": ArmConfig(
        arm="B0",
        notes=("不加载 Skill；单轮提示 + 工具循环",),
    ),
    "B1": ArmConfig(
        arm="B1",
        use_text_skill=True,
        notes=("Skill 只以文本形式进入提示词",),
    ),
    "B2": ArmConfig(
        arm="B2",
        use_text_skill=True,
        use_state_machine=True,
        notes=("强制 INIT→LOCALIZE→GENERATE→PRECHECK→VERIFY→FINALIZE",),
    ),
    "B3": ArmConfig(
        arm="B3",
        use_text_skill=True,
        use_state_machine=True,
        use_rule_engine=True,
        notes=("规则命中即短路，不再调用模型",),
    ),
    "B4": ArmConfig(
        arm="B4",
        use_text_skill=True,
        use_state_machine=True,
        use_rule_engine=True,
        check_evidence_validity=True,
        notes=("证据过期或冲突时拒绝复用，仅拒绝不修正",),
    ),
    "B5": ArmConfig(
        arm="B5",
        use_text_skill=True,
        use_state_machine=True,
        use_rule_engine=True,
        check_evidence_validity=True,
        use_cost_router=True,
        notes=("探针与模型之间做成本感知选择；预算不足时弃权",),
    ),
}


def arm_config(arm: str) -> ArmConfig:
    """取某个臂的配置。"""
    key = str(arm or "").strip().upper()
    if key not in _ARM_TABLE:
        raise ArmConfigError(
            "未知臂：{!r}；合法取值 {}".format(arm, list(ALL_ARMS))
        )
    return _ARM_TABLE[key]


def all_arm_configs() -> dict[str, ArmConfig]:
    """全部臂配置的拷贝（返回新 dict，防止调用方改坏全局状态）。"""
    return dict(_ARM_TABLE)


# ---------------------------------------------------------------------------
# 文本 Skill
# ---------------------------------------------------------------------------

#: 文本 Skill 正文（B1 起注入提示词）。
#:
#: 这段文字是 B1 相对 B0 的**唯一**增量来源，因此它必须是「方法描述」
#: 而不是「答案提示」：若它泄露了某个具体实例的修复路径，
#: B1 的修复率就不再代表「方法可迁移」，而代表「提示泄露」。
#: 文中不含任何仓库名、模块名与用例名。
TEXT_SKILL = """\
Inspect the issue and production source. Make the smallest fix; preserve tests.
Return one JSON object only.
"""


def build_system_prompt(
    arm: str,
    *,
    repo: str = "",
    instance_id: str = "",
    issue_text: str = "",
    extra_context: str = "",
) -> list[dict[str, Any]]:
    """构造该臂的初始对话消息。

    刻意把「系统提示」与「用户消息」分开：``extra_context`` 是本次
    运行的现场事实（仓库、实例、issue），放在用户消息里，
    而 ``TEXT_SKILL`` 是方法说明，放在系统消息里。
    两者混在一起会让「Skill 是否起作用」无法从事件流里区分。
    """
    cfg = arm_config(arm)
    messages: list[dict[str, Any]] = []

    if cfg.use_text_skill:
        messages.append({"role": "system", "content": TEXT_SKILL})
    else:
        messages.append({
            "role": "system",
            "content": "你是一个软件工程助手，负责根据 issue 描述修复代码缺陷。",
        })

    user_parts = []
    if instance_id:
        user_parts.append("任务实例：{}".format(instance_id))
    if repo:
        user_parts.append("仓库：{}".format(repo))
    user_parts.append("issue 描述：\n{}".format(issue_text.strip() or "（无）"))
    if extra_context.strip():
        user_parts.append("附加信息：\n{}".format(extra_context.strip()))
    messages.append({"role": "user", "content": "\n\n".join(user_parts)})
    return messages


__all__ = [
    "ALL_ARMS",
    "ARM_LABEL",
    "ARM_TIER",
    "ArmConfig",
    "ArmConfigError",
    "TEXT_SKILL",
    "all_arm_configs",
    "arm_config",
    "build_system_prompt",
]
