"""mypaper 研究系统运行时。

本包实现研究对象本体的四个可执行组件：

* :mod:`src.state_machine` —— ESM，证据状态机与硬约束 I1–I7；
* :mod:`src.evidence_store` —— EES，类型化证据存储与有效性判定；
* :mod:`src.rule_engine` —— R01–R12 确定性规则与四值谓词；
* :mod:`src.cost_router` —— CAR，成本感知动态路由。

外加支撑件：:mod:`src.fact_probes`（探针生成）、
:mod:`src.trace_logger`（逐动作事件记录）、
:mod:`src.evaluation_adapter`（隔离评测器）、
:mod:`src.llm_adapter`（模型调用与成本记账）。

设计原则与治理约束一致：语义集中在契约与目录里，代码只做解释与执行；
口径分散在多处必然漂移，而漂移的表现是「门禁看起来通过、实际没生效」。
"""

__all__ = [
    "cost_router",
    "evaluation_adapter",
    "evidence_store",
    "fact_probes",
    "llm_adapter",
    "rule_engine",
    "state_machine",
    "trace_logger",
]
