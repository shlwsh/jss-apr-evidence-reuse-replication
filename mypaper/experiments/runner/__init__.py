"""P1 执行层（runner）。

本包是 P1 阶段「跑一次实验」所需的全部执行代码，与治理层
（``experiments/tools/datactl``）严格分工：

* 治理层只**校验** RUN bundle，不生成；
* 本包只**生成** RUN bundle，不判定论文结论。

分层理由与 P0 的 ``experiments/scripts/run_p0_formal.py`` 相同：
``capture_mode=observed`` 的快照必须在执行**之前**采集，``run_id`` 必须
由脚本生成，``raw/`` 一经写入不可变。这三件事若靠人工按顺序敲命令，
迟早会出错，且错了之后无法从产物里看出来。

模块清单
--------

===========================  ==========================================
模块                          职责
===========================  ==========================================
``task_assets``              Agent 可见事实与评测器专属事实的分家
``docker_env``               容器生命周期、命令执行、工作树指纹
``llm_client``               独立网关健康诊断客户端（不参与修复生成）
``arms``                     B1–B5 臂的能力开关与提示词片段
``native_execution``         唯一生成路径：Mini-SWE-agent 原生循环和工具协议
``native_pair``              先 B4、后 B5 的隔离配对控制
``native_assets``            冻结数据读取与浅层源码准备
``evaluator``                隔离评测器（独立镜像、独立容器）
正式 P1 编排尚未实现；native_execution 当前仅允许 exploratory。
``bundle``                   RUN bundle 封存（清单 + 校验和）
===========================  ==========================================

隔离边界（硬约束 I7 / K-9）
---------------------------
Agent 侧与评测器侧的**物理**分界是容器镜像：

* Agent 容器跑 **基础镜像**，其中不含 test patch；
* 评测容器跑 **派生镜像**（基础镜像 + test patch 烘焙层），
  其 digest 必然不同于基础镜像，因此 ``DQ-GATE-EVAL-001`` 的
  「镜像 digest 必须不同」不是靠声明，而是靠镜像层的事实保证。

评测器侧读取的 test patch 来自仓库外的上游数据集，Agent 侧代码路径上
没有任何入口可以读到它 —— Agent 的工具面只有「在容器里执行 shell」。
"""

__all__ = [
    "native_execution",
    "native_pair",
    "native_assets",
    "arms",
    "bundle",
    "docker_env",
    "evaluator",
    "llm_client",
    "task_assets",
]
