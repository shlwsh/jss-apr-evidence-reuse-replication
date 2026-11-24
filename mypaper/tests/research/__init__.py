"""研究系统单测（tests/research）。

与 ``tests/datactl`` 的分工：

* ``tests/datactl`` 验的是**治理门禁**会不会红（schema、registry、RUN 完整性）；
* ``tests/research`` 验的是**研究系统本身**的行为是否符合契约
  （ESM 转移、EES 失效判定、R01–R12 触发、路由器决策、事件记录）。

两者都阻塞 ``make check``，但失败含义不同：datactl 红说明数据不可信，
research 红说明算法实现与契约不一致。

这里存在的理由有具体来由：W3-4 阶段的 ESM 曾有三处缺陷（守卫委派未登记、
``executed_tests_passed`` 无处置真、``finalize`` 用了越权动作），
它们都能让「补丁未经预检查就进 VERIFY」这类路径复活，却全部逃过了
仅覆盖治理层的测试。所以研究组件必须有直接的行为测试。
"""