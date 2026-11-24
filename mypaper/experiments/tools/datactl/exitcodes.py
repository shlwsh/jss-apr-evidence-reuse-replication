"""退出码与错误码。

退出码契约（方案§3.2.1）：

==== ======================================================================
 0   通过
 2   阻塞失败（门禁判定不通过）
 3   工具错误（配置缺失、IO 失败、内部异常）
 4   用法错误（未知子命令、缺少必需参数）
==== ======================================================================

「不留 WARNING 出口」：WARN 只写报告，不改变退出码。要么 PASS（0），
要么阻塞（2）。不允许出现「有 WARN 但退出 0」之外的第三种含义。

实现方式是把退出码的取值收敛到本模块，CLI 各分支只允许引用常量。
"""

from __future__ import annotations

EXIT_OK = 0
EXIT_BLOCKED = 2
EXIT_TOOL_ERROR = 3
EXIT_USAGE = 4

EXIT_NAMES = {
    EXIT_OK: "PASS",
    EXIT_BLOCKED: "BLOCKED",
    EXIT_TOOL_ERROR: "TOOL_ERROR",
    EXIT_USAGE: "USAGE_ERROR",
}

# 错误码前缀。方案附录 C。
PREFIX_SCHEMA = "DQ-SCHEMA-"
PREFIX_RUN = "DQ-RUN-"
PREFIX_GATE = "DQ-GATE-"
PREFIX_REG = "DQ-REG-"
PREFIX_SCAN = "DQ-SCAN-"
PREFIX_PROV = "DQ-PROV-"
PREFIX_STRESS = "DQ-STRESS-"
PREFIX_VM = "DQ-VM-"
PREFIX_REPRO = "REPRO-G"


class ToolError(Exception):
    """工具自身错误 → 退出 3。与门禁阻塞（退出 2）严格区分。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class UsageError(Exception):
    """用法错误 → 退出 4。"""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class GateBlocked(Exception):
    """门禁阻塞 → 退出 2。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message