"""实验治理工具集。

单一生产 CLI 入口：``python -m experiments.tools.datactl``。
禁止旁路脚本——所有对注册表、schema、RUN bundle 的读写都必须经过本包。
"""

__all__ = ["tools"]