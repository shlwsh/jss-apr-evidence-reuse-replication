"""五消费者对账（薄封装）。

方案附录 A 把 ``scripts/audit_value_matrix.py`` 列为对外入口之一。
本脚本**不含任何判定逻辑**——判定全部在
``experiments.tools.datactl.audit_cmd`` 里，避免出现两套对账口径。

用法：
    python scripts/audit_value_matrix.py
    python scripts/audit_value_matrix.py --json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.tools.datactl.audit_cmd import run
from experiments.tools.datactl.exitcodes import EXIT_OK, EXIT_TOOL_ERROR, ToolError


def main() -> int:
    as_json = "--json" in sys.argv[1:]
    try:
        report = run()
    except ToolError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return EXIT_TOOL_ERROR

    if as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.render())
    return report.exit_code if report.exit_code else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
