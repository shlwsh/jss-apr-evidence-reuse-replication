# 列出合同声明的全部镜像 digest（只读）
#
# 供 scripts/fetch_images.sh 调用。输出每行一个 sha256:<digest>。
# 不联网，不调用 docker。

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    contracts_dir = Path(__file__).resolve().parents[1] / "experiments" / "contracts"
    digests: set[str] = set()

    for path in sorted(contracts_dir.glob("EXP-*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"warn: 无法读取 {path.name}：{exc}", file=sys.stderr)
            continue
        for name, body in (doc.get("images") or {}).items():
            digest = body.get("digest")
            if digest:
                digests.add(digest)

    for d in sorted(digests):
        print(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())