"""核验原生会话制品哈希，并输出带来源的对比摘要。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))
from experiments.runner.native_session_summary import summarize_session


def verified_summary(directory: Path) -> dict:
    manifest = json.loads((directory / "artifact_hashes.json").read_text(encoding="utf-8"))
    for name, digest in manifest.items():
        path = (directory / name).resolve()
        if path.parent != directory.resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("session_artifact_integrity_failed")
    return summarize_session(directory)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", action="append", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = Path(args.output).resolve()
    if not out.is_relative_to((WORKSPACE / "docs-md/audit-evidence").resolve()):
        raise ValueError("output_outside_audit_root")
    sessions = [Path(p).resolve() for p in args.session]
    summaries = [verified_summary(directory) for directory in sessions]
    result = {"generated_at": datetime.now(timezone.utc).isoformat(), "paper_evidence": False,
              "sessions": summaries, "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"sessions_verified": len(summaries), "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
