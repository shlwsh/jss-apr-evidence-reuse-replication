"""只读分类历史 pilot 的具体失败条件；输出新审计，不改历史判定。"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.runner.evaluator import parse_django_log


def classify_failure(result, outcome, parsed):
    expected = set(outcome.get("fail_to_pass", []) + outcome.get("pass_to_pass", []))
    extras = {key: value for key, value in parsed.items() if key not in expected}
    reasons = []
    if extras:
        reasons.append("EXTRA_TEST_OUTSIDE_EXPECTED")
    if outcome.get("duplicate_output"):
        reasons.append("DESCRIPTION_ALIAS_COLLISION")
    if expected - set(parsed):
        reasons.append("EXPECTED_ID_MISSING")
    if any(parsed.get(key) in {"FAILED", "ERROR"} for key in expected):
        reasons.append("REQUIRED_TEST_FAILED")
    return {"generation_status": result.get("status"), "patch_admission_status": result.get("patch_ready"),
            "historical_resolved": outcome.get("resolved"), "reason_codes": reasons,
            "extra_ids": extras, "missing_ids": sorted(expected - set(parsed)),
            "duplicate_aliases": outcome.get("duplicate_output", []),
            "repair_status": "not_reclassified"}


def audit_pair(task_dir):
    rows = []
    for arm in ("b4", "b5"):
        root = task_dir / arm
        paths = [root / name for name in ("result.json", "candidate_outcome.json", "evaluator_candidate.log")]
        if not all(path.is_file() for path in paths):
            continue
        result, outcome = [json.loads(path.read_text(encoding="utf-8")) for path in paths[:2]]
        expected = outcome["fail_to_pass"] + outcome["pass_to_pass"]
        parsed = parse_django_log(paths[2].read_text(encoding="utf-8"), expected)
        rows.append({"task": task_dir.name, "arm": arm, **classify_failure(result, outcome, parsed),
                     "inputs": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [row for task in sorted(Path(args.input).glob("task_*")) for row in audit_pair(task)]
    with Path(args.output).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"tier": "exploratory", "paper_evidence": False, "audit_only": True, "rows": rows},
                  stream, ensure_ascii=False, indent=2)
    print(json.dumps({"rows": len(rows), "output": args.output}))


if __name__ == "__main__":
    main()
