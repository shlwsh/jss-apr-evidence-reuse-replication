"""在新独立评测容器中重评已封存候选；不调用模型、不读取 gold patch。"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import uuid
import jsonschema

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))
from experiments.runner.task_assets import build_task_assets
from experiments.runner.native_assets import p0_record
from experiments.runner.evaluator import build_evaluator_image, run_evaluation, remove_image
from src.evaluation_adapter import build_verdict


def reevaluate(source: Path, output: Path) -> dict:
    output = output.resolve()
    if not output.is_relative_to((WORKSPACE / "docs-md/audit-evidence").resolve()):
        raise ValueError("output_outside_audit_root")
    output.mkdir(parents=True, exist_ok=False)
    implementation = [ROOT / "experiments/runner" / name for name in (
        "evaluator.py", "structured_tests.py", "public_result_sink.py")]
    implementation += [Path(__file__), ROOT / "src/evaluation_adapter.py"]
    (output / "implementation_hashes.json").write_bytes(json.dumps({str(p.relative_to(WORKSPACE)):
        hashlib.sha256(p.read_bytes()).hexdigest() for p in implementation}, indent=2).encode())
    rows = []
    for task_dir in sorted(source.glob("task_*")):
        for arm in ("b4", "b5"):
            session = task_dir / arm
            config = json.loads((session / "configuration.json").read_text(encoding="utf-8"))
            old = json.loads((session / "result.json").read_text(encoding="utf-8"))
            patch_bytes = (session / "candidate.patch").read_bytes()
            if hashlib.sha256(patch_bytes).hexdigest() != old["candidate_sha256"]:
                raise ValueError("archived_patch_sha_mismatch")
            refs = config["references"]
            for name in ("manifest", "baseline_registry", "p0_evidence"):
                p = WORKSPACE / refs[name]["path"]
                if hashlib.sha256(p.read_bytes()).hexdigest() != refs[name]["sha256"]:
                    raise ValueError("frozen_data_drift")
            registry = json.loads((WORKSPACE / refs["baseline_registry"]["path"]).read_text(encoding="utf-8"))
            upstream = Path(registry["upstream_path"])
            if hashlib.sha256(upstream.read_bytes()).hexdigest() != registry["upstream_sha256"]:
                raise ValueError("upstream_dataset_drift")
            assets = build_task_assets(upstream, [old["task_id"]])[old["task_id"]]
            p0, _, _ = p0_record(old["task_id"], WORKSPACE / refs["p0_evidence"]["path"])
            tag = "p8-native-reeval:" + uuid.uuid4().hex[:12]
            target = output / task_dir.name / arm
            target.mkdir(parents=True)
            def write(name, data):
                (target / name).write_bytes(json.dumps(data, ensure_ascii=False, indent=2).encode())
            try:
                image = build_evaluator_image(base_image_ref=p0["image_ref"],
                    base_digest=p0["image_digest"], test_patch=assets.evaluator.test_patch,
                    tag=tag, base_commit=assets.agent.base_commit)
                args = dict(evaluator_image=image, test_command=assets.evaluator.test_command,
                    fail_to_pass=assets.evaluator.fail_to_pass, pass_to_pass=assets.evaluator.pass_to_pass,
                    instance_id=assets.instance_id, base_commit=assets.agent.base_commit, structured=True)
                run_id = "RUN-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
                baseline = run_evaluation(**args, model_patch="", run_id=run_id + "-base")
                candidate = run_evaluation(**args, model_patch=patch_bytes.decode(), run_id=run_id,
                    require_candidate=True, baseline_run=baseline.structured_run)
                verdict = build_verdict(candidate.outcome, agent_image_digest=p0["image_digest"],
                    runtime_sealed_before_evaluate=old.get("agent_runtime_sealed") is True)
                jsonschema.validate(verdict, json.loads((ROOT / "experiments/schemas/evaluation_verdict.schema.json").read_text(encoding="utf-8")))
                for phase, result in (("baseline", baseline), ("candidate", candidate)):
                    write(phase + "_outcome.json", asdict(result.outcome))
                    write(phase + "_classification.json", result.classification)
                    write(phase + "_inventory.json", result.structured_run.inventory)
                    (target / (phase + ".ndjson")).write_bytes(result.structured_run.raw.encode())
                    (target / (phase + ".log")).write_bytes(result.test_output.encode())
                write("evaluation_verdict.json", verdict)
                row = {"task_id": assets.instance_id, "arm": arm, "resolved": verdict["resolved"],
                    "repair_status": candidate.outcome.repair_status,
                    "reason_codes": candidate.classification["reason_codes"],
                    "baseline_qualified": candidate.classification["baseline_qualified"],
                    "observed_count": candidate.outcome.observed_count,
                    "archived_patch_sha256": old["candidate_sha256"], "source_session": str(session)}
                rows.append(row)
                write("artifact_hashes.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in target.iterdir() if p.is_file()})
                print(json.dumps(row, ensure_ascii=False), flush=True)
            finally:
                remove_image(tag)
    summary = {"tier": "exploratory", "paper_evidence": False, "model_calls": 0,
               "rows": rows, "all_resolved": len(rows) == 6 and all(row["resolved"] == 1 for row in rows)}
    (output / "reevaluation_summary.json").write_bytes(json.dumps(summary, ensure_ascii=False, indent=2).encode())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    raise SystemExit(0 if reevaluate(Path(args.input), Path(args.output))["all_resolved"] else 2)
