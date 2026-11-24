"""原生 unittest/Django 的真实身份采集与纯函数判定；不读取模型输出。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import shlex
from typing import Any
import uuid

from experiments.runner.public_result_sink import (
    install_public_result_sink, build_sink_command, collect_sink_records, parse_sink_ndjson,
)


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


@dataclass
class StructuredRun:
    inventory: list[dict] = field(default_factory=list)
    results: dict[str, str] = field(default_factory=dict)
    duplicates: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    reported_tests_run: int | None = None
    exit_code: int = -1
    timed_out: bool = False
    log: str = ""
    raw: str = ""
    reasons: list[str] = field(default_factory=list)
    wall_seconds: float = 0.0

    @property
    def inventory_sha256(self) -> str:
        return canonical_sha(self.inventory)


def parse_structured_run(raw: str, *, exit_code: int, timed_out: bool = False,
                         log: str = "") -> StructuredRun:
    run = StructuredRun(raw=raw, exit_code=exit_code, timed_out=timed_out, log=log)
    try:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        inventories = [row for row in rows if row.get("record_type") == "inventory"]
        if len(inventories) != 1:
            run.reasons.append("INVENTORY_MISSING_OR_DUPLICATED")
        else:
            run.inventory = inventories[0]["tests"]
        parsed = parse_sink_ndjson(raw, "reject")
        run.results = dict(parsed.results)
        run.duplicates = list(parsed.duplicates)
        run.conflicts = list(parsed.conflicts)
        run.reported_tests_run = parsed.reported_tests_run
        if len(parsed.summary_records) != 1:
            run.reasons.append("RUNNER_SUMMARY_MISSING_OR_DUPLICATED")
    except (ValueError, KeyError, TypeError):
        run.reasons.append("STRUCTURED_PAYLOAD_INVALID")
    ids = [row.get("test_id") for row in run.inventory]
    parent_results = {key: value for key, value in run.results.items() if "#subtest:" not in key}
    if not ids or any(not isinstance(key, str) or not key for key in ids):
        run.reasons.append("EMPTY_OR_INVALID_INVENTORY")
    if len(ids) != len(set(ids)):
        run.reasons.append("INVENTORY_DUPLICATE_ID")
    if set(ids) != set(parent_results) or run.reported_tests_run != len(ids):
        run.reasons.append("INVENTORY_RESULT_COUNT_MISMATCH")
    if run.duplicates or run.conflicts:
        run.reasons.append("DUPLICATE_OR_CONFLICTING_CANONICAL_ID")
    if timed_out or exit_code not in {0, 1}:
        run.reasons.append("TEST_EXECUTION_INVALID")
    failed = any(value in {"FAILED", "ERROR", "XPASS"} for value in run.results.values())
    if (exit_code == 0 and failed) or (exit_code == 1 and not failed):
        run.reasons.append("PROCESS_RESULT_MISMATCH")
    return run


def run_structured_tests(container, argv: list[str], *, phase: str, timeout: int) -> StructuredRun:
    import time
    started = time.monotonic()
    source = Path(__file__).with_name("public_result_sink.py").read_bytes()
    directory = "/tmp/p8-sink-" + uuid.uuid4().hex
    installed = install_public_result_sink(container, source, sink_dir=directory,
        sink_sha256=hashlib.sha256(source).hexdigest(), timeout_seconds=min(timeout, 60))
    if not installed.present:
        return StructuredRun(reasons=["SINK_INSTALL_FAILED"])
    # Suite inventory and parent result counts must come from one native process.
    command_argv = list(argv)
    if any(part.endswith("runtests.py") for part in command_argv):
        cleaned = []
        skip = False
        for part in command_argv:
            if skip:
                skip = False
                continue
            if part == "--parallel":
                skip = True
            elif not part.startswith("--parallel="):
                cleaned.append(part)
        command_argv = cleaned + ["--parallel", "1"]
    sink_path = directory + "/results.ndjson"
    command = "cd /testbed && env B5_SINK_STRICT=1 " + build_sink_command(
        command_argv, directory, sink_path, phase)
    response = container.exec(command, timeout=timeout)
    raw = collect_sink_records(container, sink_path, timeout_seconds=60) or ""
    run = parse_structured_run(raw, exit_code=response.exit_code,
        timed_out=getattr(response, "timed_out", False), log=(response.stdout or "") + (response.stderr or ""))
    run.wall_seconds = time.monotonic() - started
    return run


def resolve_expected_aliases(aliases: list[str], inventory: list[dict]) -> tuple[dict[str, list[str]], list[str]]:
    mapping: dict[str, set[str]] = {}
    for row in inventory:
        for name in (row.get("test_id"), row.get("display_name"), row.get("short_description")):
            if name:
                mapping.setdefault(name, set()).add(row["test_id"])
    resolved = {alias: sorted(mapping.get(alias, ())) for alias in aliases}
    return resolved, [alias for alias, members in resolved.items() if not members]


def _is_pre_suite_crash(run: StructuredRun) -> bool:
    """无补丁或候选运行在进入 unittest 套件前即非零退出，未产出清单与摘要。"""
    return (
        not run.timed_out
        and run.exit_code != 0
        and not run.inventory
        and run.reported_tests_run is None
        and "INVENTORY_MISSING_OR_DUPLICATED" in run.reasons
        and "RUNNER_SUMMARY_MISSING_OR_DUPLICATED" in run.reasons
    )


def qualify_structured_baseline(
    f2p: list[str], p2p: list[str], baseline: StructuredRun
) -> dict[str, Any]:
    """入组前无补丁结构化基线资格核验（fail-closed）。

    要求：
    1. 基线结构化运行无任何内部原因码（完整 inventory + runner_summary + 零重复/冲突）；
    2. F2P/P2P 预期别名全部唯一解析且无重叠；
    3. 所有 P2P 在未打补丁基线上均 PASSED；
    4. 所有额外测试均为 PASSED 或 SKIPPED；
    5. 至少一个 F2P 在未打补丁基线上为 FAILED 或 ERROR。
    """
    reasons = list(baseline.reasons)
    pre_suite_crash = _is_pre_suite_crash(baseline)
    if pre_suite_crash:
        reasons.append("BASELINE_PRE_SUITE_CRASH")
    alias_map, unknown = resolve_expected_aliases(f2p + p2p, baseline.inventory)
    required_f2p = sorted({item for alias in f2p for item in alias_map.get(alias, ())})
    required_p2p = sorted({item for alias in p2p for item in alias_map.get(alias, ())})
    if unknown:
        reasons.append("EXPECTED_ALIAS_UNRESOLVED")
    if not f2p or len(f2p + p2p) != len(set(f2p + p2p)) or set(required_f2p) & set(required_p2p):
        reasons.append("EXPECTED_PARTITIONS_INVALID")
    expected = set(required_f2p + required_p2p)
    p2p_not_passed = sorted(key for key in required_p2p if baseline.results.get(key) != "PASSED")
    f2p_failed = sorted(key for key in required_f2p if baseline.results.get(key) in {"FAILED", "ERROR"})
    extra_bad = {
        key: value
        for key, value in baseline.results.items()
        if key not in expected and "#subtest:" not in key and value not in {"PASSED", "SKIPPED"}
    }
    if p2p_not_passed:
        reasons.append("BASELINE_P2P_NOT_ALL_PASSED")
    if required_f2p and not f2p_failed:
        reasons.append("BASELINE_F2P_NOT_FAILING")
    if extra_bad:
        reasons.append("BASELINE_EXTRA_TEST_FAILED")
    qualified = (
        not baseline.reasons
        and not unknown
        and not p2p_not_passed
        and bool(f2p_failed)
        and not extra_bad
        and "EXPECTED_PARTITIONS_INVALID" not in reasons
    )
    if not qualified and "BASELINE_NOT_QUALIFIED" not in reasons:
        reasons.append("BASELINE_NOT_QUALIFIED")
    return {
        "qualified": qualified,
        "pre_suite_crash": pre_suite_crash,
        "reason_codes": list(dict.fromkeys(reasons)),
        "inventory_sha256": baseline.inventory_sha256,
        "observed_count": baseline.reported_tests_run,
        "required_f2p_count": len(required_f2p),
        "required_p2p_count": len(required_p2p),
        "f2p_failed_count": len(f2p_failed),
        "p2p_not_passed": p2p_not_passed,
        "extra_bad": extra_bad,
    }


def classify_test_execution(f2p: list[str], p2p: list[str], run: StructuredRun,
                            baseline: StructuredRun | None = None) -> dict:
    reasons = list(run.reasons)
    alias_map, unknown = resolve_expected_aliases(f2p + p2p, run.inventory)
    required_f2p = sorted({item for alias in f2p for item in alias_map.get(alias, ())})
    required_p2p = sorted({item for alias in p2p for item in alias_map.get(alias, ())})
    if unknown:
        reasons.append("EXPECTED_ALIAS_UNRESOLVED")
    if not f2p or len(f2p + p2p) != len(set(f2p + p2p)) or set(required_f2p) & set(required_p2p):
        reasons.append("EXPECTED_PARTITIONS_INVALID")
    expected = set(required_f2p + required_p2p)
    missing = sorted(expected - set(run.results))
    skipped = sorted(key for key in expected if run.results.get(key) in {"SKIPPED", "XFAIL"})
    failed = sorted(key for key in expected if run.results.get(key) != "PASSED")
    extras = {key: value for key, value in run.results.items() if key not in expected and "#subtest:" not in key}
    if missing:
        reasons.append("EXPECTED_ID_MISSING")
    if skipped:
        reasons.append("REQUIRED_TEST_SKIPPED")
    if failed:
        reasons.append("REQUIRED_TEST_FAILED")
    if any(value not in {"PASSED", "SKIPPED"} for value in extras.values()):
        reasons.append("EXTRA_TEST_FAILED_OR_UNKNOWN")
    if any(value != "PASSED" for key, value in run.results.items() if "#subtest:" in key):
        reasons.append("SUBTEST_FAILED")
    identity_reasons = set(run.reasons) | ({"EXPECTED_ALIAS_UNRESOLVED"} if unknown else set())
    if "EXPECTED_PARTITIONS_INVALID" in reasons:
        identity_reasons.add("EXPECTED_PARTITIONS_INVALID")
    baseline_ok = None
    if baseline is not None:
        baseline_has_valid_inventory = bool(baseline.inventory) and not baseline.reasons
        baseline_ok = (baseline_has_valid_inventory and baseline.inventory_sha256 == run.inventory_sha256
            and all(baseline.results.get(key) == "PASSED" for key in required_p2p)
            and all(value in {"PASSED", "SKIPPED"} for key, value in baseline.results.items()
                    if key not in expected and "#subtest:" not in key)
            and any(baseline.results.get(key) in {"FAILED", "ERROR"} for key in required_f2p))
        if baseline_has_valid_inventory and baseline.inventory_sha256 != run.inventory_sha256:
            reasons.append("INVENTORY_CHANGED_FROM_BASELINE")
            identity_reasons.add("INVENTORY_CHANGED_FROM_BASELINE")
        if _is_pre_suite_crash(baseline):
            reasons.append("BASELINE_PRE_SUITE_CRASH")
            identity_reasons.add("BASELINE_PRE_SUITE_CRASH")
        if not baseline_ok:
            reasons.append("BASELINE_NOT_QUALIFIED")
            identity_reasons.add("BASELINE_NOT_QUALIFIED")
    if run.exit_code != 0:
        reasons.append("TEST_PROCESS_NOT_SUCCESSFUL")
    valid = not reasons
    return {"resolved": int(valid), "repair_status": "resolved" if valid else (
                "undetermined" if identity_reasons or baseline_ok is False else "unresolved"),
            "execution_valid": not any(x in run.reasons for x in ("TEST_EXECUTION_INVALID", "PROCESS_RESULT_MISMATCH")),
            "identity_valid": not identity_reasons, "reason_codes": list(dict.fromkeys(reasons)),
            "f2p": required_f2p, "p2p": required_p2p, "alias_map": alias_map,
            "missing": missing, "skipped": skipped, "failed": failed,
            "extras": extras, "baseline_qualified": baseline_ok,
            "inventory_sha256": run.inventory_sha256, "observed_count": run.reported_tests_run}
