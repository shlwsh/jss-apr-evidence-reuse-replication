"""Structured unittest result capture shared by the host and agent container.

This file intentionally uses only the Python standard library and syntax that
works on Python 3.6.  It becomes active only when ``B5_RESULT_SINK`` is set.
"""
from __future__ import print_function

import hashlib
import json
import os
import shlex
import threading
import time
from collections import namedtuple
from posixpath import normpath


SINK_VERSION = "1"
_LOCK = threading.Lock()
_PID = os.getpid()
_STARTED = 0
_SUBTESTS = {}
_TEST_STARTS = {}
_RUN_DEPTH = 0
_TEST_TERMINALS = set()
_SUBTEST_FAILURES = set()

SinkInstallResult = namedtuple(
    "SinkInstallResult", "present source_sha256 sink_path sink_dir reason")
SinkParseResult = namedtuple(
    "SinkParseResult",
    "results occurrences duplicates conflicts summary_records reported_tests_run identity_source",
)
IdentityValidation = namedtuple(
    "IdentityValidation", "complete reason_codes missing extra reported_tests_run")
IDENTITY_VALIDATION_REASON_CODES = frozenset((
    "public_scope_identity_unavailable",
    "public_scope_identity_status_conflict",
    "public_scope_duplicate_rejected_by_policy",
    "runner_summary_missing",
    "sink_record_count_mismatch",
    "expected_set_mismatch",
))


def _path():
    return os.environ.get("B5_RESULT_SINK")


def _phase():
    return os.environ.get("B5_RESULT_PHASE")


def _reset_after_fork():
    global _PID, _STARTED, _SUBTESTS, _TEST_STARTS, _LOCK
    current = os.getpid()
    if current != _PID:
        _PID = current
        _STARTED = 0
        _SUBTESTS = {}
        _TEST_STARTS = {}
        _LOCK = threading.Lock()


def _append(payload):
    path = _path()
    if not path:
        return
    if os.environ.get("B5_SINK_STRICT") == "1" and _RUN_DEPTH != 1:
        return
    _reset_after_fork()
    payload["phase"] = _phase()
    payload["sink_version"] = "2" if os.environ.get("B5_SINK_STRICT") == "1" else SINK_VERSION
    payload["pid"] = os.getpid()
    line = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    # The lock protects threads; O_APPEND and one os.write keep process writes
    # from interleaving on the shared file.
    with _LOCK:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            written = os.write(descriptor, line)
            if written != len(line):
                raise IOError("short structured result write")
        finally:
            os.close(descriptor)


def _identity(test):
    try:
        value = test.id()
    except Exception:
        value = None
    if not isinstance(value, str) or not value:
        return None
    return value


def _record(test, status, duration_s=None):
    global _STARTED
    if not _path():
        return
    if os.environ.get("B5_SINK_STRICT") == "1" and _RUN_DEPTH != 1:
        return
    test_id = _identity(test)
    if not test_id:
        return
    _STARTED += 1
    _TEST_TERMINALS.add((os.getpid(), test_id))
    event = {"record_type": "test", "test_id": test_id, "status": status}
    if os.environ.get("B5_SINK_STRICT") == "1":
        event["display_name"] = str(test)
        event["short_description"] = test.shortDescription()
    if duration_s is None:
        started = _TEST_STARTS.get((os.getpid(), test_id))
        duration_s = time.monotonic() - started if started is not None else 0.0
    event["duration_s"] = max(0.0, float(duration_s))
    _append(event)


def _install_timing_hooks():
    try:
        import unittest
        original_start = getattr(unittest.TestResult, "startTest")
        original_stop = getattr(unittest.TestResult, "stopTest")
    except Exception:
        return
    if not getattr(original_start, "_b5_sink_wrapped_startTest", False):
        def start_wrapped(self, test):
            _reset_after_fork()
            test_id = _identity(test)
            if test_id:
                key = (os.getpid(), test_id)
                _TEST_STARTS[key] = time.monotonic()
                _SUBTESTS[key] = 0
                _TEST_TERMINALS.discard(key)
                _SUBTEST_FAILURES.discard(key)
            return original_start(self, test)
        setattr(start_wrapped, "_b5_sink_wrapped_startTest", True)
        setattr(unittest.TestResult, "startTest", start_wrapped)
    if not getattr(original_stop, "_b5_sink_wrapped_stopTest", False):
        def stop_wrapped(self, test):
            _reset_after_fork()
            test_id = _identity(test)
            try:
                return original_stop(self, test)
            finally:
                if test_id:
                    key = (os.getpid(), test_id)
                    if (os.environ.get("B5_SINK_STRICT") == "1" and _SUBTESTS.get(key, 0)
                            and key not in _TEST_TERMINALS):
                        _record(test, "FAILED" if key in _SUBTEST_FAILURES else "PASSED")
                    _TEST_STARTS.pop(key, None)
                    _SUBTESTS.pop(key, None)
        setattr(stop_wrapped, "_b5_sink_wrapped_stopTest", True)
        setattr(unittest.TestResult, "stopTest", stop_wrapped)


def _wrap_result_method(name, status):
    try:
        import unittest
        original = getattr(unittest.TestResult, name)
    except Exception:
        return
    marker = "_b5_sink_wrapped_" + name
    if getattr(original, marker, False):
        return

    def wrapped(self, test, *args, **kwargs):
        started = time.monotonic()
        try:
            return original(self, test, *args, **kwargs)
        finally:
            _record(test, status)

    setattr(wrapped, marker, True)
    setattr(unittest.TestResult, name, wrapped)


def _install_subtest_hook():
    try:
        import unittest
        original = getattr(unittest.TestResult, "addSubTest")
    except Exception:
        return
    if getattr(original, "_b5_sink_wrapped_addSubTest", False):
        return

    def wrapped(self, test, subtest, err):
        started = time.monotonic()
        try:
            return original(self, test, subtest, err)
        finally:
            if _path():
                _reset_after_fork()
                parent_id = _identity(test)
                if parent_id:
                    key = (os.getpid(), parent_id)
                    sequence = _SUBTESTS.get(key, 0) + 1
                    _SUBTESTS[key] = sequence
                    failed = err is not None
                    if failed:
                        _SUBTEST_FAILURES.add(key)
                    status = "PASSED"
                    if failed:
                        failure_type = err[0] if isinstance(err, tuple) and err else Exception
                        try:
                            is_failure = issubclass(failure_type, getattr(test, "failureException", AssertionError))
                        except TypeError:
                            is_failure = False
                        status = "FAILED" if is_failure else "ERROR"
                    _record_id = "{}#subtest:{}".format(parent_id, sequence)
                    _append({
                        "record_type": "test",
                        "test_id": _record_id,
                        "status": status,
                        "duration_s": max(0.0, time.monotonic() - started),
                    })

    setattr(wrapped, "_b5_sink_wrapped_addSubTest", True)
    setattr(unittest.TestResult, "addSubTest", wrapped)


def _install_summary_hook():
    try:
        import unittest
        original = getattr(unittest.TestResult, "stopTestRun")
    except Exception:
        return
    if getattr(original, "_b5_sink_wrapped_stopTestRun", False):
        return

    def wrapped(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        finally:
            if _path():
                _reset_after_fork()
                _append({
                    "record_type": "summary",
                    "reported_tests_run": int(getattr(self, "testsRun", 0)),
                    "observed_events": _STARTED,
                })

    setattr(wrapped, "_b5_sink_wrapped_stopTestRun", True)
    setattr(unittest.TestResult, "stopTestRun", wrapped)


def _install_sympy_reporter_hooks(mod):
    """Wrap sympy.utilities.runtests.PyTestReporter to emit structured NDJSON events."""
    reporter_cls = getattr(mod, "PyTestReporter", None)
    if reporter_cls is None or getattr(reporter_cls, "_b5_sympy_wrapped", False):
        return
    state = {
        "filename": "",
        "current_name": None,
        "current_id": None,
        "started": 0.0,
        "seen": {},
        "inventory": [],
    }

    def _emit_sympy(payload):
        global _RUN_DEPTH
        prev = _RUN_DEPTH
        _RUN_DEPTH = 1
        try:
            _append(payload)
        finally:
            _RUN_DEPTH = prev

    orig_enter_file = reporter_cls.entering_filename
    def entering_filename(self, filename, n):
        state["filename"] = str(filename or "")
        return orig_enter_file(self, filename, n)

    orig_enter_test = reporter_cls.entering_test
    def entering_test(self, f):
        name = getattr(f, "__name__", None) or str(f)
        base_id = "{}::{}".format(state["filename"], name) if state["filename"] else name
        cnt = state["seen"].get(base_id, 0) + 1
        state["seen"][base_id] = cnt
        cid = base_id if cnt == 1 else "{}#{}".format(base_id, cnt)
        state["current_name"] = name
        state["current_id"] = cid
        state["started"] = time.monotonic()
        return orig_enter_test(self, f)

    def _wrap_outcome(method_name, status):
        orig = getattr(reporter_cls, method_name)
        def wrapped(self, *args, **kwargs):
            try:
                return orig(self, *args, **kwargs)
            finally:
                if _path() and state["current_id"]:
                    cid = state["current_id"]
                    name = state["current_name"]
                    dur = max(0.0, time.monotonic() - state["started"])
                    state["inventory"].append({
                        "test_id": cid,
                        "display_name": name,
                        "short_description": None,
                    })
                    _emit_sympy({
                        "record_type": "test",
                        "test_id": cid,
                        "display_name": name,
                        "short_description": None,
                        "status": status,
                        "duration_s": dur,
                    })
                    state["current_id"] = None
                    state["current_name"] = None
        setattr(reporter_cls, method_name, wrapped)

    reporter_cls.entering_filename = entering_filename
    reporter_cls.entering_test = entering_test
    for m_name, st in (
        ("test_pass", "PASSED"),
        ("test_fail", "FAILED"),
        ("test_exception", "ERROR"),
        ("test_skip", "SKIPPED"),
        ("test_xfail", "XFAIL" if os.environ.get("B5_SINK_STRICT") == "1" else "PASSED"),
        ("test_xpass", "XPASS" if os.environ.get("B5_SINK_STRICT") == "1" else "FAILED"),
    ):
        _wrap_outcome(m_name, st)

    orig_finish = reporter_cls.finish
    def finish(self):
        try:
            return orig_finish(self)
        finally:
            if _path() and state["inventory"]:
                _emit_sympy({"record_type": "inventory", "tests": list(state["inventory"])})
                _emit_sympy({
                    "record_type": "summary",
                    "reported_tests_run": len(state["inventory"]),
                    "observed_events": len(state["inventory"]),
                })
    reporter_cls.finish = finish
    reporter_cls._b5_sympy_wrapped = True


def _install_sympy_import_hook():
    """Install a lightweight sys.meta_path hook active only for SymPy bin/test runs."""
    import sys
    argv_str = " ".join(str(a) for a in getattr(sys, "argv", ()))
    if "bin/test" not in argv_str and "sympy" not in argv_str:
        return
    if "sympy.utilities.runtests" in sys.modules:
        _install_sympy_reporter_hooks(sys.modules["sympy.utilities.runtests"])
        return

    class _SymPyRuntestsHook(object):
        def find_spec(self, fullname, path, target=None):
            if fullname != "sympy.utilities.runtests":
                return None
            sys.meta_path.remove(self)
            import importlib.util
            spec = importlib.util.find_spec(fullname)
            if spec and spec.loader:
                orig_exec = spec.loader.exec_module
                def exec_module(module):
                    orig_exec(module)
                    _install_sympy_reporter_hooks(module)
                spec.loader.exec_module = exec_module
            return spec

    if not any(type(h).__name__ == "_SymPyRuntestsHook" for h in sys.meta_path):
        sys.meta_path.insert(0, _SymPyRuntestsHook())


def install():
    if not _path():
        return
    for method, status in (
        ("addSuccess", "PASSED"),
        ("addFailure", "FAILED"),
        ("addError", "ERROR"),
        ("addSkip", "SKIPPED"),
        ("addExpectedFailure", "XFAIL" if os.environ.get("B5_SINK_STRICT") == "1" else "PASSED"),
        ("addUnexpectedSuccess", "XPASS" if os.environ.get("B5_SINK_STRICT") == "1" else "FAILED"),
    ):
        _wrap_result_method(method, status)
    _install_subtest_hook()
    _install_summary_hook()
    _install_timing_hooks()
    if os.environ.get("B5_SINK_STRICT") == "1":
        _install_inventory_hook()
    _install_sympy_import_hook()


def _install_inventory_hook():
    """Collect the built native suite before executing any test, without changing it."""
    import unittest
    original = unittest.TextTestRunner.run
    if getattr(original, "_b5_inventory", False):
        return

    def run(self, suite):
        global _RUN_DEPTH
        inventory = []

        def visit(node):
            if isinstance(node, unittest.TestSuite):
                for child in node:
                    visit(child)
            else:
                inventory.append({"test_id": _identity(node), "display_name": str(node),
                                  "short_description": node.shortDescription()})

        _RUN_DEPTH += 1
        try:
            if _RUN_DEPTH == 1:
                visit(suite)
                _append({"record_type": "inventory", "tests": inventory})
            return original(self, suite)
        finally:
            _RUN_DEPTH -= 1

    run._b5_inventory = True
    unittest.TextTestRunner.run = run


def source_sha256():
    with open(__file__, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def install_public_result_sink(container, sink_source, *, sink_dir, sink_sha256,
                               timeout_seconds):
    """Install this module in a container and verify bytes after transport."""
    if isinstance(sink_source, str):
        sink_source = sink_source.encode("utf-8")
    if not isinstance(sink_source, bytes):
        raise TypeError("sink_source must be bytes or text")
    if not isinstance(sink_dir, str) or not sink_dir.startswith("/"):
        return SinkInstallResult(False, hashlib.sha256(sink_source).hexdigest(),
                                 None, sink_dir, "sink_directory_invalid")
    normalized_dir = normpath(sink_dir)
    if normalized_dir != sink_dir.rstrip("/") or normalized_dir == "/":
        return SinkInstallResult(False, hashlib.sha256(sink_source).hexdigest(),
                                 None, sink_dir, "sink_directory_invalid")
    actual = hashlib.sha256(sink_source).hexdigest()
    if not sink_sha256 or actual != sink_sha256:
        return SinkInstallResult(False, actual, None, sink_dir, "source_sha256_mismatch")
    sink_path = sink_dir.rstrip("/") + "/sitecustomize.py"
    command = "mkdir -p {} && cat > {}".format(
        shlex.quote(sink_dir), shlex.quote(sink_path))
    try:
        result = container.exec(command, timeout=timeout_seconds, stdin_data=sink_source)
        if getattr(result, "exit_code", 1) != 0:
            return SinkInstallResult(False, actual, sink_path, sink_dir,
                                     "sink_install_failed")
        readback = container.exec("cat {}".format(shlex.quote(sink_path)),
                                  timeout=timeout_seconds)
        if getattr(readback, "exit_code", 1) != 0:
            return SinkInstallResult(False, actual, sink_path, sink_dir,
                                     "sink_readback_failed")
        observed = hashlib.sha256((readback.stdout or "").encode("utf-8")).hexdigest()
        if observed != actual:
            # Docker's UTF-8 decoding is lossless for this ASCII Python source.
            return SinkInstallResult(False, observed, sink_path, sink_dir,
                                     "sink_readback_sha256_mismatch")
    except Exception:
        return SinkInstallResult(False, actual, sink_path, sink_dir,
                                 "sink_install_failed")
    return SinkInstallResult(True, actual, sink_path, sink_dir, "")


def build_sink_command(argv, sink_dir, sink_path, phase):
    """Wrap argv with process-scoped sink settings without changing argv order."""
    if isinstance(argv, str):
        argv = shlex.split(argv)
    if not isinstance(argv, (list, tuple)) or not argv or not all(
            isinstance(item, str) and item for item in argv):
        raise ValueError("sink_command_argv_invalid")
    command = " ".join(shlex.quote(item) for item in argv)
    return "env PYTHONPATH={}:$PYTHONPATH B5_RESULT_SINK={} B5_RESULT_PHASE={} {}".format(
        shlex.quote(str(sink_dir)), shlex.quote(str(sink_path)),
        shlex.quote(str(phase)), command)


def collect_sink_records(container, sink_path, *, timeout_seconds):
    result = container.exec("cat {}".format(shlex.quote(str(sink_path))),
                            timeout=timeout_seconds)
    if getattr(result, "exit_code", 1) != 0:
        return None
    return result.stdout or ""


def parse_sink_ndjson(payload, duplicate_policy, phase=None):
    if duplicate_policy not in {"reject", "dedupe_identical_id"}:
        raise ValueError("duplicate_policy_unresolved")
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    if not isinstance(payload, str):
        raise ValueError("result_sink_payload_invalid")
    results = {}
    occurrences = {}
    conflicts = set()
    summary_records = []
    for line_number, line in enumerate(payload.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (TypeError, ValueError) as exc:
            raise ValueError("result_sink_invalid_ndjson_line_{}".format(line_number)) from exc
        if not isinstance(row, dict) or row.get("sink_version") not in {SINK_VERSION, "2"}:
            raise ValueError("result_sink_record_invalid")
        if phase is not None and row.get("phase") != phase:
            continue
        if row.get("record_type") == "inventory" and row.get("sink_version") == "2":
            continue
        if row.get("record_type") == "summary":
            count = row.get("reported_tests_run")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("result_sink_summary_invalid")
            summary_records.append(row)
            continue
        if row.get("record_type") != "test":
            raise ValueError("result_sink_record_invalid")
        test_id = row.get("test_id")
        status = row.get("status")
        if not isinstance(test_id, str) or not test_id or status not in {
                "PASSED", "FAILED", "SKIPPED", "ERROR", "UNKNOWN", "XFAIL", "XPASS"}:
            raise ValueError("result_sink_test_identity_invalid")
        occurrences[test_id] = occurrences.get(test_id, 0) + 1
        previous = results.get(test_id)
        if previous is not None and previous != status:
            conflicts.add(test_id)
        elif previous is None:
            results[test_id] = status
    duplicate_ids = tuple(sorted(test_id for test_id, count in occurrences.items()
                                 if count > 1 and duplicate_policy == "reject"))
    reported = sum(row["reported_tests_run"] for row in summary_records)
    return SinkParseResult(
        results, occurrences, duplicate_ids, tuple(sorted(conflicts)),
        tuple(summary_records), reported if summary_records else None,
        "structured_sink",
    )


def validate_identity_completeness(parsed, expected_ids, *, duplicate_policy,
                                   present, ran_count=None):
    """Return stable reason codes for completeness/identity failures."""
    reasons = []
    if not present:
        reasons.append("public_scope_identity_unavailable")
    expected = set(expected_ids or ())
    observed = set(parsed.results)
    missing = tuple(sorted(expected - observed))
    extra = tuple(sorted(observed - expected))
    if parsed.conflicts:
        reasons.append("public_scope_identity_status_conflict")
    if duplicate_policy == "reject" and any(count > 1 for count in parsed.occurrences.values()):
        reasons.append("public_scope_duplicate_rejected_by_policy")
    if not parsed.summary_records:
        reasons.append("runner_summary_missing")
    elif ran_count is not None and parsed.reported_tests_run != ran_count:
        reasons.append("sink_record_count_mismatch")
    elif parsed.reported_tests_run is not None and parsed.reported_tests_run <= 0:
        reasons.append("sink_record_count_mismatch")
    elif parsed.reported_tests_run is not None:
        parent_occurrences = sum(
            count for test_id, count in parsed.occurrences.items()
            if "#subtest:" not in test_id)
        if parent_occurrences != parsed.reported_tests_run:
            reasons.append("sink_record_count_mismatch")
    if missing or extra:
        reasons.append("expected_set_mismatch")
    return IdentityValidation(
        not reasons, tuple(dict.fromkeys(reasons)), missing, extra,
        parsed.reported_tests_run,
    )


install()
