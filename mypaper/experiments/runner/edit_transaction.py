"""基于固定源码快照的原子行区间编辑事务。"""
from __future__ import annotations

import difflib
import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


class EditTransactionError(ValueError):
    pass


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SourceSnapshot:
    path: str
    text: str
    source_sha256: str
    base_candidate_sha256: str


@dataclass(frozen=True)
class ValidatedEdit:
    path: str
    base_candidate_sha256: str
    source_sha256: str
    start_line: int
    delete_count: int
    new_lines: tuple[str, ...]


def snapshot_source(container: Any, path: str, base_ref: str) -> SourceSnapshot:
    if not path or path.startswith("/") or "\\" in path or ".." in path.split("/"):
        raise EditTransactionError("invalid_path")
    text = container.read_file(path, ref=base_ref)
    if not isinstance(text, str):
        raise EditTransactionError("source_not_text")
    return SourceSnapshot(path, text, _sha(text), str(base_ref))


def validate_edit_transaction(
    action: Mapping[str, Any], snapshot: SourceSnapshot,
    policy: Mapping[str, Any] | None = None,
) -> tuple[ValidatedEdit, ...]:
    policy = policy or {}
    if action.get("base_candidate_sha256") != snapshot.base_candidate_sha256:
        raise EditTransactionError("stale_base_candidate")
    if action.get("source_sha256") != snapshot.source_sha256:
        raise EditTransactionError("stale_source_snapshot")
    operations = action.get("operations")
    if not isinstance(operations, list) or not operations:
        raise EditTransactionError("operations_empty_or_invalid")
    max_ops = int(policy.get("max_operations", 8))
    max_lines = int(policy.get("max_changed_lines", 40))
    if len(operations) > max_ops:
        raise EditTransactionError("too_many_operations")
    source_lines = snapshot.text.splitlines(keepends=True)
    parsed: list[ValidatedEdit] = []
    spans: list[tuple[int, int]] = []
    for op in operations:
        if not isinstance(op, dict) or set(op) != {"path", "start_line", "delete_count", "original_sha256", "new_lines"}:
            raise EditTransactionError("operation_shape_invalid")
        if op["path"] != snapshot.path:
            raise EditTransactionError("path_mismatch")
        start, count = op["start_line"], op["delete_count"]
        if isinstance(start, bool) or not isinstance(start, int) or start < 1:
            raise EditTransactionError("start_line_invalid")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise EditTransactionError("delete_count_invalid")
        begin = start - 1
        end = begin + count
        if end > len(source_lines):
            raise EditTransactionError("line_range_out_of_bounds")
        old = "".join(source_lines[begin:end])
        if _sha(old) != op["original_sha256"]:
            raise EditTransactionError("original_range_hash_mismatch")
        new_lines = op["new_lines"]
        if not isinstance(new_lines, list) or not all(isinstance(x, str) and "\n" not in x and "\r" not in x and "\x00" not in x for x in new_lines):
            raise EditTransactionError("new_lines_invalid")
        if count + len(new_lines) > max_lines:
            raise EditTransactionError("change_size_exceeded")
        if any(begin < right and left < end for left, right in spans):
            raise EditTransactionError("overlapping_operations")
        spans.append((begin, end))
        parsed.append(ValidatedEdit(snapshot.path, snapshot.base_candidate_sha256, snapshot.source_sha256, start, count, tuple(new_lines)))
    return tuple(sorted(parsed, key=lambda item: item.start_line, reverse=True))


def build_candidate_diff(edits: Sequence[ValidatedEdit], snapshot: SourceSnapshot) -> str:
    if not edits:
        raise EditTransactionError("no_validated_edits")
    if any(e.path != snapshot.path or e.source_sha256 != snapshot.source_sha256 or e.base_candidate_sha256 != snapshot.base_candidate_sha256 for e in edits):
        raise EditTransactionError("edit_snapshot_mismatch")
    before = snapshot.text.splitlines(keepends=True)
    after = list(before)
    for edit in sorted(edits, key=lambda item: item.start_line, reverse=True):
        start = edit.start_line - 1
        lines = [line + "\n" for line in edit.new_lines]
        after[start:start + edit.delete_count] = lines
    diff = "".join(difflib.unified_diff(before, after, fromfile="a/" + snapshot.path, tofile="b/" + snapshot.path, n=3, lineterm="\n"))
    if "@@ " not in diff:
        raise EditTransactionError("generated_noop")
    return "diff --git a/{0} b/{0}\n{1}".format(snapshot.path, diff)


def build_structured_action_diff(
    action: Mapping[str, Any],
    snapshot: SourceSnapshot,
    *,
    max_operations: int = 8,
    max_changed_lines: int = 40,
) -> str:
    """把 REPLACE/EDIT 约束到同一源码快照，再原子构造完整候选 diff。"""
    source_lines = snapshot.text.splitlines(keepends=True)
    raw_operations: list[dict[str, Any]] = []
    if set(action) == {"path", "start_line", "delete_count", "new_lines"}:
        path = action.get("path")
        start_line = action.get("start_line")
        delete_count = action.get("delete_count")
        new_lines = action.get("new_lines")
        if path != snapshot.path:
            raise EditTransactionError("path_mismatch")
        if (isinstance(start_line, bool) or not isinstance(start_line, int)
                or start_line < 1 or isinstance(delete_count, bool)
                or not isinstance(delete_count, int) or delete_count < 1):
            raise EditTransactionError("replacement_coordinates_invalid")
        if (not isinstance(new_lines, list)
                or not all(isinstance(line, str) for line in new_lines)):
            raise EditTransactionError("replacement_lines_invalid")
        begin = start_line - 1
        end = begin + delete_count
        if end > len(source_lines):
            raise EditTransactionError("line_range_out_of_bounds")
        original = "".join(source_lines[begin:end])
        raw_operations.append({
            "path": snapshot.path,
            "start_line": start_line,
            "delete_count": delete_count,
            "original_sha256": _sha(original),
            "new_lines": new_lines,
        })
    elif set(action) == {"path", "line", "operations"}:
        if action.get("path") != snapshot.path:
            raise EditTransactionError("path_mismatch")
        line_number = action.get("line")
        operations = action.get("operations")
        if (isinstance(line_number, bool) or not isinstance(line_number, int)
                or not 1 <= line_number <= len(source_lines)):
            raise EditTransactionError("line_range_out_of_bounds")
        if (not isinstance(operations, list) or not operations
                or len(operations) > max_operations):
            raise EditTransactionError("operations_empty_or_over_limit")
        original_line = source_lines[line_number - 1].removesuffix("\n")
        edited_line = original_line
        for op in operations:
            if (not isinstance(op, Mapping)
                    or set(op) != {"op", "anchor", "occurrence", "text"}):
                raise EditTransactionError("edit_operation_shape_invalid")
            kind, anchor, occurrence, inserted = (
                op["op"], op["anchor"], op["occurrence"], op["text"])
            if kind not in {"insert_before", "insert_after", "replace"}:
                raise EditTransactionError("edit_operation_invalid")
            if not isinstance(anchor, str) or not anchor or "\n" in anchor or "\r" in anchor:
                raise EditTransactionError("edit_anchor_invalid")
            if isinstance(occurrence, bool) or not isinstance(occurrence, int) or occurrence < 1:
                raise EditTransactionError("edit_occurrence_invalid")
            if not isinstance(inserted, str) or "\n" in inserted or "\r" in inserted or "\x00" in inserted:
                raise EditTransactionError("edit_text_invalid")
            starts: list[int] = []
            offset = 0
            while True:
                found = edited_line.find(anchor, offset)
                if found < 0:
                    break
                starts.append(found)
                offset = found + len(anchor)
            if len(starts) < occurrence:
                raise EditTransactionError("edit_anchor_occurrence_not_found")
            start = starts[occurrence - 1]
            end = start + len(anchor)
            if kind == "insert_before":
                edited_line = edited_line[:start] + inserted + edited_line[start:]
            elif kind == "insert_after":
                edited_line = edited_line[:end] + inserted + edited_line[end:]
            else:
                edited_line = edited_line[:start] + inserted + edited_line[end:]
        if edited_line == original_line:
            raise EditTransactionError("generated_noop")
        original = source_lines[line_number - 1]
        raw_operations.append({
            "path": snapshot.path,
            "start_line": line_number,
            "delete_count": 1,
            "original_sha256": _sha(original),
            "new_lines": [edited_line],
        })
    else:
        raise EditTransactionError("structured_action_shape_invalid")

    validated = validate_edit_transaction(
        {
            "base_candidate_sha256": snapshot.base_candidate_sha256,
            "source_sha256": snapshot.source_sha256,
            "operations": raw_operations,
        },
        snapshot,
        {"max_operations": max_operations,
         "max_changed_lines": max_changed_lines},
    )
    return build_candidate_diff(validated, snapshot)
