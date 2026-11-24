"""从大型源码文件中抽取可核验、带真实行号的 AST 窗口。"""
from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SourceWindow:
    path: str
    start_line: int
    end_line: int
    source_sha256: str
    text: str
    symbol: str
    tier: str = "exact"
    score: int = 0


def extract_source_windows(
    path: str,
    source: str,
    symbols: Iterable[str],
    *,
    max_chars: int,
    max_windows: int = 3,
    expansion_step: int = 4,
) -> tuple[SourceWindow, ...]:
    if max_chars <= 0 or max_windows <= 0 or expansion_step <= 0:
        raise ValueError("window limits and expansion_step must be positive")
    source_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ()
    ordered = list(dict.fromkeys(symbol for symbol in symbols if symbol))
    wanted = set(ordered)
    priority = {symbol: len(ordered) - index for index, symbol in enumerate(ordered)}
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    nodes = [node for node in ast.walk(tree) if isinstance(node, kinds) and node.name in wanted]
    windows: list[SourceWindow] = []
    used = 0
    def add_node(node: ast.AST, *, tier: str, score: int, header: ast.ClassDef | None = None) -> bool:
        nonlocal used
        core_start = max(1, node.lineno)
        core_end = min(len(lines), node.end_lineno or node.lineno)
        start = max(1, core_start - expansion_step)
        end = min(len(lines), core_end + expansion_step)
        body = "\n".join(
            "{:4d} | {}".format(index, lines[index - 1])
            for index in range(start, end + 1)
        )
        snippet = body
        if header is not None and not start <= header.lineno <= end:
            snippet = "{:4d} | {}\n...\n{}".format(
                header.lineno, lines[header.lineno - 1], body)
        if used + len(snippet) > max_chars:
            return False
        windows.append(SourceWindow(path, start, end, source_sha, snippet, node.name, tier, score))
        used += len(snippet)
        return True

    def method_score(node: ast.AST) -> int:
        terms = {node.name}
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                terms.add(child.id)
            elif isinstance(child, ast.Attribute):
                terms.add(child.attr)
        return sum(priority.get(term, 0) for term in terms & wanted)

    for node in sorted(nodes, key=lambda n: (-priority[n.name], n.lineno)):
        if len(windows) >= max_windows:
            break
        if add_node(node, tier="exact", score=priority[node.name]):
            continue
        if isinstance(node, ast.ClassDef):
            methods = [child for child in node.body
                       if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for method in sorted(methods, key=lambda n: (-method_score(n), n.lineno)):
                if len(windows) >= max_windows:
                    break
                add_node(method, tier="method", score=method_score(method), header=node)
    if windows:
        return tuple(windows)

    # 在结构名与 issue 标识符共享名称片段时进行二跳检索。
    def parts(value: str) -> set[str]:
        return {part.lower() for part in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+", value)}

    issue_parts = set().union(*(parts(symbol) for symbol in ordered)) if ordered else set()
    nearby = [node for node in ast.walk(tree) if isinstance(node, kinds)
              and node.name not in wanted and issue_parts & parts(node.name)]
    for node in sorted(nearby, key=lambda n: (-len(issue_parts & parts(n.name)), n.lineno)):
        if len(windows) >= max_windows:
            break
        add_node(node, tier="second_hop", score=len(issue_parts & parts(node.name)))
    if windows:
        return tuple(windows)

    outline = []
    for node in tree.body:
        if isinstance(node, kinds):
            outline.append("{} {} lines {}-{}".format(
                type(node).__name__, node.name, node.lineno, node.end_lineno or node.lineno))
            if isinstance(node, ast.ClassDef):
                outline.extend("  {} {} lines {}-{}".format(
                    type(child).__name__, child.name, child.lineno, child.end_lineno or child.lineno)
                    for child in node.body if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)))
    if outline:
        text = "\n".join(outline)[:max_chars]
        windows.append(SourceWindow(path, 1, len(lines), source_sha, text, "", "overview_only", 0))
    return tuple(windows)
