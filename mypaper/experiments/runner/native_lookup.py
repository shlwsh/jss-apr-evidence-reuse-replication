"""重复只读检索的负证据路由；不解析、生成或改写补丁。"""
from __future__ import annotations
import re
import shlex
import json


def negative_lookup_patterns(command: str) -> list[str]:
    """只接受 cd / grep / exit-code echo 的受限组合，不执行输入的 shell 文本。"""
    if any(token in command for token in ("$(`", "$(", "`", "\n", "|", ">", "<")):
        return []
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&")
        lexer.whitespace_split = True
        groups = [[]]
        for token in lexer:
            if token in {";", "&&"}:
                groups.append([])
            elif token in {"&", ";;"}:
                return []
            else:
                groups[-1].append(token)
    except ValueError:
        return []
    patterns = []
    for group in groups:
        if not group:
            continue
        if group == ["cd", "/testbed"]:
            continue
        if group[0] == "echo" and all(re.fullmatch(r"[A-Za-z_]\w*=\$\?", part) for part in group[1:]):
            continue
        if group[0] != "grep":
            return []
        args = group[1:]
        while args and args[0] in {"-n", "-F", "-E"}:
            args = args[1:]
        if len(args) != 2 or args[0].startswith("-") or not re.fullmatch(r"[A-Za-z0-9_./-]+", args[1]) or ".." in args[1].split("/"):
            return []
        patterns.append(args[0])
    return sorted(set(patterns))


def is_negative_lookup_output(output: str) -> bool:
    return all(re.fullmatch(r"[A-Za-z_]\w*=1", line) for line in output.splitlines() if line.strip())


def expand_negative_lookup(container, patterns: list[str], *, timeout: int):
    """固定包装器如实保存 git grep 的 0/1 结果；不把未找到当执行故障。"""
    code = ("import subprocess,json,sys; "
            "r=subprocess.run(['git','grep','-n','-F','--',sys.argv[1]],stdout=subprocess.PIPE,stderr=subprocess.PIPE); "
            "print(json.dumps({'pattern':sys.argv[1],'returncode':r.returncode,"
            "'matches':r.stdout.decode('utf-8','replace'),'stderr':r.stderr.decode('utf-8','replace')})); "
            "sys.exit(0 if r.returncode in (0,1) else 2)")
    observations = []
    for pattern in patterns:
        argv = ["python", "-c", code, pattern]
        response = container.exec("cd /testbed && " + shlex.join(argv), timeout=timeout)
        observations.append((argv, response))
    return observations
