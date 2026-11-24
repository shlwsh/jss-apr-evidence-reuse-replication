"""10097 串行 runner 诊断：判断 undetermined 是否由并行 PicklingError 造成。

只做诊断，不写任何 RUN bundle。输出写到 .temp/ 以 UTF-8 原样保存
（不能用 PowerShell 的 ``>`` 重定向：它会把 docker 输出编码成 UTF-16LE
并插入 ``docker : `` 噪声前缀，日志随即不可解析）。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.scripts.p0_env_verification_container import (  # noqa: E402
    baseline_failures_match,
    load_baseline,
    parse_collected,
    parse_failures,
)

IMAGE = (
    "swebench/sweb.eval.x86_64.django_1776_django-10097"
    "@sha256:1070029012296376173a209d7b4017bac70e27d5ab631b7fccfe3045cfa31c90"
)
SCRIPT = Path(".temp/diag_10097.sh")
OUT = Path(".temp/diag_10097_serial")


def main() -> int:
    cmd = [
        "docker", "run", "--rm", "--network", "none", "-w", "/testbed",
        "-e", "TZ=UTC", "-e", "LC_ALL=C.UTF-8", "-e", "LANG=C.UTF-8",
        "-e", "PYTHONHASHSEED=0", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", "{}:/diag.sh:ro".format(SCRIPT.resolve()),
        IMAGE, "sh", "/diag.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=3600)
    OUT.with_suffix(".stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    OUT.with_suffix(".stderr.log").write_text(proc.stderr or "", encoding="utf-8")

    collected = parse_collected(proc.stdout or "", proc.stderr or "")
    failures = parse_failures(proc.stdout or "", proc.stderr or "")
    base = load_baseline(Path("datasets/baselines/swe-bench-verified_baseline.json"))
    rec = base.get("django__django-10097")
    p2p_hits = baseline_failures_match(rec, failures)

    print("exit_code  = {}".format(proc.returncode))
    print("collected   = {}".format(collected))
    print("failed      = {}".format(len(failures)))
    if rec is not None:
        p2p = rec.get("pass_to_pass") or rec.get("PASS_TO_PASS") or []
        print("p2p_size    = {}".format(len(p2p)))
    print("p2p_failures= {}".format(len(p2p_hits)))
    print("verdict     = {}".format(
        "infra_invalid(p2p broken)" if p2p_hits
        else "valid" if (collected or 0) > 0 else "infra_invalid"))
    if p2p_hits:
        print("sample      = {}".format(p2p_hits[:5]))
    return 0


if __name__ == "__main__":
    sys.exit(main())