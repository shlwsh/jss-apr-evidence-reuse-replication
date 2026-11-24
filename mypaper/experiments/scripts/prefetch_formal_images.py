"""显式联网预取正式留出集镜像（--platform linux/amd64，仅按 formal_sample_isolation_v1.json 划界拉取）。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys


def _local_slugs() -> set[str]:
    out = subprocess.check_output(["docker", "images", "--format", "{{.Repository}}"], text=True)
    return {line.strip() for line in out.splitlines() if "sweb.eval" in line}


def _pull_one(iid: str) -> tuple[str, bool, str]:
    slug = iid.replace("__", "_1776_")
    repo = f"swebench/sweb.eval.x86_64.{slug}"
    proc = subprocess.run(
        ["docker", "pull", "--platform", "linux/amd64", f"{repo}:latest"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        return iid, False, (proc.stderr or proc.stdout).strip()[-200:]
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    digest = ""
    for line in out.splitlines():
        if "Digest:" in line:
            digest = line.split("Digest:", 1)[1].strip()
    return iid, True, digest or "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explicit", action="store_true")
    parser.add_argument("--isolation", default="experiments/catalog/formal_sample_isolation_v1.json")
    parser.add_argument("--django-target", type=int, default=42)
    parser.add_argument("--sympy-target", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not args.explicit:
        print("拒绝执行：必须显式传入 --explicit。", file=sys.stderr)
        return 4

    iso = json.loads(Path(args.isolation).read_text(encoding="utf-8"))
    local = _local_slugs()

    def _needed(pool_ids: list[str], target: int) -> list[str]:
        ready = [iid for iid in pool_ids if any(iid.replace("__", "_1776_") in r for r in local)]
        missing = [iid for iid in pool_ids if iid not in set(ready)]
        need_n = max(0, target - len(ready))
        print(f"  ready={len(ready)} target={target} -> pulling {min(need_n, len(missing))}", flush=True)
        return missing[:need_n]

    print("[prefetch] Django dev holdout:", flush=True)
    dj_pull = _needed(iso["pools"]["django_formal_holdout_dev"], args.django_target)
    print("[prefetch] SymPy final holdout:", flush=True)
    sy_pull = _needed(iso["pools"]["sympy_formal_holdout_final"], args.sympy_target)

    todo = dj_pull + sy_pull
    if not todo:
        print("[prefetch] All target images already local!", flush=True)
        return 0

    ok_count = 0
    fail_list = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_pull_one, iid): iid for iid in todo}
        for i, fut in enumerate(as_completed(futs), start=1):
            iid, ok, info = fut.result()
            if ok:
                ok_count += 1
            else:
                fail_list.append((iid, info))
            print(f"[prefetch] [{i}/{len(todo)}] {iid}: ok={ok} {info}", flush=True)

    print(f"[prefetch] DONE: ok={ok_count}/{len(todo)} failed={len(fail_list)}", flush=True)
    return 0 if not fail_list else 2


if __name__ == "__main__":
    raise SystemExit(main())
