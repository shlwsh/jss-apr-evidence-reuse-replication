"""T39: 重建投稿复现白名单 MANIFEST.sha256，覆盖 datactl / 复算 / 单测实际依赖。"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MANIFEST.sha256"

# 九个正式封存 RUN（不得漏收）。
FORMAL_RUNS = [
    "RUN-20261122T113621Z-bc7a84",
    "RUN-20261122T113621Z-721527",
    "RUN-20261122T113621Z-f1d635",
    "RUN-20261122T143905Z-72b84a",
    "RUN-20261122T143905Z-f5e68a",
    "RUN-20261123T025819Z-871adf",
    "RUN-20261123T025819Z-11da32",
    "RUN-20261123T025819Z-836b7c",
    "RUN-20261123T025819Z-dd877f",
]

# Registry-referenced supporting RUNs required by offline datactl gates.
REGISTRY_SUPPORT_RUNS = [
    "RUN-20261023T070425Z-66b032",
]

INCLUDE_GLOBS = [
    "ARTIFACT_README.md",
    "LICENSE",
    "DATA_LICENSE.md",
    "project-config.yaml",
    "Makefile",
    "experiments/__init__.py",
    "experiments/tools/**/*.py",
    "experiments/scripts/*.py",
    "experiments/catalog/**/*",
    "experiments/schemas/**/*",
    "experiments/registry/**/*",
    "experiments/derived/**/*",
    "experiments/baselines/**/*",
    "experiments/migration/**/*",
    "experiments/contracts/**/*",
    "experiments/runner/**/*.py",
    "configs/**/*",
    "rules/**/*",
    "profiles/**/*",
    "contracts/**/*",
    "paper/**/*",
    "tests/**/*.py",
    "src/**/*.py",
    "scripts/**/*.py",
    "scripts/**/*.sh",
    "datasets/manifests/**/*",
    "datasets/baselines/**/*",
    "experiments/compose/**/*",
]


def _skip(path: Path) -> bool:
    parts = set(path.parts)
    if "__pycache__" in parts or ".pytest_cache" in parts:
        return True
    if path.is_relative_to(ROOT / "paper") and (
        path.suffix in {".aux", ".bbl", ".blg", ".fdb_latexmk", ".fls", ".log", ".out"}
        or path.name.endswith(".synctex.gz")
    ):
        return True
    if path.suffix in {".pyc", ".pyo"}:
        return True
    name = path.name
    if name.startswith(".env") or name.endswith(".env"):
        return True
    if name in {".DS_Store"}:
        return True
    return False


def _collect() -> list[Path]:
    found: set[Path] = set()
    for pattern in INCLUDE_GLOBS:
        for path in ROOT.glob(pattern):
            if path.is_file() and not _skip(path):
                found.add(path.resolve())
    allowed_runs = set(FORMAL_RUNS) | set(REGISTRY_SUPPORT_RUNS)
    for run_id in sorted(allowed_runs):
        run_dir = ROOT / "experiments" / "runs" / run_id
        if not run_dir.is_dir():
            raise FileNotFoundError(run_dir)
        for path in run_dir.rglob("*"):
            if path.is_file() and not _skip(path):
                found.add(path.resolve())
    # Keep any previously whitelisted non-run files that still exist.
    old = ROOT / "MANIFEST.sha256"
    if old.is_file():
        for line in old.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            _, rel = line.split(None, 1)
            path = (ROOT / rel).resolve()
            if path.is_file() and not _skip(path):
                # Drop non-allowed RUN bundles from legacy manifest.
                if "experiments/runs/RUN-" in rel.replace("\\", "/"):
                    run_name = rel.split("experiments/runs/")[1].split("/")[0]
                    if run_name not in allowed_runs:
                        continue
                # Never retain a self-entry; MANIFEST is added only when packing.
                if path.resolve() == OUT.resolve():
                    continue
                found.add(path)
    return sorted(found, key=lambda p: p.relative_to(ROOT).as_posix())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    files = _collect()
    lines = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rel = path.relative_to(ROOT).as_posix()
        lines.append(f"{digest}  {rel}")
    # MANIFEST lists content files only. Packagers must add MANIFEST.sha256 itself
    # to the archive; sha256sum -c does not require a self-hash entry.
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(lines)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
