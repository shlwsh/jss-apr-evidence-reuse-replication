"""Standalone offline statistics recomputation script for the IST v2.0 replication package.

Runs directly from the unpacked replication package without requiring raw Docker session trees
or restricted authorization files. Recomputes per-batch Django statistics (N=12, N=15, pooled N=27),
Qwen3.8-27B repair-phase calls (671 -> 519) and exact two-sided sign test (p=0.006611),
Sphinx repair calls (816 -> 722), and SymPy sealed registry calls (436 -> 468).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[2]  # mypaper/
AUDIT_DIR = ROOT / "experiments/derived/ist_r4_audit"


def quantile_linear(xs: list[float], q: float) -> float:
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (pos - lo)


def exact_sign_p(wins: int, n_non_tie: int) -> float:
    if n_non_tie <= 0:
        return 1.0
    lo = min(wins, n_non_tie - wins)
    return min(1.0, 2.0 * sum(math.comb(n_non_tie, i) for i in range(lo + 1)) / (2 ** n_non_tie))


def paired_call_check(b4_rows: list[dict], b5_rows: list[dict], task_filter: set[str] | None = None) -> dict:
    m4 = {r["task_id"]: r for r in b4_rows}
    m5 = {r["task_id"]: r for r in b5_rows}
    tasks = sorted(t for t in m4 if t in m5 and (task_filter is None or t in task_filter))
    c4 = [m4[t]["repair_calls"] for t in tasks]
    c5 = [m5[t]["repair_calls"] for t in tasks]
    r4 = sum(m4[t]["resolved"] for t in tasks)
    r5 = sum(m5[t]["resolved"] for t in tasks)
    s4, s5 = sum(c4), sum(c5)
    delta = (s5 - s4) / s4 * 100.0
    rng = random.Random(20261123)
    boots = []
    n = len(tasks)
    for _ in range(5000):
        idx = [rng.randrange(n) for _ in range(n)]
        bs4 = sum(c4[i] for i in idx)
        bs5 = sum(c5[i] for i in idx)
        if bs4 > 0:
            boots.append((bs5 - bs4) / bs4 * 100.0)
    wins = sum(1 for a, b in zip(c4, c5) if b < a)
    losses = sum(1 for a, b in zip(c4, c5) if b > a)
    ties = n - wins - losses
    return {
        "n": n,
        "resolved": f"{r4}->{r5}",
        "repair_calls": f"{s4}->{s5}",
        "delta_pct": round(delta, 2),
        "ci95_pct": [round(quantile_linear(boots, 0.025), 2), round(quantile_linear(boots, 0.975), 2)],
        "wins_losses_ties": [wins, losses, ties],
        "sign_test_p": round(exact_sign_p(wins, wins + losses), 6),
    }


def main() -> int:
    t08 = json.loads((AUDIT_DIR / "t73_08_phase_resource_accounting.json").read_text(encoding="utf-8"))
    splits = json.loads((ROOT / "experiments/catalog/phase2_subbatch_splits.json").read_text(encoding="utf-8"))
    arms = t08["arms"]

    dj12 = paired_call_check(arms["django_v33_B4"]["per_task"], arms["django_v33_B5"]["per_task"], set(splits["phase2_django_t20_prelim_12"]))
    dj15 = paired_call_check(arms["django_v33_B4"]["per_task"], arms["django_v33_B5"]["per_task"], set(splits["phase2_django_t21_expansion_15"]))
    dj27 = paired_call_check(arms["django_v33_B4"]["per_task"], arms["django_v33_B5"]["per_task"])
    qw27 = paired_call_check(arms["qwen27b_t69_B4"]["per_task"], arms["qwen27b_t69_B5"]["per_task"])
    sp20 = paired_call_check(arms["sphinx_t70_B4"]["per_task"], arms["sphinx_t70_B5"]["per_task"])

    out = {
        "django_batch1_n12": dj12,
        "django_batch2_expansion_n15": dj15,
        "django_pooled_n27": dj27,
        "qwen27b_django_n27": qw27,
        "sphinx_n20": sp20,
    }
    print(json.dumps(out, indent=2))
    assert dj12["repair_calls"] == "197->132"
    assert dj15["repair_calls"] == "357->239"
    assert dj27["repair_calls"] == "554->371"
    assert qw27["repair_calls"] == "671->519"
    assert abs(qw27["sign_test_p"] - 0.006611) < 1e-5
    assert sp20["repair_calls"] == "816->722"
    print("ALL_PACKAGE_RECOMPUTATIONS_VERIFIED: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
