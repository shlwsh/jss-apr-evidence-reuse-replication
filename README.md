# Replication Package v2.0.0 (IST Submission — Layered Offline Verification)

> **Release v2.0.0 (2026-12-01):** Extends v1.0.0 (214 sealed historical P1 sessions) with phase-separated audit summaries, standalone per-task statistical recomputation, and portable IST manuscript/figure reconstruction.

## Quick Verification in a Clean Directory

### Layer 1: Rebuild All IST Macros (187), Figures (5 PDF/PNG + Provenance), and 21-Page PDF
```bash
python3 mypaper/experiments/scripts/generate_ist_paper_artifacts.py
cd mypaper/paper
pdflatex -interaction=nonstopmode main_ist.tex
bibtex main_ist
pdflatex -interaction=nonstopmode main_ist.tex
pdflatex -interaction=nonstopmode main_ist.tex
```

### Layer 2: Independently Recompute Per-Task Paired Statistics
Verifies Django Batch 1 (`197->132`), Batch 2 unseen expansion (`357->239`), Pooled N=27 (`554->371`), Qwen3.8-27B repair calls (`671->519`, exact two-sided sign test `p=0.006611`), and Sphinx (`816->722`):
```bash
python3 mypaper/experiments/scripts/recompute_ist_v2_stats.py
```

### Layer 3: Restricted Raw Session Trees
Raw Docker session logs (`docs-md/audit-evidence/*`) are held by the corresponding author (`shihonglei0042@link.tyut.edu.cn`) due to archive size and operational boundaries and are provided to peer reviewers upon request.

---

# Standalone Anonymous Replication Package — Evidence Reuse, Test-Identity Verification, and Estimated API Cost Trade-offs in Repository-Level Program Repair

The package supports offline verification of the nine sealed formal runs, recomputation of the reported single-arm and paired statistics (cost, resolution, and wall-time distributions), and regeneration of four figures and their LaTeX macros. After installing the Python dependencies, these checks run in the unpacked directory without a network connection, model credentials, or Docker.

**Review package.** The manuscript names the supplementary archive `jss-replication-20261124-112500.tar.gz`. Extract it to an empty directory and run the commands below from the extracted `mypaper/`, which contains `MANIFEST.sha256`.

Rebuild the whitelist after dependency changes:

```bash
python experiments/scripts/build_replication_manifest.py
```

---

## 1. Dependencies & Installation

- **Python**: `>= 3.10` (tested on Python 3.12)
- **Offline verification dependencies**: `pyyaml`, `jsonschema`, `matplotlib`, `numpy`
  ```bash
  pip install pyyaml jsonschema matplotlib numpy
  ```
- **Optional (PDF compilation)**: `latexmk`, pdfLaTeX, and BibTeX, with the [Elsevier `elsarticle` bundle](https://ctan.org/pkg/elsarticle), including `elsarticle-harv.bst`. From `paper/`, run `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`. The shipped PDF is already compiled.

---

## 2. Verification Tiers & Scope Boundaries

| Tier | Required Assets | Reproduces |
|---|---|---|
| **Tier A: Standalone Offline Verification (Default)** | Unpacked `mypaper/` + Python packages above | Verifies sealed immutable P1 RUNs (`checksums.sha256` + `run_manifest.json`), rebuilds `result_registry.jsonl` (55 records), recomputes paired CIs/tests/LOO/both-evaluated sensitivities (`experiments/derived/paired_statistics_recomputed.json`), verifies 51/51 numeric registry endpoints (`max_abs_diff = 0.00e+00`), regenerates `results_macros.tex` + 4 publication figures (PDF + 300 DPI PNG + `_provenance.json`), and passes all 10 `datactl all` gates. |
| **Tier B: Unit Test Suite** | Same Python environment | Discovers 386 tests. The packaged inputs yield 202 passing runner tests and 181 passing research tests (383 pass total). Three research tests skip because their historical validation fixtures are outside the package scope. |
| **Tier C: Live End-to-End LLM Re-Execution (Optional)** | Docker + SWE-bench Verified images (pinned digests in `experiments/contracts/*.json`) + provider API key (`DEEPSEEK_API_KEY`, excluded from package) | Re-runs live trajectories via `experiments/scripts/run_p1_campaign.py`; subject to stochastic LLM sampling and provider API billing. |

The package includes `experiments/derived/event_evidence_coverage.json`. It records 214/214 supervisor logs, 764/764 matching evidence-file hashes, 14 direct event comparisons, and 750 matches to action-scheduling snapshots. The action comparisons link each reuse event to a unique supervisor action by action ID, probe ID, and evidence ID. Recomputing this summary with `experiments/scripts/audit_event_evidence_coverage.py` requires the original session logs held by the authors.

The package also includes the author-derived route summary `experiments/derived/route_event_coverage.json` and the de-identified decision index `experiments/derived/review/route_decision_index_anonymized.jsonl` (400 `RUN_PROBE` decision records: Django 104+25, SymPy 258+13). Reviewers can re-sum phases, probe IDs, and event-window execution/reuse labels from the anonymized index (pre-model targets: Django 14 executed / 90 reused; SymPy 47 / 211). Regenerating either file with `experiments/scripts/audit_route_event_coverage.py` still requires the author-side session trees under `docs-md/audit-evidence/`.

---

## 3. Sealed Formal P1 RUN Inventory (9 Immutable Bundles, 214 Attempts / 190 Evaluated Verdicts)

| Phase | Repository | Arm | Contract ID | Immutable RUN ID | $N$ ($N_{\text{eval}}$) |
|---|---|---|---|---|---:|
| Phase I | `django/django` (`dev`) | `B4` (v31) | `EXP-P1-B4-DJANGO-V2` | `RUN-20261122T113621Z-bc7a84` | 32 (30) |
| Phase I | `django/django` (`dev`) | `B5` (v31) | `EXP-P1-B5-DJANGO-V2` | `RUN-20261122T113621Z-721527` | 32 (28) |
| Phase I | `django/django` (`dev`) | `B3_fixed_order` (v31, `context_only`) | `EXP-P1-B3-FIXED-ORDER-DJANGO-V1` | `RUN-20261122T113621Z-f1d635` | 32 (32) |
| Phase I | `sympy/sympy` (`final`) | `B4` (v32) | `EXP-P1-B4-SYMPY-V1` | `RUN-20261122T143905Z-72b84a` | 16 (13) |
| Phase I | `sympy/sympy` (`final`) | `B5` (v32) | `EXP-P1-B5-SYMPY-V1` | `RUN-20261122T143905Z-f5e68a` | 16 (11) |
| Phase II | `django/django` (`dev`, 0-exp.) | `B4-v33` | `EXP-P1-B4-DJANGO-V3` | `RUN-20261123T025819Z-871adf` | 27 (25) |
| Phase II | `django/django` (`dev`, 0-exp.) | `B5-v33` | `EXP-P1-B5-DJANGO-V3` | `RUN-20261123T025819Z-11da32` | 27 (25) |
| Phase II | `sympy/sympy` (`final`, retest) | `B4-v33` | `EXP-P1-B4-SYMPY-V2` | `RUN-20261123T025819Z-836b7c` | 16 (13) |
| Phase II | `sympy/sympy` (`final`, retest) | `B5-v33` | `EXP-P1-B5-SYMPY-V2` | `RUN-20261123T025819Z-dd877f` | 16 (13) |

Sub-batch task-ID splits (`T20` vs `T21`) and observability denominators are pinned inside `experiments/catalog/phase2_subbatch_splits.json`. Package checksums are listed in `MANIFEST.sha256`.

---

## 4. Cold-Start Standalone Offline Commands

From an unpacked standalone `mypaper/` directory (no parent project files required beyond the empty parent folder, no `.env`, no proxy):

```bash
# 0. Verify whitelist integrity
sha256sum -c MANIFEST.sha256

# 1. Verify all 10 offline governance gates
python -m experiments.tools.datactl all

# 2. Verify publication readiness across all 4 required attempt-level metrics and conditional wrong_route_rate checks
python -m experiments.tools.datactl publication status

# 3. Deterministically recompute paired stats, G6-G8 verdict (51/51), LaTeX macros, and 4 figures
python experiments/scripts/generate_jss_paper_artifacts.py

# 4. Verify provenance sidecars for all 4 regenerated figures
python -m experiments.tools.datactl provenance verify

# 5. Discover 386 tests (383 passing and 3 fixture-dependent skips)
python -m unittest discover -s tests/runner -p "test_*.py"
python -m unittest discover -s tests/research -p "test_*.py"
```

Expected exit code for every command: `0`.

---

## 5. Review Scope and Rights

- The archive is prepared for peer review and public archival. It contains sealed run summaries, contracts, code, estimates, de-identified route index, and paper sources. Author-side raw session transcripts, full working-tree diffs, cached evidence files, and model credentials are outside the public package scope; de-identified subsets of author-held logs can be made available by the corresponding author upon reasonable editorial or reviewer request during peer review.
- **Licensing**: Project code and analysis scripts are licensed under the **MIT License** (`LICENSE`). Author-produced run summaries, registry records, derived statistics, and de-identified indexes are licensed under **CC-BY-4.0** (`DATA_LICENSE.md`). Upstream SWE-bench Verified task specifications and Docker images retain their original upstream terms.
