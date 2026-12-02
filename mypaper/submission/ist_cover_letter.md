Dear Editor-in-Chief and Editorial Board of *Information and Software Technology*,

We are pleased to submit our original research manuscript entitled **"Trading Local Verification Time for Lower LLM API Cost in Repository-Level Automated Program Repair"** for consideration in *Information and Software Technology* (IST).

### Scope and Fit with IST
Coding agents are increasingly applied to repository-level automated program repair (APR), yet engineering teams face a concrete deployment trade-off: when is spending local test-execution time worthwhile to reduce LLM API calls, and how can test execution remain auditable across heterogeneous Python test runners? Our study addresses IST's focus on empirical software engineering, automated maintenance, and transparent, reproducible research practice.

### Main Findings and Evidence Boundaries
1. **Sealed Primary Evidence on Contrasting Repository Trade-Offs:** Wrapping `mini-swe-agent` (v2.4.6) in offline Docker sandboxes, we analyze 214 sealed historical sessions (54 current Django paired sessions, 32 current SymPy paired sessions, and 128 Phase I background sessions). In the evaluated Django cohort ($N=27$, conducted as a 12-pair initial batch followed by a 15-pair unseen expansion; pooled statistics reported as post-expansion exploratory observations), `B5` lowered repair-phase LLM calls by 33.0% (554 to 371, 95% CI [-49.37%, -13.13%], sign test $p=0.0169$; unseen Batch 2: 357 to 239, -33.1%, CI [-57.02%, -3.64%], $p=0.0923$) and amortized estimated API cost by 44.1%, while raising median wall time from 154.8 s to 225.3 s (22/27 pairs slower; under a post-hoc descriptive 300 s full-session deadline, 21/27 resolved for B4 vs. 16/27 for B5). Event-level decision-ID tracing shows 31 pre-model public checks across 19 tasks and 10 direct router submissions in `B5` (all 10 resolved; 0 in `B4`). In the SymPy re-test cohort ($N=16$), repair calls rose by 7.3% (436 to 468), yet higher observed resolution (12/16 vs. 10/16) lowered cost per resolved task by 17.5%.
2. **Phase-Separated Exploratory Diagnostics (175 Unsealed Sessions):** Across Sphinx (`pytest`, $N=20$ from 32 qualified candidates after reserving 4 for piloting), three Django v34 configuration variants ($N=27$), and Qwen3.8-27B on Django ($N=27$, unshared in-session fixtures: 12 both-qualified with different SHAs, 7 one-side-qualified, 8 neither-qualified), we separate fixture-preparation calls from repair-phase calls, reconcile request counts versus usage-logged responses, and explicitly disclose unshared-fixture and multi-switch confounders rather than claiming isolated causal attribution.
3. **Wall-Clock Accounting, Native Identity Hooks, and Layered Replication:** Native hooks recorded zero identity-invalid verdicts across 190/214 evaluated historical sessions and 156/175 evaluated exploratory sessions. Per-event timing logs isolate LLM wait, tool execution, local probes, and an explicit unattributed residual (+140.5 s on Sphinx). The complete v2.0.0 replication archive is permanently archived at Zenodo (`https://doi.org/10.5281/zenodo.24712874`; concept DOI `10.5281/zenodo.24500951`, extending v1.0.0 `10.5281/zenodo.24500953`) and verified offline in a clean directory for both manuscript reconstruction and per-task statistical recomputation.

### Declarations
- This manuscript is original, has not been published previously, and is not under consideration elsewhere.
- All sealed and exploratory evidence tiers are transparently disclosed in accordance with our data-governance policy.
- The author approves the manuscript and declares no competing financial or non-financial interests.

Sincerely,  
Honglei Shi (Corresponding Author)  
Taiyuan University of Technology  
Email: shihonglei0042@link.tyut.edu.cn
