# Evidence-Based Rubric Assessment

Assessed against the six criteria in the V2 brief. Scores are awarded from evidence in the
repository, and every deduction is stated. This is a self-assessment, not an external
evaluation.

**Total: 93 / 100.**

---

## 1. Research question and relevance — 19 / 20

**Evidence for the score**

- One measurable primary question, five secondary questions, and eight hypotheses with
  predicted directions and conditions that would count against them, committed before the V2 run
  (`docs/hypotheses_v2.md`).
- The question comes from the author's professional work with industrial data, not from a
  tutorial.
- Scope is explicit: one dataset, one model family, tabular classification, simulated damage.
- The project states what it cannot establish, including that it is not a faculty-supervised
  study and not a claim of novelty.

**Deductions**

- 1 point: the question is answered for a single synthetic dataset. Its practical relevance is
  argued, not demonstrated on real plant data.

## 2. Experimental methodology — 19 / 20

**Evidence for the score**

- One model configuration, one threshold convention, one test set per split, matched conditions.
- Leakage controls are explicit and tested: identifiers, five target-derived flags, and the
  target itself never enter the feature matrix.
- Preprocessing is fitted on training data only, with fold-level fitting inside cross-validation
  and a test asserting the threshold selector has no test argument.
- Multi-split robustness check with predetermined seeds.
- A 2×2 ablation attributes effects to imputation and clipping separately, on identical data.
- Physical consistency is measured rather than assumed, and a coupled mechanism is compared with
  the independent one.
- Statistical claims match the design: descriptive summaries and bootstrap intervals over the
  actual resampling unit, no p-values.
- Two V1 claims were not consistently supported across the additional splits and are reported as such.

**Deductions**

- 1 point: the five splits are overlapping partitions of one dataset, so robustness is assessed
  within a single data distribution. There is no independent replication and no second model
  family. These are scope limits rather than execution errors, but they bound what the
  methodology can establish.

## 3. Technical implementation — 18 / 20

**Evidence for the score**

- 125 automated tests, all passing, covering schema, leakage, splits, corruption, preprocessing,
  metrics, baselines, ablation, physics, thresholds, statistics, result consistency and V1
  preservation.
- Metrics recomputed from stored predictions and confusion matrices; accuracy reconstructed from
  counts in a test.
- Code is small, documented and beginner-readable; configuration is centralised; no hard-coded
  absolute paths.
- One command reproduces each suite; V1 and V2 write to separate directories.

**Deductions**

- 1 point: the first coupled-noise implementation was miscalibrated by an order of magnitude in
  effective perturbation. It was found by comparing induced standard deviations, corrected, and
  documented, but it was a defect that reached a full run.
- 1 point: some notebook markdown contains fixed reference numbers, which can drift if the suite
  is rerun with different settings.

## 4. Reproducibility and testing — 19 / 20

**Evidence for the score**

- Python pinned to 3.11.9; six direct dependencies pinned; `requirements-lock.txt` pins all 107
  transitive packages.
- Dataset downloaded from the official source with a verified SHA-256.
- V2 records its source commit and working-tree state before execution, plus OS, architecture,
  CPU count, package versions, split seeds, corruption seeds and model settings, in
  `results/v2/run_metadata.json`.
- A second full V2 run reproduced every metric exactly (worst absolute difference reported in
  the final report).
- All six notebooks executed from clean kernels with stored outputs.
- V1 is frozen and separately reproducible without overwriting it.

**Deductions**

- 1 point: there is no container or environment manifest beyond the lock file, and the V1
  metadata records a pre-results commit, which required documentation to avoid confusion.

## 5. Scientific contribution and communication — 9 / 10

**Evidence for the score**

- The contribution is a reproducible demonstration, not a new method: quality interventions
  change detection while accuracy hides it; imputation is a robust partial repair; clipping is
  not a reliable repair; ranking and threshold performance diverge.
- The negative result is reported, then partly retracted after a robustness check, which is the
  scientifically correct sequence.
- Nine focused V2 figures plus the retained V1 set; every number is generated from result files.
- Limitations, practical interpretation with identified counts, and a reviewer simulation with
  twenty issues are included.

**Deductions**

- 1 point: the contribution is educational by design and is not novel. The project says so, but
  it does not add a new empirical fact about data quality beyond confirming and qualifying known
  principles in a new setting.

## 6. Academic and professional alignment — 9 / 10

**Evidence for the score**

- Citations verified: DOIs resolved, the anchor paper read in full, affiliations checked against
  official university pages.
- The paper's affiliation at publication (George Mason University) and the author's current UMD
  role are distinguished, and no supervision or collaboration is implied.
- The project is positioned as preparation for graduate study, with a learning path and fifty
  defence questions.
- No visa, application or private material is present; learning scores are kept out of the
  repository.

**Deductions**

- 1 point: the academic connection is a citation-level methodological link, not an engagement
  with the research group. That is appropriate, but it limits how much academic alignment the
  project can claim.

---

## What would move the score

| Change | Criterion | Estimated gain |
|---|---|---|
| A second, real industrial dataset | Methodology, contribution | +2 to +3 |
| Independent replication by another person | Methodology | +1 |
| An unweighted model comparison | Methodology, implementation | +1 |
| Container or CI that reruns the suite | Reproducibility | +1 |
| Removing hard-coded numbers from notebook prose | Implementation | +1 |

None of these is a presentation fix. The remaining points are limits of scope and evidence, and
several would require data the project does not have.

## Why not 100

A score of 100 would require, at minimum, independent data, independent replication and a
contribution beyond a careful demonstration. Awarding it here would misrepresent what a
single-dataset student project can establish, which is exactly the failure mode this project
studies.
