# Methodology

A living record of *why* the experiment is built the way it is. Each phase appends a
section. Observations are kept separate from interpretations; limitations are written
down as they are noticed, not reconstructed at the end.

---

## Phase 1 — Environment and repository initialization

**Date:** 2026-11-28

### Environment decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Python version | 3.11.9 (pyenv, pinned in `.python-version`) | Available locally, well supported by the scientific stack, and the same version can be recreated later. |
| Dependency isolation | Project-local virtual environment in `.venv/` | Keeps this project's package versions from affecting other work on the machine, and vice versa. |
| Dependency pinning | Exact versions in `requirements.txt` | Reproducibility: "pandas 3.x" can behave differently from "pandas 3.1.1". Re-running the project a year later should not silently change results. |
| Kernel | Registered `datafirst` Jupyter kernel | Notebooks always run with the project environment, not whatever Python the editor happens to find. |
| Shared settings | `src/config.py` | One definition of the feature set, seed, split and hyperparameters, imported by every notebook. Prevents Condition A, B and C from quietly drifting apart. |

Installed stack: Python 3.11.9, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1,
matplotlib 3.11.2, jupyterlab 4.6.6, ipykernel 7.4.0.

Nothing outside the agreed stack was added: no frameworks, no database, no cloud
services, no neural networks.

### Why the repository is laid out this way

- **`notebooks/` is for reasoning, `src/` is for reusable definitions.** A notebook that
  defines its own column list or seed is a future inconsistency. Notebooks import from
  `config.py` instead.
- **`data/raw/` is gitignored, `results/figures/` is committed.** Raw data is a
  downloaded artefact that can be re-fetched and verified; figures are *findings* that
  should stay readable in the repository and in the README.
- **`docs/` records process, not just conclusions.** The learning journal and this file
  are part of the deliverable because the project's purpose is understanding, and
  because a reader cannot judge a result without knowing the decisions behind it.

### Dataset handling decision

The raw CSV is not committed. Phase 2 will add a download script plus a checksum, so the
input is provably the published version. This trades a small amount of convenience for a
stronger reproducibility guarantee — and avoids redistributing data unnecessarily.

### Known properties of the dataset to account for later

These are documented now because they shape the corruption design in Phase 5; they are
not yet verified against the downloaded file.

1. **Target imbalance.** Machine failure is rare (on the order of a few percent of rows).
   Accuracy will be a weak metric; stratified splitting and class weighting are needed.
2. **Target-derived columns.** `TWF`, `HDF`, `PWF`, `OSF`, `RNF` are failure-mode flags,
   and the target is their logical OR. They are excluded as leakage.
3. **Physically linked features.** Process temperature is close to air temperature plus a
   roughly constant offset, and torque × rotational speed is related to machine power.
   This matters for Phase 5: noise added independently to physically coupled features
   creates *inconsistent* records, which is a different (and arguably more realistic)
   corruption than noise added to independent features.
4. **`Type` is categorical** (L/M/H quality variant) and must be encoded, not dropped.
5. **Synthetic data.** The records are simulated, so relationships are cleaner and more
   regular than in real plant data. Any conclusion is conditional on that.

### Limitations recorded so far

- Single dataset, single model family, single split. Differences between conditions will
  be reported with a fixed seed; without repeated resampling, small differences cannot be
  distinguished from split-to-split variation.
- Corruption is simulated. Real-world missingness and measurement error have structure
  (sensor drift, downtime, manual entry) that random injection does not reproduce.
- "Outlier treatment" is a modelling choice with real costs; removing extreme values can
  also remove genuine precursors of failure. This must be examined, not assumed.

### Open questions for the design (to resolve before Phase 4/5)

- Should corruption be applied to all features or only to sensor features?
- What corruption *levels* are meaningful — e.g. 5%, 10%, 20%, 30% missingness?
- Is "measurement error" best modelled as additive Gaussian noise, multiplicative
  noise, or a fixed sensor bias?
- Should Condition C's imputation be applied before or after outlier treatment?
