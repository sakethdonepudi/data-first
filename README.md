# DATAFIRST

**From Data Cleaning to Machine Learning: An Experimental Study of Data Quality and Predictive Performance**

An independent, single-person study of one narrow question:

> Can data cleansing improve machine learning performance when training data contains
> missing values and measurement errors?

This repository is a learning project. It is built to practise the full empirical
workflow — acquisition, exploratory analysis, controlled corruption, remediation,
comparative evaluation, writing — with each step documented as it happens. It is not
faculty-supervised research, not a reproduction of any published study, and it makes
no claim to scientific novelty.

---

## Status

| Phase | Description | State |
|-------|-------------|-------|
| 1 | Environment and repository initialization | **complete** |
| 2 | Dataset acquisition and exploratory data analysis | not started |
| 3 | Descriptive statistics and class imbalance | not started |
| 4 | Baseline Random Forest model | not started |
| 5 | Controlled data corruption | not started |
| 6 | Data cleansing and preprocessing | not started |
| 7 | Comparative evaluation | not started |
| 8 | Literature review and interpretation | not started |
| 9 | GitHub documentation and reproducibility | not started |
| 10 | LinkedIn technical article | not started |

Results are added to this file only after they are produced. Nothing here is
pre-filled with expected numbers.

---

## Research design (fixed up front)

One dataset, one model, three conditions, one untouched test set.

| Condition | Training data | Purpose |
|-----------|---------------|---------|
| **A — Original** | Raw training features | Reference performance |
| **B — Corrupted** | Training features with injected missing values and measurement noise | Quantify the cost of poor data quality |
| **C — Remediated** | Condition B, cleaned with median imputation and basic outlier treatment | Quantify how much of the loss can be recovered |

Rules that hold across all conditions:

- The same rows go into every condition: the split is stratified and performed once,
  on the original data, with a fixed seed (`RANDOM_STATE = 42`).
- The test set is never corrupted, never imputed, and never used for any decision.
- Every transformation that learns from data (imputation, outlier bounds, scaling) is
  fitted on training data only, then applied to test data.
- The Random Forest keeps identical hyperparameters in A, B and C. Only the data differs.
- Corruption levels and seeds are recorded, so Condition B is exactly reproducible.

Corrupting *training* data and testing on clean *original* data is deliberate: it makes
the test set a fixed measuring instrument, so differences between A, B and C are caused
by training-data quality alone.

### Leakage prevention

`UDI` and `Product ID` are identifiers. `TWF`, `HDF`, `PWF`, `OSF` and `RNF` are
failure-mode flags recorded when a failure occurs — and `Machine failure` is the logical
OR of those five flags. Using any of them as input would leak the label. They are
excluded in `src/config.py` and never offered to the model.

---

## Dataset

AI4I 2020 Predictive Maintenance Dataset — 10,000 synthetic industrial records of a
milling process, with binary `Machine failure` as the target.

- Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5HS5C

The dataset is **not** committed to this repository. Phase 2 adds a download script that
fetches it into `data/raw/` and verifies a checksum, so the raw data is always exactly
the published version.

---

## Repository structure

```text
.
├── data/
│   ├── raw/                  # downloaded dataset (gitignored)
│   └── processed/            # derived files (gitignored)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_model.ipynb
│   ├── 03_data_corruption.ipynb
│   ├── 04_data_cleaning.ipynb
│   └── 05_comparative_analysis.ipynb
├── src/
│   ├── config.py             # paths, column lists, seeds, frozen hyperparameters
│   └── check_environment.py  # verifies the local setup
├── results/
│   └── figures/              # saved plots referenced by the README and notebooks
├── references/
│   └── literature_review.md
├── docs/
│   ├── learning_journal.md   # what I learned, phase by phase
│   └── methodology.md        # decisions, assumptions, limitations
├── README.md
└── requirements.txt
```

Notebooks are numbered in the order they are executed. Each one is self-contained and
reads the previous stage's outputs from disk rather than relying on hidden state.

---

## Setup

Requires Python 3.11 (pinned in `.python-version`).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name datafirst --display-name "Python (DATAFIRST)"
.venv/bin/python src/check_environment.py
.venv/bin/jupyter lab
```

Then select the **Python (DATAFIRST)** kernel in any notebook.

`src/config.py` is the single source of truth for column lists, seeds and model
hyperparameters. If an experiment setting changes, it changes there — nowhere else.

---

## Metrics

Accuracy, precision, recall, F1, ROC-AUC and the confusion matrix are all reported.

Accuracy alone is misleading here: machine failures are rare (roughly 3–4% of records),
so a model that predicts "no failure" for every row scores over 96% accuracy while
catching nothing. Recall and F1 describe whether the failures that matter are actually
found; ROC-AUC describes ranking quality independent of a chosen threshold. The
confusion matrix shows the actual error types — a missed failure and a false alarm have
very different costs in maintenance.

---

## Integrity notes

- All reported numbers come from executed notebooks in this repository.
- Negative and inconclusive results are reported as they are. If cleaning does not
  recover performance, that is the finding.
- Corruption is always applied to training features only, and original values are never
  used to reconstruct corrupted ones — that would trivialise Condition C.
- Related work is cited as inspiration for the research question. No affiliation,
  supervision or collaboration with any author or institution is implied.

---

## Related work

Alam, F. F., & Shehu, A. (2022). Data Size and Quality Matter: Generating
Physically-Realistic Distance Maps of Protein Tertiary Structures. *Biomolecules*, 12(7),
908. https://doi.org/10.3390/biom12070908

This study borrows a *principle* from that paper — that training data quality is a
first-class variable in predictive performance — and tests it in a much simpler,
non-biological setting. See `references/literature_review.md` (Phase 8) for the full
discussion.
