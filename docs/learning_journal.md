# Learning Journal

A running record of what I understand at each phase, written after studying the work rather
than after building it. Entries mix three things and keep them separate: what the project
did, what I can now explain, and what I still cannot.

**Rules for this file**

- One section per phase, dated.
- Record wrong first intuitions too; they are the best evidence of progress.
- Do not mark anything as understood until I can explain it without notes.
- Keep personal assessment notes out of this file. It is intended to be readable by others.

---

## Phase 1 — Environment and repository setup

**Date:** 2026-11-28
**Status:** implemented; my own study of it is ongoing

### What was built

- A project-local virtual environment with pinned versions recorded in `requirements.txt`.
- `.python-version` fixing Python 3.11.9.
- `src/config.py` as the single source of truth for columns, seeds, split and
  hyperparameters.
- `src/check_environment.py` to verify the setup.
- The folder structure, `.gitignore`, README and documentation scaffolding.
- A registered Jupyter kernel so notebooks run in the project environment.

### Ideas I should be able to explain

1. Why a virtual environment is necessary, and what breaks without one.
2. Why a pinned version is part of an experiment, not housekeeping.
3. Why shared configuration prevents conditions A, B and C from drifting apart.
4. What leakage is, using `PWF` as the example.
5. Why raw data is gitignored and figures are not.

### My notes

_To be written after working through Module 1 of `docs/project_walkthrough.md`._

### Open questions

- What exactly is the difference between `venv` and `pyenv`? One manages packages, the other
  interpreters, but I want to be able to explain it cleanly.

---

## Phase 2 — Dataset acquisition and exploratory analysis

**Date:** 2026-11-29
**Status:** project implemented; study ongoing

### What the project did

- Downloaded the AI4I 2020 dataset from UCI and verified its SHA-256 checksum.
- Recorded provenance, license and dimensions in `data/README.md`.
- Built `src/data_loader.py` to download, validate the schema, select features and persist
  one stratified split.
- Produced `notebooks/01_data_exploration.ipynb`.
- Wrote `docs/data_dictionary.md` from computed values.

### Things worth remembering

- The CSV has a UTF-8 byte-order mark, so it is read with `utf-8-sig`. Otherwise the first
  column is `\ufeffUDI`.
- There are no missing values and no duplicate rows, so all damage in this project is
  injected deliberately.
- The failure-mode flags reconstruct the target in 9,973 of 10,000 rows. The 27 exceptions
  are recorded, not explained away.
- Air temperature and process temperature correlate at about 0.88; speed and torque at
  about −0.88.
- `Type` is 60/30/10 (L/M/H), not the 50/30/20 stated in the dataset description.

### My notes

_To be written after Module 2._

---

## Phase 3 — Descriptive statistics and class imbalance

**Date:** 2026-11-29

### What was measured

- Failure rate: 339 of 10,000 (3.39%).
- Test set: 68 failures, so recall moves in ~1.5 point steps.
- Coefficients of variation range from 0.7% (air temperature) to 59% (tool wear), which is
  why noise is scaled per feature.
- The IQR fence sits at roughly ±2.7 SD for a normal distribution, so it trims about 0.7%
  of legitimate values.

### My notes

_To be written after Module 2 and 3._

---

## Phase 4 — Reference model

**Date:** 2026-11-29

### What was measured

| Metric | Value |
|---|---|
| Accuracy | 0.9805 |
| Precision | 0.9394 |
| Recall | 0.4559 |
| F1 | 0.6139 |
| ROC-AUC | 0.9657 |
| Average precision | 0.7803 |

The gap between ROC-AUC and F1 is the thing to explain: the model ranks well, but the 0.5
threshold produces few alarms.

### My notes

_To be written after Module 4 and 6._

---

## Phase 5 — Controlled corruption

**Date:** 2026-11-29

### What was measured

| Condition | F1 | Recall |
|---|---|---|
| Clean | 0.614 | 0.456 |
| 20% cells missing | 0.359 | 0.227 |
| 20% noise (fraction of SD) | 0.350 | 0.218 |

Missingness and noise are different quantities: one is a proportion of cells, the other a
magnitude applied to every cell.

### My notes

_To be written after Module 5._

---

## Phase 6 — Remediation

**Date:** 2026-11-29

### What was measured

- Imputation: F1 0.359 to 0.400 at 20% missing; 0.495 to 0.520 at 10%.
- Clipping under noise: F1 0.350 to 0.294 at 20%, 0.486 to 0.456 at 10%.
- Clipping on clean data: F1 0.614 to 0.600, with 387 values clipped.

The negative result is the part I need to be able to defend first.

### My notes

_To be written after Module 5 and the walkthrough's Module 9 questions 19, 27 and 36._

---

## Phase 7 — Comparative evaluation

**Date:** 2026-11-29

### What the comparison supports

1. Damage reduces performance in both mechanisms.
2. Imputation recovers part of the loss from missingness, more so at higher rates.
3. Clipping does not recover the loss from noise and costs something on clean data.
4. Recovery is partial everywhere; no condition returns to the reference.

### What it does not support

- That cleaning is generally beneficial.
- That any difference is statistically significant.
- That the result transfers to real sensor data without further work.

### My notes

_To be written after Module 7._

---

## Phase 8 — Literature

**Date:** 2026-11-29

### What was read

- Alam and Shehu (2022), full text. Multi-structure generation for proteins, with training
  set quality and composition varied deliberately. Effects were metric-specific: quality
  mattered for long-range contacts, less for short-range.
- Supporting work on data cascades, imputation comparison, missing-data mechanisms and
  precision-recall evaluation.

### My notes

_To be written after Module 8, including one paragraph in my own words on how the anchor
paper relates to this project and how it does not._

---

## Phase 9 — Communication

**Date:** 2026-11-29

### Drafts prepared

- Technical report (`docs/technical_report.md`).
- Literature review (`references/literature_review.md`).
- LinkedIn article and post drafts.
- This journal and the walkthrough.

### My notes

The drafts are a starting point, not my voice yet. Before publication I need to rewrite the
opening and closing in my own words, and check every claim about my own experience.

---

## Recurring questions to return to

1. Why does recall degrade faster than precision when data gets worse?
2. Why does the IQR fence flag legitimate values in a normal distribution?
3. When is a 0.02 change in F1 meaningful, and when is it one test record?
4. What would make this experiment's conclusion unsafe to transfer to a real factory?

---

## Phase 10 — V2 robustness and validation

**Date:** 2026-11-29

### What was added

- Five additional train-test splits, fixed before the run.
- A 2×2 ablation separating imputation from clipping.
- A majority-class baseline.
- A threshold chosen by cross-validation inside the training data.
- A physically coupled noise mechanism, plus diagnostics for the independent one.
- Descriptive statistics with bootstrap intervals over the seed or split.

### What changed in my understanding of the results

The imputation effect survived: it improved F1 in all five new splits. The clipping effect did
not survive as a general claim. The direction was mixed across splits, and the cost of clipping
clean data did not replicate.

That means the honest conclusion is narrower than the first round suggested. I need to be able
to explain why a result can be real in one split and not robust across splits, and why that is
not the same as the result being wrong.

The threshold analysis added a second correction: much of the recall loss at 0.5 is an
operating-point effect. Ranking quality stayed high.

### Questions I should be able to answer

1. Why are five overlapping splits not five independent samples?
2. Why does the ablation support attributing the missingness gain to imputation?
3. Why is selecting a threshold on the test set leakage, and what makes cross-validation
   different?
4. Why can a physically consistent simulation still be unrealistic?
5. What is the difference between an effect being real and being robust?

### My notes

_To be written after Modules 10–13 of the walkthrough and the V2 questions in
`docs/LEARN_DATAFIRST.md`._
