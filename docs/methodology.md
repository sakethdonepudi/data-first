# Methodology

This document describes the study as it was actually run. It was written alongside the
implementation, and every setting here corresponds to a value in `src/config.py`.

---

## 1. Research question

**Primary:** can basic data cleansing improve the predictive performance of a machine
learning model when its training data contains missing values and measurement errors?

**Secondary:**

1. How does missing data affect predictive performance?
2. How does measurement noise affect predictive performance?
3. Can simple preprocessing recover lost performance?
4. Does the severity of corruption influence reliability?
5. Why can accuracy alone be misleading when predicting rare events?

## 2. Scope

One dataset, one model family, three conditions, one fixed test set. The study isolates
the effect of *training data quality* by holding everything else constant. It does not
compare algorithms, tune hyperparameters, or attempt to build a deployable maintenance
system.

---

## 3. Environment

| Decision | Choice | Reason |
|---|---|---|
| Python | 3.11.9, pinned in `.python-version` | Reproducible interpreter |
| Isolation | project-local `.venv` | No interference with other projects |
| Pinning | exact versions in `requirements.txt` | A library upgrade is a change to the experiment |
| Shared settings | `src/config.py` | One definition of features, seeds, split and hyperparameters |
| Notebook kernel | `datafirst` | Notebooks cannot silently use a different environment |

Installed stack: numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2,
jupyterlab 4.6.6, ipykernel 7.4.0.

No frameworks, databases, cloud services or neural networks are used.

---

## 4. Dataset

AI4I 2020 Predictive Maintenance Dataset, 10,000 synthetic records, 14 columns.

- Source: https://archive.ics.uci.edu/dataset/601/ai4i
- DOI: 10.24432/C5HS5C
- License: CC BY 4.0
- SHA-256 of `data/raw/ai4i2020.csv`:
  `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`
- Downloaded: 2026-11-28; verified again on every load

The raw file is never edited and is not committed to Git. `src/data_loader.py` downloads
it from the official archive, verifies the checksum, and fails loudly on a mismatch. A
full data dictionary is in `docs/data_dictionary.md`.

The dataset is synthetic and the file has a UTF-8 byte-order mark, which is why it is
read with `encoding="utf-8-sig"`. Without that, the first column name becomes `\ufeffUDI`
and every schema check fails for a confusing reason.

---

## 5. Feature selection and leakage

Model inputs:

- five numeric measurements: air temperature, process temperature, rotational speed,
  torque, tool wear;
- one categorical feature: product type (L/M/H), one-hot encoded into three columns.

Excluded:

| Column | Reason for exclusion |
|---|---|
| `UDI` | Row identifier; no generalisable signal |
| `Product ID` | Identifier encoding variant and serial number |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Recorded only when a failure occurs; unavailable at prediction time |
| `Machine failure` | The target |

The failure-mode flags are excluded even though they reconstruct the target imperfectly
(27 of 10,000 records disagree). The exclusion does not depend on perfect agreement: a
variable that exists only after the event cannot be used to predict the event.

An empirical check is run in notebook 01 and asserted in `tests/test_data.py`.

---

## 6. The fixed split

A single stratified 80/20 split is created once and stored as row positions in
`data/processed/split_indices.npz`.

| | Rows | Failures | Failure rate |
|---|---|---|---|
| Training | 8,000 | 271 | 3.39% |
| Test | 2,000 | 68 | 3.40% |

Properties enforced by tests:

- created with `random_state = 42`, so recomputation reproduces it exactly;
- train and test indices are disjoint and cover all 10,000 rows;
- feature and label positions stay aligned;
- every experiment loads these indices instead of splitting again.

The test set is never corrupted, never imputed, never clipped and never used to choose a
setting. All model-development decisions use training data only.

---

## 7. Model

`RandomForestClassifier` with frozen hyperparameters:

| Parameter | Value |
|---|---|
| `n_estimators` | 300 |
| `max_depth` | None |
| `min_samples_leaf` | 1 |
| `class_weight` | `balanced_subsample` |
| `n_jobs` | −1 |
| `random_state` | 42 (in every condition) |

No hyperparameter search is performed. Tuning would change the object of study: the
difference between conditions must come from the data, not from different model
settings.

`balanced_subsample` reweights each bootstrap sample by class frequency. With 3.4%
positives, an unweighted forest would mostly learn to predict "no failure".

Decision threshold: **0.5 for every run**, so precision, recall and F1 are compared at
one operating point. ROC-AUC and average precision are threshold-free.

---

## 8. Experimental conditions

| Condition | Training data | Purpose |
|---|---|---|
| **A** | Original, clean features | Reference |
| **B** | Features corrupted by one mechanism at one level | Cost of damage |
| **C** | The same corrupted features, cleaned | Effect of remediation |
| **A + clip** | Clean features, cleaning pipeline applied | Post-hoc diagnostic |

Condition A + clip was added after the main results, to test whether the cleaning
treatment itself changes performance on undamaged data. It is reported as a diagnostic
and was not used to select the main method.

### 8.1 Missing values (B1)

- Applied to the five numeric features only.
- The rate is the fraction of numeric **cells** in the training set:
  `n_missing = round(rate × 5 × 8,000)`.
- Rates: 5%, 10%, 20%, giving 2,000, 4,000 and 8,000 removed cells.
- Cells are sampled independently, so affected rows are fewer than cells. At 10%, about
  a third of rows contain at least one missing cell. This is reported per run.
- Target labels are never modified.

### 8.2 Measurement noise (B2)

- Applied to every cell of the five numeric features.
- The level is a **magnitude**, not a proportion: the added Gaussian error has standard
  deviation `level × std(feature)` computed on the clean training column.
- Levels: 5%, 10%, 20% of each feature's own standard deviation.
- Values are floored at zero, since all five measurements are physically non-negative.
- Noise is added independently per column. This deliberately creates physically
  inconsistent records (temperature gap, speed–torque power relationship); the
  consequence is measured in notebook 03 and reported as a limitation.

The distinction between a cell proportion and an error magnitude is central. "10%
missing" and "10% noise" are not the same amount of damage and are never described as
though they were.

### 8.3 Combined (B3)

One secondary condition: 10% missing cells plus 10% noise, noise applied first. It tests
whether two mechanisms together behave like the sum of their separate effects.

---

## 9. Remediation (Experiment C)

Two steps, both fitted on the corrupted training data of that run:

1. **Median imputation** of the five numeric features.
2. **IQR clipping** to `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]` per feature.

Both are implemented in `src/preprocessing.py::CleaningPipeline`, which stores the
learned medians and bounds as attributes. It is never given test data during `fit`.

Categorical encoding is *not* part of remediation: it is structural and applied
identically in A, B and C.

What remediation is not:

- It does not drop rows. Row counts stay equal across conditions.
- It does not use the original clean values. Tests assert that medians learned from
  corrupted data differ from those learned from clean data.
- It does not restore missing cells; it replaces them with a plausible constant.

### Why the test set is not transformed

Experiment C's pipeline is fitted on corrupted training data and applied to that same
training data. The test set is only structurally encoded (one-hot `Type`), so A, B and C
are all scored on identical test inputs. This isolates the training-data effect.

In deployment, the fitted transformations would also be applied to incoming data
(imputation is necessary when a sensor reading is missing). That is a separate question
and is listed as a limitation rather than mixed into the comparison.

---

## 10. Repetition and seeds

- The train/test split and the model random seed are fixed for all runs.
- Each corruption condition is repeated with five corruption seeds: 101–105.
- Each seed produces an independent random pattern of damage at the same rate or level.
- B and C share the seed, so each corrupted dataset has exactly one remediated
  counterpart.

Recorded per run: run id, condition, mechanism, rate or level, corruption seed, model
seed, training rows, input columns, missing cells, imputed cells, clipped values,
affected-row fraction, strategy, threshold, hyperparameters, all metrics, confusion
matrix counts and training time.

The spread across seeds measures **sensitivity to the simulated damage**. It is not a
confidence interval for a real industrial population, and no significance test is
claimed.

---

## 11. Evaluation

All metrics are computed once per model on the same 2,000 test rows.

| Metric | Definition | Why it is reported |
|---|---|---|
| Accuracy | correct / all | Context only; dominated by the majority class |
| Precision | TP / (TP + FP) | Cost of a false alarm |
| Recall | TP / (TP + FN) | Share of real failures caught |
| F1 | harmonic mean of precision and recall | Balance at the fixed threshold |
| ROC-AUC | ranking quality across thresholds | Threshold-free, optimistic under imbalance |
| Average precision | step-wise area under the precision-recall curve | Primary threshold-free summary for the rare class |
| Confusion matrix | TP, TN, FP, FN | Which errors are actually made |

Average precision here is scikit-learn's `average_precision_score`, which uses step
interpolation. It is **not** the trapezoidal area under the PR curve, and is labelled
accordingly.

Recovery is defined as:

```
recovery = (C − B) / (A − B)
```

The denominator can be zero or negative, in which case recovery is undefined and
reported as NaN. It is never coerced to zero.

Effect sizes are small and quantised: with 68 test failures, one record changes recall
by about 1.5 percentage points. Differences of a few thousandths of an F1 point
therefore correspond to one or two records and should not be over-interpreted.

---

## 12. Leakage and contamination controls

| Risk | Control |
|---|---|
| Identifier used as feature | `DROP_COLUMNS` in config, asserted by tests |
| Target-derived flags | Excluded, with an empirical audit of their relationship to the target |
| Test data influencing training | Split indices persisted; corruption functions only accept training frames |
| Test data influencing preprocessing | Pipeline fitted on training data only; asserted by tests |
| Different model per condition | Hyperparameters frozen in config; asserted identical across runs |
| Different test data per condition | One encoded test matrix reused; 2,000 rows checked |
| Hyperparameters tuned on results | No tuning performed |

---

## 13. Automated validation

`tests/` contains 65 `unittest` tests covering:

- dataset schema, checksum, dimensions, missingness and duplicates;
- exclusion of leakage columns and the target from inputs;
- split reproducibility, disjointness, completeness and stratification;
- corruption reproducibility, exact rate on cells, target preservation and test-set
  preservation;
- noise magnitude and the zero floor;
- training-only fitting of the cleaning pipeline;
- metric ranges, confusion matrix consistency and recovery-ratio edge cases;
- result-file completeness, matched pairs, identical hyperparameters, recomputed
  accuracy, and figure existence.

Reproducibility was verified by running the full suite twice into separate output
folders and comparing every metric: the maximum absolute difference was 0.0. Only
training times differed, as expected.

---

## 14. Limitations

1. **Synthetic data.** The records are generated, with cleaner relationships than real
   plant data.
2. **Simulated corruption.** Missingness is MCAR by construction; real sensor
   missingness is often MAR or MNAR.
3. **Independent noise.** Physically coupled features become inconsistent; a coupled
   noise model would be more realistic and was not attempted.
4. **One model family.** A different model may respond differently to the same damage.
5. **One split, five seeds.** Split-to-split variation is not measured.
6. **Small test set.** 68 failures make metrics coarse.
7. **Basic cleaning only.** Median imputation and IQR clipping are baselines, not
   state-of-the-art.
8. **Untransformed test set.** Deployment would apply the pipeline at inference; that is
   not simulated.
9. **No uncertainty claims.** The study reports descriptive differences, not statistical
   significance.
10. **Synthetic ground truth.** "Recovery" means recovery of test performance, not of the
    original values. The latter is explicitly not measured, because using original values
    would invalidate the experiment.

---

## 15. What would strengthen the study next

- Repeated splits (for example grouped cross-validation) to separate split variation
  from corruption variation.
- Imputation methods that use other features (k-NN, iterative), compared against median.
- A coupled noise model that preserves the temperature gap and the power relationship.
- Noise added only to features, with measurement error also applied at test time, to
  represent deployment conditions.
- A second model family, to check whether the conclusion is model-specific.
- Structured missingness (whole rows, whole sensors, values missing when extreme) to move
  from MCAR towards realistic MAR/MNAR patterns.

---

# V2 Addendum: robustness, attribution and corrections

V2 does not replace the design above. It keeps the V1 split, model, corruption definitions
and results frozen under `results/v1/`, and adds a second round of experiments under
`results/v2/`. Hypotheses and the analysis plan were committed before the V2 run
(`docs/hypotheses_v2.md`).

## 16. Additional splits

Five predetermined stratified 80/20 splits (seeds 2024–2028) are created with the same
`train_test_split` call and stored separately as row indices. Seed 42 keeps its original
filename and rows, so V1 remains reproducible.

Each new split runs a focused condition set rather than every V1 level:

| Condition | Training data |
|---|---|
| A | Clean |
| A + clipping | Clean, with the cleaning pipeline applied |
| B missing 20% | 20% of numeric cells removed |
| C missing 20% | Same corrupted data, median imputation only |
| B noise 20% | σ = 20% of feature SD |
| C noise 20% | Same corrupted data, IQR clipping only |

Two corruption seeds (101, 102) are used per corrupted condition; the two seeds share the
same split, so they are not independent. The split is therefore the resampling unit for the
across-split summary, not the individual run.

Overlapping splits of one dataset are repeated designs, not independent populations. No
significance test is performed.

## 17. Remediation ablation

The V1 condition C bundled imputation and clipping. V2 separates them in a 2×2 design on
identical corrupted data:

| Arm | Impute | Clip |
|---|---|---|
| none | no | no |
| impute | yes | no |
| clip | no | yes |
| both | yes | yes |

Each arm is fitted on the same corrupted training frame for a given condition and seed, then
encoded with the same category levels and evaluated on the same test matrix. Comparisons are
therefore matched by construction.

`CleaningPipeline` gained `impute` and `clip` flags. With `clip=False` the pipeline stops
after filling; with `impute=False` NaN is left for the forest and only the fence is applied.

## 18. Coupled-noise sensitivity experiment

V1 added independent Gaussian noise per feature, which breaks the 10 K temperature gap and
the speed–torque power relationship. V2 adds a mechanism that preserves both:

- a shared additive offset of `level × SD(air)` on both temperatures;
- speed perturbed by `level × SD(speed)` with torque rescaled by `S / S'`, preserving
  `torque × speed` exactly;
- tool wear independent, as before.

The induced marginal magnitudes are matched for air temperature, speed and tool wear, larger
for process temperature (same absolute offset on a smaller-SD feature) and about half for
torque (rescaled through the speed ratio). This residual mismatch is reported rather than
hidden.

**Correction recorded.** The first implementation used a lognormal multiplier with a 20%
relative standard deviation. That perturbed speed and torque far more strongly than the
independent mechanism, and its F1 (0.081) was not comparable. The defect was found by
comparing induced standard deviations across mechanisms, corrected before interpretation, and
is documented in `docs/reviewer_simulation.md` (R8).

Neither mechanism is a validated sensor model. The comparison tests sensitivity to physical
consistency, not realism.

## 19. Threshold selection

The default threshold stays 0.5 for every V1-comparable result. A second operating point is
selected by five-fold stratified cross-validation **inside the training data**:

1. split the training rows into five folds;
2. within each fold, fit the arm's preprocessing on the fold's training portion, encode, fit
   the forest, and predict the held-out fold;
3. collect out-of-fold probabilities;
4. choose the threshold that maximises out-of-fold F1, with ties resolved toward the higher
   threshold (fewer alarms);
5. refit on all training rows and evaluate the test set at 0.5 and at the selected threshold.

`thresholds.select_threshold_cv` takes no test argument, and a test asserts that.

Two different quantities are involved. The out-of-fold F1 used to choose among candidate
thresholds may be optimistically biased, because many candidates are compared on the same
predictions. The test metrics are measured on a partition that selection never sees, so they
are not contaminated; they estimate the performance of this selection procedure on held-out
data, not the performance of a threshold fixed in advance. Precision and recall are reported
separately so the trade-off is visible.

## 20. Statistical approach

For matched differences the study reports mean, median, standard deviation, minimum, maximum,
and counts of positive, negative and exactly zero differences. A percentile bootstrap
interval (10,000 resamples, seed 42) is computed over the unit that was actually varied:
corruption seeds within a condition, or splits across splits.

Limitations stated explicitly:

- five units produce a wide interval, and that is the correct representation of thin evidence;
- bootstrap resampling of five seeds does not create population-level uncertainty;
- overlapping splits are dependent;
- no p-values are reported, because the design does not supply an independent sampling
  process.

## 21. Corrections to V1 claims

| V1 statement | V2 evidence | Status |
|---|---|---|
| Clipping lowers F1 under noise | Mean −0.039 across splits, but 2 up / 3 down | Weakened: not directionally robust |
| Clipping costs performance on clean data | Mean +0.010, 3 up / 1 down / 1 flat | Withdrawn as a general claim |
| Imputation helps missingness | 5/5 splits positive, +0.065 mean | Confirmed |
| Accuracy hides the damage | Accuracy 0.966–0.981 vs F1 0.294–0.614 | Confirmed |
| Recall deteriorates because of data quality | Much of it is the 0.5 operating point | Qualified |

The V1 figures and tables are unchanged. The corrections apply to interpretation, and the
report distinguishes the two rounds throughout.

## 22. Reproducibility of V2

The V2 suite records, before execution, the source commit, working-tree state, Python and
platform, package versions, dataset checksum, split seeds, corruption seeds, model
configuration and threshold procedure in `results/v2/run_metadata.json`. The recorded commit
is the code that was run; result files created after that commit are not part of it, which
avoids circular metadata.

Running the suite twice produced identical metrics. The comparison script checks every
numeric column of every result table except training times, and the worst absolute difference
is reported in the final report.
