# V1 Methodology Audit

An independent review of the V1 implementation, performed before the V2 experiments.
Every item below was checked against the code and the data, not against the report's
description of the code.

---

## 1. Dataset acquisition and provenance

| Check | Result |
|---|---|
| Official source | UCI dataset 601, archive URL in `src/config.py` |
| DOI | 10.24432/C5HS5C, matches the UCI page |
| License | CC BY 4.0, stated in README and LICENSE |
| Checksum | `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`, verified on load |
| Columns / rows | 14 / 10,000, matching the published file |
| Header encoding | UTF-8 BOM present; read with `utf-8-sig`; first column is `UDI`, not `\ufeffUDI` |
| Raw file immutability | Never written to after download |

**Finding:** no issue. The checksum was recomputed from the committed download procedure and
matches the value recorded at acquisition.

**Note on attribution:** the dataset page requires credit under CC BY 4.0. Attribution is
present in the README, `data/README.md` and the LICENSE file. No dataset file is
redistributed.

## 2. Feature selection and leakage

Reviewed in `src/data_loader.py::make_features` and `src/config.py`.

| Check | Result |
|---|---|
| Target excluded from inputs | Yes; `Machine failure` never enters X |
| Identifiers excluded | `UDI`, `Product ID` |
| Failure-mode flags excluded | `TWF`, `HDF`, `PWF`, `OSF`, `RNF` |
| Model input columns | 5 numeric + 3 one-hot `Type` = 8 |
| Assertion coverage | `tests/test_data.py` checks every exclusion |

**Finding:** no leakage. The one thing worth stating explicitly, because it looks like a
contradiction: the failure-mode flags are excluded even though they do not perfectly
reconstruct the target. Exclusion follows from when the variable exists (at or after the
failure), not from how well it predicts.

## 3. Verification of the 27 disagreements

Recomputed directly from `data/raw/ai4i2020.csv`:

```
rows where any failure-mode flag is 1 : 348
rows where Machine failure is 1       : 339
agree                                 : 9,973
disagree                              : 27
```

The 27 disagreements are not one category:

| Pattern | Count |
|---|---|
| `RNF` = 1 and target = 0 | 18 |
| target = 1 and all five flags = 0 | 9 |

**Implication.** The published description states that the target is set when any failure
mode is true. In 27 records it is not. This does not affect feature selection (the flags are
excluded either way), but it does mean the dataset contains internal inconsistency that the
description does not mention. We record the counts and do not speculate about the cause: the
data documentation does not explain it, and no file in the release provides a per-record
rationale. Reporting a cause would be invention.

## 4. Duplicate observations

Checked at three levels, because "duplicate row" means different things depending on which
columns are included:

| Check | Columns used | Duplicates |
|---|---|---|
| Full record | all 14 inc. identifiers | 0 |
| Measurements plus flags | everything except `UDI`, `Product ID` | 0 |
| Legitimate model features only | 5 numeric + `Type` | 0 |
| Features plus target | model features + `Machine failure` | 0 |

The first check is nearly vacuous because `UDI` is unique. The third is the one that matters
for modelling: no two records share the same eight model inputs. There is therefore no risk
of the same input appearing in train and test with different labels.

## 5. Train-test splitting

| Check | Result |
|---|---|
| Method | `train_test_split`, `stratify=y` |
| Size | 8,000 / 2,000 |
| Random state | 42, recorded |
| Persistence | Row indices in `data/processed/split_indices.npz` |
| Reuse | Every V1 condition loads the same indices |
| Overlap | None; asserted by tests |
| Label alignment | Asserted by tests |
| Test-set isolation | Corruption and cleaning never receive test rows |

**Finding:** the split logic is correct. One limitation, not an error: a single split cannot
separate split-to-split variation from condition effects. V2 addresses this with five
additional splits.

## 6. Model configuration

| Check | Result |
|---|---|
| Estimator | `RandomForestClassifier` |
| Trees | 300 |
| Depth | unlimited |
| `min_samples_leaf` | 1 |
| Class weight | `balanced_subsample` |
| `n_jobs` | −1 |
| Seed | 42 in every condition |
| Threshold | 0.5 in every condition |
| Tuning | none performed |

**Finding:** the configuration is identical across conditions, verified by asserting a single
unique `hyperparameters` value in the results table.

**Critique:** `balanced_subsample` is a modelling choice that raises recall and lowers
precision. It was not justified against an unweighted baseline in V1. V2 does not change it,
because changing the model would break comparability with V1, but the majority-class baseline
and the threshold analysis make the consequences visible. This is recorded as a limitation,
not corrected silently.

## 7. Corruption generation

| Check | Result |
|---|---|
| Missingness unit | Fraction of numeric **cells** |
| Rates | 5%, 10%, 20% → 2,000 / 4,000 / 8,000 of 40,000 cells |
| Sampling | Without replacement, independent across cells |
| Reproducibility | `SeedSequence(seed).spawn(2)`, one stream per mechanism |
| Target modification | None; corruption only accepts features |
| Noise definition | Gaussian, σ = level × feature SD from clean training data |
| Noise floor | 0, because all measurements are non-negative |
| Noise coupling | Independent per feature |

**Finding:** implementation matches the documented definitions, and the tests check the exact
cell counts.

**Critique:** independent noise breaks two physical relationships. V1 measured the
consequence in notebook 03 and reported it as a limitation; V2 adds a coupled mechanism to
test whether the conclusion depends on that artefact.

**Terminology risk:** V1 compares "20% missing" with "20% noise" in tables. They are not the
same amount of damage. Both the report and README state this, but the parallel labelling can
still invite a false equivalence. V2 keeps the parallel levels for design symmetry and makes
the distinction explicit in every table caption.

## 8. Missing-value handling in the corrupted condition

V1 trains Experiment B on NaN directly, relying on scikit-learn's native support for missing
values in tree ensembles (documented in the user guide, section 1.11.5). Verified on the
installed version (1.9.1) with a direct fit.

**Finding:** correct, and it is what keeps B and C distinct. If the model could not accept
NaN, B would have needed an implicit fallback, and the comparison would have been confounded.

## 9. Imputation and clipping

| Check | Result |
|---|---|
| Imputation | Median per numeric column |
| Fitting data | Corrupted training only |
| Outlier rule | `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]` per column |
| Treatment | Clip, do not drop |
| Row count | Preserved |
| Test-set transformation | None, by design |
| Original-value access | None; medians from corrupted data differ from clean medians |

**Finding:** no test-set leakage and no restoration from clean values. The test asserts the
medians differ, which is the available evidence that corrupted data was used.

**Critique:** the pipeline is applied as a single treatment in V1, so the individual
contributions of imputation and clipping cannot be separated from the B/C contrast. V2's
ablation fixes this. V1's own clipping diagnostic (clean data clipped) was a partial
substitute and is retained.

**Observation:** with a 1.5×IQR fence on near-normal features, only about 1% of values are
clipped. A performance change of a few F1 points from so few cells deserves scrutiny, which
the V2 ablation and the per-seed counts provide.

## 10. Categorical encoding

`Type` becomes three 0/1 columns, with the vocabulary learned from training data. Unknown
levels encode as all zeros rather than raising. Encoding is applied identically in A, B and C.

**Finding:** correct and structurally identical across conditions, so it cannot explain any
difference between them.

## 11. Metrics and thresholds

| Check | Result |
|---|---|
| Accuracy | correct |
| Precision / recall / F1 | correct, `zero_division=0` |
| ROC-AUC | correct; constant scores use the 0.5 convention when both classes are present |
| Average precision | `average_precision_score`, step interpolation |
| Confusion matrix | correct; sums checked |
| Threshold | 0.5 fixed in all runs |
| Averaging | binary only; no macro/weighted F1 |

**Finding:** metric implementations are correct. The reported F1 is the F1 of the positive
(failure) class, not a macro average, and the report says so.

**Critique 1:** the fixed 0.5 threshold is right for a controlled comparison but means recall
partly reflects the threshold. V2 adds a training-only threshold selection.

**Critique 2:** percentage changes of F1 in V1 (for example "recovered 16%") are ratios of
metric points, not percentages of the baseline. They are labelled as ratios; V2 reports
percentage points wherever the unit matters.

## 12. Reproducibility

| Check | Result |
|---|---|
| Seeds recorded | split 42, model 42, corruption 101–105 |
| Environment pinned | Python 3.11.9 and six packages |
| Dataset checksum | recorded and verified |
| Rerun agreement | identical metrics, difference 0.0 |
| Metadata commit | records the commit checked out at run time (pre-commit), documented as such |

**Finding:** reproducible. The metadata's `git_commit` refers to the state before the result
files were committed, which is accurate rather than stale. V2 records its source commit
before execution for the same reason and states it explicitly.

## 13. Summary of corrections and non-corrections

| Item | Verdict | Action |
|---|---|---|
| Feature leakage | None found | — |
| Split logic | Correct | — |
| Metric formulas | Correct | — |
| Corruption definitions | Correct, physically unrealistic | V2 coupled-noise comparison |
| B/C contrast confounds two treatments | Valid critique | V2 ablation |
| Single split | Valid limitation | V2 multi-split |
| Fixed threshold | Valid limitation | V2 threshold analysis |
| No majority baseline | Gap | V2 adds it |
| No confirmation that figures match results | Checked by hand | V2 automated figure existence checks |
| Figure title "clipping removes signal" | Overinterpretation | Corrected before V1 was frozen |
| Failure-mode disagreement cause | Unknown | Reported, not explained |
| Dataset description's 50/30/20 `Type` split | Contradicted by data (60/30/10) | Reported |

No V1 result was found to be wrong. The issues found are limitations of design and
interpretation, and each is addressed or explicitly retained in V2.
