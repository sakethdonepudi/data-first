# V2 Hypotheses and Pre-registered Analysis Plan

Written and committed before the V2 experiments were executed. The purpose is to prevent
the analysis from being shaped after seeing results.

V1 findings are exploratory: one split, five corruption seeds. V2 tests whether they are
robust and tries to attribute them to specific preprocessing steps.

---

## Fixed settings for V2

| Item | Value |
|---|---|
| Dataset | AI4I 2020, SHA-256 `dc6630cd…bc8a8e` |
| Model | Random Forest, 300 trees, `balanced_subsample`, seed 42 |
| Split | Stratified 80/20 |
| Additional split seeds | **2024, 2025, 2026, 2027, 2028** |
| Corruption seeds (multi-split) | **101, 102** |
| Corruption seeds (ablation, threshold, physics) | **101–105** |
| Severe corruption level | 20% of cells missing; noise σ = 20% of feature SD |
| Decision threshold | 0.50 unless a training-only procedure selects otherwise |
| Bootstrap | 10,000 resamples, seed 42, percentile interval |

These values were chosen for runtime and comparability, not after inspecting results.

---

## Hypotheses

### H1 — Accuracy illusion

**Claim:** accuracy is insensitive to the data-quality interventions, while recall and F1
are not.

**Measured as:** the range of accuracy across A, corrupted and remediated conditions
compared with the range of recall and F1. Also the accuracy gap between the
majority-class baseline and the reference model.

**Predicted direction:** accuracy range across conditions < 0.02; recall range > 0.20.

**Would not support the hypothesis if:** accuracy moves by more than 0.02 while recall moves by less than 0.10.

### H2 — Split robustness

**Claim:** V1's directional findings do not depend on the particular split.

**Measured as:** for each of five new splits, the sign of
`F1(C_impute) − F1(B_missing)` and `F1(C_clip) − F1(B_noise)`.

**Predicted direction:** imputation helps in at least 4 of 5 splits; clipping hurts in at
least 4 of 5 splits.

**Would not support the hypothesis if:** either mechanism changes sign in 2 or more splits.

### H3 — Mechanism dependence of remediation

**Claim:** the effect of remediation depends on the corruption mechanism.

**Measured as:** the mean matched difference for imputation under missingness versus
clipping under noise, in the same experiment.

**Predicted direction:** imputation difference > 0; clipping difference < 0.

**Would not support the hypothesis if:** both differences have the same sign, or either is indistinguishable from
zero across splits.

### H4 — Generic preprocessing can remove useful information

**Claim:** clipping applied to clean training data lowers performance, independently of
corruption.

**Measured as:** `F1(A + clip) − F1(A)` on the original split and on each new split.

**Predicted direction:** negative in at least 3 of 6 splits.

**Would not support the hypothesis if:** the difference is positive or zero in most splits.

### H5 — Ablation attribution

**Claim:** under missingness, the gain comes from imputation rather than clipping; under
noise, any loss comes from clipping rather than imputation.

**Measured as:** a 2×2 design of imputation on/off and clipping on/off, on identical
corrupted datasets.

**Predicted direction:**
- missingness: impute-on arms > impute-off arms;
- noise: clip-on arms ≤ clip-off arms, and imputation on/off is identical because there
  are no missing cells.

**Would not support the hypothesis if:** clipping contributes more than imputation under missingness, or
imputation changes results under noise.

### H6 — Threshold dependence

**Claim:** the deterioration in failure detection is partly a threshold effect, and a
training-only threshold improves recall at a precision cost.

**Measured as:** recall and F1 at the default 0.5 threshold versus a threshold selected by
5-fold cross-validation on training data only.

**Predicted direction:** the selected threshold is below 0.5 for most conditions; recall
and F1 rise; precision falls.

**Would not support the hypothesis if:** the selected threshold does not change recall meaningfully (< 0.02) or if
selection is unstable across corruption seeds.

### H7 — Physical consistency

**Claim:** independent per-feature noise breaks physical relationships, and a coupled noise
mechanism that preserves them produces different results.

**Measured as:** temperature-gap standard deviation, speed–torque correlation, and the
share of records outside the documented 3,500–9,000 W band; plus test F1 under both
mechanisms at 10% noise.

**Predicted direction:** independent noise inflates the gap SD and pushes power outside the
band; coupled noise preserves both. F1 differs between mechanisms.

**Would not support the hypothesis if:** the invariants are not preserved, or F1 is identical.

### H8 — Statistical honesty

**Claim:** five corruption seeds and five splits are too few for formal inference.

**Decision:** report descriptive summaries and bootstrap intervals over the resampling unit
(seed or split), and state explicitly that overlapping splits are not independent
populations. No significance tests.

---

## Planned analyses

| Analysis | Unit of resampling | Reported |
|---|---|---|
| Majority baseline | none (one test set) | all metrics, confusion matrix, AP, ROC-AUC 0.5 by convention |
| Multi-split robustness | split (n = 5) | per-split metrics, mean, SD, range, direction counts |
| Ablation | corruption seed (n = 5) | F1 by arm, matched differences, counts of positive/negative |
| Physical consistency | none (deterministic given seed) | gap SD, correlations, ranges, power band share |
| Threshold | corruption seed (n = 5) | selected threshold, metrics at 0.5 and at selected |
| Statistics | seed or split | mean, median, SD, min, max, sign counts, bootstrap CI |

## Things this plan will not do

- No significance tests.
- No threshold selection using the test set.
- No comparison across different corruption realisations.
- No claim that the coupled noise mechanism represents real sensor behaviour.
- No redefinition of hypotheses after seeing results. If a result contradicts a hypothesis,
  it is reported as a contradiction.
