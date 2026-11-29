# DATAFIRST: When Cleaning Data Helps, and When It Hurts

### A controlled empirical study of training data quality and machine learning performance in industrial predictive maintenance

*Research title: From Data Cleaning to Machine Learning: An Experimental Study of Data Quality
and Predictive Performance. Version 2, November 2026. An independent study. Not peer reviewed,
not faculty supervised, and not a claim of scientific novelty.*

---

## Abstract

Does basic data cleansing improve a model when its training data is damaged? This study
answers with a controlled experiment on the AI4I 2020 predictive maintenance dataset
(10,000 synthetic industrial records, 3.39% machine failures). One Random Forest
configuration is trained on clean data, on corrupted data, and on the same corrupted data
after cleaning, and every model is scored on an untouched test set.

Version 1 used one stratified split. Missingness and measurement noise both reduced F1 from
0.614 to about 0.35, while accuracy stayed near 0.98. The V1 cleaning treatment, median
imputation followed by IQR clipping, recovered part of the missingness loss (F1 0.359 to 0.400
at 20% missing). Clipping did not recover the noise loss in that split (F1 0.350 to 0.294).

Version 2 tests whether those findings survive five additional splits, separates imputation
from clipping in a 2×2 ablation, and adds a majority-class baseline, a training-only
threshold analysis, a physically coupled noise mechanism, and descriptive statistics.

The imputation finding is robust: it improved F1 in all five new splits, mean +0.065, and the
ablation shows the gain comes from imputation alone. The clipping findings are not robust.
Across five new splits the effect of clipping under noise changed sign (two positive, three
negative, mean −0.039), and the apparent cost of clipping clean data did not replicate (three
positive, one negative, one zero, mean +0.010). On the original split, clipping reduced F1 in
13 of 15 matched pairs; that remains true but is split-specific.

The threshold analysis adds a further qualification: threshold-free ranking stays strong
(ROC-AUC about 0.96), and a threshold chosen without the test set raises recall from about
0.22 to 0.63–0.74 for the corrupted models, at a precision cost of about 0.28–0.32. Much of
the "detection loss" is an operating-point effect, not a ranking collapse.

The conclusion is deliberately modest. In this setting, cleaning helped when it matched the
kind of damage. Imputation is a robust partial repair for missing cells. Outlier clipping is
not a reliable repair for diffuse measurement noise, but its measured harm is smaller and less
consistent than version 1 suggested.

---

## 1. Introduction

My work has involved industrial databases, data processing and data cleansing. In that
setting, much of the effort goes into deciding whether a value can be trusted: an outlier or
an event, a blank or a genuine absence. A model built on data nobody interrogated can be
confidently wrong.

Rather than a general interest in machine learning, that experience produced a specific
question: if training data becomes less reliable, what happens to predictions, and does basic
cleaning recover what was lost?

This report describes two rounds of work. V1 was an exploratory experiment on one split. V2
checks whether the V1 conclusions survive different splits and isolates which preprocessing
step is responsible. V2 changed two of the V1 claims, and those changes are reported rather
than hidden.

## 2. Research questions and hypotheses

**Primary:** can appropriate data cleansing improve predictive performance when industrial
training data contains missing values and measurement errors?

**Secondary:**

1. Can conventional accuracy conceal deterioration in failure detection?
2. Are the observed effects consistent across different train-test splits?
3. Does remediation effectiveness depend on the type and severity of corruption?
4. Can generic preprocessing remove useful predictive information?
5. Does the classification threshold influence observed deterioration?

Hypotheses were written before the V2 experiments, with predicted directions and conditions
that would count against them, in `docs/hypotheses_v2.md`. In summary: accuracy insensitive while recall falls
(H1); imputation helps across splits (H2); classification depends on mechanism (H3); clipping
costs something on clean data (H4); ablation attributes gains to imputation and losses to
clipping (H5); a training-only threshold raises recall at a precision cost (H6); independent
noise breaks physical relationships (H7); and five seeds are too few for formal inference
(H8).

Two hypotheses were not consistently supported across the additional splits. H4 did not
replicate, and the clipping half of H2 changed sign. Those results are in Section 8.

## 3. Related work

Alam and Shehu (2022) study how the size, quality and composition of a training set affect a
generative model's ability to reproduce protein tertiary structure. They vary input quality
through X-ray resolution (2.0, 2.5 and 3.0 Å) and composition through mixtures of 64, 72 and
90-residue fragments. Lower-quality input damaged the model's ability to reproduce long-range
contacts while leaving short-range contacts largely intact, and adding more low-quality data
did not compensate.

Three ideas transfer: data quality can be an experimental variable; effects can be
metric-specific; and variation across runs must be reported. The domains, models and
evaluation targets are entirely different, and this study does not reproduce that work.

Supporting literature informs the framing. Sambasivan et al. (2021) document data cascades in
high-stakes AI. Jadhav et al. (2019) find simple imputation a reasonable baseline. Little and
Rubin (2019) distinguish missingness mechanisms, which matters because this study's corruption
is MCAR by construction. Saito and Rehmsmeier (2015) show precision-recall curves are more
informative than ROC on imbalanced data. Matzka (2020) documents the dataset and its five
failure modes.

## 4. Dataset

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, DOI
10.24432/C5HS5C, CC BY 4.0. 10,000 synthetic records of a milling process.

| Property | Value |
|---|---|
| Rows × columns | 10,000 × 14 |
| Missing values in the published file | 0 |
| Duplicate rows | 0, including with identifiers removed and with model features only |
| Target | `Machine failure`: 339 positives (3.39%) |
| Model inputs | 5 numeric features + one-hot product type (8 columns) |
| Excluded | `UDI`, `Product ID`, and five failure-mode flags |

Two empirical observations matter. First, the failure-mode flags reconstruct the target in
9,973 of 10,000 records, but disagree in 27: 18 have `RNF` flagged with no failure label, and
9 are labelled failures with no flag. They are excluded regardless, because they exist only
after the event. Second, the features are physically coupled: the air-to-process temperature
gap averages 10.00 K with SD 1.00 K, and speed correlates with torque at r = −0.88.

A full data dictionary is in `docs/data_dictionary.md`.

## 5. Experimental design

### 5.1 Fixed elements

| Element | Value |
|---|---|
| Split | Stratified 80/20 |
| V1 split seed | 42 |
| V2 additional split seeds | 2024–2028 |
| Model | Random Forest, 300 trees, `balanced_subsample` |
| Model seed | 42 in every run |
| Default threshold | 0.50 |
| Corruption seeds | 101–105 (V1); 101–102 per split (V2) |

### 5.2 Conditions

| Condition | Training data |
|---|---|
| A | Original features |
| B | Corrupted features, no remediation |
| C | Same corrupted features, cleaned |
| Ablation arms | none, impute only, clip only, both |

### 5.3 Corruption

**Missing values:** 5%, 10% or 20% of numeric training cells (2,000–8,000 of 40,000), sampled
independently. Ten percent of cells affects about a third of rows, not 10% of rows.

**Measurement noise:** Gaussian error on every numeric cell, with σ equal to 5%, 10% or 20% of
that feature's standard deviation in the clean training data. This is a magnitude, not a
proportion of cells.

**Combined:** 10% missing plus 10% noise.

**Coupled noise (V2):** shared additive error on both temperatures, preserving the 10 K gap;
speed perturbed by `level × SD(speed)` with torque rescaled to hold power exactly; tool wear
independent. Magnitudes are matched to the independent mechanism and the residual mismatch is
documented.

### 5.4 Remediation

Median imputation per numeric column, followed by IQR clipping to
`[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`. Both fitted on the corrupted training data of that run. The
test set is only structurally encoded, so A, B and C are scored on identical inputs.

### 5.5 Evaluation

Accuracy, precision, recall, F1, ROC-AUC, average precision (step-wise) and the confusion
matrix at a fixed threshold, plus a second threshold selected by five-fold cross-validation
inside training data. All metrics are binary for the failure class; no macro averaging is
used.

## 6. V1 exploratory results

Mean over five corruption seeds; A is deterministic.

| Condition | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---|---|---|---|---|---|
| A original | 0.9805 | 0.9394 | 0.4559 | 0.6139 | 0.9657 | 0.7803 |
| A + clipping | 0.9800 | 0.9375 | 0.4412 | 0.6000 | 0.9690 | 0.7777 |
| B missing 5% | 0.9784 | 0.8875 | 0.4176 | 0.5673 | 0.9631 | 0.7574 |
| B missing 10% | 0.9765 | 0.9202 | 0.3382 | 0.4945 | 0.9631 | 0.7492 |
| B missing 20% | 0.9726 | 0.8831 | 0.2265 | 0.3594 | 0.9629 | 0.6970 |
| C missing 5% | 0.9783 | 0.8857 | 0.4147 | 0.5646 | 0.9639 | 0.7540 |
| C missing 10% | 0.9770 | 0.8925 | 0.3676 | 0.5204 | 0.9632 | 0.7396 |
| C missing 20% | 0.9732 | 0.8372 | 0.2647 | 0.4001 | 0.9604 | 0.6938 |
| B noise 5% | 0.9786 | 0.9150 | 0.4088 | 0.5643 | 0.9645 | 0.7627 |
| B noise 10% | 0.9761 | 0.9060 | 0.3324 | 0.4856 | 0.9670 | 0.7488 |
| B noise 20% | 0.9725 | 0.8944 | 0.2176 | 0.3499 | 0.9563 | 0.6471 |
| C noise 5% | 0.9778 | 0.9002 | 0.3912 | 0.5445 | 0.9671 | 0.7556 |
| C noise 10% | 0.9752 | 0.8979 | 0.3059 | 0.4559 | 0.9659 | 0.7387 |
| C noise 20% | 0.9712 | 0.8810 | 0.1765 | 0.2939 | 0.9583 | 0.6297 |
| B combined 10% | 0.9737 | 0.9201 | 0.2500 | 0.3919 | 0.9632 | 0.7267 |
| C combined 10% | 0.9740 | 0.8931 | 0.2676 | 0.4114 | 0.9643 | 0.7003 |

V1 read this as: damage hurts detection; the combined treatment helps missingness; clipping
hurts noise and costs a little on clean data. Because V1 bundled imputation and clipping, its
tables cannot separate the two; V2 does that in the ablation below.

![Accuracy and recall](../results/v2/figures/v2_fig01_accuracy_illusion.png)

## 7. Majority-class baseline

The constant "no failure" predictor on the same 2,000 test rows:

| Metric | Value |
|---|---|
| Accuracy | 0.9660 |
| Precision | 0.0000 (no predicted positives; defined as 0) |
| Recall | 0.0000 |
| F1 | 0.0000 |
| ROC-AUC | 0.5000 (constant-score convention) |
| Average precision | 0.0340 (equals the positive rate) |
| Confusion matrix | 1,932 TN, 0 FP, 68 FN, 0 TP |

A model that is right 96.6% of the time and misses every failure is the reference point the
other metrics have to beat. The reference model's accuracy is 0.9805, only 1.45 points higher,
while its F1 is 0.614.

## 8. V2 robustness validation

### 8.1 Across five new splits

Each split is evaluated with two corruption seeds per corrupted condition; the split is the
resampling unit.

| Condition | Mean F1 | SD | Min | Max |
|---|---|---|---|---|
| A original | 0.5937 | 0.0735 | 0.5263 | 0.6792 |
| A + clipping | 0.6032 | 0.0641 | 0.5263 | 0.6792 |
| B missing 20% | 0.3622 | 0.0283 | 0.3335 | 0.4061 |
| C missing 20%, imputed | 0.4271 | 0.0289 | 0.3885 | 0.4492 |
| B noise 20% | 0.3613 | 0.0598 | 0.2945 | 0.4421 |
| C noise 20%, clipped | 0.3223 | 0.0180 | 0.2946 | 0.3394 |

Matched differences, one value per split:

| Comparison | Mean | Median | Range | Up / down / zero | Bootstrap 95% |
|---|---|---|---|---|---|
| Imputation under missingness | +0.0649 | +0.0610 | +0.019 to +0.113 | 5 / 0 / 0 | +0.036 to +0.094 |
| Clipping under noise | −0.0390 | −0.0465 | −0.123 to +0.027 | 2 / 3 / 0 | −0.084 to +0.005 |
| Clipping on clean data | +0.0096 | +0.0126 | −0.025 to +0.040 | 3 / 1 / 1 | −0.010 to +0.028 |

**Interpretation.** The imputation effect is consistent in sign and its interval excludes zero
across these five splits. The clipping-under-noise effect has a negative mean but changes sign,
and its interval includes zero. The clean-data clipping cost does not replicate at all. V1's
two clipping claims are therefore downgraded:

* clipping does not reliably recover noise loss, and on average in this design makes it
  slightly worse;
* the cost of clipping undamaged data is small, split-dependent, and not a general finding.

Nothing here is a significance test. Five overlapping splits of one dataset are a robustness
check, not a sample from a population.

### 8.2 Ablation

Mean F1 over five corruption seeds, on identical corrupted data per seed.

| Condition | None | Impute only | Clip only | Both |
|---|---|---|---|---|
| Clean control | 0.6139 | 0.6139 | 0.6000 | 0.6000 |
| 20% missing | 0.3594 | **0.4174** | 0.3470 | 0.4001 |
| 20% noise | 0.3499 | 0.3499 | 0.2939 | 0.2939 |
| Combined 10% | 0.3919 | 0.4169 | 0.3715 | 0.4114 |

This separates what V1 could not:

* Under missingness, imputation alone gains +0.058 F1, clipping alone loses −0.012, and the
  combination gains +0.041. Clipping removes part of the benefit.
* Under noise, imputation is an exact no-op, as it must be when there are no missing cells.
  Clipping alone loses −0.056.
* On clean data, clipping costs −0.014 in this split, consistently with V1, though not across
  the new splits.
* Combined corruption shows the additive pattern: imputation helps, clipping hurts, and F1
  nets slightly positive while ranking quality falls.

![Ablation](../results/v2/figures/v2_fig07_ablation.png)

## 9. Threshold analysis

V1 evaluated everything at 0.5. V2 keeps those results and adds a threshold chosen by
five-fold cross-validation inside the training data (no test rows used).

| Condition | Selected threshold | Recall 0.5 → selected | Precision 0.5 → selected | F1 0.5 → selected |
|---|---|---|---|---|
| A original | 0.290 | 0.456 → 0.706 | 0.939 → 0.762 | 0.614 → 0.733 |
| B missing 20% | 0.218 | 0.227 → 0.703 | 0.883 → 0.577 | 0.359 → 0.631 |
| C missing 20%, imputed | 0.241 | 0.277 → 0.744 | 0.857 → 0.600 | 0.417 → 0.658 |
| B noise 20% | 0.225 | 0.218 → 0.627 | 0.894 → 0.578 | 0.350 → 0.598 |
| C noise 20%, clipped | 0.231 | 0.177 → 0.618 | 0.881 → 0.601 | 0.294 → 0.608 |

The selected threshold is consistently below 0.5, because the class-weighted forest produces
scores that are conservative near the default. At that operating point, the corrupted models
catch 62–74% of failures, close to the reference model's 71%, at a precision cost of roughly
0.28–0.32.

Two conclusions follow, both limited:

1. Much of the "deterioration in failure detection" at 0.5 is a threshold effect. Ranking
   quality, as measured by ROC-AUC and average precision, falls far less than recall at 0.5.
2. Threshold adjustment is not a free fix. It buys recall by accepting more false alarms, and
   a maintenance team may prefer the conservative operating point depending on costs.

Threshold selection uses training data only. Because several candidate thresholds are compared on the same out-of-fold predictions, the winning out-of-fold F1 can be optimistically biased as an estimate of that threshold's performance. That optimism applies to the validation estimate used for selection. The test partition is untouched and is never used in selection, so the reported test metrics are not contaminated by it. They describe the performance of this selection procedure on held-out data, not the performance of a threshold fixed in advance. Precision and recall are reported separately so the trade-off is visible.

![PR and ROC curves](../results/v2/figures/v2_fig08_pr_roc.png)

## 10. Physical consistency

AI4I's features are coupled. Independent noise breaks both relationships; a coupled mechanism
preserves them at a matched magnitude.

| Training data | Temperature gap SD (K) | corr(air, process) | Power SD (W) | Share outside 3.5–9 kW |
|---|---|---|---|---|
| Clean | 1.000 | 0.876 | 1,072 | 1.02% |
| Independent noise 20% | 1.114 | 0.843 | 1,131 | 1.73% |
| Coupled noise 20% | 1.000 | 0.880 | 1,072 | 1.02% |

At 20% noise, the independent mechanism produces power values outside the documented
failure band 70% more often than the clean data, and many of those records are not
failing machines. The coupled mechanism preserves both invariants exactly.

The sensitivity experiment (five seeds, 20% level) gives mean F1 0.415 for coupled noise and
0.350 for independent noise, with recall 0.268 versus 0.218. Coupled noise is less damaging.
Part of that difference is the mechanism and part is residual magnitude mismatch: torque is
perturbed by about 0.10 SD rather than 0.20, and process temperature by 0.27 rather than 0.20.
The comparison is comparable, not identical, and the report says so.

**Interpretation.** The absolute performance under noise depends on how physically consistent
the simulation is. That does not overturn the ablation, which is computed within one mechanism,
but it does mean the size of the noise effect should not be quoted as if the corruption were a
validated sensor model. Neither mechanism is.

![Physical consistency](../results/v2/figures/v2_fig09_physical_consistency.png)

## 11. Practical interpretation

One identified representative run (corruption seed 101, V1 split), not an average:

| Condition | Failures | Caught | Missed | False alarms | Recall | Precision |
|---|---|---|---|---|---|---|
| A original | 68 | 31 | 37 | 2 | 0.456 | 0.939 |
| B missing 20% | 68 | 17 | 51 | 3 | 0.250 | 0.850 |
| C missing 20% (impute + clip) | 68 | 22 | 46 | 5 | 0.324 | 0.815 |
| C missing 20% (impute only) | 68 | 20 | 48 | 5 | 0.294 | 0.800 |
| B noise 20% | 68 | 15 | 53 | 1 | 0.221 | 0.938 |
| C noise 20% (clip only) | 68 | 13 | 55 | 1 | 0.191 | 0.929 |

A hypothetical cost scenario, **illustrative only and not a financial claim**: $10,000 per
missed failure and $500 per false alarm gives $511,500 for B missing 20%, $462,500 for the
remediated version, and $550,500 for B noise 20%. The point is the shape of the trade-off:
missed failures dominate, so a treatment that converts false alarms into caught failures is
worth much more than one that only reduces alarms. At the selected threshold, recall rises
sharply and precision falls, which would be attractive under these weights and unattractive
under the opposite ones.

No deployment claim is made. The dataset is synthetic, the model is one forest, and the costs
are invented to make the trade-off concrete.

## 12. Discussion

Three findings survive the V2 checks.

**Imputation is a robust partial repair for missing cells.** It improved F1 in all five new
splits and in the ablation, and the effect grows with the missing rate. It cannot restore the
original values: the median is a guess, identical for every affected row in a column, and the
best result remains below the clean reference.

**Accuracy is the wrong headline metric for this problem.** Every condition, including one
that detects nothing, scores between 0.966 and 0.981. F1 over the same conditions ranges from
0.294 to 0.614. Any conclusion based on accuracy would be wrong.

**Ranking and classification are different questions.** ROC-AUC stays near 0.96 across
conditions, and a training-only threshold recovers much of the recall that the 0.5 threshold
hid. A reviewer who looked only at default-threshold recall would overstate the damage; one
who looked only at ROC-AUC would understate it.

Two V1 claims did not survive:

**Clipping under noise.** The negative mean persists, and on the original split the effect is
consistent across five seeds. But the sign changes across splits, so the claim must be weakened
to "does not reliably help, and tends to hurt slightly in this setting".

**Clipping on clean data.** V1's −0.014 F1 was one split. Across five new splits the mean is
+0.010 and three of five are positive. The general claim is withdrawn.

The V2 ablation explains why the clipping story is plausible but fragile. Clipping removes
about 1% of values, concentrated in the tails, where failure precursors live. Removing them
costs a little, but the cost depends on whether the split happens to place enough of those
records in the test set to move F1 by one or two records. With 68 test failures, that is the
resolution limit.

## 13. Limitations

1. **Synthetic data.** Cleaner relationships than real plant records.
2. **Simulated corruption.** MCAR missingness, not the structured MAR/MNAR patterns of real
   sensor loss.
3. **No validated noise model.** Independent noise is physically inconsistent; the coupled
   mechanism is internally consistent but not calibrated to any sensor. Magnitudes are
   approximately matched.
4. **One model family.** `balanced_subsample` was chosen in V1 and held fixed; no unweighted
   comparison exists, so absolute metrics depend on that choice.
5. **One dataset.** Five splits and five seeds of the same 10,000 records are repeated designs,
   not independent populations.
6. **Small test set.** 68 failures; one record moves recall by 1.5 points.
7. **Threshold selection compares candidate thresholds.** The out-of-fold F1 used for
   selection may be optimistically biased; test metrics are measured on held-out data and are
   not contaminated by selection.
8. **Test set untransformed.** Deployment would apply imputation and clipping at inference.
9. **No significance claims.** Descriptive statistics and bootstrap intervals only.
10. **Recovery ratios are unstable** when the denominator is small; raw differences are the
    primary quantity.

## 14. Future work

- Repeated splits or grouped cross-validation with enough units to estimate intervals properly.
- Imputation methods that use other features (k-NN, iterative), compared under the same
  protocol and with fold-level fitting.
- A noise model calibrated against real sensor error distributions, if such data can be
  obtained.
- Cost-sensitive threshold selection with explicit maintenance costs, rather than a hypothetical
  illustration.
- A second model family to test whether the clipping result is model-specific.
- Structured missingness, including sensor outages and missingness related to extreme values.

## 15. References

1. Alam, F. F., & Shehu, A. (2022). Data Size and Quality Matter: Generating
   Physically-Realistic Distance Maps of Protein Tertiary Structures. *Biomolecules*, 12(7),
   908. https://doi.org/10.3390/biom12070908
2. Sambasivan, N., Kapania, S., Highfill, H., Akrong, D., Paritosh, P., & Aroyo, L. (2021).
   "Everyone wants to do the model work, not the data work": Data Cascades in High-Stakes AI.
   *CHI 2021*. https://doi.org/10.1145/3411764.3445518
3. Jadhav, A., Pramod, D., & Ramanathan, K. (2019). Comparison of Performance of Data
   Imputation Methods for Numeric Dataset. *Applied Artificial Intelligence*, 33(10), 879–897.
   https://doi.org/10.1080/08839514.2019.1637138
4. Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.).
   Wiley.
5. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the
   ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3),
   e0118432. https://doi.org/10.1371/journal.pone.0118432
6. Matzka, S. (2020). Explainable Artificial Intelligence for Predictive Maintenance
   Applications. *2020 Third International Conference on Artificial Intelligence for
   Industries (AI4I)*, 89–93. https://doi.org/10.1109/AI4I49448.2020.00023
7. Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning
   Repository. https://doi.org/10.24432/C5HS5C
8. Gupta, N., Mujumdar, S., Patel, H., Masuda, S., Panwar, N., Bandyopadhyay, S., Mehta, S.,
   Guttula, S., Afzal, S., Mittal, R. S., & Munigala, V. (2021). Data Quality for Machine
   Learning Tasks. *KDD 2021 Tutorial*. https://doi.org/10.1145/3447548.3470817
9. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine
   Learning Research*, 12, 2825–2830.

## 16. Reproducibility

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
python -m src.data_loader
python -m src.run_experiments --out-dir results/repro_v1   # V1 check, does not overwrite
python -m src.run_v2                                       # V2 suite into results/v2
python -m unittest discover -s tests -t .
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

V2 records its source commit, environment, dataset checksum, split seeds, corruption seeds and
model settings in `results/v2/run_metadata.json`. A second full run produced identical metrics: the
worst absolute difference across every metric and count in every V2 table was 0.0. Training
times differed, as expected.

## Appendix: comparison with the anchor paper

| Dimension | Alam and Shehu (2022) | DATAFIRST |
|---|---|---|
| Research domain | Computational structural biology | Industrial predictive maintenance |
| Data representation | 2D distance and contact maps of protein fragments | Structured tabular records |
| Model | Convolutional VAE with spatial pyramidal pooling (β-CVAE-SPP) | Random Forest |
| Experimental intervention | Controlled input quality (X-ray resolution) and training composition | Simulated corruption and remediation |
| Evaluation | Earth mover's distance on backbone, short- and long-range contact distributions | Precision, recall, F1, ROC-AUC, average precision |
| Scope | Published academic research | Introductory independent empirical study |

Similarities: data quality treated as a variable; metric-specific effects; repeated runs with
reported variation. Differences: domain, model class, data type, evaluation target, and the
fact that this study injects damage while the paper exploits naturally varying structure
quality. No affiliation, supervision or collaboration is claimed.
