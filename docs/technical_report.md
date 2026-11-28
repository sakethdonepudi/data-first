# From Data Cleaning to Machine Learning: An Experimental Study of Data Quality and Predictive Performance

*DATAFIRST — an independent study. Prepared November 2026.*

---

## Abstract

Does basic data cleansing improve a model's predictive performance when its training
data is damaged? This study answers the question with a controlled experiment on the
AI4I 2020 predictive maintenance dataset (10,000 synthetic industrial records, 3.39%
machine failures). A single Random Forest configuration was trained under three
conditions, all evaluated once on the same untouched 2,000-record test set: clean
training data (A), training data corrupted with missing values or measurement noise (B),
and the same corrupted data after median imputation and IQR clipping (C). Each corruption
condition was repeated with five seeds. Missingness and noise both reduced performance,
with F1 falling from 0.614 to 0.359 at 20% missing cells and to 0.350 at 20% noise.
Median imputation recovered part of the loss from missingness, raising F1 from 0.359 to
0.400 at the highest rate. IQR clipping did not recover loss from measurement noise: F1
fell from 0.350 to 0.294 at 20% noise, and the same clipping applied to clean data also
reduced F1 slightly (0.614 to 0.600). The honest conclusion is that cleaning is not one
action with one effect. A treatment helps when it matches the shape of the damage.
General-purpose cleaning can remove signal while appearing to be good practice.

**Keywords:** data quality, data cleaning, missing values, measurement error, random
forest, class imbalance, reproducibility

---

## 1. Introduction

My work has involved industrial databases, data processing and data cleansing. In that
setting, a surprisingly large share of effort goes into deciding whether a value can be
trusted: is this sensor reading an outlier or an event, is this blank a failure of the
instrument or a genuine absence. The stakes are practical. A model built on data that was
never interrogated can be confidently wrong.

That experience produced a specific question rather than a general interest in machine
learning: if the training data becomes less reliable, what happens to a model's
predictions, and does basic cleaning recover what was lost?

This report describes a small, fully reproducible experiment built to ask that question
in a setting where the damage can be measured exactly. It is an introductory independent
investigation. It does not claim novelty, faculty supervision or publication, and it
reports a negative result alongside a positive one.

## 2. Research question

**Can basic data cleansing improve the predictive performance of a machine learning model
when its training data contains missing values and measurement errors?**

Secondary questions:

1. How does missing data affect predictive performance?
2. How does measurement noise affect predictive performance?
3. Can simple preprocessing recover lost performance?
4. Does the severity of corruption influence reliability?
5. Why can accuracy alone be misleading when predicting rare events?

Scope: one dataset, one model family, two corruption mechanisms at three levels each,
one combined condition, five corruption seeds, one fixed split.

## 3. Related work

Alam and Shehu (2022) study how the size, quality and composition of a training set affect
a generative model's ability to learn protein tertiary structure. Working with three
non-redundant views of the Protein Data Bank that differ in X-ray resolution (2.0, 2.5 and
3.0 Å), and five training-set compositions built from fragment lengths of 64, 72 and 90
residues, they show that lower-quality training structures degrade the model's ability to
reproduce long-range contacts, while short-range contacts are largely unaffected. More
data of lower quality does not compensate: the lowest-resolution input produces the worst
long-range results despite containing the most structures.

Three ideas transfer to this study: data quality can be an experimental variable rather
than a background assumption; effects can be metric-specific; and variation across runs
must be reported rather than a single number. The domains, models and evaluation targets
are entirely different, and DATAFIRST is not a reproduction of that work.

Wider literature supports the framing. Sambasivan et al. (2021) document "data cascades"
in high-stakes AI, where unresolved data problems compound into system failures long
after deployment. Jadhav et al. (2019) find that simple imputation is a reasonable
baseline whose elaborate alternatives do not automatically justify their complexity.
Little and Rubin (2019) distinguish missingness mechanisms, which matters because this
study's corruption is MCAR by construction while real sensor loss often is not. Saito and
Rehmsmeier (2015) show that precision-recall curves are more informative than ROC curves
on imbalanced data, which is why average precision is reported here.

## 4. Dataset

AI4I 2020 Predictive Maintenance Dataset (Matzka, 2020), UCI Machine Learning Repository,
DOI 10.24432/C5HS5C, CC BY 4.0. 10,000 synthetic records of a milling process with 14
columns.

| Property | Value |
|---|---|
| Rows × columns | 10,000 × 14 |
| Missing values in published file | 0 |
| Duplicate rows | 0 |
| Target | `Machine failure`: 339 positives (3.39%) |
| Numeric features used | air temperature, process temperature, rotational speed, torque, tool wear |
| Categorical feature used | product type (L 6,000, M 2,997, H 1,003) |
| Excluded | `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF` |

Two empirical observations shaped the analysis. First, the five failure-mode flags
reconstruct the target in 9,973 of 10,000 records, but disagree in 27: 18 have `RNF`
flagged with no failure label, and 9 are labelled failures with no flag. They are excluded
regardless, because they exist only after the event they would predict. Second, the
features are physically coupled: the air-to-process temperature gap averages 10.00 K with
SD 1.00 K, and rotational speed correlates with torque at r = −0.88, the signature of
roughly constant power. Corruption that ignores these relationships is therefore not fully
realistic.

A full data dictionary is in `docs/data_dictionary.md`.

Figure: class distribution.

![Class distribution](../results/v1/figures/fig01_class_distribution.png)

## 5. Methodology

### 5.1 Design

A single stratified split (8,000 train, 271 failures; 2,000 test, 68 failures) was
created once, persisted as row indices, and reused by every run. A single Random Forest
configuration (300 trees, `balanced_subsample`, seed 42, threshold 0.5) was used
throughout, with no tuning. All preprocessing that learns from data was fitted on training
data only.

| Condition | Training data |
|---|---|
| A | Original features |
| B | Corrupted features, no remediation |
| C | Same corrupted features, median imputation + IQR clipping |

### 5.2 Corruption

**Missing values.** Rates of 5%, 10% and 20% of numeric training cells (2,000, 4,000 and
8,000 of 40,000 cells), sampled independently and reproducibly. Because cells are sampled
rather than rows, 10% of cells affects about one third of rows; both quantities are
recorded per run.

**Measurement noise.** Gaussian error added to every numeric cell, with σ = 5%, 10% or
20% of that feature's standard deviation in the clean training data. Values are floored at
zero. The level is a magnitude, not a proportion of cells.

**Combined.** 10% missing cells plus 10% noise, noise first.

Each condition was repeated with corruption seeds 101–105. The model seed and split stayed
fixed, so variation reflects the random pattern of damage only.

### 5.3 Remediation

Median imputation and IQR clipping to `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`, fitted on the
corrupted training set of that run. No original values were used to restore damaged
records, and no rows were dropped. The test set was not transformed, so A, B and C are
scored on identical inputs.

### 5.4 Evaluation

Accuracy, precision, recall, F1, ROC-AUC, average precision (step-wise) and the confusion
matrix, all at threshold 0.5 on the same 2,000 test records. Recovery is
`(C − B) / (A − B)`, undefined when corruption caused no loss.

## 6. Results

Mean over five corruption seeds except Experiment A, which is deterministic.

| Condition | n | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---|---|---|---|---|---|---|
| A · original | 1 | 0.9805 | 0.9394 | 0.4559 | 0.6139 | 0.9657 | 0.7803 |
| A + clipping (diagnostic) | 1 | 0.9800 | 0.9375 | 0.4412 | 0.6000 | 0.9690 | 0.7777 |
| B · missing 5% | 5 | 0.9784 | 0.8875 | 0.4176 | 0.5673 | 0.9631 | 0.7574 |
| B · missing 10% | 5 | 0.9765 | 0.9202 | 0.3382 | 0.4945 | 0.9631 | 0.7492 |
| B · missing 20% | 5 | 0.9726 | 0.8831 | 0.2265 | 0.3594 | 0.9629 | 0.6970 |
| C · missing 5% | 5 | 0.9783 | 0.8857 | 0.4147 | 0.5646 | 0.9639 | 0.7540 |
| C · missing 10% | 5 | 0.9770 | 0.8925 | 0.3676 | 0.5204 | 0.9632 | 0.7396 |
| C · missing 20% | 5 | 0.9732 | 0.8372 | 0.2647 | 0.4001 | 0.9604 | 0.6938 |
| B · noise 5% | 5 | 0.9786 | 0.9150 | 0.4088 | 0.5643 | 0.9645 | 0.7627 |
| B · noise 10% | 5 | 0.9761 | 0.9060 | 0.3324 | 0.4856 | 0.9670 | 0.7488 |
| B · noise 20% | 5 | 0.9725 | 0.8944 | 0.2176 | 0.3499 | 0.9563 | 0.6471 |
| C · noise 5% | 5 | 0.9778 | 0.9002 | 0.3912 | 0.5445 | 0.9671 | 0.7556 |
| C · noise 10% | 5 | 0.9752 | 0.8979 | 0.3059 | 0.4559 | 0.9659 | 0.7387 |
| C · noise 20% | 5 | 0.9712 | 0.8810 | 0.1765 | 0.2939 | 0.9583 | 0.6297 |
| B · combined 10% | 5 | 0.9737 | 0.9201 | 0.2500 | 0.3919 | 0.9632 | 0.7267 |
| C · combined 10% | 5 | 0.9740 | 0.8931 | 0.2676 | 0.4114 | 0.9643 | 0.7003 |

Standard deviation of F1 across seeds: 0.019–0.042 for B conditions and 0.020–0.054 for C
conditions, so differences of a few thousandths are within seed-to-seed variation.

### 6.1 What the reference model does

F1 is 0.614 while recall is only 0.456, at precision 0.939. The model is conservative: it
raises few alarms but is usually right when it does. ROC-AUC (0.966) is much higher than
F1, which means the model ranks failures well and the fixed 0.5 threshold, not the
ranking, is producing few alarms. Average precision (0.780) is the threshold-free summary
that best reflects this.

A model that always predicts "no failure" scores 0.966 accuracy with zero recall,
illustrating why accuracy is not a useful verdict here.

![Reference confusion matrix](../results/v1/figures/fig05_reference_confusion_matrix.png)

### 6.2 Corruption reduces performance

F1 falls monotonically with both mechanisms:

| Level | Missing | Noise |
|---|---|---|
| 5% | 0.567 | 0.564 |
| 10% | 0.495 | 0.486 |
| 20% | 0.359 | 0.350 |

The pattern is nearly identical for the two mechanisms at the same nominal level, but the
nominal levels mean different things: 20% missing removes 8,000 cells, while 20% noise
perturbs all 40,000. Recall degrades more sharply than precision, so the models become
quieter as data gets worse rather than noisier.

![F1 across missingness levels](../results/v1/figures/fig07_missingness.png)

![F1 across noise levels](../results/v1/figures/fig08_noise.png)

### 6.3 Imputation helps when values are missing

At 20% missing cells, remediation raises F1 from 0.359 to 0.400 and recall from 0.227 to
0.265. At 10%, F1 moves from 0.495 to 0.520. At 5% the change is slightly negative
(−0.003) and inside the seed spread: there is little damage to repair.

Recovery is partial. Of the 0.255 F1 lost at 20% missingness, imputation recovers about
0.041, roughly 16%. A missing cell is gone; the median is a plausible constant, not the
lost value.

### 6.4 Clipping does not help under noise, and costs something everywhere

Under measurement noise, remediation makes F1 worse at every level, and increasingly so:

| Noise level | B F1 | C F1 | Change |
|---|---|---|---|
| 5% | 0.564 | 0.545 | −0.020 |
| 10% | 0.486 | 0.456 | −0.030 |
| 20% | 0.350 | 0.294 | −0.056 |

Across the 15 noise pairs, 13 move in the negative direction. The mechanism is not that
clipping removes many values: with 1.5×IQR bounds roughly ±2.7 standard deviations from
the mean, only about 300–390 of 40,000 cells are clipped. It is that the clipped cells sit
in the tails where failure precursors live, and removing them costs more than the modest
noise removal gains.

The diagnostic supports this. Applying the same pipeline to *clean* training data clips
387 values and lowers F1 from 0.614 to 0.600, with recall falling from 0.456 to 0.441. The
treatment has a cost even when there is nothing to repair.

![Recovery comparison](../results/v1/figures/fig10_recovery.png)

![Clipping diagnostic](../results/v1/figures/fig11_clipping_diagnostic.png)

### 6.5 Combined corruption

At 10% missing plus 10% noise, remediation raises F1 from 0.392 to 0.411 and recall from
0.250 to 0.268, while average precision falls from 0.727 to 0.700. The combined condition
behaves like a mixture: imputation helps where cells are missing, clipping hurts where
noise dominates, and the two effects partly cancel in F1 while diverging in ranking
quality. With one level and five seeds, this is a descriptive observation, not a
decomposition.

### 6.6 Variation across seeds

Within any level, F1 across the five corruption seeds spreads by about 0.02–0.05. That is
larger than several of the differences discussed above, which is exactly why the study
reports means with standard deviations and avoids significance claims.

![Variation across seeds](../results/v1/figures/fig09_repetition_variability.png)

## 7. Discussion

The study's answer to its research question is qualified. Cleaning *can* improve
predictive performance, but only when the treatment matches the damage. Median imputation
recovers part of the loss from missing values because it puts a plausible value where
there was none. IQR clipping does not recover loss from measurement noise because noise
does not produce a small number of extreme outliers; it shifts every value slightly, and
clipping addresses the wrong shape of problem. Meanwhile clipping removes the tail values
that carry much of the failure signal, so it has a cost even on clean data.

This is not a reason to abandon cleaning. It is a reason to stop treating "cleaning" as a
single step with a known sign. In practice, an analyst should ask what kind of damage a
particular dataset contains before choosing a treatment, and should verify the treatment
on held-out data rather than assuming it helps.

Three further observations are worth keeping:

1. **Recall degrades faster than precision.** Damaged training data makes the model more
   conservative, which in maintenance means missing failures rather than raising false
   alarms. The metric that matters most is also the one that suffers most.
2. **Imputation is a bound, not a repair.** It recovered roughly 16% of the lost F1 at the
   highest missing rate. No imputation method can recover information that was never
   recorded, and this baseline makes the ceiling visible.
3. **Accuracy barely moves.** Accuracy varies between 0.971 and 0.981 across conditions
   whose F1 ranges from 0.294 to 0.614. Anyone reading only accuracy would conclude that
   data quality hardly matters.

## 8. Limitations

- **Synthetic data.** AI4I is generated; relationships are cleaner and more regular than
  in real plant data.
- **Simulated corruption.** Missingness is MCAR by construction. Real sensor loss is often
  MAR or MNAR, and median imputation is biased under MNAR.
- **Independent noise.** Noise added per feature creates physically inconsistent records:
  the temperature gap and the power relationship are broken. A coupled noise model would
  be more realistic and was not attempted.
- **One model, one split.** A different model family or a different split may respond
  differently. Split-to-split variation is not measured.
- **Small test set.** 68 failures mean metrics move in ~1.5 point steps; small differences
  are coarse.
- **Basic cleaning only.** k-NN or iterative imputation might recover more; that is future
  work, not a claim made here.
- **Test set not transformed.** In deployment the pipeline would also apply at inference.
  Mixing that into the comparison would confound training-data effects with input-pipeline
  effects, so it is left as a separate question.
- **No causal claim.** The experiment shows that an intervention on training data changes
  test performance under these conditions. It does not establish a causal law about data
  quality in general.

## 9. Future work

Several questions need more than this study can currently support:

- Separating split variation from corruption variation with repeated splits or grouped
  cross-validation, and estimating intervals rather than describing spread.
- Comparing imputation strategies (median, k-NN, iterative) under the same protocol.
- A coupled noise model that preserves the temperature gap and speed–torque relationship.
- Applying measurement error at test time as well, to represent deployment.
- Structured missingness (whole sensors, whole shifts, values missing when extreme) to move
  towards MAR/MNAR.
- A second model family to test whether the negative clipping result is model-specific.
- Cost-sensitive evaluation, where a missed failure and a false alarm have explicit
  monetary weights.

## 10. References

1. Alam, F. F., & Shehu, A. (2022). Data Size and Quality Matter: Generating
   Physically-Realistic Distance Maps of Protein Tertiary Structures. *Biomolecules*,
   12(7), 908. https://doi.org/10.3390/biom12070908
2. Sambasivan, N., Kapania, S., Highfill, H., Akrong, D., Paritosh, P., & Aroyo, L.
   (2021). "Everyone wants to do the model work, not the data work": Data Cascades in
   High-Stakes AI. *CHI 2021*. https://doi.org/10.1145/3411764.3445518
3. Jadhav, A., Pramod, D., & Ramanathan, K. (2019). Comparison of Performance of Data
   Imputation Methods for Numeric Dataset. *Applied Artificial Intelligence*, 33(10),
   879–897. https://doi.org/10.1080/08839514.2019.1637138
4. Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data*
   (3rd ed.). Wiley.
5. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than
   the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*,
   10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
6. Matzka, S. (2020). Explainable Artificial Intelligence for Predictive Maintenance
   Applications. *2020 Third International Conference on Artificial Intelligence for
   Industries (AI4I)*, 89–93. https://doi.org/10.1109/AI4I49448.2020.00023
7. Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning
   Repository. https://doi.org/10.24432/C5HS5C
8. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of
   Machine Learning Research*, 12, 2825–2830.

## Appendix: reproducibility

```
python -m src.check_environment
python -m src.run_experiments          # full suite, ~4 minutes
python -m unittest discover -s tests -t .
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

Running the suite twice produced identical metrics (maximum absolute difference 0.0). All
figures and tables in this report are generated from `results/`, not transcribed by hand.
The analysis was implemented with AI assistance; the author's own study of the methods
follows in the learning phase.
