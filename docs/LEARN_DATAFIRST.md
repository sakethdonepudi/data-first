# Learn DATAFIRST

A study path through the completed project, plus fifty defence questions. Written for
someone with working Python and analytics experience who is still building statistics and
machine learning foundations.

Nothing here is marked as learned. The only test is whether you can explain a choice
without notes, to someone who has not read the project.

---

## How to use this document

1. Read the one-sentence, 30-second and 2-minute explanations at the end. If you cannot
   reproduce the 2-minute version in your own words, the rest will not stick.
2. Work through the concepts in order. Each has a one-paragraph intuition and a pointer to
   where the project uses it.
3. Attempt the fifty questions in writing before opening the answers. Wrong attempts are
   more useful than recognition.
4. Re-run the commands in `README.md` and check that you get the same numbers.
5. Do not publish the LinkedIn drafts until you can defend their claims.

## Concept path

### 1. Python, pandas and data types

A DataFrame is a table with named columns. Most analysis is selection, filtering, grouping
and missing-value handling. Types matter: an integer column cannot hold NaN without becoming
a float, and a text column cannot enter a model without encoding.

Project: `src/data_loader.py`, `notebooks/01_data_exploration.ipynb`. Note the file's
byte-order mark and the `utf-8-sig` read.

### 2. Descriptive statistics

Centre (mean, median), spread (variance, standard deviation, IQR), and shape (symmetric,
skewed, bounded). The IQR fence at 1.5×IQR sits near ±2.7 SD for a normal distribution, so it
trims about 0.7% of perfectly normal values. That is a property of the rule, not an error
rate.

Project: notebook 01, `docs/data_dictionary.md`.

### 3. Features, targets and leakage

Features are what the model sees; the target is what it predicts. Leakage is any feature
that would not exist at prediction time, or that encodes the answer. Here, five
failure-mode flags are recorded because a failure happened, so they cannot be inputs even
though they only reconstruct the target in 9,973 of 10,000 rows.

Project: `src/config.py::DROP_COLUMNS`, `tests/test_data.py`.

### 4. Train-test splitting

Fit on training data, judge on held-out data. Stratification preserves the class proportion.
A persisted split, stored as row indices, makes "the same rows" checkable rather than
assumed.

Project: `src/data_loader.py::create_split`, `data/processed/split_indices*.npz`.

### 5. Classification and the Random Forest

A decision tree splits on the feature and threshold that most reduce impurity, usually Gini:

```
Gini(node) = 1 − Σ pₖ²
```

A forest averages many trees, each on a bootstrap sample and a random feature subset.
Averaging decorrelated trees reduces variance. `balanced_subsample` reweights classes inside
each bootstrap sample so the 3.4% positive class is not ignored.

Project: `src/evaluation.py::build_model`, `src/config.py::RF_PARAMS`.

### 6. Missing data and measurement noise

Missing data is an absent value. Its mechanism matters: MCAR (independent of everything),
MAR (explainable by observed variables), MNAR (depends on the missing value itself). This
project injects MCAR missingness by construction.

Measurement noise is a wrong but present value. It has a magnitude, not a proportion of
cells. Independent per-feature noise also breaks physical relationships, which V2 measures.

Project: `src/corruption.py`, `notebooks/03_data_corruption.ipynb`.

### 7. Imputation and clipping

Imputation replaces a missing value with an estimate. It is a guess, not a recovery.
Clipping caps extreme values at a boundary. Both learn parameters, so both must be fitted on
training data only.

Project: `src/preprocessing.py::CleaningPipeline`, `notebooks/04_data_cleaning.ipynb`.

### 8. Imbalance and the confusion matrix

With 3.39% positives, accuracy is dominated by the majority class. The confusion matrix
separates the two error types: missed failures (false negatives) and false alarms (false
positives).

Project: `src/baselines.py`, notebook 02.

### 9. Precision, recall, F1, ROC-AUC, average precision

Precision: of the alarms raised, how many were real. Recall: of the real failures, how many
were caught. F1: their harmonic mean. ROC-AUC: ranking quality across thresholds, often
optimistic under imbalance. Average precision: step-wise area under the precision-recall
curve, focused on the rare class.

Project: `src/evaluation.py`, `docs/technical_report.md`.

### 10. Thresholds

A model outputs scores; a threshold turns scores into labels. Ranking quality and
classification performance are different things. This project keeps 0.5 for the controlled
comparison and adds a training-only cross-validated threshold as a separate analysis.

Project: `src/thresholds.py`.

### 11. Repeated experiments and matched comparisons

Repeat the same condition with several seeds and compare only matched pairs: the same
corrupted rows, cleaned and uncleaned. Never compare different corruption realisations and
attribute the difference to the treatment.

Project: `src/ablation.py`, `src/robustness.py`.

### 12. Statistical honesty

Five seeds are not five populations. Report mean, median, spread, range, and the count of
positive and negative differences. Bootstrap intervals over the unit that was actually
varied are descriptive, not significance tests.

Project: `src/statistics.py`.

### 13. Research integrity

State what the design can establish. Distinguish observation from interpretation. Report
negative results. Do not claim supervision, collaboration or novelty. Keep private
assessment material out of public files.

Project: `docs/methodology.md`, `docs/publication_checklist.md`.

### 14. Reading the literature

Read a paper as an argument: question, data, method, result, caveat. The anchor paper varies
training-set quality, size and composition for a generative protein model, and finds effects
that depend on the metric. The transfer to this project is methodological only.

Project: `references/literature_review.md`.

---

## Fifty defence questions

### Beginner

1. What is the target variable and what share of records are positive?
2. How many rows are in the training and test sets?
3. Name the five numeric model inputs.
4. Why are `UDI` and `Product ID` excluded?
5. What is a false negative here, and why is it costly?
6. What does stratified splitting preserve?
7. What is a random seed and why is it recorded?
8. What does NaN mean and how does the forest use it in Experiment B?
9. What is a hyperparameter? Name three used here.
10. Why is the target excluded from the feature matrix?
11. What is the difference between precision and recall in one sentence each?
12. What does the confusion matrix show that accuracy does not?

### Intermediate

13. Why are `TWF` through `RNF` excluded even though they do not perfectly reconstruct the
    target?
14. What does "10% missing" mean precisely, and why is it not 10% of rows?
15. What does "10% noise" mean, and how does it differ from 10% missing?
16. Why is accuracy a poor primary metric here? Use actual numbers.
17. Why is average precision reported alongside ROC-AUC?
18. What is the minority-class rate in the test set and how coarse do the metrics become?
19. What is the difference between Condition A + clipping and Condition C?
20. Why is the cleaning pipeline fitted only on training data?
21. Why is the test set left untransformed, and what does that choice cost?
22. Why does clipping lower F1 under noise?
23. Why does imputation help more at 20% missing than at 5%?
24. What does the recovery ratio measure and when is it undefined?
25. Why does `class_weight="balanced_subsample"` raise recall and lower precision?
26. Why can ROC-AUC be 0.966 while recall is 0.456?

### Challenging

27. Explain how bootstrap sampling and random feature subsets reduce variance.
28. Write the Gini formula and explain a value of zero.
29. Why is the 1.5×IQR fence a modelling decision rather than a data repair?
30. Why is this project's missingness MCAR, and how would MNAR change the imputation result?
31. Why does independent noise create physically impossible records? Name the two
    relationships.
32. How does the coupled-noise mechanism preserve those relationships, and what does that
    test?
33. Why does the study avoid significance tests, and what design would justify one?
34. What would change if the test set were also corrupted?
35. Why can the combined condition improve F1 while lowering average precision?
36. Why is high ROC-AUC not evidence of deployment readiness?
37. How would you separate model variance from corruption variance?
38. What is the strongest threat to external validity?

### Research methodology

39. What is the independent variable in V1, and what is held fixed?
40. Why does V2 vary the split seed but keep the model seed fixed?
41. Why are five overlapping splits not five independent samples?
42. What does a matched comparison require, and how does the ablation enforce it?
43. Why can the ablation attribute a change to imputation or clipping when V1 could not?
44. Why must threshold selection use training-only data, and how is that enforced in code?
45. What is the difference between an observed effect, its consistency, its uncertainty, its
    statistical significance and its practical significance?

### Academic literature

46. What question does Alam and Shehu (2022) ask, and what data do they vary?
47. What did they find about data quality, and which metric was affected?
48. Why is "generated data resembles the training distribution" a weaker claim than
    "generated data is useful"?
49. In that paper, why can the effects of quality and size not be fully separated?
50. State precisely how DATAFIRST relates to that paper, and what it does not claim.

---

## Answers

**1.** `Machine failure`; 339 of 10,000 records, 3.39%.

**2.** 8,000 training rows (271 failures) and 2,000 test rows (68 failures).

**3.** Air temperature, process temperature, rotational speed, torque, tool wear.

**4.** They identify records rather than describe them, so they can only support memorisation.

**5.** A machine that failed but was predicted not to. The failure happens without warning,
   which is the expensive outcome in maintenance.

**6.** The class proportion, so the test set is not accidentally easier or harder.

**7.** A number that initialises a pseudo-random process. Recording it makes the run
   repeatable.

**8.** NaN is a missing value. Tree ensembles can route missing values down a default branch
   learned during training, so no imputation is needed in B.

**9.** A setting chosen before training. Examples: number of trees, maximum depth, class
   weight, random seed.

**10.** Otherwise the model learns the answer directly and the score is meaningless.

**11.** Precision: of the records flagged as failures, the share that really failed. Recall:
   of the real failures, the share that was flagged.

**12.** The two error types. Accuracy collapses both into one number and hides which mistake
   the model makes.

**13.** They exist only after a failure, so they are unavailable at prediction time. Exclusion
   follows from availability, not from predictive strength.

**14.** 10% of the numeric cells across five features: 4,000 of 40,000 in training. Cells are
   sampled independently, so about a third of rows contain at least one missing cell.

**15.** 10% noise means every numeric cell is perturbed, with the error's standard deviation
   equal to 10% of that feature's SD. It is a magnitude, not a proportion of cells.

**16.** Predicting "no failure" always gives 0.966 accuracy with zero recall. Across the
   studied conditions accuracy stays between 0.971 and 0.981 while F1 ranges from 0.294 to
   0.614.

**17.** ROC-AUC can look optimistic when negatives dominate; average precision focuses on the
   rare positive class. Reporting both separates ranking quality from rare-class performance.

**18.** 68 of 2,000, or 3.4%. One record moves recall by about 1.5 percentage points, so small
   differences are coarse.

**19.** A + clipping applies the pipeline to clean data as a diagnostic of the treatment's own
   cost. C applies it to corrupted data to see whether it repairs damage.

**20.** Otherwise fitted medians and bounds would contain test information and the evaluation
   would no longer test generalisation.

**21.** It keeps the test inputs identical across A, B and C, isolating the training-data
   effect. The cost is that deployment, where the pipeline also runs at inference, is not
   simulated.

**22.** Noise shifts every value slightly rather than producing a few extreme outliers.
   Clipping targets the wrong shape of damage and removes tail values that carry failure
   signal.

**23.** There is more damage to repair. At 5% the change is inside seed-to-seed variation.

**24.** The share of lost performance that remediation recovered:
   `(C − B) / (A − B)`. Undefined when the corruption caused no loss.

**25.** Weighting the minority class makes the trees find more positives, raising recall. More
   false positives lower precision. The net F1 effect depends on the data.

**26.** ROC-AUC measures ranking across all thresholds. At the fixed 0.5 threshold few scores
   exceed 0.5, so few alarms are raised and recall is low.

**27.** Each tree sees a different bootstrap sample, so errors differ; each split considers a
   random feature subset, so trees decorrelate. Averaging decorrelated overfit trees reduces
   variance with little added bias.

**28.** `Gini = 1 − Σ pₖ²`. Zero means the node is pure: all its records share one class.

**29.** For normal data the fence trims a fixed small share of legitimate values. Deciding to
   clip them trades robustness against retaining extreme signal; it is not correcting an
   error.

**30.** Cells are removed independently of their values, which is MCAR. Under MNAR, missingness
   depends on the value, median imputation is biased, and the observed gain would not
   transfer.

**31.** Air and process temperature are coupled (gap about 10 K); torque and speed are coupled
   through roughly constant power. Independent noise breaks both.

**32.** The same additive error is applied to both temperatures, preserving the gap; speed is
   multiplied by `m` and torque divided by `m`, preserving power. This tests whether the V1
   conclusion depends on physically impossible records.

**33.** Five reseeded corruptions of one dataset are not independent population samples.
   Justifying inference would need repeated splits, multiple datasets or an explicit
   generative model.

**34.** The test set would become a moving target: A would be scored on clean data while B and
   C were scored on damaged data, mixing model quality with test difficulty.

**35.** Imputation adds information where cells are missing, helping thresholded F1. Clipping
   compresses the score distribution, hurting ranking quality even if a few more records
   cross the threshold.

**36.** It measures ranking on one synthetic dataset with one model and one threshold family.
   It says nothing about calibration, drift, cost trade-offs or real sensor faults.

**37.** Repeat the experiment across multiple splits with fixed corruption seeds and across
   multiple model seeds with a fixed split, then estimate the two variance components
   separately.

**38.** The data is synthetic and the corruption is simulated independently. Real faults are
   structured, correlated and often MNAR, so effect sizes are unlikely to transfer even if
   directions do.

**39.** The independent variable is the experimental condition (clean, corrupted, remediated).
   Split, model, threshold, seeds and test set are held fixed.

**40.** V1 already found that corruption seeds move results. V2 holds the model seed fixed so
   the only new source of variation is the split.

**41.** They are different partitions of the same 10,000 records, so they share most rows and
   the same underlying data. They are repeated designs, not independent samples.

**42.** The same corrupted rows must be compared across treatments. The ablation builds one
   corrupted frame per condition and seed, then applies all four arms to it.

**43.** The ablation isolates imputation and clipping as separate arms on identical data, so
   the difference between arms cannot come from a different corruption draw.

**44.** Selecting a threshold on test data optimises the reported metric directly and inflates
   it. The code takes no test argument in the selection function, and the tests assert that.

**45.** An observed effect is the measured difference. Consistency is how often its sign
   repeats across splits or seeds. Uncertainty is the spread or interval around it.
   Statistical significance is a claim about a sampling process, which this design does not
   supply. Practical significance is whether the change matters operationally.

**46.** How training-set size, quality and composition affect a generative model's ability to
   reproduce protein tertiary structure. They vary input quality through X-ray resolution and
   composition through fragment-length mixtures.

**47.** Lower-quality input damaged long-range contact reconstruction while leaving short-range
   contacts largely unaffected; more low-quality data did not compensate.

**48.** Resemblance to the training distribution does not establish biological usefulness or
   correctness of the generated structures.

**49.** The three input datasets differ in both resolution and size, so quality and quantity
   move together across them.

**50.** DATAFIRST borrows the idea that data quality is an experimental variable and that
   effects can be metric-specific, and applies it to tabular classification. It does not
   reproduce the paper, does not use its methods, and claims no affiliation, supervision or
   novelty.

---

## One-sentence summary

In one controlled tabular experiment, damaging training data lowered failure-detection
performance while leaving accuracy almost unchanged, and basic cleaning helped only when the
treatment matched the kind of damage.

## Thirty-second explanation

I damaged the training data of a fixed Random Forest in two ways, missing cells and
measurement noise, and then tried to repair it with median imputation and outlier clipping.
Both kinds of damage lowered F1 from about 0.61 to about 0.35, but accuracy stayed near 0.97.
Imputation recovered part of the loss from missing values. Clipping did not recover the noise
loss, and it slightly hurt even clean data. So cleaning is not automatically good; it depends
on what went wrong.

## Two-minute explanation

The project asks whether basic data cleaning improves a model when its training data is
damaged. I used the AI4I predictive maintenance dataset, 10,000 synthetic industrial records
with a 3.4% failure rate, and one Random Forest held fixed throughout.

I made one stratified split and kept the test set untouched. Then I trained the model three
ways: on clean data, on corrupted data, and on the same corrupted data after cleaning.
Corruption was either missing cells, at 5, 10 or 20% of numeric cells, or measurement noise,
with a standard deviation of 5, 10 or 20% of each feature's own spread. Each condition was
repeated with five seeds.

F1 fell from 0.61 on clean data to about 0.35 at the highest level of either kind of damage.
Recall fell from 0.46 to about 0.22. Accuracy barely moved, staying between 0.97 and 0.98,
which is why a model that always predicts "no failure" would look almost as good.

Median imputation helped when cells were missing: F1 rose from 0.36 to 0.40 at 20% missing.
Outlier clipping did not help with noise: F1 fell from 0.35 to 0.29, and clipping clean data
also cost a little. The interpretation is that noise does not create a few extreme outliers,
it shifts every value, so clipping treats the wrong problem and removes tail values that carry
failure signal.

The V2 work checks whether this survives five different splits, separates imputation from
clipping in a controlled ablation, tests a more physically consistent noise mechanism, and
adds a threshold chosen without touching the test set. It also adds a majority-class baseline
and descriptive statistics with bootstrap intervals.

The limitations are real: one synthetic dataset, one model family, simulated damage, and
small test numbers. I would not generalise beyond saying that in this setting, cleaning helped
when it matched the damage, and hurt when it did not.
