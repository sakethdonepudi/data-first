# Project Walkthrough — A Personal Learning Curriculum

This document is the study companion for DATAFIRST. The project was implemented first and
this curriculum follows it, so every concept below can be checked against real code and
real numbers in this repository.

**How to use it**

- Work through the modules in order. Each has: intuition, where to look in the project, a
  coding exercise, and conceptual questions.
- Do the exercise before reading the answer to anything. The point is to reconstruct the
  reasoning, not to recognise it.
- Nothing here is marked "mastered". Only your own ability to explain it, without notes,
  counts.
- A suggested pace is three weeks: modules 1–3 in week one, 4–6 in week two, 7–9 in week
  three. Module 9 is a self-test, not new material.

**Ground rule:** if you cannot explain a choice in this project to someone who has not
read it, you do not yet own that choice. That is the standard to aim for, and it is higher
than "the code runs".

---

## Module 1 — Python and pandas

### Intuition

A pandas `DataFrame` is a table with named columns and an index. Most analysis is
selecting columns, filtering rows, grouping, and handling missing values. The goal is to
be able to answer "what is in this table" without guessing.

- A `Series` is one column: values plus an index.
- `.loc` selects by label, `.iloc` by position. Mixing them up is a common bug.
- `NaN` is a float value meaning "missing", and it propagates through arithmetic unless
  handled deliberately.
- `groupby` splits rows into groups, applies something, and combines the result.

### In the project

- `src/data_loader.py`: `load_raw`, `make_features`, `get_train_test`.
- `notebooks/01_data_exploration.ipynb`: every basic operation on a real table.
- Notice `encoding="utf-8-sig"`. The file starts with a byte-order mark; without this the
  first column is named `\ufeffUDI` and every later check fails confusingly.

### Exercise

In a scratch notebook:

1. Load the raw data and print the shape, dtypes, and the number of missing values.
2. Compute the failure rate by product type using `groupby`.
3. Select the rows where torque is above 60 Nm and tool wear above 150 minutes. How many
   are there, and what share of them failed?
4. Reproduce the training/test index load with `np.load`, and verify that
   `set(train) & set(test)` is empty.

### Questions

1. Why does `frame[column].median()` ignore NaN while `frame[column].mean()` can behave
   differently depending on the call?
2. What is the difference between `df["col"]` and `df[["col"]]`, and why does it matter
   when passing data to scikit-learn?
3. Why store split *indices* rather than two copies of the data?

### Expected outcome

You can open any CSV, describe its structure, filter and group it, and explain why
missing values need explicit handling.

---

## Module 2 — Descriptive statistics

### Intuition

A distribution is described by where it sits (centre), how wide it is (spread) and its
shape (symmetric, skewed, multi-modal, bounded).

- Mean: the balance point, sensitive to extreme values.
- Median: the middle value, robust to extremes.
- Variance: average squared distance from the mean.
  `var = Σ(xᵢ − x̄)² / (n − 1)`
- Standard deviation: the square root of variance, back in the original units.
- Quartiles: values below which 25%, 50% and 75% of observations fall.
- IQR = Q3 − Q1, the width of the middle half.
- Outlier fence: values outside `Q1 − 1.5·IQR` or `Q3 + 1.5·IQR`.

For a normal distribution, the 1.5×IQR fence sits at about ±2.7 standard deviations, so
it flags roughly 0.7% of a perfectly normal sample. That is not an error rate; it is a
property of the rule. This matters in this project, because the features are close to
normal and the fence is therefore not "finding bad data", it is trimming tails.

### In the project

- `notebooks/01_data_exploration.ipynb`, section 4 and 6.
- `src/preprocessing.py`: `CleaningPipeline.fit` computes medians and fences.
- The observed coefficient of variation: about 0.7% for air temperature, about 59% for
  tool wear. That is why noise is scaled per feature rather than fixed in absolute units.

### Exercise

1. For torque, compute mean, median, SD, Q1, Q3, IQR and both fences.
2. Count values outside the fences and compare with 0.7% of 10,000.
3. Standardise torque: `(x − mean) / SD`. Recompute the fences in standardised units.
   Confirm they are about ±2.7.
4. Repeat for tool wear. Is it as close to normal? Plot a histogram to check.

### Questions

1. Why is the median preferred over the mean when a column has a few extreme values?
2. If the fence flags 1% of undamaged values, is it wrong? What is it actually doing?
3. Why did this project use each feature's own SD to scale noise instead of a fixed
   number of units?

### Expected outcome

You can describe a distribution numerically, interpret an IQR fence, and explain why
"outlier" and "error" are not synonyms.

---

## Module 3 — Machine learning foundations

### Intuition

Supervised learning finds a function from features to a target using examples. The
essential discipline is the separation between data used to fit and data used to judge.

- Features (`X`) are what the model sees; the target (`y`) is what it predicts.
- Training data fits the model; test data estimates how it will behave on unseen records.
- Generalisation is performance on data the model has not seen.
- Overfitting is fitting noise in the training data; training performance rises while test
  performance falls.
- Data leakage is any information in the features that would not be available at
  prediction time, or that encodes the answer.

### In the project

- `src/data_loader.py`: `make_features` removes the target and the seven leakage columns.
- `tests/test_data.py`: asserts that none of those columns reaches the model.
- `notebooks/02_baseline_model.ipynb`: the split, the model, and its metrics.

The clearest leakage example: `PWF` is 1 only when a power failure happened. It is
essentially a timestamped confession. A model using it would score near-perfectly offline
and be useless in a factory, because the flag does not exist before the failure.

### Exercise

1. Train the model with `PWF` added as a feature. Record F1. Explain the result.
2. Train on the test set and evaluate on the training set. Compare with the honest run.
3. Deliberately shuffle the labels and train again. What happens to test performance, and
   what does that tell you about your evaluation pipeline?

### Questions

1. Why is a high training score not evidence of a good model?
2. Give two distinct reasons a column can be leakage, using columns from this dataset.
3. What exactly would go wrong if the split were created after corruption, with a
   different seed each time?

### Expected outcome

You can explain the train/test separation, recognise leakage in a data dictionary, and
describe why a shuffled-label run is a useful sanity check.

---

## Module 4 — Random Forest

### Intuition

A decision tree repeatedly splits the data on the feature and threshold that best separate
the classes. "Best" is measured by impurity, commonly Gini:

```
Gini(node) = 1 − Σ pₖ²
```

over the class proportions `pₖ` in that node. A pure node has Gini 0.

A single tree overfits easily: grown deep enough, it can memorise every training row. A
Random Forest reduces this by averaging many trees, each trained on a bootstrap sample
(rows drawn with replacement) and each considering only a random subset of features at
each split. Averaging many decorrelated trees lowers variance without adding much bias.

Class weighting changes how much each class contributes to impurity. `balanced_subsample`
reweights within each bootstrap sample, so the 3.4% failure class is not drowned out.

### In the project

- `src/config.py`: 300 trees, no depth limit, `balanced_subsample`, seed 42.
- `src/evaluation.py`: `build_model`, `fit_and_evaluate`.
- `notebooks/02_baseline_model.ipynb`: feature importances.

Observed importances concentrate on tool wear, torque and rotational speed. Product type
contributes little.

### Exercise

1. Train forests with 10, 50, 100 and 300 trees. Plot test F1 against the number of trees.
   Where does it flatten?
2. Train with `class_weight=None` and compare recall. Explain the direction of the change.
3. Set `max_depth=3` and compare. Which metric suffers more, precision or recall?
4. Print the importances and check they sum to 1.

### Questions

1. Why does averaging many trees help, given that each tree is trained on the same data?
2. What does a bootstrap sample contain, and why does it leave some rows out?
3. Why does `balanced_subsample` raise recall and usually lower precision?
4. Why is feature importance not a causal statement?

### Expected outcome

You can explain bagging, impurity, class weighting and the bias–variance trade-off using
this project's parameters.

---

## Module 5 — Data quality

### Intuition

Data quality problems are not one thing. Each has a shape, and the shape determines which
treatment can help.

- **Missingness**: cells with no value. Mechanisms are MCAR (missingness independent of
  everything), MAR (explainable by observed variables) and MNAR (related to the missing
  value itself).
- **Measurement noise**: every value is slightly wrong, in a way that has a distribution.
- **Outliers**: a small number of values far from the rest. They may be errors, or genuine
  rare events.
- **Imputation**: replacing a missing value with an estimate. It is a guess, not a repair.
- **Clipping**: capping extreme values at a boundary. It reduces the influence of extremes
  and also destroys them.

This project's missingness is MCAR by construction. Real sensor outages often are not:
a sensor may drop readings when it overheats, which is MNAR, and median imputation is
biased in that case.

### In the project

- `src/corruption.py`: `inject_missing`, `inject_noise`, `corrupt`.
- `src/preprocessing.py`: `CleaningPipeline`.
- `notebooks/03_data_corruption.ipynb` and `04_data_cleaning.ipynb`.
- `results/paired_differences.csv`: the measured effect of each treatment.

Measured in V1: the combined treatment improves F1 at 10% and 20% missing cells; clipping
lowers F1 under noise at all three levels and also lowers F1 on clean data. The V2 ablation
later shows that the missingness gain belongs to imputation and that clipping works against it.

### Exercise

1. Reproduce the missingness table for 5%, 10% and 20% and verify the cell counts.
2. Compute the fraction of rows affected at each rate and explain why it is not equal to
   the cell rate.
3. Add a bias instead of noise: add a constant +3 K to process temperature. Does
   clipping fix it? Does imputation? Why not?
4. Try `iqr_k = 3.0` for clipping and compare with `1.5`. Explain the direction.

### Questions

1. Why can imputation never recover the true missing value in this experiment?
2. Why is clipping an appropriate response to a faulty sensor spike but not to diffuse
   noise?
3. If missingness were MNAR, how would the positive imputation result change, and why?
4. What does it mean that the pipeline's medians differ from the clean medians?

### Expected outcome

You can distinguish missingness, noise and outliers, choose a treatment for each, and
explain why a treatment can be harmful.

---

## Module 6 — Evaluation

### Intuition

With a rare class, most metrics need to be read carefully.

From the confusion matrix:

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | TN | FP |
| actual 1 | FN | TP |

- Accuracy = (TP + TN) / all. Dominated by the majority class.
- Precision = TP / (TP + FP). Of the alarms raised, how many were real.
- Recall = TP / (TP + FN). Of the real failures, how many were caught.
- F1 = 2·P·R / (P + R). Harmonic mean; low if either is low.
- ROC-AUC: probability a random positive is ranked above a random negative. Threshold-free
  and often optimistic under imbalance, because TN dominates the false positive rate.
- Average precision: step-wise area under the precision-recall curve. Focused on the rare
  class. Not the same as trapezoidal PR-AUC.

Thresholds matter. A model can rank well and still raise almost no alarms at 0.5, which is
exactly what happens here: ROC-AUC 0.966 with recall 0.456.

### In the project

- `src/evaluation.py`: `evaluate_predictions`, `recovery_ratio`.
- `notebooks/02_baseline_model.ipynb`: metric-by-metric reading.
- `notebooks/05_comparative_analysis.ipynb`: degradation and recovery.

Measured: the trivial all-zero model scores 0.966 accuracy with zero recall. The real
model scores 0.9805 accuracy and catches 45.6% of failures.

### Exercise

1. Recompute every metric by hand from the reference confusion matrix and check it against
   the reported value.
2. Move the threshold to 0.3 and 0.7. Tabulate precision, recall and F1. Explain the trade.
3. Compute average precision for a model that outputs random scores. Compare with the real
   model.
4. Compute the recovery ratio for a case where C is worse than B. Explain why it is
   negative, and why it is NaN when B equals A.

### Questions

1. Why can accuracy be high while recall is zero?
2. Why is average precision more informative than ROC-AUC for this dataset?
3. What is the difference between average precision and trapezoidal PR-AUC, and why does
   the label matter?
4. Why is a single threshold a limitation when comparing conditions?

### Expected outcome

You can derive all metrics from a confusion matrix, explain the precision–recall trade-off,
and say why the choice of summary metric changes the story.

---

## Module 7 — Research methodology

### Intuition

A controlled experiment changes one thing at a time and measures the effect. Everything
else must be held fixed, or the comparison measures the wrong thing.

- Independent variable: the experimental condition (clean, corrupted, cleaned).
- Dependent variable: the metric (F1, recall, average precision).
- Controlled variables: split, model, thresholds, seeds, test set.
- Confound: a difference between conditions other than the intended one.
- Replication: repeating with different random draws to see how much the result moves.
- Reproducibility: the same code and data produce the same result.

Two design choices in this project are worth understanding deeply:

1. **The test set is never corrupted.** Otherwise the measuring instrument would change
   along with the thing being measured, and the comparison would be uninterpretable.
2. **Corruption seeds vary, model seed does not.** Variation across repetitions therefore
   describes the random pattern of damage, not the model's randomness.

### In the project

- `docs/methodology.md`: every decision with its reason.
- `results/run_metadata.json`: the exact configuration of the recorded run.
- `tests/`: assertions that the controls actually hold.

### Exercise

1. Change the model seed only, keeping corruption fixed. How much does F1 move? What does
   that tell you about attributing small differences?
2. Change the split seed and rerun one condition. Compare with the reported spread.
3. Write a one-paragraph methods section for this experiment without looking at the docs.
   Then compare.

### Questions

1. Why does varying the corruption seed but not the model seed make the interpretation
   cleaner?
2. What would be confounded if the test set were also corrupted?
3. Why is "five seeds" not the same as "five independent datasets"?
4. What does reproducibility require beyond keeping the code?

### Expected outcome

You can state the design in one paragraph, identify confounds, and explain what the
reported spread does and does not mean.

---

## Module 8 — Academic literature

### Intuition

A research paper is an argument, not a tutorial. Read it in this order: what question, what
data, what method, what result, what caveat. Only then decide whether the result supports
the claim.

For the anchor paper:

- **Problem**: a single protein structure is an incomplete description; the paper generates
  multi-structure views.
- **Data**: three PDB views differing in X-ray resolution (2.0, 2.5, 3.0 Å), five training
  compositions by fragment length (64, 72, 90).
- **Method**: CVAE with spatial pyramidal pooling, extended with a disentanglement term
  (β-CVAE-SPP).
- **Evaluation**: generated versus training distributions, compared with earth mover's
  distance on % backbone, short-range and long-range contact scores.
- **Result**: lower input quality damages long-range contact learning; composition matters;
  more data of lower quality does not compensate.
- **Caveat**: distributional similarity is not biological usefulness; X-ray only; quality
  and size are confounded across the three input sets.

### What transfers, and what does not

Transfers: data quality as an independent variable; metric-specific effects; reporting
variation across runs; respecting domain constraints.

Does not transfer: the domain, the model class, the data type, the evaluation target.

### In the project

- `references/literature_review.md`: the full discussion.
- `references/bibliography.bib`: verified references.

### Exercise

1. Open the paper's results section and find the sentence that supports "quality matters
   for long-range contacts". Write down the figure it refers to.
2. Find one claim in the paper that would *not* transfer to tabular data, and say why.
3. Write three sentences connecting the paper's finding to this project's clipping result,
   without claiming the two studies agree on anything they do not measure.

### Questions

1. Why is "generated data resembles the training distribution" a weaker claim than
   "generated data is useful"?
2. In the anchor paper, why can the effect of quality and the effect of size not be fully
   separated?
3. What is the difference between being inspired by a paper and reproducing it?
4. Why does this project avoid claiming that its results generalise to real factories?

### Expected outcome

You can summarise the anchor paper's method and finding accurately, and state precisely
how this project relates to it.

---

## Module 9 — Project defence

Thirty-eight questions, ordered by difficulty. Answers follow in a separate section; try to
answer before reading.

### Beginner

1. What is the target variable, and what proportion of records are positive?
2. How many rows are in the training set and the test set?
3. Name the five numeric features used by the model.
4. Why are `UDI` and `Product ID` excluded?
5. What is a false negative in this problem, and why is it costly?
6. What does it mean that the split is stratified?
7. What is a random seed, and why is one recorded for every run?
8. What does `NaN` mean, and how does the forest handle it in Experiment B?
9. What is a hyperparameter? Name two used here.
10. Why is the target excluded from the feature matrix?

### Intermediate

11. Why are `TWF` through `RNF` excluded, even though they do not perfectly reconstruct
    the target?
12. What does "10% missing" mean here, and why is it not 10% of rows?
13. What does "10% noise" mean, and how does it differ from 10% missing?
14. Why is accuracy a poor primary metric for this dataset? Use the actual numbers.
15. Why is average precision reported alongside ROC-AUC?
16. What is the difference between Condition A + clipping and Condition C?
17. Why is the cleaning pipeline fitted only on training data?
18. Why does the test set remain untransformed, and what is the cost of that choice?
19. Why does clipping lower F1 under noise?
20. Why does imputation help more at 20% missing than at 5%?
21. What does the recovery ratio measure, and when is it undefined?
22. Why are five corruption seeds used, and what does their spread represent?
23. Why can a model with ROC-AUC 0.966 have recall of only 0.456?
24. Why does `class_weight="balanced_subsample"` change recall more than precision?

### Challenging

25. Explain how a bootstrap sample and random feature subsets reduce variance in a forest.
26. Write the Gini impurity formula and explain what a value of 0 means.
27. The 1.5×IQR fence flags about 0.7% of a normal sample. Why does that make "outlier
     treatment" a modelling decision rather than a data repair?
28. Why is the missingness in this experiment MCAR, and how would MNAR change the
    interpretation of the imputation result?
29. Why does independent per-feature noise create physically impossible records, and which
    two relationships are affected?
30. Why does the study avoid a significance test, and what would be needed to justify one?
31. What would change if the corruption were applied to the test set as well?
32. Why does the combined condition show a gain in F1 but a loss in average precision?
33. Why is the model's high ROC-AUC not evidence that it is deployment-ready?
34. How would you extend this design to separate model variance from corruption variance?
35. What is the strongest threat to the external validity of the conclusion, and why?
36. If a reviewer said "your cleaning method was too weak, of course it failed", how would
    you respond with the evidence available?
37. Explain why the reference model's precision is high while its recall is low, in terms
    of class weighting and threshold.
38. If you had to defend one sentence from this project in a graduate interview, which
    would it be, and what would you need to be able to prove?

---

## Answers

**1.** `Machine failure`; 339 of 10,000 records, 3.39%.

**2.** 8,000 training rows (271 failures) and 2,000 test rows (68 failures).

**3.** Air temperature, process temperature, rotational speed, torque, tool wear.

**4.** They identify records rather than describe them. An identifier can only help a model
memorise, and it carries no generalisable signal.

**5.** A record that actually failed but was predicted not to. In maintenance this is the
expensive error: the machine breaks without warning.

**6.** The split preserves the class proportions in both parts, so the test set is not
accidentally easier or harder than the training set.

**7.** A number that initialises a pseudo-random process, making it repeatable. Every run
records one so any result can be reproduced exactly.

**8.** NaN means "missing value". The forest's trees can route missing values down a
default branch learned during training, so Experiment B needs no imputation.

**9.** A setting chosen before training rather than learned from data. Examples: number of
trees, class weight, maximum depth, random seed.

**10.** Including it would let the model learn the answer directly, producing a meaningless
score.

**11.** They exist only after a failure, so they cannot be available at prediction time.
Exclusion follows from when the variable exists, not from how well it predicts.

**12.** 10% of the numeric cells across five features, so 4,000 of 40,000 cells. Cells are
sampled independently, so about a third of rows contain at least one missing cell, not 10%
of rows.

**13.** 10% noise means every numeric cell is perturbed, with the added error's standard
deviation equal to 10% of that feature's standard deviation. It is a magnitude, not a
proportion of cells.

**14.** Failures are 3.39% of records. Predicting "no failure" always scores 0.966
accuracy with zero recall. Accuracy across the studied conditions stays between 0.971 and
0.981 while F1 ranges from 0.294 to 0.614.

**15.** ROC-AUC ignores the actual rarity of positives and can look optimistic; average
precision focuses on the precision-recall trade-off for the rare class. Reporting both
separates ranking quality from rare-class performance.

**16.** A + clipping applies the cleaning pipeline to clean training data, as a diagnostic
to measure the treatment's own cost. Condition C applies it to corrupted data to see
whether it repairs damage.

**17.** Otherwise the fitted medians and bounds would contain information from the test
set, and the evaluation would no longer be a fair test of generalisation.

**18.** Keeping test inputs identical across A, B and C isolates the effect of training-data
quality. The cost is that deployment, where the pipeline would also run at inference, is
not simulated.

**19.** Noise shifts every value slightly; it does not create a small number of extreme
outliers. Clipping targets the wrong shape of problem and removes tail values that carry
failure signal. Measured: F1 0.350 to 0.294 at 20% noise.

**20.** More damage means more missing cells to fill, so imputation has more to repair. At
5%, the change is inside seed-to-seed variation.

**21.** The share of lost performance that remediation recovered:
`(C − B) / (A − B)`. Undefined when the corruption caused no loss, because there is no
loss to recover.

**22.** To measure how much the particular random pattern of damage matters at a fixed
rate. The spread describes sensitivity to simulated corruption, not uncertainty about real
factories.

**23.** ROC-AUC measures ranking across all thresholds. At the fixed 0.5 threshold, few
scores exceed 0.5, so few alarms are raised and recall is low. The model ranks well but
operates conservatively.

**24.** Class weighting makes the minority class count more during tree construction, so
the model finds more positives, raising recall. It also raises false positives, lowering
precision. The net effect on F1 depends on the data.

**25.** Each tree sees a different bootstrap sample, so its errors differ. Each split
considers a random subset of features, so trees are decorrelated. Averaging many
decorrelated, individually overfit trees reduces variance without a large increase in bias.

**26.** `Gini = 1 − Σ pₖ²`. Gini 0 means the node is pure: all records in it belong to one
class.

**27.** For a normal distribution the fence trims a fixed small share of perfectly
legitimate values. Deciding to clip them is a trade-off between robustness and retaining
extreme signal, not a correction of an error.

**28.** Cells are removed independently of their values, which is MCAR by construction.
MNAR would mean missingness depends on the value itself; median imputation would then be
biased, and the observed gain would not transfer.

**29.** Air and process temperature are coupled (gap about 10 K), and torque and rotational
speed are coupled through roughly constant power. Adding independent noise breaks both
relationships, creating combinations the machine would rarely produce.

**30.** Five reseeded corruptions of one dataset are not independent samples from a
population, so a p-value would answer the wrong question. Justifying a test would require
repeated splits, multiple datasets or an explicit generative model of the data.

**31.** The test set would become a moving target: A would be scored on clean data while B
and C were scored on damaged data, so differences would mix model quality with test
difficulty. It would also answer a different question, about deployment rather than
training data.

**32.** Imputation adds information where cells are missing, which helps thresholded F1.
Clipping removes tail values and compresses the score distribution, which hurts ranking
quality even when a few more records cross the threshold.

**33.** ROC-AUC measures ranking on one synthetic dataset at one threshold-independent
view. It says nothing about calibration, drift, cost trade-offs, or behaviour on real
sensor faults.

**34.** Repeat the whole experiment across multiple train/test splits with fixed corruption
seeds, and across multiple model seeds with a fixed split. The variance components can
then be estimated separately.

**35.** The dataset is synthetic and the corruption is simulated MCAR missingness plus
independent Gaussian noise. Real faults are structured, correlated and often MNAR, so the
sizes of the effects are unlikely to transfer even if the directions do.

**36.** The study's claim is not that cleaning is useless; it is that clipping does not
match diffuse noise and has a measurable cost. That is supported by the clipping
diagnostic on clean data (F1 0.614 to 0.600). A stronger method is a reasonable future
extension, and the limitation is stated; it does not rescue the specific treatment tested.

**37.** `balanced_subsample` shifts the model toward the minority class, and the 0.5
threshold is still conservative relative to the score distribution, so only confident
positives are flagged. Few alarms, mostly correct: high precision, lower recall.

**38.** A defensible sentence is: "In this controlled experiment, median imputation
recovered part of the performance lost to missing training data, while IQR clipping
reduced performance under measurement noise and also cost performance on clean data."
To defend it you need the matched-pair deltas, the clipping diagnostic, the seed spread,
and a clear statement that the effect is small, descriptive and conditional on simulated
damage.

---

## Study checklist

- [ ] Reproduce the full suite from a clean environment and compare with `results/`
- [ ] Explain each figure without reading its caption
- [ ] Derive every metric from the confusion matrix by hand
- [ ] Read the anchor paper's results section and map it to the literature review
- [ ] Answer all 38 questions without notes
- [ ] Rewrite the abstract in your own words, including the negative result
- [ ] Identify three things you would do differently, and why

Only after that should the LinkedIn drafts be treated as your own words rather than a
starting point.

---

# V2 Addendum: robustness, attribution and honest contradiction

V1 ended with three claims: damage hurts detection, the combined treatment helps missingness, clipping hurts. V2 tests
them. One survives, one weakens, one is withdrawn. That process is the most valuable part of
the project to understand, so it has its own modules.

The fifty-question defence set is in `docs/LEARN_DATAFIRST.md`, which supersedes the thirty-eight
questions above as the main self-test. The V1 questions remain as a subset.

## Module 10 — Multiple splits and robustness

### Intuition

A single train/test split is one sample of the modelling problem. Changing the split changes
which rows are learned from and which are scored, so a difference between two conditions can be
partly a property of that split. Repeating the design across several splits is the cheapest way
to see whether a direction is stable.

This is not the same as having independent datasets. Five overlapping partitions of the same
10,000 records share most rows, so they are repeated designs, not replicates from a population.

### In the project

- `src/robustness.py`, `docs/hypotheses_v2.md`.
- `results/v2/robustness_deltas.csv`, one difference per split.
- Figure `v2_fig06_split_robustness.png`.

### Exercise

1. Read the five deltas for imputation and for clipping. Count the signs by hand and compare
   with the figure caption.
2. Explain why the standard deviation across splits is not a standard error.
3. Compute what the result would look like if you had reported only the split with the largest
   clipping loss. Then explain why that would be wrong.

### Questions

1. Why are two corruption seeds inside one split not independent observations?
2. What does a bootstrap interval over five splits actually describe?
3. Why can a mean be negative while the effect is called "not robust"?

### Expected outcome

You can explain repeated designs, matched comparisons across splits, and the difference between
consistency and statistical significance.

## Module 11 — Ablation and attribution

### Intuition

If a treatment has two parts, comparing "both" with "neither" cannot tell you which part acted.
A 2×2 design does: imputation on/off crossed with clipping on/off, on the same corrupted data.

Attribution still has limits. A performance change is consistent with a mechanism; it does not
prove one. The clipping result is explained by tail removal, but the experiment measures
performance, not the information content of the removed values.

### In the project

- `src/ablation.py`, `results/v2/ablation_summary.csv`, `v2_fig07_ablation.png`.
- The clean control: clipping alone costs 0.014 F1 on the original split.

### Exercise

1. Reproduce the missingness row of the ablation table from `ablation_results.csv`.
2. Verify that under noise, imputation-on and imputation-off are numerically identical, and
   explain why they must be.
3. For the combined condition, check whether the effects are additive. If not, where does the
   interaction appear?

### Questions

1. Why must all four arms see the same corrupted rows?
2. What does it mean that "impute only" beats "impute + clip" under missingness?
3. Which causal claim is supported by the ablation, and which is not?

### Expected outcome

You can design and read a factorial comparison, and state its inferential limits.

## Module 12 — Thresholds, ranking and operating points

### Intuition

A classifier outputs a score. A threshold turns scores into labels. Precision, recall and F1
depend on that choice; ROC-AUC and average precision do not. A model can rank well and still
look bad at a badly chosen threshold.

Selecting a threshold on the test set is leakage. Selecting it by cross-validation inside the
training data is legitimate, but if the criterion is F1 then the test F1 at that threshold is
optimistic for that rule.

### In the project

- `src/thresholds.py`, `results/v2/threshold_results.csv`, `v2_fig08_pr_roc.png`.
- Selected thresholds cluster around 0.22–0.29, far below 0.5.

### Exercise

1. Recompute recall at 0.5 and at the selected threshold for one condition from the stored
   scores.
2. Plot the precision-recall curve for the clean model and mark both operating points.
3. Explain why the selected threshold is lower for the class-weighted model.

### Questions

1. Why does lowering the threshold raise recall and lower precision?
2. Why is ROC-AUC unchanged when the threshold changes?
3. Why is "the corrupted model detects fewer failures" incomplete without naming the threshold?

### Expected outcome

You can separate ranking quality from operating-point performance and explain leakage in
threshold selection.

## Module 13 — Physical consistency and statistical honesty

### Intuition

Corruption is a model of a data problem, and a bad model of the problem can change the
conclusion. Adding noise independently to coupled measurements creates records no machine would
produce. Measuring that is part of validating the experiment.

Statistics has to match the design. Resampling five seeds describes sensitivity to the simulated
damage. It does not estimate uncertainty about factories, and it does not license a p-value.

### In the project

- `src/corruption.py::inject_coupled_noise`, `src/physics.py`.
- `results/v2/physical_diagnostics.csv`, `coupled_noise_results.csv`.
- `src/statistics.py`, `results/v2/statistics_summary.csv`.
- `v2_fig09_physical_consistency.png`.

### Exercise

1. Verify from the diagnostics that coupled noise preserves the temperature gap and the power
   distribution, while independent noise does not.
2. Compare the induced standard deviations of each feature under both mechanisms. Which feature
   is least comparable, and why?
3. Rewrite one sentence from the report so that it states an observation rather than a
   mechanism.

### Questions

1. Why is a physically consistent corruption not automatically a realistic one?
2. What is the resampling unit for the split-level interval, and why not the run?
3. Distinguish observed effect, consistency, uncertainty, significance and practical
   significance using this project's numbers.

### Expected outcome

You can audit whether a simulation supports the claim built on it, and report descriptive
statistics without inflating them into inference.
