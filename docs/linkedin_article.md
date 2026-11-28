# From Data Cleaning to Machine Learning: Does Better Data Produce Better Predictions?

*Draft for review. Figures, claims and wording to be checked by the author before
publication.*

---

At BioPetroClean I worked with operational databases: readings that arrived late, sensors
that dropped out, and values that looked plausible until they did not. Later, as a data
analyst, I kept meeting the same question. Before anyone builds a dashboard or a model,
someone has to decide whether the data underneath it can be trusted.

That question is usually answered by habit. Missing values get filled with an average.
Extreme values get trimmed. The dataset is declared clean, and the modelling begins.

I wanted to know whether those habits work. Measurably: if training data is damaged, does
a model get worse, and does basic cleaning bring it back?

## The experiment

I built a small controlled study around the AI4I 2020 predictive maintenance dataset, a
public collection of 10,000 synthetic industrial records where the target is whether a
machine failed. Failures are rare, about 3.4% of records, which is typical of maintenance
data and immediately makes evaluation interesting.

The design is plain. One Random Forest, the same hyperparameters and decision threshold,
and one stratified 80/20 split created once and reused. Three conditions:

- **A:** train on the original data, to establish a reference.
- **B:** train on corrupted data, with no repair.
- **C:** train on the same corrupted data after median imputation and outlier clipping.

Every model is scored on the same untouched 2,000 records. The test set is never corrupted,
because otherwise the measuring instrument would change along with the thing being
measured.

Two kinds of damage were injected, and the difference matters.

Missing values were removed from a share of the numeric training cells: 5%, 10% and 20%.
Because cells are sampled rather than rows, 10% of cells affects roughly a third of rows,
much harsher than "10% of rows" sounds.

Measurement noise was different. Every numeric cell was perturbed, with the error scaled to
that feature's own standard deviation. This is not 20% of cells being wrong; it is every
cell being slightly wrong.

Each condition was repeated with five corruption seeds, so the numbers are means across
repetitions, not single runs.

## What happened

Damage clearly hurt. On clean data the model reached an F1 score of 0.614. With 20% of
training cells missing, F1 fell to 0.359. With noise at 20% of each feature's standard
deviation, it fell to 0.350. Recall, the share of real failures the model caught, dropped
from 0.456 to roughly 0.22 in both cases.

Then the two cleaning steps behaved very differently.

Median imputation helped where values were missing. At 20% missing cells it raised F1 from
0.359 to 0.400 and recall from 0.227 to 0.265. At 10% it raised F1 from 0.495 to 0.520. It
did not restore the original performance, and it could not: a missing value is gone, and
the median is a plausible guess, not a recovery.

Outlier clipping did not help with noise. At every noise level it made F1 slightly worse:
0.564 to 0.545 at the lowest level, 0.350 to 0.294 at the highest. Thirteen of fifteen
matched pairs moved in the negative direction.

I had expected cleaning to help, or at worst to be neutral. The negative result was the
most useful part of the project.

## Why clipping failed

The explanation is about the shape of the damage. Measurement noise does not produce a
small number of extreme outliers. It shifts every value a little. Clipping, which caps
values outside an interquartile range fence, treats the wrong problem. Meanwhile the values
it removes are the ones in the tails, and in this dataset those tails carry much of the
failure signal: high torque, long tool wear, unusual speed.

To test that explanation instead of assuming it, I applied the same pipeline to clean
training data. It clipped about 1% of cells and still lowered F1 from 0.614 to 0.600. The
treatment has a cost even when there is nothing to repair.

That reframed the project. Cleaning is not one action with one effect. Each treatment
matches some problems and misses others, and a general-purpose pipeline can quietly remove
information while looking like good practice.

## Why accuracy would have hidden all of this

Across all conditions, accuracy stayed between 0.971 and 0.981. F1 over the same runs
ranged from 0.294 to 0.614. A model that always predicts "no failure" already scores 0.966.

If I had reported accuracy, the conclusion would have been that data quality hardly
matters. The metric would have been technically correct and practically misleading.
Precision, recall, F1 and average precision told a different story, and the confusion
matrix showed which errors were actually being made: mostly missed failures, not false
alarms.

## Where this sits in the literature

The project was inspired by a paper by Fardina Alam and Amarda Shehu (Biomolecules, 2022)
on generating realistic distance maps of protein structures. They ask how the size, quality
and composition of a training set affect a generative model's ability to learn structural
patterns.

The finding that stayed with me is that effects can be metric-specific. Lower-quality input
damaged the model's ability to reproduce long-range structural contacts while leaving
short-range contacts largely intact. In my simpler setting the same pattern appeared:
cleaning helped one metric under one kind of damage and hurt it under another.

The connection is methodological, not a reproduction. Their domain, models and evaluation
are different, and I have no affiliation with that research.

## What this does not show

This is one synthetic dataset, one model family, one split and five corruption seeds. The
corruption is simulated: missingness is random rather than structured, and noise is added
independently per feature, which breaks the physical relationships between the temperature
readings and between speed and torque.

Real sensor data is messier. A sensor that fails when it overheats produces missingness
related to the value itself, a harder problem than random blanks. With only 68 failures in
the test set, small differences are coarse.

So the conclusion is modest: in this controlled setting, imputation recovered part of the
loss from missing data, clipping did not recover the loss from noise, and accuracy was the
least useful metric throughout. I would not generalise further without a second dataset and
a second model.

## What I am still working on

Two questions interest me more than the ones I answered.

First, what happens when damage is structured rather than random? Missingness that arrives
in blocks, by sensor or by shift, is closer to what actually happens in a plant and may
behave differently from the independent corruption I simulated.

Second, how should cleaning be chosen? Right now it is chosen by convention. A better
approach would diagnose the damage first, select a treatment, and verify on held-out data
that it helped rather than assuming it.

Both need more statistics than I currently have, which is part of why I am going to
graduate school. For now, the most useful habit I take from this project is simple: before
trusting a model, ask what happened to its data, and make the answer measurable rather than
assumed.

The code, notebooks, results and a full write-up are here:
https://github.com/sakethdonepudi/data-first

## References

Alam, F. F., & Shehu, A. (2022). Data Size and Quality Matter: Generating
Physically-Realistic Distance Maps of Protein Tertiary Structures. *Biomolecules*, 12(7),
908. https://doi.org/10.3390/biom12070908

Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning
Repository. https://doi.org/10.24432/C5HS5C

Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the
ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3),
e0118432. https://doi.org/10.1371/journal.pone.0118432
