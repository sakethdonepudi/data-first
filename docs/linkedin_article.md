# Why 98% Accuracy Can Be Misleading: What Data Quality Taught Me About Machine Learning

*Draft for review. Claims about personal understanding remain provisional until the author
completes the study phase.*

---

A model that predicts "no machine failure" every single time scored 96.6% accuracy on my test
data. It caught zero failures.

That result explains why I stopped trusting accuracy as a summary of a model, and it led to a
controlled experiment about what happens when training data is damaged.

## Where the question came from

At BioPetroClean I worked with industrial databases: readings that arrived late, sensors that
dropped out, values that looked plausible until they did not. Later, as a data analyst, I kept
meeting the same decision in a different form. Before anyone builds a dashboard or a model,
someone has to decide whether the data underneath it can be trusted.

That decision is usually made by habit. Missing values get filled with an average. Extreme
values get trimmed. The dataset is declared clean, and the modelling begins.

I wanted to know whether those habits work. Not in general, and not as a slogan, but measurably.

## The experiment

I used the AI4I 2020 predictive maintenance dataset: 10,000 synthetic industrial records, with
machine failure as the target. Failures are about 3.4% of records, typical of maintenance data.

One Random Forest, the same settings, one stratified 80/20 split, one untouched test set. Three
conditions: clean training data, deliberately damaged training data, and the same damaged data
after basic cleaning.

Damage came in two forms. Missing values were removed from a share of the numeric training
cells: 5, 10 and 20%. Because cells are sampled rather than rows, 10% of cells affects about a
third of rows, which is harsher than "10% of rows" sounds.

Measurement noise was different. Every numeric cell was perturbed, with the error scaled to that
feature's own standard deviation. This is not 20% of cells being wrong. It is every cell being
slightly wrong.

Each condition was repeated with several seeds, so the reported numbers are not single runs.

## What happened

Damage clearly hurt. F1 fell from 0.61 on clean data to about 0.35 at the highest level of
either kind of damage. Recall, the share of real failures caught, fell from 0.46 to roughly
0.22.

Accuracy stayed between 0.97 and 0.98.

That contrast is the whole point. If I had reported accuracy, the conclusion would have been
that data quality hardly matters. The metric would have been technically correct and practically
useless.

Then the two cleaning steps behaved very differently.

Median imputation helped when values were missing. At 20% missing cells it raised F1 from 0.36
to 0.42. A missing value is gone, so the median is a guess, but a useful one.

Outlier clipping did not help with noise. In the first round it made things worse: F1 fell from
0.35 to 0.29 at the highest noise level. The explanation I find most plausible is about the
shape of the damage. Noise does not create a handful of extreme outliers; it shifts every value
a little. Clipping targets the first problem, and the values it removes sit in the tails, where
failure precursors such as high torque and long tool wear live.

## Then the result changed

I did not want to publish a conclusion resting on one split of one dataset, so I repeated the
focused experiment on five more splits, wrote my hypotheses down before running them, and
separated imputation from clipping in a controlled comparison.

The imputation result held. It improved F1 in all five new splits, by 0.06 on average.

The clipping result did not hold cleanly. Across the five new splits the effect changed sign:
two splits positive, three negative, average minus 0.039. The average still points the same way,
but the direction is not reliable. A related result, that clipping cost performance even on
clean data, did not replicate at all: three of five splits went the other way.

That was uncomfortable to write down, and it is the most honest part of the project. The
strongest version of the claim I can defend is narrower: in this setting, clipping does not
reliably repair measurement noise and tends to make it slightly worse, but the effect is small
and split-dependent.

## Why the metrics disagreed

The other thing that changed my reading was the threshold.

A classifier outputs a score. A threshold turns scores into labels. I had fixed it at 0.5 for
comparability, which is standard practice in a controlled experiment, but it means recall partly
reflects the threshold rather than the model.

ROC-AUC stayed around 0.96 across conditions. When I chose a threshold by cross-validation
inside the training data, without touching the test set, recall for the damaged models rose from
about 0.22 to between 0.63 and 0.74. Precision fell from roughly 0.88 to 0.58.

So a large part of the "deterioration in failure detection" was an operating-point effect. The
models still ranked failures well; at 0.5 they were simply raising very few alarms. That is not
a free fix. Lowering the threshold buys recall with false alarms, and whether that is a good
trade depends on what each error costs.

## Where this sits in the literature

The project was inspired by a paper by Fardina Alam and Amarda Shehu in Biomolecules (2022) on
generating realistic distance maps of protein structures. They ask how the size, quality and
composition of a training set affect a generative model's ability to learn structural patterns.

Their finding that stayed with me is that effects can be metric-specific. Lower-quality input
damaged the model's ability to reproduce long-range structural contacts while leaving
short-range contacts largely intact. In my much simpler setting the same pattern appeared:
cleaning helped one metric under one kind of damage and did not help under another.

The connection is methodological, not a reproduction. Their domain, models and evaluation are
different, and I have no affiliation with that research.

## What this does not show

One synthetic dataset, one model family, simulated damage. Missing values are random rather than
structured, and noise is added by a mechanism I designed rather than measured from a real
sensor. Real sensor loss often relates to the value itself, which is harder.

With 68 failures in the test set, one record moves recall by about 1.5 points. Small differences
should not be over-read, and I report spread across runs rather than significance tests, because
five repeats of one dataset are not five independent populations.

None of this supports a deployment claim.

## What I am still working on

Two questions interest me more than the ones I answered.

First, what happens when damage is structured rather than random? Missingness that arrives in
blocks, by sensor or by shift, is closer to what happens in a plant, and it may behave
differently.

Second, how should cleaning be chosen? It is usually chosen by convention. A better approach
would diagnose the damage, choose a treatment, and verify that it helped rather than assuming
it. That requires more statistics than I have now, which is part of why I am going to graduate
school.

The habit I take from this project is simple: before trusting a model, ask what happened to its
data, and make the answer measurable.

Code, notebooks, results and the full report:
https://github.com/sakethdonepudi/data-first

## References

Alam, F. F., & Shehu, A. (2022). Data Size and Quality Matter: Generating
Physically-Realistic Distance Maps of Protein Tertiary Structures. *Biomolecules*, 12(7), 908.
https://doi.org/10.3390/biom12070908

Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository.
https://doi.org/10.24432/C5HS5C

Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC
Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432.
https://doi.org/10.1371/journal.pone.0118432
