# DATAFIRST

### From Data Cleaning to Machine Learning: An Experimental Study of Data Quality and Predictive Performance

Can basic data cleansing improve a machine learning model when its training data is
damaged? This repository answers that question with a small, fully reproducible
experiment on the AI4I 2020 predictive maintenance dataset. One Random Forest
configuration is trained under three conditions — clean data, corrupted data, and the
same corrupted data after cleaning — and every model is scored once on the same untouched
test set. The result is partly a confirmation and partly a negative finding: imputation
recovers performance when values are missing, while outlier clipping does not repair
measurement noise and carries a cost of its own.

---

## Motivation

I have spent several years working with industrial databases, data processing and data
cleansing, and now work as a data analyst. In that work, the hardest questions are rarely
about model architecture. They are about whether a sensor reading can be trusted, whether
a blank means "no measurement" or "no problem", and how much confidence a dashboard
deserves when its inputs are imperfect.

This project takes that professional question into a setting where it can be measured
precisely: a dataset small enough to run end to end, large enough to be non-trivial, and
synthetic enough that every injected error is known exactly. It is an introductory
independent study, not faculty-supervised research, and it does not claim scientific
novelty. Its value is methodological: a controlled comparison, reported honestly,
including where the hypothesis fails.

## Research question

> Can basic data cleansing improve the predictive performance of a machine learning model
> when its training data contains missing values and measurement errors?

Secondary questions: how missing data and measurement noise each affect performance, how
much of the loss simple preprocessing can recover, whether severity matters, and why
accuracy alone misleads when failures are rare.

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i),
UCI Machine Learning Repository, 10,000 synthetic industrial records, 14 columns.

| | |
|---|---|
| Target | `Machine failure` (339 positives, 3.39%) |
| Model inputs | 5 numeric sensors + product type (one-hot) |
| Excluded | `UDI`, `Product ID`, and five failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) |
| License | CC BY 4.0, DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C) |
| Missing values | none in the published file; all damage in this study is injected |
| Duplicate rows | none |

The failure-mode flags are excluded because they are recorded only when a failure occurs.
They reconstruct the target in 9,973 of 10,000 records, so leaving them in would hand the
model the answer. The full audit, including the 27 disagreements, is in
[`docs/data_dictionary.md`](docs/data_dictionary.md).

## Design

```
                    raw AI4I data (10,000 rows)
                              |
                 stratified 80/20 split, seed 42
                    /                     \
          8,000 train rows            2,000 test rows
                              |        (never corrupted,
                              |         never imputed)
             +----------------+----------------+
             |                                 |
      Experiment A                       Experiment B
      clean features               inject missing cells / noise
             |                                 |
             |                       +---------+---------+
             |                       |                   |
             |                B: model as-is      Experiment C
             |                (native NaN)        median imputation
             |                                   + IQR clipping
             |                                   (fit on B only)
             |                       |                   |
             +-----------+-----------+---------+---------+
                         |
              same model, same threshold,
              same 2,000-row test set
                         |
                  metrics + figures
```

| Condition | Training data | Purpose |
|---|---|---|
| **A** | Original features | Reference |
| **B** | Corrupted features (5%, 10%, 20%) | Cost of damage |
| **C** | The same corrupted features, cleaned | Effect of remediation |

Corruption is applied to training data only, and each condition is repeated with five
corruption seeds. The model, threshold, split and test set never change. Missingness is
defined as a fraction of numeric cells; noise is defined as a magnitude relative to each
feature's standard deviation. Those are different quantities and are never conflated.

## Key findings

1. **Damage reduces performance, in both mechanisms.** F1 falls from 0.614 on clean data
   to 0.359 with 20% of training cells missing and to 0.350 with noise at 20% of each
   feature's standard deviation. Recall falls from 0.456 to roughly 0.22.
2. **Median imputation helps when values are missing, and more so as damage grows.** F1
   rises from 0.359 to 0.400 at 20% missing and from 0.495 to 0.520 at 10%. At 5% the
   effect is inside seed-to-seed variation.
3. **IQR clipping does not repair measurement noise.** It lowers F1 at every noise level,
   from 0.564 to 0.545 at 5% and from 0.350 to 0.294 at 20%. Thirteen of fifteen matched
   pairs move in the negative direction.
4. **The cleaning pipeline has a cost even on clean data.** Applying it to undamaged
   training data clips 387 values and lowers F1 from 0.614 to 0.600. Clipping removes tail
   values, and the tails contain much of the failure signal.
5. **Accuracy hides all of this.** Accuracy stays between 0.971 and 0.981 across
   conditions whose F1 ranges from 0.294 to 0.614. A trivial "never fail" model already
   scores 0.966.

The practical lesson is that cleaning is not a single action with a known sign. A
treatment helps when it matches the shape of the damage.

## Results

Mean over five corruption seeds. Experiment A is deterministic.

| Condition | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---|---|---|---|---|---|
| A · original | 0.9805 | 0.9394 | 0.4559 | **0.6139** | 0.9657 | 0.7803 |
| A + clipping (diagnostic) | 0.9800 | 0.9375 | 0.4412 | 0.6000 | 0.9690 | 0.7777 |
| B · missing 5% | 0.9784 | 0.8875 | 0.4176 | 0.5673 | 0.9631 | 0.7574 |
| B · missing 10% | 0.9765 | 0.9202 | 0.3382 | 0.4945 | 0.9631 | 0.7492 |
| B · missing 20% | 0.9726 | 0.8831 | 0.2265 | 0.3594 | 0.9629 | 0.6970 |
| C · missing 5% | 0.9783 | 0.8857 | 0.4147 | 0.5646 | 0.9639 | 0.7540 |
| C · missing 10% | 0.9770 | 0.8925 | 0.3676 | 0.5204 | 0.9632 | 0.7396 |
| C · missing 20% | 0.9732 | 0.8372 | 0.2647 | 0.4001 | 0.9604 | 0.6938 |
| B · noise 5% | 0.9786 | 0.9150 | 0.4088 | 0.5643 | 0.9645 | 0.7627 |
| B · noise 10% | 0.9761 | 0.9060 | 0.3324 | 0.4856 | 0.9670 | 0.7488 |
| B · noise 20% | 0.9725 | 0.8944 | 0.2176 | 0.3499 | 0.9563 | 0.6471 |
| C · noise 5% | 0.9778 | 0.9002 | 0.3912 | 0.5445 | 0.9671 | 0.7556 |
| C · noise 10% | 0.9752 | 0.8979 | 0.3059 | 0.4559 | 0.9659 | 0.7387 |
| C · noise 20% | 0.9712 | 0.8810 | 0.1765 | 0.2939 | 0.9583 | 0.6297 |
| B · combined 10% | 0.9737 | 0.9201 | 0.2500 | 0.3919 | 0.9632 | 0.7267 |
| C · combined 10% | 0.9740 | 0.8931 | 0.2676 | 0.4114 | 0.9643 | 0.7003 |

### Imputation recovers part of the loss from missing cells

![F1 across missingness levels](results/v1/figures/fig07_missingness.png)

### Clipping does not recover the loss from noise

![F1 across noise levels](results/v1/figures/fig08_noise.png)

### The cleaning pipeline costs something even on clean data

![Clipping diagnostic](results/v1/figures/fig11_clipping_diagnostic.png)

More figures: [`results/v1/figures/`](results/figures).

## Installation

Requires Python 3.11 (pinned in `.python-version`).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.check_environment          # versions, folders, dataset hash
```

## Reproduction

```bash
# 1. dataset (downloads from UCI and verifies SHA-256)
python -m src.data_loader

# 2. full experiment suite: A, B, C, figures, CSV/JSON results (~4 minutes)
python -m src.run_experiments

# 3. fast smoke run into results/smoke/ (never overwrites real results)
python -m src.run_experiments --smoke

# 4. tests (65 tests; result-file tests skip until step 2 has run)
python -m unittest discover -s tests -t .

# 5. notebooks, in order, from a clean kernel
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

Running the suite twice produced identical metrics (maximum absolute difference 0.0);
only training times differed. Details in
[`docs/methodology.md`](docs/methodology.md).

## Repository structure

```
data-first/
├── data/
│   ├── raw/                  # downloaded dataset (gitignored)
│   ├── processed/            # split indices (gitignored)
│   └── README.md
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_model.ipynb
│   ├── 03_data_corruption.ipynb
│   ├── 04_data_cleaning.ipynb
│   └── 05_comparative_analysis.ipynb
├── src/
│   ├── config.py             # features, seeds, split, hyperparameters
│   ├── data_loader.py        # download, checksum, schema, split
│   ├── preprocessing.py      # encoding + cleaning pipeline
│   ├── corruption.py         # missingness and noise
│   ├── evaluation.py         # model and metrics
│   ├── visualization.py      # all 11 figures
│   ├── run_experiments.py    # the single reproduction command
│   └── check_environment.py
├── results/
│   ├── figures/              # PNG + SVG
│   ├── experiment_results.csv
│   ├── summary_metrics.csv
│   ├── paired_differences.csv
│   ├── reference_predictions.csv
│   └── run_metadata.json
├── tests/                    # 65 unittest checks
├── references/
│   ├── literature_review.md
│   └── bibliography.bib
├── docs/
│   ├── methodology.md
│   ├── data_dictionary.md
│   ├── technical_report.md
│   ├── project_walkthrough.md
│   ├── learning_journal.md
│   ├── linkedin_article.md
│   ├── linkedin_post.md
│   └── publication_checklist.md
├── README.md
├── requirements.txt
├── LICENSE
└── .python-version
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/technical_report.md`](docs/technical_report.md) | Full report: abstract, method, results, discussion, limitations |
| [`docs/methodology.md`](docs/methodology.md) | Every design decision, with its reason and known limitation |
| [`docs/data_dictionary.md`](docs/data_dictionary.md) | Columns, roles, observed statistics, leakage audit |
| [`references/literature_review.md`](references/literature_review.md) | Anchor paper and supporting literature, with verified citations |
| [`docs/project_walkthrough.md`](docs/project_walkthrough.md) | Learning curriculum and 38 project-defense questions |
| [`docs/learning_journal.md`](docs/learning_journal.md) | Running notes per development phase |

## Related work

Alam, F. F., & Shehu, A. (2022). *Data Size and Quality Matter: Generating
Physically-Realistic Distance Maps of Protein Tertiary Structures.* Biomolecules, 12(7),
908. https://doi.org/10.3390/biom12070908

That paper studies how training-set quality, size and composition affect a generative
model of protein structures. It motivated the way this project treats data quality as an
experimental variable and expects effects to be metric-specific. The relationship is
methodological: different domain, different model class, different evaluation target, and
no collaboration with or supervision by its authors.

## Limitations

- Synthetic data, with cleaner relationships than real plant records.
- Simulated corruption: missingness is MCAR by construction, while real sensor loss is
  often MAR or MNAR.
- Noise is added independently per feature, which breaks the physical temperature and
  power relationships.
- One model family, one split, five corruption seeds. No statistical significance is
  claimed; the reported spread describes sensitivity to simulated damage.
- 68 test failures, so metrics move in steps of about 1.5 percentage points.
- The cleaning pipeline is a baseline (median imputation, 1.5×IQR clipping), not a
  state-of-the-art method.
- The test set is left untransformed, isolating the training-data effect from the effect of
  an inference-time pipeline.

## Future directions

Repeated splits and interval estimates; comparison with k-NN and iterative imputation;
coupled noise that preserves physical relationships; error applied at test time; structured
missingness; a second model family; and cost-sensitive evaluation with explicit weights for
missed failures and false alarms.

## Attribution and license

Code, notebooks and analysis: MIT, see [`LICENSE`](LICENSE).

Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository,
CC BY 4.0, https://doi.org/10.24432/C5HS5C. Not redistributed here; the loader fetches it
from the official archive.

Implementation of this study was developed with AI assistance, with the experimental design,
interpretation and review responsibilities retained by the author. The learning phase, in
which the methods are studied and defended, follows the project.

---

*Prepared by Saketh Donepudi, 2026. This is an independent study and is not affiliated with
or supervised by the University of Maryland or the authors of any cited work.*
