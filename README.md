# DATAFIRST: When Cleaning Data Helps, and When It Hurts

**A controlled empirical study of training data quality and machine learning performance in
industrial predictive maintenance.**

This title is not a claim that data cleaning matters more than model choice. The project
holds one model fixed, a Random Forest, and varies only the quality of its training data and
the cleaning applied to it. The question is when a data intervention helps, when it does
nothing, and when it makes things worse.

---

## The question

> Can appropriate data cleansing improve predictive performance when industrial training
> data contains missing values and measurement errors?

## What was done, in one paragraph

The AI4I 2020 predictive maintenance dataset (10,000 synthetic records, 3.39% failures) is
split once in V1 and five more times in V2. A single Random Forest configuration is trained
on clean data, on deliberately corrupted data, and on the same corrupted data after cleaning.
Corruption is either missing cells (5/10/20% of numeric training cells) or measurement noise
(σ = 5/10/20% of each feature's standard deviation). Cleaning is median imputation plus IQR
clipping. Every model is scored once on an untouched test set, at a fixed threshold and at a
threshold chosen by training-only cross-validation.

## Four findings

1. **The accuracy illusion.** Every condition, including a model that never predicts failure,
   scores between 0.966 and 0.981 accuracy. Over the same conditions F1 ranges from 0.294 to
   0.614, and recall from 0.00 to 0.456. Accuracy cannot tell a working model from a useless
   one, so it is reported only as context.

2. **Missing-data remediation works, and the result is robust.** Damage lowers F1 from 0.614 on
   clean data to about 0.35 at 20% missing cells or 20% noise. Median imputation recovers part
   of the missingness loss: 0.359 to 0.417 imputation-only in the ablation, and a gain in all
   five additional splits (mean +0.065, range +0.019 to +0.113).

3. **Clipping results are mixed across additional splits.** IQR clipping lowered F1 in the
   original split (0.350 to 0.294 at 20% noise) and in the ablation (−0.056), but across five
   additional splits the direction changed: two positive, three negative, mean −0.039. The
   apparent cost on clean data also did not replicate (mean +0.010). It is not a reliable
   repair for diffuse noise.

4. **Classification threshold trade-offs.** ROC-AUC stays near 0.96 while recall at the 0.5
   threshold falls to 0.18–0.22 for the damaged conditions. A threshold selected by
   training-only cross-validation raises recall to 0.62–0.74, at a precision cost of
   0.28–0.32. Much of the apparent detection loss is an operating-point effect, not a ranking
   collapse.

The honest summary: cleaning helped when it matched the kind of damage. Imputation is a
partial, robust repair for missing cells. Outlier clipping is not a reliable repair for
measurement noise, and its measured harm is smaller and less consistent than the first round
suggested.

![Accuracy says every model is fine. Recall does not.](results/v2/figures/v2_fig01_accuracy_illusion.png)

## V1 and V2

| | V1 | V2 |
|---|---|---|
| Purpose | Exploratory | Robustness and attribution |
| Splits | 1 (seed 42) | 5 additional (seeds 2024–2028) |
| Corruption seeds | 5 per condition | 2 per split, 5 per ablation |
| Remediation | one combined treatment | 2×2 ablation: none / impute / clip / both |
| Baseline | none | majority class, formally evaluated |
| Threshold | 0.5 only | 0.5 plus training-only cross-validated |
| Noise | independent only | independent plus physically coupled |
| Statistics | counts and spread | counts, spread, bootstrap intervals |
| Result | clipping hurts noise, costs on clean data | imputation robust; clipping claims weakened |

V1 artefacts are frozen under [`results/v1/`](results/v1). V2 artefacts are under
[`results/v2/`](results/v2). Nothing in V2 rewrites V1.

| Comparison | V1 | V2 (five new splits) |
|---|---|---|
| Missingness remediation | +0.041 F1 at 20% (combined treatment) | +0.065 mean, 5/5 (imputation only) |
| Clipping under noise | −0.056 F1 at 20% (combined; imputation is a no-op) | −0.039 mean, 2 up / 3 down |
| Clipping on clean data | −0.014 F1 | +0.010 mean, 3 up / 1 down / 1 flat |

## Four figures

**Does the direction survive new splits?**

![Split robustness](results/v2/figures/v2_fig06_split_robustness.png)

**Which step does what?**

![Remediation ablation](results/v2/figures/v2_fig07_ablation.png)

**Matched effects, one dot per corrupted dataset**

![Matched remediation effects](results/v2/figures/v2_fig05_matched_remediation.png)

**Physical consistency changes the corruption**

![Physical consistency](results/v2/figures/v2_fig09_physical_consistency.png)

## Why the negative result matters

Measurement noise does not produce a handful of extreme outliers. It shifts every value a
little. IQR clipping targets the first shape of problem and not the second, and the values it
removes sit in the tails, where failure precursors like high torque and long tool wear live.
That is a plausible mechanism and the ablation is consistent with it, but the across-split
result shows the size of the effect is not stable. The project reports both.

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i), UCI
Machine Learning Repository, DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), CC BY 4.0.

- 10,000 rows × 14 columns, no missing values and no duplicate records.
- Target: `Machine failure`, 339 positives (3.39%).
- Model inputs: 5 numeric sensors + one-hot product type.
- Excluded: `UDI`, `Product ID`, and `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.
- The failure-mode flags reconstruct the target in 9,973 of 10,000 rows. The 27 exceptions are
  counted, not explained away.
- Not redistributed: `src/data_loader.py` downloads it and verifies SHA-256.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt      # direct dependencies
# or, for the exact environment used here (107 pinned packages):
# .venv/bin/pip install -r requirements-lock.txt
.venv/bin/python -m src.data_loader

# V1 (writes to a separate folder, does not overwrite the archive)
.venv/bin/python -m src.run_experiments --out-dir results/repro_v1

# V2 suite, ~7 minutes
.venv/bin/python -m src.run_v2

# tests (125 checks)
.venv/bin/python -m unittest discover -s tests -t .

# notebooks, from a clean kernel
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

A smoke version of V2 runs in about a minute:

```bash
.venv/bin/python -m src.run_v2 --smoke
```

The V2 suite records its source commit, environment, dataset checksum, split seeds, corruption
seeds and model configuration in `results/v2/run_metadata.json`.

## Repository

```
data-first/
├── data/                     dataset and split indices (gitignored)
├── notebooks/                01–06, executed, documenting V1 and V2
├── src/
│   ├── config.py             features, seeds, split, hyperparameters, V1/V2 paths
│   ├── data_loader.py        download, checksum, schema, splits
│   ├── preprocessing.py      encoding, imputation, clipping
│   ├── corruption.py         missingness, independent and coupled noise
│   ├── evaluation.py         model and metrics
│   ├── baselines.py          majority-class baseline
│   ├── ablation.py           2×2 remediation ablation
│   ├── robustness.py         five additional splits
│   ├── physics.py            physical consistency diagnostics
│   ├── thresholds.py         training-only threshold selection
│   ├── statistics.py         descriptive summaries and bootstrap intervals
│   ├── visualization.py      V1 figures
│   ├── v2_visualization.py   V2 figures
│   ├── run_experiments.py    V1 suite
│   ├── run_v2.py             V2 suite
│   └── check_environment.py
├── results/
│   ├── v1/                   frozen V1 artefacts and figures
│   └── v2/                   V2 tables, metadata and figures
├── tests/                    125 unittest checks
├── references/               literature review and bibliography
├── docs/
│   ├── technical_report.md   full report, V1 and V2
│   ├── methodology.md        design decisions and corrections
│   ├── v1_v2_audit.md        independent audit of V1
│   ├── hypotheses_v2.md      pre-registered hypotheses and analysis plan
│   ├── data_dictionary.md
│   ├── reviewer_simulation.md
│   ├── project_walkthrough.md
│   ├── LEARN_DATAFIRST.md    fifty defence questions with answers
│   ├── learning_journal.md
│   ├── linkedin_article.md
│   ├── linkedin_post.md
│   └── publication_checklist.md
├── README.md  ·  requirements.txt  ·  requirements-lock.txt  ·  LICENSE
```

## Documentation

| Document | What it answers |
|---|---|
| [Technical report](docs/technical_report.md) | Full method, results, discussion, limitations |
| [Methodology](docs/methodology.md) | Why each design decision was made, and what changed in V2 |
| [V1 audit](docs/v1_v2_audit.md) | Independent check of the first implementation |
| [Hypotheses](docs/hypotheses_v2.md) | What was predicted before V2, and what would count against it |
| [Reviewer simulation](docs/reviewer_simulation.md) | Twenty issues, their severity and resolution |
| [Data dictionary](docs/data_dictionary.md) | Every column, role and measured statistic |
| [Literature review](references/literature_review.md) | Anchor paper and supporting work, citations verified |
| [Learning path](docs/LEARN_DATAFIRST.md) | Concepts, fifty defence questions, three explanations |

## Related work

Alam, F. F., & Shehu, A. (2022). *Data Size and Quality Matter: Generating
Physically-Realistic Distance Maps of Protein Tertiary Structures.* Biomolecules, 12(7), 908.
https://doi.org/10.3390/biom12070908

The paper varies training-set quality, size and composition for a generative model of protein
structure, and finds metric-specific effects. This project borrows the framing for tabular
classification: data quality as an experimental variable, effects checked against more than one
metric. It is not a reproduction, and no supervision, collaboration or affiliation is claimed.

## Limitations

- Synthetic data and simulated corruption. Missingness is MCAR; real sensor loss is often MAR
  or MNAR and clustered.
- No validated noise model. Independent noise breaks physical relationships; the coupled
  mechanism preserves them at approximately matched magnitude but is not calibrated to a sensor.
- One model family, with `balanced_subsample` fixed. Absolute metrics depend on that choice.
- Five splits and five seeds of one dataset are repeated designs, not independent populations.
  No significance tests are performed.
- 68 test failures, so metrics move in steps of about 1.5 percentage points.
- The test set is never transformed, isolating the training-data effect from deployment-time
  preprocessing.

## License and attribution

Code, notebooks and analysis: MIT, see [LICENSE](LICENSE).

Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0,
https://doi.org/10.24432/C5HS5C.

## AI-assisted development

Implementation, experiment scaffolding and drafting were developed with AI assistance. The
author retains responsibility for the design, the interpretation and the review, and the
learning phase follows the project. Claims of personal understanding in the LinkedIn drafts
remain provisional until that phase is complete.

---

*Saketh Donepudi, 2026. Independent study. Not affiliated with or supervised by the University
of Maryland or the authors of any cited work.*
