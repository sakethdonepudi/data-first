# DATAFIRST: When Cleaning Data Helps, and When It Hurts

**A controlled empirical study of training data quality and machine learning performance in
industrial predictive maintenance.**

---

## Overview

Data cleaning is usually treated as an unconditional good. This project tests that assumption
with a controlled experiment: one Random Forest configuration, one dataset, and training data
that is deliberately damaged and then repaired.

The study asks under what conditions cleaning improves or degrades predictive performance. It
reports a robust positive result for median imputation under missingness, a conditional and
inconsistent result for IQR clipping under measurement noise, and a demonstration that accuracy
can conceal the loss of failure detection entirely.

The work is an independent, reproducible empirical investigation. It does not propose a new
algorithm and does not claim deployment readiness.

## Research question

> Under what conditions does data cleaning improve or degrade machine learning performance when
> training data contains missing values and measurement errors?

Four supplementary questions follow: how corruption affects performance, whether remediation
depends on the type of corruption, whether accuracy conceals poor failure detection, and how
classification thresholds change the picture.

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i),
UCI Machine Learning Repository, DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C),
CC BY 4.0.

- 10,000 synthetic industrial records, 14 columns.
- Target: `Machine failure`, 339 positives (3.39%).
- Model inputs: five numeric sensors plus a one-hot product type.
- Excluded: `UDI`, `Product ID`, and the five failure-mode flags, which exist only after a
  failure and would leak the label.
- No missing values or duplicate records in the published file. All damage in this study is
  injected deliberately.

The dataset is not redistributed. The loader downloads it from UCI and verifies its SHA-256.
Column definitions and measured statistics are in [docs/data_dictionary.md](docs/data_dictionary.md).

## Methodology

A single stratified 80/20 split is created once (V1) and five additional predetermined splits
are used for robustness (V2). Every model is evaluated once on an untouched test set.

| Condition | Training data |
|---|---|
| A | Original features |
| B | Corrupted features (missing cells or measurement noise) |
| C | The same corrupted features after cleaning |

- **Missingness:** 5%, 10% or 20% of numeric training cells set to NaN.
- **Noise:** Gaussian error on every numeric cell, with σ equal to 5%, 10% or 20% of that
  feature's standard deviation.
- **Cleaning:** median imputation plus IQR clipping, fitted on corrupted training data only.
- **Ablation:** none, impute only, clip only, and both, on identical corrupted data.
- **Model:** Random Forest, 300 trees, `balanced_subsample`, fixed seed and threshold.
- **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, average precision, confusion
  matrix, plus a threshold chosen by five-fold cross-validation inside the training data.

The test set is never corrupted, imputed or clipped. A second full run reproduced every metric
and count exactly.

## Key results

1. **The accuracy illusion.** Every condition, including a majority-class baseline that detects
   no failures, scores between 0.966 and 0.981 accuracy. F1 over the same conditions ranges from
   0.294 to 0.614, and recall from 0.00 to 0.456.
2. **Imputation is a robust partial repair for missing cells.** F1 rises from 0.359 to 0.417
   under 20% missing cells in the ablation, and improves in all five additional splits (mean
   +0.065, range +0.019 to +0.113).
3. **Clipping is not a reliable repair for diffuse noise.** It lowers F1 in the original split
   (0.350 to 0.294 at 20% noise) and in the ablation (−0.056), but across five additional splits
   the direction is mixed: two improve, three worsen, mean −0.039.
4. **Much of the detection loss is a threshold effect.** ROC-AUC stays near 0.96. For the
   corrupted conditions, a training-only threshold raises recall from 0.18–0.28 to 0.62–0.74,
   at a precision cost of 0.26–0.32.

![Accuracy says every model is fine. Recall says otherwise.](results/v2/figures/v2_fig01_accuracy_illusion.png)

![Does the direction survive new splits?](results/v2/figures/v2_fig06_split_robustness.png)

![Which preprocessing step changes performance?](results/v2/figures/v2_fig07_ablation.png)

## Related work

The full bibliography is in [references/bibliography.bib](references/bibliography.bib) (18
verified sources). The studies below are the closest directly relevant work.

- **Saito and Rehmsmeier (2015).** Precision-recall curves are more informative than ROC curves
  under class imbalance, which explains why accuracy misleads here.
  https://doi.org/10.1371/journal.pone.0118432
- **Little and Rubin (2019).** The MCAR/MAR/MNAR framework for missing data, which makes the
  missingness result conditional on random removal.
  https://doi.org/10.1002/9781119482260
- **Li et al. (2021), CleanML.** Across 14 datasets and five error types, cleaning often helps
  but can also harm, which is consistent with the mixed clipping result.
  https://doi.org/10.1109/ICDE51399.2021.00009
- **Mohammed et al. (2025).** A broader tabular study showing that quality effects depend on the
  dimension, the algorithm and the polluted pipeline stage.
  https://doi.org/10.1016/j.is.2025.102549
- **Jäger and Biessmann (2024).** A defect-aware cleaning method that improves downstream
  performance in most cases, in contrast to a generic pipeline.
  https://proceedings.mlr.press/v238/jager24a.html
- **Alam and Shehu (2022).** A methodological precedent for varying training quality
  deliberately and finding metric-specific effects, in a different domain.
  https://doi.org/10.3390/biom12070908
- **Breiman (2001).** The Random Forest algorithm used, fixed across all conditions.
  https://doi.org/10.1023/A:1010933404324
- **Matzka (2020).** The AI4I 2020 dataset and its five failure modes.
  https://doi.org/10.24432/C5HS5C

Saito and Rehmsmeier, Little and Rubin, and Alam and Shehu informed the original V1 design.
CleanML, Mohammed et al., Jäger and Biessmann, and several other entries in the bibliography
were identified after the experiments; they provide context and comparison and did not inspire
the original study.

## Limitations

- Synthetic data; simulated MCAR missingness rather than structured sensor loss.
- One model family, with class weighting fixed and untested against alternatives.
- No validated sensor-noise model; independent and coupled mechanisms are both approximations.
- Five overlapping splits of one dataset are repeated designs, not independent populations.
- 68 test failures, so small differences are one or two records; no significance claims.

## Reproduction

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

python -m src.data_loader
python -m src.run_experiments --out-dir results/repro_v1   # V1, does not overwrite results/v1
python -m src.run_v2                                       # V2 suite into results/v2
python -m unittest discover -s tests -t .                  # 125 tests
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

A fast smoke run of the second suite is available with `python -m src.run_v2 --smoke`.

## Technical report

The complete report, including methodology, results, discussion, limitations and all references,
is available as a PDF: [docs/technical_report.pdf](docs/technical_report.pdf).

## Repository structure

```
data/                 dataset download and split indices (data files gitignored)
notebooks/            01-06, executed
src/                  acquisition, preprocessing, corruption, models, experiments
results/v1/           frozen V1 results and figures
results/v2/           V2 results, metadata and figures
tests/                125 automated checks
references/           bibliography.bib (18 verified sources)
docs/                 data dictionary and technical report PDF
README.md  ·  LICENSE  ·  requirements.txt  ·  requirements-lock.txt
```

## License and attribution

Code and analysis: MIT, see [LICENSE](LICENSE).

Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0,
https://doi.org/10.24432/C5HS5C. Not redistributed; the loader verifies its checksum.

## AI-assisted development

Implementation, experiment scaffolding and drafting were developed with AI assistance. The
author retains responsibility for the design, interpretation and review. The study of the
methods continues.

---

*Saketh Donepudi, 2026. Independent study. Not affiliated with, supervised by, or endorsed by
the authors of any cited work.*
