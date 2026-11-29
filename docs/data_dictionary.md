# Data Dictionary — AI4I 2020 Predictive Maintenance Dataset

All figures on this page were computed from `data/raw/ai4i2020.csv` (SHA-256
`dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`) and are
reproduced in `notebooks/01_data_exploration.ipynb`.

- **Source:** UCI Machine Learning Repository, dataset 601
- **DOI:** [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C)
- **License:** CC BY 4.0
- **Downloaded:** 2026-11-28
- **Dimensions:** 10,000 rows × 14 columns
- **Missing values in the published file:** none
- **Duplicate rows:** none

The dataset is synthetic. It was generated to resemble predictive maintenance data
from a milling process and does not describe real machines. See
the dataset's introductory paper (Matzka, 2020) in `references/bibliography.bib`.

---

## Columns

| Column | Stored type | Role in this study | Values / range | Mean (SD) |
|---|---|---|---|---|
| `UDI` | integer | identifier, excluded | 1 to 10,000 | 5,000.5 (2,886.9) |
| `Product ID` | string | identifier, excluded | 10,000 distinct values, prefix L/M/H | not applicable |
| `Type` | string | feature, one-hot encoded | `L` (6,000), `M` (2,997), `H` (1,003) | not applicable |
| `Air temperature [K]` | float | feature | 295.3 to 304.5 | 300.00 (2.00) |
| `Process temperature [K]` | float | feature | 305.7 to 313.8 | 310.01 (1.48) |
| `Rotational speed [rpm]` | integer | feature | 1,168 to 2,886 | 1,538.78 (179.28) |
| `Torque [Nm]` | float | feature | 3.8 to 76.6 | 39.99 (9.97) |
| `Tool wear [min]` | integer | feature | 0 to 253 | 107.95 (63.65) |
| `Machine failure` | integer | **target** | 0 (9,661), 1 (339) | 0.0339 (0.181) |
| `TWF` | integer | target-derived, excluded | 0/1, 46 positives | not used |
| `HDF` | integer | target-derived, excluded | 0/1, 115 positives | not used |
| `PWF` | integer | target-derived, excluded | 0/1, 95 positives | not used |
| `OSF` | integer | target-derived, excluded | 0/1, 98 positives | not used |
| `RNF` | integer | target-derived, excluded | 0/1, 19 positives | not used |

`Rotational speed` and `Tool wear` are stored as integers but are measurements that
were rounded during generation, not counts or categories.

---

## Feature definitions

These descriptions summarise how the dataset's authors document the generation
process. They are not observations from this study.

| Feature | Documented generation |
|---|---|
| `Air temperature` | Random walk, normalised to a standard deviation of 2 K around 300 K |
| `Process temperature` | Random walk with standard deviation 1 K, added to air temperature plus 10 K |
| `Rotational speed` | Derived from a 2,860 W power requirement, with normally distributed noise |
| `Torque` | Normal around 40 Nm with SD 10 Nm, truncated at zero |
| `Tool wear` | Minutes of tool use, with quality variants adding 5/3/2 minutes (H/M/L) |
| `Type` | Product quality variant: low, medium, high |

Observed in the data: the mean air-to-process temperature gap is 10.00 K, which matches
the documented construction. Torque and rotational speed correlate at r = −0.88, the
expected signature of roughly constant power.

---

## Target and failure modes

`Machine failure` is 1 if any of five failure modes occurred. The published
documentation states this, and it is mostly true in the data, but not exactly:

| Check | Count |
|---|---|
| Rows where at least one mode flag is 1 | 348 |
| Rows where `Machine failure` is 1 | 339 |
| Rows where the OR of flags equals the target | 9,973 |
| Rows where they disagree | **27** |
| `RNF` flagged but target = 0 | 18 |
| Target = 1 but no mode flagged | 9 |

Because the flags are recorded only when a failure occurs, they are unavailable at
prediction time and are excluded regardless of whether they reconstruct the target
exactly. `UDI` and `Product ID` are excluded because they identify records rather than
describe them.

The four remaining numeric failure modes are documented threshold rules (for example,
overstrain when tool wear × torque exceeds a variant-specific limit). They were not
used to build features, because doing so would embed knowledge of the failure
mechanism that the model is supposed to learn.

---

## Missingness and duplicates

The published file is complete: 0 missing cells, 0 duplicate rows and 0 duplicate
measurement records once `UDI` and `Product ID` are removed. Any missingness in this
study is introduced deliberately, in `src/corruption.py`, and only to training data.

This matters for the experimental design: corruption is the only source of missing
values, so the difference between Condition B and Condition C is entirely attributable
to the cleaning step.

---

## Target distribution and its consequences

| | Count | Share |
|---|---|---|
| No failure | 9,661 | 96.61% |
| Failure | 339 | 3.39% |

In the stratified test split (2,000 rows) there are 68 failures. Each failure is
therefore about 1.5% of the test set, so recall and F1 move in visible steps when a
handful of records change class. Differences smaller than about 0.015 in these metrics
should be read as one record, not as a precise effect.

---

## Data quality used in this study

| Property | Value |
|---|---|
| Rows | 10,000 |
| Training rows | 8,000 |
| Test rows | 2,000 |
| Training failures | 271 |
| Test failures | 68 |
| Numeric model features | 5 |
| Encoded model inputs | 8 (5 numeric + 3 one-hot `Type`) |
| Excluded columns | 7 (`UDI`, `Product ID`, 5 failure-mode flags) |
| Decision threshold | 0.50 |

See the technical report (`docs/technical_report.pdf`) for the reasoning behind each choice.
