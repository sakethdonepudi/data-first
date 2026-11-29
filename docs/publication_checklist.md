# Publication Checklist

Status as of 2026-11-29. Nothing has been pushed to GitHub and nothing has been published on
LinkedIn. Publication requires the author's explicit approval.

**Done** means verified in this repository. **Pending** means it needs the author.

---

## 1. Dataset

| Item | Status | Evidence |
|---|---|---|
| Official source | Done | UCI dataset 601, `src/config.py` |
| Raw file preserved | Done | `data/raw/ai4i2020.csv`, never edited |
| SHA-256 recorded and verified | Done | `dc6630cd…bc8a8e`, checked on load |
| Download date and license | Done | 2026-11-28, CC BY 4.0, `data/README.md` |
| Schema validated | Done | `data_loader.validate_schema`, tests |
| Duplicate checks at four column scopes | Done | `docs/v1_v2_audit.md` |
| Data dictionary | Done | `docs/data_dictionary.md` |
| Attribution | Done | README, LICENSE, report |

## 2. Experimental integrity (V1)

| Item | Status | Evidence |
|---|---|---|
| Leakage columns excluded | Done | `config.DROP_COLUMNS`, asserted |
| Target excluded from inputs | Done | `make_features`, asserted |
| Single fixed test set | Done | `data/processed/split_indices.npz` |
| No train/test contamination | Done | disjoint and untouched-test tests |
| Corruption reproducible | Done | same-seed equality tests |
| Rates exactly as requested | Done | exact cell-count tests |
| Target preserved | Done | target-series test |
| Matched B/C samples | Done | `pair_id`, results test |
| Training-only preprocessing | Done | pipeline tests |
| Consistent model configuration | Done | single hyperparameter string |
| Test set untransformed by cleaning | Done | metadata note and tests |
| V1 artefacts frozen and unchanged | Done | `results/v1/`, 72 runs, tests |

## 3. Experimental integrity (V2)

| Item | Status | Evidence |
|---|---|---|
| Hypotheses written before the run | Done | `docs/hypotheses_v2.md`, committed first |
| Five additional splits predetermined | Done | seeds 2024–2028 in config |
| Splits reproducible and disjoint | Done | `tests/test_robustness.py` |
| Matched conditions within a split | Done | one test matrix per split, tests |
| Ablation arms on identical data | Done | `pair_id` completeness test |
| Threshold selection uses training only | Done | no test argument, asserted |
| Physical invariants preserved by coupled noise | Done | gap and power tests |
| Coupled magnitude matched and documented | Done | docstrings, report, R8 |
| Majority baseline with explicit conventions | Done | `src/baselines.py`, tests |
| Statistics match the resampling unit | Done | split vs seed, report |
| No significance tests | Done | stated in report and methodology |
| V1 claims corrected where not consistently supported | Done | audited table in methodology |

## 4. Execution

| Item | Status | Evidence |
|---|---|---|
| V1 smoke and full runs | Done | `results/v1/` |
| V2 smoke run | Done | reduced suite executed before the full run |
| V2 full run | Done | `results/v2/`, 64 ablation + 50 robustness runs |
| Notebooks 01–06 executed from clean kernels | Done | outputs stored |
| V1 figures retained | Done | `results/v1/figures/` |
| V2 figures generated | Done | nine figures, PNG and SVG |
| Automated tests executed | Done | 125 tests, all passing |
| Reproducibility check | Done | see Section 6 |
| PDF report | Done | `docs/technical_report.pdf`, pandoc + typst |

## 5. Citation verification

| Reference | Verified how | Status |
|---|---|---|
| Alam & Shehu 2022, 10.3390/biom12070908 | Full text read from PMC9313347; DOI resolved | Verified |
| Sambasivan et al. 2021, 10.1145/3411764.3445518 | Crossref metadata | Verified |
| Jadhav et al. 2019, 10.1080/08839514.2019.1637138 | Crossref metadata | Verified |
| Saito & Rehmsmeier 2015, 10.1371/journal.pone.0118432 | Crossref metadata | Verified |
| Matzka 2020 conference paper, 10.1109/AI4I49448.2020.00023 | Crossref metadata | Verified |
| Matzka 2020 dataset, 10.24432/C5HS5C | UCI dataset page | Verified |
| Gupta et al. 2021, 10.1145/3447548.3470817 | Crossref metadata and IBM Research page | Verified |
| Little & Rubin 2019 | Standard reference; book, no DOI | Verified bibliographically |
| Pedregosa et al. 2011 | Standard reference; JMLR page | Verified |

Dr. Alam's current position was checked against UMD department and program pages. The paper
itself lists George Mason University, where the research was done in 2022. The distinction is
stated in the literature review, and no supervision or affiliation is implied.

## 6. Documentation

| Item | Status |
|---|---|
| README, 60-second readable | Done |
| Technical report with V1 and V2 | Done |
| Methodology with design and corrections | Done |
| Independent V1 audit | Done |
| Pre-registered V2 hypotheses | Done |
| Reviewer simulation, 20 issues | Done |
| Data dictionary | Done |
| Literature review, citations verified | Done |
| Learning path, 50 questions with answers | Done |
| Project walkthrough, 13 modules | Done |
| Learning journal | Done, Phase 1–9 scaffold |
| LinkedIn article draft | Done, pending author review |
| LinkedIn post draft | Done, pending author review |
| Limitations and negative results | Done |

## 7. Reproducibility

| Item | Status | Notes |
|---|---|---|
| Dependencies pinned | Done | six direct dependencies plus `requirements-lock.txt` with all 107 |
| Python pinned | Done | 3.11.9 |
| Dataset checksum | Done | verified |
| Source commit recorded | Done | `results/v2/run_metadata.json` |
| Working-tree state recorded | Done | same file |
| OS and hardware recorded | Done | platform, machine, CPU count |
| Split and corruption seeds recorded | Done | same file |
| Second full run compared | Done | worst difference 0.0 across all metrics and counts; training times vary |
| V1 reproduction does not overwrite the archive | Done | `--out-dir results/repro_v1` |
| Notebook execution commands documented | Done | README and report |

## 8. Publication hygiene

| Item | Status |
|---|---|
| No credentials or API keys in tracked files | Done |
| No personal assessment scores in the repository | Done, kept in gitignored `.context/` |
| No private application material | Done |
| No machine-specific absolute paths in tracked files | Done, checked |
| Dataset not redistributed | Done |
| Git history inspected for sensitive content | Done |
| No fabricated affiliation or supervision | Done |
| AI assistance acknowledged | Done |

## 9. Pending author actions

1. Read `docs/technical_report.md` end to end and correct anything that does not match your
   own account.
2. Review both LinkedIn drafts. Several sentences state understanding provisionally.
3. Complete the learning phase: `docs/LEARN_DATAFIRST.md`, then the 50 questions.
4. Decide whether the learning journal should be public in its current form.
5. Approve the push. No remote changes have been made.

## 10. Known issues carried forward

| Issue | Impact | Handling |
|---|---|---|
| Single dataset, one model family | External validity | Stated everywhere, not claimed otherwise |
| Clipping effect split-dependent | V1 claim weakened | Reported as mixed, not selected away |
| Class weighting untested | Absolute metrics depend on it | Documented limitation |
| Threshold tuned for F1 | Out-of-fold selection estimate may be optimistic; test metrics untouched | Stated precisely, precision/recall reported |
| Notebook prose has fixed numbers | Drift on rerun | V1 artefacts frozen; documented |
| V1 metadata points at pre-results commit | Reader confusion | Explained in `results/v1/README.md` |
