# Publication Checklist

Status as of 2026-11-29. Nothing has been pushed to GitHub and nothing has been published
on LinkedIn. Publication requires the author's explicit approval.

Legend: **Done** means verified in this repository. **Pending** means it cannot be completed
without the author.

---

## 1. Dataset

| Item | Status | Evidence |
|---|---|---|
| Official source used | Done | `src/config.py::DATASET_URL`, UCI dataset 601 |
| Raw file preserved unchanged | Done | `data/raw/ai4i2020.csv`, never edited |
| SHA-256 recorded and verified | Done | `dc6630cd...bc8a8e`, checked on every load |
| Download date recorded | Done | 2026-11-28, `data/README.md` |
| License verified | Done | CC BY 4.0, confirmed on the UCI dataset page |
| Schema validated | Done | `data_loader.validate_schema`, `tests/test_data.py` |
| Data dictionary complete | Done | `docs/data_dictionary.md` |
| Attribution present in README and LICENSE | Done | both files |

## 2. Experimental integrity

| Item | Status | Evidence |
|---|---|---|
| Leakage columns excluded | Done | `config.DROP_COLUMNS`, asserted in tests |
| Target excluded from inputs | Done | `make_features`, asserted in tests |
| Single fixed test set | Done | `data/processed/split_indices.npz`, 2,000 rows |
| No train/test contamination | Done | disjoint-index test, untouched-test test |
| Reproducible corruption | Done | same-seed equality tests |
| Corruption rates exactly as requested | Done | cell-count test and results test |
| Target labels preserved | Done | test asserting the target series is unchanged |
| Matched B/C samples | Done | `pair_id` join, results test |
| Training-only preprocessing | Done | fit/transform separation, tests |
| Consistent model configuration | Done | single hyperparameter string across all runs |
| Decision threshold consistent | Done | 0.5 everywhere, single value in results |
| Test set not transformed by cleaning | Done | documented in methodology and metadata |
| Hyperparameters not tuned on results | Done | no tuning performed; diagnostic reported separately |

## 3. Execution

| Item | Status | Evidence |
|---|---|---|
| Smoke run executed | Done | reduced run completed before the full suite; artefacts not committed |
| Full suite executed | Done | 72 runs in `results/experiment_results.csv` |
| All notebooks executed from a clean kernel | Done | outputs stored in all five notebooks |
| Results generated | Done | 5 result files in `results/` |
| Figures generated | Done | 11 figures, PNG and SVG |
| Automated tests executed | Done | 65 tests, all passing |
| Reproduction command verified | Done | second run, maximum metric difference 0.0 |

### Test summary

```
python -m unittest discover -s tests -t .
Ran 65 tests
OK
```

Coverage: dataset schema and checksum, leakage exclusion, split reproducibility and
disjointness, corruption reproducibility and rate accuracy, target and test-set
preservation, training-only preprocessing, metric validity, result-file consistency,
figure existence.

## 4. Documentation

| Item | Status |
|---|---|
| README complete | Done |
| Literature review complete, citations verified | Done |
| Technical report complete | Done |
| Methodology complete | Done |
| Data dictionary complete | Done |
| Learning curriculum complete | Done |
| Learning journal | Done (Phase 1 entry; later phases pending the learning work) |
| LinkedIn article drafted | Done, pending author review |
| LinkedIn post drafted | Done, pending author review |
| Limitations documented | Done, in report, methodology and README |
| Negative result reported | Done |

### Citation verification

| Reference | Verified how | Status |
|---|---|---|
| Alam & Shehu 2022, 10.3390/biom12070908 | Full text read from PMC9313347; DOI resolved | Verified |
| Sambasivan et al. 2021, 10.1145/3411764.3445518 | Crossref metadata | Verified |
| Jadhav et al. 2019, 10.1080/08839514.2019.1637138 | Crossref metadata | Verified |
| Saito & Rehmsmeier 2015, 10.1371/journal.pone.0118432 | Crossref metadata | Verified |
| Matzka 2020 conference paper, 10.1109/AI4I49448.2020.00023 | Crossref metadata | Verified |
| Matzka 2020 dataset, 10.24432/C5HS5C | UCI dataset page | Verified |
| Little & Rubin 2019 | Standard reference; book, no DOI | Verified bibliographically |
| Pedregosa et al. 2011 | Standard reference; JMLR page | Verified |

Dr. Alam's current position was checked against UMD department and program pages. The
paper itself lists George Mason University, where the research was done in 2022. This
distinction is stated in the literature review and no supervision or affiliation is implied.

## 5. Publication hygiene

| Item | Status | Notes |
|---|---|---|
| No sensitive data in tracked files | Done | checked for keys, tokens, e-mails, home paths |
| No personal assessment scores in the repository | Done | learning scores kept in a gitignored private file |
| No fabricated authorship or affiliation | Done | README and report state independence plainly |
| No unsupported claims | Done | negative result, limitations, no significance claims |
| No broken internal links | Done | link check performed |
| Git working tree reviewed | Done | see final report |
| Dataset not redistributed | Done | `data/raw` gitignored |
| AI assistance acknowledged | Done | README and technical report appendix |

## 6. Pending author actions

These cannot be completed by an assistant and are not marked done:

1. **Review the LinkedIn article and post.** Both are drafts. Claims of personal
   understanding must be checked by the author; several sentences are written
   provisionally.
2. **Read the technical report end to end.** Correct anything that does not match the
   author's own account of their professional experience.
3. **Complete the learning phase** in `docs/project_walkthrough.md`, including the 38
   defence questions.
4. **Decide on publication of the learning journal.** The current file is a scaffold; the
   author may prefer to keep it private.
5. **Approve the push.** No remote changes have been made.

## 7. Known issues

| Issue | Impact | Handling |
|---|---|---|
| Notebook markdown contains a few hard-coded reference numbers | Risk of drift if rerun with different settings | Numbers match `results/`; rerun regenerates outputs but not prose |
| Figures are large PNG and SVG | Repository size, about 6 MB total | Acceptable for figure quality |
| Five seeds only | Limits inference | Documented as a limitation, no significance claimed |
