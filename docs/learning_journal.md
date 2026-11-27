# Learning Journal

A running record of what I actually understood at each phase — not a summary of what the
code does. Entries are written after the discussion for that phase, and unanswered
questions stay visible until they are answered.

**How to use this file**

- One section per phase, dated.
- Separate *what I did* from *what I now understand* from *what I still cannot explain*.
- Record wrong first intuitions. They are the most useful evidence of progress later.
- Leave assessment answers out until I have written them myself.

---

## Phase 1 — Environment and repository initialization

**Date:** 2026-11-28
**Status:** complete (assessment pending)

### What we did

- Inspected the repository: it was empty apart from an initial commit, with the remote
  already pointing at GitHub.
- Confirmed the local toolchain: Python 3.11.9 through pyenv, pip available, internet
  access working.
- Created a project-local virtual environment and installed the agreed scientific stack
  at pinned versions.
- Created the folder structure, `.gitignore`, `requirements.txt`, `.python-version`,
  `README.md`, and the first two source files.
- Registered the environment as a Jupyter kernel named `datafirst`.
- Ran `src/check_environment.py` to verify the setup end to end.

### Key ideas I should be able to explain

1. **Virtual environment.** A private folder of packages attached to one project. Without
   it, two projects needing different pandas versions would break each other.
2. **Pinning versions.** A version number is part of the experiment. If scikit-learn
   changes a default, an unpinned rerun is a different experiment.
3. **Single source of truth for settings.** `src/config.py` holds the feature list, seed,
   split and hyperparameters. Three conditions compared against each other must differ in
   exactly one thing — the training data — and that is only possible if everything else
   is defined once.
4. **Leakage.** `Machine failure` is the OR of `TWF`, `HDF`, `PWF`, `OSF`, `RNF`. Keeping
   those columns would let the model read the answer off the input. Identifiers (`UDI`,
   `Product ID`) are excluded for a different reason: they carry no generalisable signal.
5. **What is committed vs. what is regenerated.** Code, docs and figures are committed.
   Raw data and derived files are not; they are reproducible from a download script.

### Questions I was asked

1. Why does a virtual environment matter here, and what exactly would go wrong without
   one?
   - _Answer:_

2. `Machine failure` is the logical OR of five other columns. What is the model actually
   learning if those five columns are left in, and why would the resulting test score be
   meaningless?
   - _Answer:_

3. `requirements.txt` lists exact versions. Give one concrete way that an unpinned
   dependency could change this study's conclusions without anyone editing the
   experiment.
   - _Answer:_

4. *(Practical)* Run `src/check_environment.py`, open `src/config.py`, and explain in your
   own words what each of the four settings groups (`DROP_COLUMNS`,
   `NUMERIC_FEATURES` / `CATEGORICAL_FEATURES`, `RANDOM_STATE` / `TEST_SIZE`,
   `RF_PARAMS`) controls and why it lives in a shared file instead of a notebook.
   - _Answer:_

### Gaps to close

- Filled in after the discussion below.

### Commit for this phase

`chore: initialize project environment and repository structure`
