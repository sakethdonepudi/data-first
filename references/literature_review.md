# Literature Review

> **Status: not started.** This file is a placeholder created in Phase 1 so the
> repository structure is complete. It will be written in Phase 8, after the
> experiments, so that the discussion of prior work is informed by what was actually
> observed. Nothing below is a claim of results.

## Anchor reference

Alam, F. F., & Shehu, A. (2022). *Data Size and Quality Matter: Generating
Physically-Realistic Distance Maps of Protein Tertiary Structures.* Biomolecules, 12(7),
908. https://doi.org/10.3390/biom12070908

## Why this paper

It treats training-data size and quality as variables that affect predictive
performance, rather than as fixed background conditions. DATAFIRST borrows that framing
and applies it to a much simpler tabular problem: does deliberate damage to training data
measurably reduce performance, and does basic cleansing recover it?

The relationship is one of *inspiration*, not reproduction. The domain (protein
structural biology), the models (deep generative models) and the scale are all different.

## To be added in Phase 8

- What the paper actually does, method by method, and which of its claims transfer.
- Why tabular industrial data makes a useful contrast case.
- Prior work on missing-data imputation and its effect on classifier performance
  (e.g. classic treatments of mean/median imputation vs. multiple imputation).
- Prior work on measurement error / label noise and its effect on tree ensembles.
- Where this small study's design is weaker than the literature, stated plainly.
- Full reference list with DOIs.
