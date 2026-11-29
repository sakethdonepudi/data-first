# Independent Reviewer Simulation

A critical review written as if the project had been submitted to an experienced data
science instructor. The purpose is to find problems, not to defend the work. Severity is
judged by whether the issue could change a conclusion, not by how hard it is to fix.

Scale: **High** could invalidate a claim; **Medium** weakens a claim or its generality;
**Low** affects presentation or reproducibility hygiene.

---

## R1. V1 rested on a single train-test split

**Severity:** High
**Evidence:** `results/v1/run_metadata.json` records one split, seed 42. All V1 conclusions
compare conditions within that split.
**Problem:** differences between conditions could be split-specific. The reported
seed-to-seed spread covers corruption draws, not split draws.
**Correction:** V2 adds five predetermined splits with a focused condition set.
**Status:** Resolved for the headline conditions.
**Remaining:** five overlapping partitions of one dataset are still not independent
populations, and the V2 interval reflects that limitation.

## R2. V1's B/C contrast confounds two treatments

**Severity:** High
**Evidence:** Experiment C applies median imputation and IQR clipping together. The report
attributes the difference to "cleaning".
**Problem:** a gain could come from imputation, a loss from clipping, or both. V1's
clean-data clipping diagnostic was only indirect evidence.
**Correction:** V2 runs a 2×2 ablation (none, impute, clip, both) on identical corrupted
data.
**Status:** Resolved. The ablation shows the missingness gain is imputation's, and the noise
loss is clipping's, with clipping also offsetting part of the imputation gain.

## R3. No majority-class baseline in V1

**Severity:** Medium
**Evidence:** V1 compared accuracy against a hand-computed 96.6% figure in prose only.
**Problem:** a formal baseline is the standard reference for an imbalanced problem.
**Correction:** `src/baselines.py` evaluates the constant predictor with the same function
and reports all metrics, including the constant-score ROC-AUC convention (0.5).
**Status:** Resolved.

## R4. Fixed threshold confounds operating point with model quality

**Severity:** Medium
**Evidence:** V1 uses 0.5 everywhere. ROC-AUC stays near 0.96 while recall falls to 0.18.
**Problem:** "deterioration in failure detection" could be a threshold effect rather than a
ranking effect.
**Correction:** V2 selects a threshold by five-fold cross-validation inside training data and
reports both operating points.
**Status:** Resolved, and the result is important: much of the recall loss is recoverable by
threshold, at a precision cost.
**Remaining:** the out-of-fold F1 used to choose among candidate thresholds may be
optimistically biased; the held-out test metrics are not contaminated by selection. The report
states this distinction.

## R5. V1 overclaimed the clipping cost on clean data

**Severity:** High
**Evidence:** V1 reported F1 0.6139 → 0.6000 after clipping clean data and described it as
"a cost even on clean data".
**Problem:** that was one deterministic run on one split. V2's five new splits give deltas of
+0.013, +0.021, −0.025, 0.000 and +0.040: three positive, one negative, one zero. The mean is
+0.010.
**Correction:** the claim is withdrawn as a general statement. The README and report now say
that the cost observed in V1 did not replicate, and that clipping's effect on clean data is
small and split-dependent.
**Status:** Resolved by correcting the claim, not by defending it.
**Remaining:** the ablation on split 42 still shows a −0.014 F1 difference on clean data,
which is consistent with the V1 observation but not evidence of a general effect.

## R6. V1's clipping-under-noise result is directionally inconsistent across splits

**Severity:** High
**Evidence:** V1 had 13 of 15 negative pairs. V2's five splits give −0.047, +0.027, −0.123,
+0.000, −0.052: two positive, three negative, mean −0.039.
**Problem:** the sign is not reliable across splits, even though the average is negative and
the ablation on the original split is consistently negative.
**Correction:** the report separates the two statements: on the original split, clipping
reduced F1 in 13 of 15 matched pairs; across five new splits the direction was mixed. The
headline claim is reduced to "clipping does not reliably recover noise loss, and in this
setting tends to make it slightly worse".
**Status:** Reported as a partial contradiction. No attempt was made to select a favourable
split.

## R7. Independent noise is physically inconsistent

**Severity:** Medium
**Evidence:** V1's noise breaks the 10 K temperature gap and the speed–torque power
relationship; the diagnostics quantify it.
**Correction:** V2 adds a coupled mechanism that preserves both invariants at matched
magnitudes.
**Status:** Resolved as an experiment. The result is that a physically consistent mechanism
produces different absolute performance, which is exactly why the limitation mattered.
**Remaining:** neither mechanism is a validated sensor model. The coupled one is internally
consistent, not realistic.

## R8. The first V2 coupled-noise mechanism was miscalibrated

**Severity:** High (introduced during V2)
**Evidence:** the initial implementation used a lognormal multiplier with a 20% relative
standard deviation. Its F1 was 0.081 against 0.350 for independent noise, a difference far
too large to be explained by physical consistency.
**Problem:** the mechanisms were not like-for-like. Speed and torque were being perturbed by
roughly 20% of their values, not 20% of their standard deviations, so the comparison measured
magnitude, not coupling.
**Correction:** the mechanism was rewritten to perturb speed by `level × SD(speed)` and
rescale torque to hold power exactly, with a shared additive offset of `level × SD(air)` on
both temperatures. The induced standard deviations are now 0.20 for air, speed and wear,
0.27 for process temperature (same absolute offset on a smaller-SD feature) and 0.10 for
torque (rescaled by the speed ratio). The mismatch that remains is documented.
**Status:** Resolved before any V2 result was reported. The defect and its correction are
recorded in the audit trail.
**Remaining:** torque and process temperature are not at exactly the same marginal magnitude,
so the comparison is comparable rather than identical.

## R9. Recovery ratios can explode when the denominator is small

**Severity:** Medium
**Evidence:** V1's `recovery_f1` reaches −1.72 for a pair where corruption barely reduced F1.
**Problem:** dividing by a near-zero loss produces unstable numbers that invite over-reading.
**Correction:** V2 reports raw matched differences as the primary quantity, keeps recovery
ratios only as a secondary summary, returns NaN when there is no loss, and does not use the
ratio in any headline claim.
**Status:** Mitigated.
**Remaining:** the ratio is still present in the V1 artefacts, where it should be read with
care.

## R10. Many conditions, no multiplicity control

**Severity:** Medium
**Evidence:** V1 reports 35 matched pairs, V2 adds 50 robustness runs, 64 ablation runs and
21 threshold conditions.
**Problem:** scanning many conditions for the largest difference invites selection.
**Correction:** hypotheses and the analysis plan were written before the V2 run; the report
reports all conditions, not a selected subset; no significance claims are made.
**Status:** Mitigated by design and disclosure.
**Remaining:** the V1 findings were exploratory by construction, and V2 is presented as a
check on them, not as a confirmatory study.

## R11. Class weighting is untested

**Severity:** Medium
**Evidence:** `class_weight="balanced_subsample"` in every run; no unweighted comparison.
**Problem:** the choice raises recall and lowers precision, so the absolute metrics depend on
it. Another reasonable choice would shift the numbers.
**Correction:** none. Changing it in V2 would break comparability with V1.
**Status:** Unresolved, documented as a limitation.
**Remaining:** a model-selection study would be a separate project.

## R12. Test set is never transformed

**Severity:** Medium
**Evidence:** the cleaning pipeline is fitted and applied on training data only; the test set
is only structurally encoded.
**Problem:** deployment would also impute or clip incoming data. The experiment isolates
training-data quality but does not simulate deployment.
**Correction:** stated explicitly in methodology, report and limitations; a sensitivity run
would be a separate experiment.
**Status:** Unresolved by design, documented.

## R13. Small test set limits resolution

**Severity:** Medium
**Evidence:** 68 failures; one record changes recall by 1.5 percentage points.
**Problem:** differences of a few thousandths of F1 are one or two records.
**Correction:** the report quantifies the granularity and reports spread; no claim rests on
single-record differences.
**Status:** Unresolved, inherent to the dataset.

## R14. Synthetic data and simulated corruption limit external validity

**Severity:** High but unavoidable
**Evidence:** AI4I is generated; corruption is MCAR missingness and Gaussian noise.
**Problem:** real sensor loss is often MAR or MNAR and clustered; real drift is biased.
**Correction:** stated in the report, README and limitations; the paper makes no deployment
claim.
**Status:** Unresolved, and correctly so. It is the boundary of what this design can say.

## R15. Figure titles and annotations can overinterpret

**Severity:** Low (one instance was Medium)
**Evidence:** the V1 clipping figure was titled "Clipping alone removes signal from undamaged
data", an inference from a performance drop. It was corrected to "Clipping undamaged training
data lowers performance".
**Problem:** captions that state mechanisms are claims, not labels.
**Correction:** titles now describe measured quantities; interpretation lives in the text.
**Status:** Resolved.

## R16. Notebook prose contains fixed numbers

**Severity:** Low
**Evidence:** notebook 02 states the reference F1, recall and average precision in markdown.
**Problem:** if the suite is rerun with different settings, the prose can drift from the
outputs.
**Correction:** the numbers match `results/v1`; the notebooks are documented as V1 artefacts
and are not used to generate V2 results. A future version would template the numbers from the
results files.
**Status:** Accepted, documented.

## R17. V1 metadata points at a pre-results commit

**Severity:** Low
**Evidence:** `results/v1/run_metadata.json` records the Phase 1 commit with a dirty tree.
**Problem:** a reader may think the results were generated at that commit.
**Correction:** `results/v1/README.md` explains that the recorded commit is the state at run
time. V2 records its source commit before execution and states the same thing in its
metadata note.
**Status:** Resolved by documentation.

## R18. Duplicate checking could be vacuous

**Severity:** Low
**Evidence:** a full-row duplicate check yields zero trivially because `UDI` is unique.
**Correction:** the audit checks duplicates on all columns, on all non-identifier columns, on
model features only, and on features plus target. All are zero.
**Status:** Resolved.

## R19. Dataset documentation contradicts the data in two places

**Severity:** Low
**Evidence:** `Type` is 60/30/10 rather than the stated 50/30/20; the target and failure-mode
flags disagree in 27 rows.
**Problem:** a reader trusting the description would mis-specify a check.
**Correction:** both are measured and reported, with no speculative explanation of the cause.
**Status:** Documented.

## R20. Threshold selection optimises F1, which is then reported

**Severity:** Medium
**Evidence:** `select_threshold_cv` maximises out-of-fold F1; the test table then reports F1
at that threshold.
**Problem:** comparing many candidate thresholds on the same out-of-fold predictions can make
the winning out-of-fold F1 optimistic. This affects the selection estimate, not the held-out
test evaluation, which uses data the selector never sees.
**Correction:** the report distinguishes the two quantities and states that the comparison is
between operating points, with the threshold tuned for F1 specifically. Recall and precision
are reported separately so the trade-off is visible.
**Status:** Documented.

---

## Overall judgement

The strongest parts are the controls that do hold: one model, one split in V1, matched
corruption, a test set that is never touched, and a genuine negative result that survived
scrutiny. The weakest part is external validity, which no amount of internal validation can
fix for a single synthetic dataset.

The V2 work changed two V1 claims. That is the correct outcome of a robustness check, and it
is reported rather than hidden. A reviewer should treat the imputation finding as the robust
one and the clipping finding as suggestive but split-dependent.
