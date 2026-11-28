# LinkedIn launch post

*Draft. To be reviewed and, if necessary, rewritten in the author's own voice before
publication.*

---

Does cleaning your data always make your model better?

I have spent much of my career around industrial data, where deciding whether a reading can
be trusted is part of the job. So I ran a controlled experiment on 10,000 machine records:
train one model on clean data, on deliberately damaged data, and on the same damaged data
after basic cleaning.

Two results stood out.

Median imputation helped when values were missing. At 20% of cells removed, F1 rose from
0.36 to 0.40.

Outlier clipping did not help with measurement noise. It lowered F1 at every level tested,
and applying the same clipping to clean data lowered F1 from 0.61 to 0.60. It removes the
tail values that carry failure signal.

Limitation: one synthetic dataset, one model, simulated damage, and small differences. I
report the spread across seeds rather than claiming significance.

Full code, notebooks and results:
https://github.com/sakethdonepudi/data-first

If you work with messy industrial data, I would like to hear whether this matches your
experience, especially where cleaning made things worse.

Suggested image: `results/v1/figures/fig10_recovery.png`, which shows the effect of cleaning
for each damaged dataset, with negative bars where cleaning hurt.

#DataScience #MachineLearning #DataQuality #DataCleaning #PredictiveMaintenance
