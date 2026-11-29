# LinkedIn launch post

*Draft. Claims about personal understanding remain provisional until the study phase is
complete.*

---

A model that predicts "no failure" every time scored 96.6% accuracy on my test data. It caught
zero failures.

That is why I ran a controlled experiment on data quality instead of trusting a single metric.

Using 10,000 industrial machine records, I trained one Random Forest on clean data, on
deliberately damaged data, and on the same damaged data after cleaning. F1 fell from 0.61 to
about 0.35 when 20% of training cells were missing or measurement noise was large. Accuracy
stayed near 0.98 throughout.

Median imputation helped with missing values: F1 rose from 0.36 to 0.42. Outlier clipping did
not help with noise. In the first round it hurt, but when I repeated the experiment on five
more splits the direction was mixed, so I report it as unreliable rather than proven.

Limitations: one synthetic dataset, one model, simulated damage, 68 test failures, and no
significance claims.

Full code, results and an honest write-up:
https://github.com/sakethdonepudi/data-first

If you work with messy industrial data, I would like to know whether cleaning has ever made
your results worse, and how you noticed.

Suggested image: `results/v2/figures/v2_fig01_accuracy_illusion.png`. It shows four models
scoring 0.97 to 0.98 accuracy while recall ranges from 0.00 to 0.46.

#DataScience #MachineLearning #DataQuality #DataCleaning #PredictiveMaintenance
