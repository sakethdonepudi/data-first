"""Majority-class baseline: always predict "no failure".

This baseline exists to make the accuracy problem concrete. It scores the same
accuracy as a useful model can, while detecting nothing, so it fixes the lower
bound that every other metric has to be read against.

Conventions used here, stated explicitly because they affect the numbers:

* With zero predicted positives, precision is 0/0. It is reported as 0.0, the
  scikit-learn `zero_division=0` convention. It is not "undefined".
* ROC-AUC for a constant score is 0.5, the standard convention: a constant score
  cannot rank records, so it is treated as a random ranking. This is defined only
  when both classes are present; with a single class, ROC-AUC is undefined (NaN).
* Average precision for a constant score equals the positive rate, since every
  threshold yields the same precision. It is reported, but it describes the
  class balance rather than the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config


def majority_baseline_metrics(y_test: pd.Series) -> dict:
    """Evaluate the constant "no failure" predictor on the held-out test set."""
    y_true = np.asarray(y_test)
    y_pred = np.zeros(len(y_true), dtype=int)
    y_score = np.zeros(len(y_true), dtype=float)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = 0.0 if (tp + fp) == 0 else tp / (tp + fp)
    recall = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

    try:
        # scikit-learn returns 0.5 for a constant score when both classes are
        # present. That is the convention used here: no ranking information
        # means random-ranking performance, not an undefined value.
        roc_auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        roc_auc = float("nan")

    return {
        "condition": "majority_class",
        "threshold": 0.5,
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "average_precision": float(average_precision_score(y_true, y_score)),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "n_test": int(len(y_true)),
        "n_predicted_positive": 0,
        "n_test_failures": int(y_true.sum()),
        "note": "constant prediction; ROC-AUC 0.5 by convention",
    }


def save_majority_baseline(y_test: pd.Series, path=None) -> dict:
    """Compute and write the baseline row as a one-row CSV."""
    path = path or config.MAJORITY_BASELINE
    metrics = majority_baseline_metrics(y_test)
    pd.DataFrame([metrics]).to_csv(path, index=False)
    return metrics
