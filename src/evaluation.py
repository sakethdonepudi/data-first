"""Model training and evaluation, defined once for all conditions.

Every run in this study goes through `fit_and_evaluate`, so metrics can never
differ between conditions because one notebook used a different call.

Metric notes:

* `average_precision` is the area under the precision-recall curve computed as
  the (weighted) mean of precision at each recall step, NOT the trapezoidal
  area. scikit-learn's `average_precision_score` uses step interpolation.
* `roc_auc` measures ranking quality across all thresholds. The metrics above it
  are computed at one fixed threshold (config.DECISION_THRESHOLD) so that every
  condition is judged at the same operating point.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config

METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
]


def build_model(params: dict | None = None) -> RandomForestClassifier:
    """Create the study's Random Forest with frozen hyperparameters."""
    return RandomForestClassifier(**(params or config.RF_PARAMS))


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_score: np.ndarray,
    threshold: float = config.DECISION_THRESHOLD,
) -> dict:
    """Compute all reported metrics from scores and a fixed threshold."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "n_test": int(len(y_true)),
        "n_predicted_positive": int(y_pred.sum()),
    }


def fit_and_evaluate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: dict | None = None,
) -> tuple[dict, RandomForestClassifier, np.ndarray]:
    """Train one model, evaluate it, and return metrics, model and test scores."""
    model = build_model(params)

    started = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - started

    y_score = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_predictions(y_test, y_score)
    metrics["train_seconds"] = float(train_seconds)

    return metrics, model, y_score


def paired_difference(remediated: dict, corrupted: dict) -> dict:
    """Metric differences for one matched (corrupted, remediated) pair.

    Positive values mean remediation improved the metric. `recovery_ratio` is
    only reported when the reference (Experiment A) metrics are supplied, and
    it is undefined when the corruption caused no degradation, so that case is
    returned as NaN rather than as a misleading number.
    """
    result = {}
    for metric in METRIC_COLUMNS:
        result[f"delta_{metric}"] = float(remediated[metric] - corrupted[metric])
    return result


def recovery_ratio(
    repaired_value: float,
    corrupted_value: float,
    reference_value: float,
) -> float:
    """Fraction of the lost performance that remediation recovered.

    recovery = (repaired - corrupted) / (reference - corrupted)

    Undefined (NaN) when the corruption did not lower performance, because
    "recovering" a loss that never happened has no meaning.
    """
    lost = reference_value - corrupted_value
    if lost <= 0:
        return float("nan")
    return float((repaired_value - corrupted_value) / lost)
