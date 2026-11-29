"""Threshold analysis with a training-only selection procedure.

V1 fixed the threshold at 0.5 so that every condition was judged at one
operating point. That is the right choice for a controlled comparison, but it
means the reported recall is partly a property of the threshold, not only of the
model.

This module keeps the 0.5 results and adds a second operating point selected
without touching the test set:

1. Five-fold stratified cross-validation **inside the training data**.
2. Out-of-fold predicted probabilities are collected.
3. The threshold maximising out-of-fold F1 is chosen. Ties go to the highest
   threshold, i.e. the one raising fewer alarms.
4. A model is refitted on the whole training set and evaluated on the test set
   at both 0.5 and the selected threshold.

Every preprocessing step is fitted inside each fold, so imputation medians and
clipping bounds never see the validation fold. The test set is used only for the
final evaluation, never for selection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold

from src import ablation, config, corruption, evaluation, preprocessing

CONDITIONS = [
    ("A", "original", None, "none"),
    ("M_B", "missing 20%", "missing", "none"),
    ("M_C", "missing 20% + imputation", "missing", "impute"),
    ("N_B", "noise 20%", "noise", "none"),
    ("N_C", "noise 20% + clipping", "noise", "clip"),
]


def _fit_arm_and_encode(
    arm: str,
    X_raw: pd.DataFrame,
    levels: list[str],
) -> pd.DataFrame:
    """Fit the arm's preprocessing on the given rows, then encode."""
    prepared, _ = ablation.apply_arm(arm, X_raw)
    return preprocessing.encode_categorical(prepared, levels)


def select_threshold_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    levels: list[str],
    arm: str = "none",
    folds: int = config.THRESHOLD_FOLDS,
    seed: int = config.RANDOM_STATE,
) -> dict:
    """Choose a threshold from out-of-fold F1, using training data only.

    Preprocessing is refitted on each fold's training portion. The validation
    fold therefore contributes no fitted parameter.
    """
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof_scores = np.zeros(len(y_train))

    for train_index, valid_index in splitter.split(X_train, y_train):
        X_fold_train = X_train.iloc[train_index]
        X_fold_valid = X_train.iloc[valid_index]

        encoded_train = _fit_arm_and_encode(arm, X_fold_train, levels)
        encoded_valid = preprocessing.encode_categorical(X_fold_valid, levels)

        model = evaluation.build_model()
        model.fit(encoded_train, y_train.iloc[train_index])
        oof_scores[valid_index] = model.predict_proba(encoded_valid)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_train, oof_scores)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(
            (precision + recall) > 0,
            2 * precision * recall / (precision + recall),
            0.0,
        )

    best = f1.max()
    # thresholds has one fewer element than precision/recall: the last point is
    # the trivial "predict everything positive" end of the curve.
    candidates = np.flatnonzero(f1 >= best - 1e-12)
    candidates = candidates[candidates < len(thresholds)]
    chosen_index = int(candidates.max()) if len(candidates) else len(thresholds) - 1
    chosen_threshold = float(thresholds[chosen_index])

    return {
        "threshold": chosen_threshold,
        "oof_f1_at_threshold": float(best),
        "oof_average_precision": float(
            evaluation.average_precision_score(y_train, oof_scores)
        ),
        "oof_roc_auc": float(evaluation.roc_auc_score(y_train, oof_scores)),
        "n_folds": folds,
    }


def run_threshold_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    levels: list[str],
    seeds: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate default and selected thresholds for each condition and seed.

    Returns the results table and a long table of ROC/PR curve points for the
    representative conditions (first corruption seed).
    """
    seeds = seeds or config.V2_CORRUPTION_SEEDS
    X_test_encoded = preprocessing.encode_categorical(X_test, levels)
    records = []
    curves = []
    representative_seed = seeds[0]

    for condition_id, label, mechanism, arm in CONDITIONS:
        run_seeds = [0] if mechanism is None else seeds

        for seed in run_seeds:
            if mechanism is None:
                raw = X_train.copy()
            else:
                kwargs = (
                    {"missing_rate": config.SEVERE_MISSING_RATE}
                    if mechanism == "missing"
                    else {"noise_level": config.SEVERE_NOISE_LEVEL}
                )
                raw, _ = corruption.corrupt(X_train, mechanism=mechanism, seed=seed, **kwargs)

            selected = select_threshold_cv(raw, y_train, levels, arm=arm)
            encoded_train = _fit_arm_and_encode(arm, raw, levels)
            model = evaluation.build_model()
            model.fit(encoded_train, y_train)
            y_score = model.predict_proba(X_test_encoded)[:, 1]

            at_default = evaluation.evaluate_predictions(y_test, y_score, threshold=0.5)
            at_selected = evaluation.evaluate_predictions(
                y_test, y_score, threshold=selected["threshold"]
            )

            records.append(
                {
                    "condition_id": condition_id,
                    "condition": label,
                    "arm": arm,
                    "corruption_seed": seed,
                    "selected_threshold": selected["threshold"],
                    "oof_f1_at_threshold": selected["oof_f1_at_threshold"],
                    "oof_average_precision": selected["oof_average_precision"],
                    "oof_roc_auc": selected["oof_roc_auc"],
                    "n_folds": selected["n_folds"],
                    "default_recall": at_default["recall"],
                    "selected_recall": at_selected["recall"],
                    "default_precision": at_default["precision"],
                    "selected_precision": at_selected["precision"],
                    "default_f1": at_default["f1"],
                    "selected_f1": at_selected["f1"],
                    "default_accuracy": at_default["accuracy"],
                    "selected_accuracy": at_selected["accuracy"],
                    "default_n_predicted_positive": at_default["n_predicted_positive"],
                    "selected_n_predicted_positive": at_selected["n_predicted_positive"],
                    "delta_recall": at_selected["recall"] - at_default["recall"],
                    "delta_precision": at_selected["precision"] - at_default["precision"],
                    "delta_f1": at_selected["f1"] - at_default["f1"],
                }
            )

            # The clean condition has a single run with seed 0, so it is always
            # the representative run for its curves.
            if mechanism is None or seed == representative_seed:
                fpr, tpr, roc_thresholds = roc_curve(y_test, y_score)
                for f, t, th in zip(fpr, tpr, roc_thresholds):
                    curves.append(
                        {
                            "condition_id": condition_id,
                            "curve": "roc",
                            "x": float(f),
                            "y": float(t),
                            "threshold": float(th),
                        }
                    )
                precision, recall, pr_thresholds = precision_recall_curve(y_test, y_score)
                pr_thresholds = np.append(pr_thresholds, np.nan)
                for x, y, th in zip(recall, precision, pr_thresholds):
                    curves.append(
                        {
                            "condition_id": condition_id,
                            "curve": "pr",
                            "x": float(x),
                            "y": float(y),
                            "threshold": float(th) if not np.isnan(th) else np.nan,
                        }
                    )

    return pd.DataFrame(records), pd.DataFrame(curves)
