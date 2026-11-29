"""Remediation ablation: which preprocessing step does what?

Four arms on identical corrupted data:

| Arm | Median imputation | IQR clipping |
|---|---|---|
| `none` | no | no |
| `impute` | yes | no |
| `clip` | no | yes |
| `both` | yes | yes |

The pair `none`/`both` reproduces V1's Experiment B and C. The extra arms are
what allow an attribution: if `impute` alone matches `both` under missingness,
clipping contributed nothing. If `clip` alone lowers performance under noise,
imputation is not the cause.

Every arm is fitted on the same corrupted training frame for that seed. Nothing
is compared across different corruption realisations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, corruption, evaluation, preprocessing

ARMS = {
    "none": {"impute": False, "clip": False},
    "impute": {"impute": True, "clip": False},
    "clip": {"impute": False, "clip": True},
    "both": {"impute": True, "clip": True},
}

# (label, mechanism, level). Clean has no corruption.
CONDITIONS = [
    ("clean", None, None),
    ("missing_20", "missing", config.SEVERE_MISSING_RATE),
    ("noise_20", "noise", config.SEVERE_NOISE_LEVEL),
    ("combined_10", "combined", 0.10),
]


def apply_arm(arm: str, X_train: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the training frame after the arm's preprocessing, plus a report."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm!r}")

    settings = ARMS[arm]
    if not settings["impute"] and not settings["clip"]:
        return X_train.copy(), {"n_missing_imputed": 0, "n_values_clipped": 0}

    pipeline = preprocessing.CleaningPipeline(
        impute=settings["impute"], clip=settings["clip"]
    )
    report: dict = {}
    transformed = pipeline.fit_transform(X_train, report=report)
    return transformed, report


def run_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test_encoded: pd.DataFrame,
    y_test: pd.Series,
    levels: list[str],
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    """Execute every arm on every condition and return one row per run."""
    seeds = seeds or config.V2_CORRUPTION_SEEDS
    records = []

    for label, mechanism, level in CONDITIONS:
        run_seeds = [0] if mechanism is None else seeds

        for seed in run_seeds:
            if mechanism is None:
                corrupted, info = X_train.copy(), {"n_missing_cells": 0}
            else:
                kwargs = (
                    {"missing_rate": level}
                    if mechanism == "missing"
                    else {"noise_level": level} if mechanism == "noise"
                    else {"missing_rate": level, "noise_level": level}
                )
                corrupted, info = corruption.corrupt(
                    X_train, mechanism=mechanism, seed=seed, **kwargs
                )

            pair_id = f"{label}_seed{seed}"

            for arm, settings in ARMS.items():
                prepared, report = apply_arm(arm, corrupted)
                encoded = preprocessing.encode_categorical(prepared, levels)
                metrics, _, _ = evaluation.fit_and_evaluate(
                    encoded, y_train, X_test_encoded, y_test
                )

                records.append(
                    {
                        "pair_id": pair_id,
                        "condition": label,
                        "mechanism": mechanism or "none",
                        "level": level if level is not None else np.nan,
                        "corruption_seed": seed,
                        "arm": arm,
                        "impute": settings["impute"],
                        "clip": settings["clip"],
                        "n_missing_cells": int(info.get("n_missing_cells", 0)),
                        "n_missing_imputed": int(report.get("n_missing_imputed", 0)),
                        "n_values_clipped": int(report.get("n_values_clipped", 0)),
                        "n_train_rows": int(len(encoded)),
                        "hyperparameters": str(config.RF_PARAMS),
                        **{k: metrics[k] for k in evaluation.METRIC_COLUMNS},
                        "true_negatives": metrics["true_negatives"],
                        "false_positives": metrics["false_positives"],
                        "false_negatives": metrics["false_negatives"],
                        "true_positives": metrics["true_positives"],
                        "train_seconds": metrics["train_seconds"],
                    }
                )

    return pd.DataFrame(records)


def summarise_ablation(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation by condition and arm."""
    groups = ["condition", "arm", "impute", "clip"]
    metrics = evaluation.METRIC_COLUMNS
    aggregated = runs.groupby(groups, dropna=False)[metrics].agg(["mean", "std"])
    aggregated.columns = [f"{stat}_{metric}" for metric, stat in aggregated.columns]
    aggregated = aggregated.reset_index()
    counts = runs.groupby(groups, dropna=False).size().rename("n_runs").reset_index()
    return aggregated.merge(counts, on=groups, how="left")


def matched_deltas(runs: pd.DataFrame, metric: str = "f1") -> pd.DataFrame:
    """Difference between each arm and `none` for the same corrupted data."""
    base = (
        runs[runs["arm"] == "none"]
        .set_index("pair_id")[[metric]]
        .rename(columns={metric: f"none_{metric}"})
    )
    rows = []
    for _, row in runs.iterrows():
        if row["pair_id"] not in base.index:
            continue
        reference = float(base.loc[row["pair_id"], f"none_{metric}"])
        rows.append(
            {
                "pair_id": row["pair_id"],
                "condition": row["condition"],
                "arm": row["arm"],
                "corruption_seed": row["corruption_seed"],
                f"delta_{metric}": float(row[metric] - reference),
            }
        )
    return pd.DataFrame(rows)
