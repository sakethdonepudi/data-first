"""V2 robustness: does the V1 story survive five different train-test splits?

Design decisions fixed before execution (see docs/hypotheses_v2.md):

* five additional stratified 80/20 split seeds: 2024–2028;
* two corruption seeds per split, so the whole design is one model fit per
  condition and seed, not a new hyperparameter search;
* a focused subset of conditions rather than every V1 level.

The five splits overlap heavily: they are different 80/20 partitions of the same
10,000 records. They are not independent samples from a population, and the
summary treats them as five repeated designs, not as replicates in a survey.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import ablation, config, corruption, data_loader, evaluation, preprocessing

# (condition id, human label, mechanism, arm)
CONDITIONS = [
    ("A", "original", None, "none"),
    ("A_clip", "clean + clipping", None, "both"),
    ("M_B", "missing 20%", "missing", "none"),
    ("M_C", "missing 20% + imputation", "missing", "impute"),
    ("N_B", "noise 20%", "noise", "none"),
    ("N_C", "noise 20% + clipping", "noise", "clip"),
]


def run_split_experiment(
    frame: pd.DataFrame,
    split_seeds: list[int] | None = None,
    corruption_seeds: list[int] | None = None,
) -> pd.DataFrame:
    """Run the focused condition set on each split and return one row per run."""
    split_seeds = split_seeds or config.SPLIT_SEEDS_V2
    corruption_seeds = corruption_seeds or config.SPLIT_CORRUPTION_SEEDS
    records = []

    for split_seed in split_seeds:
        X_train, X_test, y_train, y_test, split = data_loader.get_train_test(
            frame, seed=split_seed
        )
        levels = preprocessing.fit_category_levels(X_train)
        X_test_encoded = preprocessing.encode_categorical(X_test, levels)

        for condition_id, label, mechanism, arm in CONDITIONS:
            seeds = [0] if mechanism is None else corruption_seeds

            for seed in seeds:
                if mechanism is None:
                    corrupted = X_train.copy()
                    info = {"n_missing_cells": 0}
                else:
                    kwargs = (
                        {"missing_rate": config.SEVERE_MISSING_RATE}
                        if mechanism == "missing"
                        else {"noise_level": config.SEVERE_NOISE_LEVEL}
                    )
                    corrupted, info = corruption.corrupt(
                        X_train, mechanism=mechanism, seed=seed, **kwargs
                    )

                prepared, report = ablation.apply_arm(arm, corrupted)
                encoded = preprocessing.encode_categorical(prepared, levels)
                metrics, _, _ = evaluation.fit_and_evaluate(
                    encoded, y_train, X_test_encoded, y_test
                )

                records.append(
                    {
                        "split_seed": split_seed,
                        "split_train_rows": split["n_train"],
                        "split_test_rows": split["n_test"],
                        "split_train_positives": split["train_positives"],
                        "split_test_positives": split["test_positives"],
                        "condition_id": condition_id,
                        "condition": label,
                        "mechanism": mechanism or "none",
                        "arm": arm,
                        "corruption_seed": seed,
                        "n_missing_cells": int(info.get("n_missing_cells", 0)),
                        "n_missing_imputed": int(report.get("n_missing_imputed", 0)),
                        "n_values_clipped": int(report.get("n_values_clipped", 0)),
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


def summarise_by_split(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean over corruption seeds within a split, one row per split and condition."""
    groups = ["split_seed", "condition_id", "condition"]
    aggregated = runs.groupby(groups, dropna=False)[evaluation.METRIC_COLUMNS].mean()
    aggregated.columns = [f"mean_{c}" for c in aggregated.columns]
    return aggregated.reset_index()


def summarise_across_splits(per_split: pd.DataFrame) -> pd.DataFrame:
    """Mean, SD, minimum and maximum across splits for each condition."""
    rows = []
    for condition_id, group in per_split.groupby("condition_id", sort=False):
        row = {
            "condition_id": condition_id,
            "condition": group["condition"].iloc[0],
            "n_splits": int(len(group)),
        }
        for metric in evaluation.METRIC_COLUMNS:
            values = group[f"mean_{metric}"]
            row[f"mean_{metric}"] = float(values.mean())
            row[f"std_{metric}"] = float(values.std(ddof=1))
            row[f"min_{metric}"] = float(values.min())
            row[f"max_{metric}"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def build_deltas(per_split: pd.DataFrame) -> pd.DataFrame:
    """Matched differences within each split, aggregated over corruption seeds.

    One row per split and comparison. Splits, not runs, are the resampling unit,
    because the two corruption seeds inside a split share the same rows.
    """
    pivot = per_split.pivot_table(
        index="split_seed", columns="condition_id", values="mean_f1"
    )
    rows = []
    for split_seed, row in pivot.iterrows():
        rows.append(
            {
                "split_seed": int(split_seed),
                "comparison": "imputation_under_missingness",
                "delta_f1": float(row["M_C"] - row["M_B"]),
            }
        )
        rows.append(
            {
                "split_seed": int(split_seed),
                "comparison": "clipping_under_noise",
                "delta_f1": float(row["N_C"] - row["N_B"]),
            }
        )
        rows.append(
            {
                "split_seed": int(split_seed),
                "comparison": "clipping_on_clean_data",
                "delta_f1": float(row["A_clip"] - row["A"]),
            }
        )
    return pd.DataFrame(rows)


def direction_counts(deltas: pd.DataFrame) -> pd.DataFrame:
    """How many splits move each comparison in each direction."""
    rows = []
    for comparison, group in deltas.groupby("comparison", sort=False):
        values = group["delta_f1"]
        rows.append(
            {
                "comparison": comparison,
                "n_splits": int(len(values)),
                "n_positive": int((values > 0).sum()),
                "n_negative": int((values < 0).sum()),
                "n_zero": int((values == 0).sum()),
                "mean_delta": float(values.mean()),
                "min_delta": float(values.min()),
                "max_delta": float(values.max()),
            }
        )
    return pd.DataFrame(rows)
