"""Descriptive statistics for matched differences.

The study never has independent samples from a population. It has repeated
simulated corruptions of one dataset, and repeated splits of the same dataset.
Both are dependent by construction. This module therefore reports:

* mean, median, standard deviation, minimum and maximum difference;
* how many differences are positive, negative or exactly zero;
* a percentile bootstrap interval for the mean difference, resampling the unit
  that was actually varied.

It deliberately provides no p-values. Resampling five seeds or five overlapping
splits cannot support a significance claim, and a bootstrap interval over five
units is wide precisely because the evidence is thin. That is the honest result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def summarise_differences(values, label: str = "") -> dict:
    """Counts and spread of a set of matched differences."""
    values = np.asarray([v for v in values if not pd.isna(v)], dtype=float)
    return {
        "label": label,
        "n": int(len(values)),
        "mean": float(values.mean()) if len(values) else float("nan"),
        "median": float(np.median(values)) if len(values) else float("nan"),
        "std": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
        "min": float(values.min()) if len(values) else float("nan"),
        "max": float(values.max()) if len(values) else float("nan"),
        "n_positive": int((values > 0).sum()),
        "n_negative": int((values < 0).sum()),
        "n_zero": int((values == 0).sum()),
    }


def bootstrap_mean_interval(
    values,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.BOOTSTRAP_SEED,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean.

    Resampling is over the provided units (corruption seeds or splits). The
    interval describes how much the mean could move if a different set of those
    units had been drawn. It is not a confidence interval for a real factory.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        means[i] = rng.choice(values, size=len(values), replace=True).mean()

    alpha = (1 - confidence) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def summarise_with_interval(values, label: str = "") -> dict:
    row = summarise_differences(values, label)
    low, high = bootstrap_mean_interval(values)
    row["bootstrap_low"] = low
    row["bootstrap_high"] = high
    row["bootstrap_confidence"] = 0.95
    return row


def v1_paired_summary(paired: pd.DataFrame) -> pd.DataFrame:
    """Summarise V1's matched B→C differences by mechanism and level.

    Resampling unit: the five corruption seeds within one condition.
    """
    rows = []
    for (mechanism, rate, level), group in paired.groupby(
        ["mechanism", "missing_rate", "noise_level"], dropna=False
    ):
        label = f"v1 {mechanism}"
        if not pd.isna(rate):
            label += f" {float(rate):.0%}"
        if not pd.isna(level):
            label += f" {float(level):.0%}"
        row = summarise_with_interval(group["delta_f1"], label)
        row["analysis"] = "v1_matched_remediation"
        row["metric"] = "f1"
        row["resampling_unit"] = "corruption_seed"
        row["n_units"] = int(len(group))
        rows.append(row)
    return pd.DataFrame(rows)
