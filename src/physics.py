"""Physical consistency of the simulated corruption.

The dataset has two relationships that a real machine would not break casually:

* process temperature is air temperature plus about 10 K;
* torque times rotational speed is mechanical power, which is roughly constant.

V1 added independent Gaussian noise to every feature, which breaks both. This
module measures how badly, and compares that mechanism with a coupled one that
preserves both relationships by construction.

Both mechanisms are synthetic approximations. Neither is a model of a sensor,
and no claim is made that the coupled version is more realistic in general; it
is only more internally consistent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, corruption, evaluation, preprocessing

# Documented power-failure band in the AI4I description, used only as a
# reference marker for how far the simulated data drifts.
POWER_BAND = (3_500.0, 9_000.0)
TEMPERATURE_GAP_RULE = 8.6


def power_watts(frame: pd.DataFrame) -> pd.Series:
    """Mechanical power in watts from torque (Nm) and speed (rpm)."""
    return frame["Torque [Nm]"] * frame["Rotational speed [rpm]"] * 2 * np.pi / 60


def temperature_gap(frame: pd.DataFrame) -> pd.Series:
    return frame["Process temperature [K]"] - frame["Air temperature [K]"]


def diagnostics(frame: pd.DataFrame, label: str) -> dict:
    """Summarise the physical properties of one training frame."""
    gap = temperature_gap(frame)
    power = power_watts(frame)

    row = {
        "label": label,
        "n_rows": int(len(frame)),
        "gap_mean": float(gap.mean()),
        "gap_sd": float(gap.std(ddof=1)),
        "gap_share_below_8.6K": float((gap < TEMPERATURE_GAP_RULE).mean()),
        "corr_air_process": float(frame["Air temperature [K]"].corr(frame["Process temperature [K]"])),
        "corr_speed_torque": float(frame["Rotational speed [rpm]"].corr(frame["Torque [Nm]"])),
        "power_mean": float(power.mean()),
        "power_sd": float(power.std(ddof=1)),
        "power_share_outside_band": float(
            ((power < POWER_BAND[0]) | (power > POWER_BAND[1])).mean()
        ),
    }

    for feature, short in (
        ("Air temperature [K]", "air"),
        ("Process temperature [K]", "process"),
        ("Rotational speed [rpm]", "speed"),
        ("Torque [Nm]", "torque"),
        ("Tool wear [min]", "wear"),
    ):
        row[f"{short}_min"] = float(frame[feature].min())
        row[f"{short}_max"] = float(frame[feature].max())

    return row


def build_diagnostics_table(X_train: pd.DataFrame) -> pd.DataFrame:
    """Clean data and both noise mechanisms at each level, one row each."""
    rows = [diagnostics(X_train, "clean")]
    for level in config.NOISE_LEVELS:
        independent, _ = corruption.inject_noise(X_train, level, seed=config.V2_CORRUPTION_SEEDS[0])
        rows.append(diagnostics(independent, f"independent noise {level:.0%}"))
        coupled, _ = corruption.inject_coupled_noise(
            X_train, level, seed=config.V2_CORRUPTION_SEEDS[0]
        )
        rows.append(diagnostics(coupled, f"coupled noise {level:.0%}"))
    return pd.DataFrame(rows)


def compare_noise_mechanisms(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test_encoded: pd.DataFrame,
    y_test: pd.Series,
    levels: list[str],
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    """Train the same model on independent versus coupled noise, same seed."""
    seeds = seeds or config.V2_CORRUPTION_SEEDS
    records = []

    for level in (config.SEVERE_NOISE_LEVEL,):
        for seed in seeds:
            for mechanism, inject in (
                ("independent", corruption.inject_noise),
                ("coupled", corruption.inject_coupled_noise),
            ):
                corrupted, info = inject(X_train, level, seed=seed)
                encoded = preprocessing.encode_categorical(corrupted, levels)
                metrics, _, _ = evaluation.fit_and_evaluate(
                    encoded, y_train, X_test_encoded, y_test
                )
                gap = temperature_gap(corrupted)
                power_change = (
                    power_watts(corrupted) - power_watts(X_train)
                ).abs()

                records.append(
                    {
                        "mechanism": mechanism,
                        "level": level,
                        "corruption_seed": seed,
                        "gap_sd": float(gap.std(ddof=1)),
                        "corr_speed_torque": float(
                            corrupted["Rotational speed [rpm]"].corr(
                                corrupted["Torque [Nm]"]
                            )
                        ),
                        "max_abs_power_change_w": float(power_change.max()),
                        **{k: metrics[k] for k in evaluation.METRIC_COLUMNS},
                    }
                )

    return pd.DataFrame(records)
