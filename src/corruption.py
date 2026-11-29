"""Reproducible corruption of training features (Experiment B).

Two mechanisms, deliberately kept separate:

* Missing values — a *proportion* of numeric cells is removed (set to NaN).
* Measurement noise — *every* numeric cell is perturbed, with a magnitude
  expressed relative to that feature's own standard deviation.

The proportion of corrupted cells and the magnitude of the error are different
quantities. A noise level of 0.10 does not mean "10% of cells are wrong"; it
means "every cell is off by about 10% of the feature's standard deviation".

Only training features are ever passed to these functions. Nothing here touches
the target or the test set, because nothing here can: they are not arguments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def _generators(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Two independent, reproducible streams derived from one seed.

    Spawning children means the missing-value pattern and the noise pattern are
    independent, while a single recorded seed reproduces both exactly.
    """
    children = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(children[0]), np.random.default_rng(children[1])


def inject_missing(
    X_train: pd.DataFrame,
    rate: float,
    seed: int,
    columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Set a fraction of numeric feature cells to NaN.

    `rate` is the fraction of CELLS across the selected columns, e.g. 0.10 with
    5 columns and 8,000 rows removes 0.10 * 40,000 = 4,000 cells (not 800 rows).
    Because cells are sampled, affected rows overlap; the info dict reports both.
    """
    if not 0.0 <= rate < 1.0:
        raise ValueError("rate must be in [0, 1)")

    columns = columns or config.NUMERIC_FEATURES
    out = X_train.copy()
    out[columns] = out[columns].astype(float)

    n_rows = len(out)
    n_cols = len(columns)
    n_cells = n_rows * n_cols
    n_to_remove = int(round(rate * n_cells))

    rng, _ = _generators(seed)
    flat_positions = rng.choice(n_cells, size=n_to_remove, replace=False)
    rows = flat_positions // n_cols
    cols = flat_positions % n_cols

    values = out[columns].to_numpy(dtype=float, copy=True)
    values[rows, cols] = np.nan
    out[columns] = values

    row_affected = np.zeros(n_rows, dtype=bool)
    row_affected[rows] = True

    info = {
        "mechanism": "missing",
        "rate": rate,
        "seed": seed,
        "n_cells_total": int(n_cells),
        "n_missing_cells": int(n_to_remove),
        "missing_rate_achieved": float(n_to_remove / n_cells),
        "n_rows_affected": int(row_affected.sum()),
        "fraction_rows_affected": float(row_affected.mean()),
    }
    return out, info


def inject_noise(
    X_train: pd.DataFrame,
    level: float,
    seed: int,
    columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Add Gaussian measurement error to every numeric feature cell.

    sigma_j = level * std(clean training column j), so the same `level` means a
    comparable relative disturbance on features with very different units
    (kelvin, rpm, newton-metres, minutes).

    Values are floored at zero because every one of these measurements is
    physically non-negative. That floor is the only plausibility constraint
    applied: noise is still added independently per column, so physically
    coupled quantities (air/process temperature, speed/torque) can become
    mutually inconsistent. That inconsistency is part of what is being studied,
    not something the simulation tries to hide.
    """
    if level < 0:
        raise ValueError("level must be non-negative")

    columns = columns or config.NUMERIC_FEATURES
    out = X_train.copy()
    numeric = out[columns].astype(float)

    sigmas = level * numeric.std(ddof=1)

    _, rng = _generators(seed)
    noise = rng.normal(loc=0.0, scale=sigmas.to_numpy(), size=numeric.shape)

    noisy = numeric.to_numpy() + noise
    n_below_zero = int((noisy < 0).sum())
    noisy = np.clip(noisy, 0.0, None)
    out[columns] = noisy

    info = {
        "mechanism": "noise",
        "level": level,
        "seed": seed,
        "n_cells_noised": int(numeric.size),
        "n_clipped_at_zero": n_below_zero,
        "sigma": {c: float(sigmas[c]) for c in columns},
    }
    return out, info


def corrupt(
    X_train: pd.DataFrame,
    mechanism: str,
    seed: int,
    missing_rate: float | None = None,
    noise_level: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Apply one corruption condition.

    mechanism: "missing", "noise" or "combined".
    Returns a new frame and a dict describing exactly what was changed.
    """
    if mechanism == "missing":
        if missing_rate is None:
            raise ValueError("missing_rate is required for the missing mechanism")
        return inject_missing(X_train, missing_rate, seed)

    if mechanism == "noise":
        if noise_level is None:
            raise ValueError("noise_level is required for the noise mechanism")
        return inject_noise(X_train, noise_level, seed)

    if mechanism == "combined":
        if missing_rate is None or noise_level is None:
            raise ValueError("combined corruption needs both rates")
        noisy, noise_info = inject_noise(X_train, noise_level, seed)
        combined, missing_info = inject_missing(noisy, missing_rate, seed)
        info = {
            "mechanism": "combined",
            "missing_rate": missing_rate,
            "noise_level": noise_level,
            "seed": seed,
            "n_cells_total": missing_info["n_cells_total"],
            "n_missing_cells": missing_info["n_missing_cells"],
            "missing_rate_achieved": missing_info["missing_rate_achieved"],
            "n_rows_affected": missing_info["n_rows_affected"],
            "fraction_rows_affected": missing_info["fraction_rows_affected"],
            "n_cells_noised": noise_info["n_cells_noised"],
            "n_clipped_at_zero": noise_info["n_clipped_at_zero"],
            "sigma": noise_info["sigma"],
        }
        return combined, info

    raise ValueError(f"unknown mechanism: {mechanism!r}")


def inject_coupled_noise(
    X_train: pd.DataFrame,
    level: float,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    """Noise that preserves two physical relationships, at a matched magnitude.

    This is a synthetic approximation, not a model of a real sensor. It exists
    to test how much the V1 conclusion depends on the noise breaking physics.

    Two invariants are preserved exactly:

    * **Temperature gap.** Both temperatures receive the same additive error,
      so `process - air` is unchanged. This represents a shared ambient shift
      rather than two independent sensors.
    * **Mechanical power.** Rotational speed is perturbed and torque is rescaled
      by `S / S'`, so `torque * speed` is unchanged. This represents a
      speed/torque trade-off at constant power.

    Magnitudes are matched to `inject_noise` so the mechanisms are comparable:

    * speed: SD of the added error = level * SD(speed), exactly as independent;
    * air temperature: level * SD(air), exactly; process gets the same absolute
      offset so the gap is preserved;
    * tool wear: level * SD(wear), exactly as independent;
    * torque: rescaled to hold power, giving a change of roughly
      level * SD(speed) * (torque / speed), which is about 0.88 times the
      independent torque perturbation at this dataset's speed/torque ratio.

    An earlier implementation used a lognormal multiplicative factor calibrated
    at `level` relative change. That was much stronger than the independent
    mechanism and is documented as a corrected calibration error.
    """
    if level < 0:
        raise ValueError("level must be non-negative")

    out = X_train.copy()
    numeric = out[config.NUMERIC_FEATURES].astype(float)
    _, rng = _generators(seed)
    n_rows = len(numeric)

    air = "Air temperature [K]"
    process = "Process temperature [K]"
    speed = "Rotational speed [rpm]"
    torque = "Torque [Nm]"
    wear = "Tool wear [min]"

    # Shared ambient error: same absolute offset on both temperatures.
    sigma_air = level * numeric[air].std(ddof=1)
    ambient = rng.normal(0.0, sigma_air, size=n_rows)

    # Speed perturbed, torque rescaled to hold power exactly.
    sigma_speed = level * numeric[speed].std(ddof=1)
    new_speed = np.clip(numeric[speed].to_numpy() + rng.normal(0.0, sigma_speed, size=n_rows), 1.0, None)
    new_torque = numeric[torque].to_numpy() * numeric[speed].to_numpy() / new_speed

    # Tool wear: independent, as in the V1 mechanism.
    sigma_wear = level * numeric[wear].std(ddof=1)

    out[air] = numeric[air].to_numpy() + ambient
    out[process] = numeric[process].to_numpy() + ambient
    out[speed] = new_speed
    out[torque] = new_torque
    out[wear] = np.clip(
        numeric[wear].to_numpy() + rng.normal(0.0, sigma_wear, size=n_rows), 0.0, None
    )

    gap_before = (numeric[process] - numeric[air]).std(ddof=1)
    gap_after = (out[process] - out[air]).std(ddof=1)
    power_before = numeric[torque] * numeric[speed]
    power_after = out[torque] * out[speed]

    info = {
        "mechanism": "coupled_noise",
        "level": level,
        "seed": seed,
        "sigma_air": float(sigma_air),
        "sigma_speed": float(sigma_speed),
        "sigma_wear": float(sigma_wear),
        "temperature_gap_sd_before": float(gap_before),
        "temperature_gap_sd_after": float(gap_after),
        "max_power_abs_change_w": float(
            (power_after - power_before).abs().max() * 2 * np.pi / 60
        ),
        "n_cells_noised": int(numeric.size),
    }
    return out, info
