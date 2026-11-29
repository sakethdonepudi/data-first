"""Run the full DATAFIRST experiment suite and write all result artefacts.

One command reproduces everything:

    python -m src.run_experiments

Smoke test (fast, separate output folder, never overwrites real results):

    python -m src.run_experiments --smoke

What it does
------------
1. Loads and validates the raw dataset.
2. Creates or loads the single fixed stratified split.
3. Experiment A: trains the reference model on clean training data.
4. Experiment B: corrupts the training features (missing cells, measurement
   noise, one combined case) for each level and each corruption seed.
5. Experiment C: applies median imputation + IQR clipping, fitted on each
   corrupted training set, to that same training set.
6. Evaluates every model once on the same untouched test set.
7. Writes run-level results, grouped summaries, matched differences, metadata
   and the ten figures.

The test set is never corrupted and never transformed by the cleaning
pipeline. That is deliberate: it stays a fixed measuring instrument, so any
difference between A, B and C is caused by the training data alone. In a real
deployment the fitted transformations would also be applied to incoming data;
that is discussed as a limitation, not simulated here.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, corruption, data_loader, evaluation, preprocessing, visualization


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _git_commit() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=config.ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except Exception:
        return None


def _git_dirty() -> bool | None:
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=config.ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return bool(status.strip())
    except Exception:
        return None


def _environment_versions() -> dict:
    packages = ["numpy", "pandas", "scikit-learn", "matplotlib", "jupyterlab", "ipykernel"]
    return {p: version(p) for p in packages}


def _base_record(condition: str, strategy: str) -> dict:
    return {
        "condition": condition,
        "strategy": strategy,
        "n_train_rows": 0,
        "n_train_features": 0,
        "n_missing_cells": 0,
        "n_missing_cells_imputed": 0,
        "n_values_clipped": 0,
        "fraction_training_rows_affected": 0.0,
        "hyperparameters": json.dumps(config.RF_PARAMS, sort_keys=True),
        "model_seed": config.RANDOM_STATE,
        "threshold": config.DECISION_THRESHOLD,
    }


# ---------------------------------------------------------------------------
# Experiment A
# ---------------------------------------------------------------------------
def run_reference(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test_encoded: pd.DataFrame,
    y_test: pd.Series,
    levels: list[str],
) -> tuple[dict, np.ndarray]:
    """Experiment A: clean training data, the reference point for everything."""
    X_train_encoded = preprocessing.encode_categorical(X_train, levels)

    metrics, _, y_score = evaluation.fit_and_evaluate(
        X_train_encoded, y_train, X_test_encoded, y_test
    )

    record = _base_record("A", "none (clean features)")
    record.update(
        {
            "run_id": "A_original",
            "mechanism": "none",
            "missing_rate": np.nan,
            "noise_level": np.nan,
            "corruption_seed": np.nan,
            "pair_id": "A_original",
            "n_train_rows": int(len(X_train_encoded)),
            "n_train_features": int(X_train_encoded.shape[1]),
        }
    )
    record.update({k: metrics[k] for k in evaluation.METRIC_COLUMNS})
    record.update(
        {
            "train_seconds": metrics["train_seconds"],
            "true_negatives": metrics["true_negatives"],
            "false_positives": metrics["false_positives"],
            "false_negatives": metrics["false_negatives"],
            "true_positives": metrics["true_positives"],
        }
    )
    return record, y_score


# ---------------------------------------------------------------------------
# Post-hoc diagnostic: does clipping alone damage clean data?
# ---------------------------------------------------------------------------
def run_clipping_diagnostic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test_encoded: pd.DataFrame,
    y_test: pd.Series,
    levels: list[str],
) -> dict:
    """Apply the Experiment C cleaning pipeline to the CLEAN training data.

    This was added after the main results showed remediation hurting under
    measurement noise. It isolates the cause: if clipping also reduces
    performance on undamaged data, the loss is caused by the treatment itself,
    not by any interaction with noise. It is reported as a diagnostic and is
    not used to choose the headline method.
    """
    pipeline = preprocessing.CleaningPipeline()
    report: dict = {}
    clipped_train = pipeline.fit_transform(X_train, report=report)
    X = preprocessing.encode_categorical(clipped_train, levels)

    metrics, _, _ = evaluation.fit_and_evaluate(X, y_train, X_test_encoded, y_test)

    record = _base_record("A_clip", "IQR clipping only on clean train (post-hoc diagnostic)")
    record.update(
        {
            "run_id": "A_clip_diagnostic",
            "mechanism": "none",
            "missing_rate": np.nan,
            "noise_level": np.nan,
            "corruption_seed": np.nan,
            "pair_id": "A_clip_diagnostic",
            "n_train_rows": int(len(X)),
            "n_train_features": int(X.shape[1]),
            "n_values_clipped": int(report["n_values_clipped"]),
        }
    )
    record.update({k: metrics[k] for k in evaluation.METRIC_COLUMNS})
    record.update(
        {
            "train_seconds": metrics["train_seconds"],
            "true_negatives": metrics["true_negatives"],
            "false_positives": metrics["false_positives"],
            "false_negatives": metrics["false_negatives"],
            "true_positives": metrics["true_positives"],
        }
    )
    return record


# ---------------------------------------------------------------------------
# Experiments B and C (matched pairs)
# ---------------------------------------------------------------------------
def run_pair(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test_encoded: pd.DataFrame,
    y_test: pd.Series,
    levels: list[str],
    mechanism: str,
    seed: int,
    missing_rate: float | None = None,
    noise_level: float | None = None,
) -> list[dict]:
    """Corrupt one training set, then model it twice: unremediated and cleaned.

    Both models see the same corrupted rows, the same test set and the same
    hyperparameters. The only difference is the remediation step.
    """
    corrupt_train, info = corruption.corrupt(
        X_train,
        mechanism=mechanism,
        seed=seed,
        missing_rate=missing_rate,
        noise_level=noise_level,
    )

    if mechanism == "missing":
        label = f"missing_{int(round(missing_rate * 100))}pct"
    elif mechanism == "noise":
        label = f"noise_{int(round(noise_level * 100))}pct"
    else:
        label = "combined_10pct"
    pair_id = f"{label}_seed{seed}"

    # --- B: no remediation. NaN goes to the Random Forest, which supports it.
    strategy_b = (
        "native NaN handling (no imputation)"
        if mechanism in ("missing", "combined")
        else "none (numeric features already complete)"
    )
    X_b = preprocessing.encode_categorical(corrupt_train, levels)
    metrics_b, _, _ = evaluation.fit_and_evaluate(X_b, y_train, X_test_encoded, y_test)

    record_b = _base_record("B", strategy_b)
    record_b.update(
        {
            "run_id": f"B_{pair_id}",
            "mechanism": mechanism,
            "missing_rate": missing_rate,
            "noise_level": noise_level,
            "corruption_seed": seed,
            "pair_id": pair_id,
            "n_train_rows": int(len(X_b)),
            "n_train_features": int(X_b.shape[1]),
            "n_missing_cells": int(info.get("n_missing_cells", 0)),
            "fraction_training_rows_affected": float(
                info.get("fraction_rows_affected", 1.0 if mechanism != "missing" else 0.0)
            ),
        }
    )
    record_b.update({k: metrics_b[k] for k in evaluation.METRIC_COLUMNS})
    record_b.update(
        {
            "train_seconds": metrics_b["train_seconds"],
            "true_negatives": metrics_b["true_negatives"],
            "false_positives": metrics_b["false_positives"],
            "false_negatives": metrics_b["false_negatives"],
            "true_positives": metrics_b["true_positives"],
        }
    )

    # --- C: fit the cleaning pipeline on this corrupted training set only.
    pipeline = preprocessing.CleaningPipeline()
    report: dict = {}
    cleaned_train = pipeline.fit_transform(corrupt_train, report=report)
    X_c = preprocessing.encode_categorical(cleaned_train, levels)
    metrics_c, _, _ = evaluation.fit_and_evaluate(X_c, y_train, X_test_encoded, y_test)

    record_c = _base_record("C", "median imputation + IQR clipping (fit on corrupted train)")
    record_c.update(
        {
            "run_id": f"C_{pair_id}",
            "mechanism": mechanism,
            "missing_rate": missing_rate,
            "noise_level": noise_level,
            "corruption_seed": seed,
            "pair_id": pair_id,
            "n_train_rows": int(len(X_c)),
            "n_train_features": int(X_c.shape[1]),
            "n_missing_cells": int(info.get("n_missing_cells", 0)),
            "n_missing_cells_imputed": int(report["n_missing_imputed"]),
            "n_values_clipped": int(report["n_values_clipped"]),
            "fraction_training_rows_affected": float(
                info.get("fraction_rows_affected", 1.0 if mechanism != "missing" else 0.0)
            ),
        }
    )
    record_c.update({k: metrics_c[k] for k in evaluation.METRIC_COLUMNS})
    record_c.update(
        {
            "train_seconds": metrics_c["train_seconds"],
            "true_negatives": metrics_c["true_negatives"],
            "false_positives": metrics_c["false_positives"],
            "false_negatives": metrics_c["false_negatives"],
            "true_positives": metrics_c["true_positives"],
        }
    )

    return [record_b, record_c]


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def summarise_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation per condition and corruption level."""
    groups = ["condition", "mechanism", "missing_rate", "noise_level"]
    metrics = evaluation.METRIC_COLUMNS + ["train_seconds"]

    aggregated = runs.groupby(groups, dropna=False)[metrics].agg(["mean", "std"])
    aggregated.columns = [f"{stat}_{metric}" for metric, stat in aggregated.columns]
    aggregated = aggregated.reset_index()

    counts = runs.groupby(groups, dropna=False).size().rename("n_runs").reset_index()
    return aggregated.merge(counts, on=groups, how="left")


def paired_differences(runs: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """Difference between C and B for each matched pair, plus recovery ratios.

    Recovery = (C - B) / (A - B) per metric, i.e. the share of the lost
    performance that remediation recovered. NaN when the corruption did not
    lower the metric, because recovering a non-existent loss is undefined.
    """
    metric_columns = evaluation.METRIC_COLUMNS
    b = runs[runs["condition"] == "B"].set_index("pair_id")
    c = runs[runs["condition"] == "C"].set_index("pair_id")
    common = b.index.intersection(c.index)

    rows = []
    for pair_id in common:
        row_c = c.loc[pair_id]
        row_b = b.loc[pair_id]
        record = {
            "pair_id": pair_id,
            "mechanism": row_b["mechanism"],
            "missing_rate": row_b["missing_rate"],
            "noise_level": row_b["noise_level"],
            "corruption_seed": row_b["corruption_seed"],
        }
        for metric in metric_columns:
            delta = float(row_c[metric] - row_b[metric])
            record[f"delta_{metric}"] = delta
            record[f"recovery_{metric}"] = evaluation.recovery_ratio(
                row_c[metric], row_b[metric], reference[metric]
            )
        rows.append(record)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_experiment_suite(
    out_dir: Path | None = None,
    smoke: bool = False,
    make_figures: bool = True,
) -> dict:
    """Execute A, B and C end to end and write the result files."""
    out_dir = Path(out_dir) if out_dir is not None else config.RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"

    params = dict(config.RF_PARAMS)
    seeds = list(config.CORRUPTION_SEEDS)
    missing_rates = list(config.MISSING_RATES)
    noise_levels = list(config.NOISE_LEVELS)
    combined = dict(config.COMBINED_CORRUPTION)

    if smoke:
        params["n_estimators"] = 50
        seeds = seeds[:1]
        missing_rates = missing_rates[:2]
        noise_levels = noise_levels[:2]
        combined = {"missing_rate": missing_rates[0], "noise_level": noise_levels[0]}

    print(f"loading dataset from {config.RAW_DATA_FILE}")
    frame = data_loader.load_validated()

    X_train, X_test, y_train, y_test, split = data_loader.get_train_test(frame)
    levels = preprocessing.fit_category_levels(X_train)
    X_test_encoded = preprocessing.encode_categorical(X_test, levels)

    print(
        f"split: {split['n_train']:,} train / {split['n_test']:,} test "
        f"({split['test_positives']} test failures, {split['test_positive_rate']:.2%})"
    )

    # Override the frozen hyperparameters only for the smoke run, and say so.
    original_params = config.RF_PARAMS
    config.RF_PARAMS = params
    try:
        print("Experiment A: reference model on clean training data")
        reference_record, reference_scores = run_reference(
            X_train, y_train, X_test_encoded, y_test, levels
        )
        print("Diagnostic: clipping applied to clean training data")
        records = [reference_record, run_clipping_diagnostic(
            X_train, y_train, X_test_encoded, y_test, levels
        )]

        planned = (
            [("missing", rate, None) for rate in missing_rates]
            + [("noise", None, level) for level in noise_levels]
            + [("combined", combined["missing_rate"], combined["noise_level"])]
        )

        for mechanism, rate, level in planned:
            for seed in seeds:
                print(f"  B/C: {mechanism} rate={rate} level={level} seed={seed}", flush=True)
                records.extend(
                    run_pair(
                        X_train, y_train, X_test_encoded, y_test, levels,
                        mechanism=mechanism, seed=seed,
                        missing_rate=rate, noise_level=level,
                    )
                )
    finally:
        config.RF_PARAMS = original_params

    runs = pd.DataFrame(records)
    columns = [
        "run_id", "pair_id", "condition", "mechanism", "missing_rate", "noise_level",
        "corruption_seed", "model_seed", "n_train_rows", "n_train_features",
        "n_missing_cells", "n_missing_cells_imputed", "n_values_clipped",
        "fraction_training_rows_affected", "strategy", "threshold", "hyperparameters",
        "train_seconds",
    ] + evaluation.METRIC_COLUMNS + [
        "true_negatives", "false_positives", "false_negatives", "true_positives",
    ]
    runs = runs[columns]
    runs.to_csv(out_dir / "experiment_results.csv", index=False)

    summary = summarise_runs(runs)
    summary.to_csv(out_dir / "summary_metrics.csv", index=False)

    reference = {m: reference_record[m] for m in evaluation.METRIC_COLUMNS}
    paired = paired_differences(runs, reference)
    paired.to_csv(out_dir / "paired_differences.csv", index=False)

    predictions = X_test_encoded.copy()
    predictions.insert(0, "y_true", y_test.to_numpy())
    predictions["y_score"] = reference_scores
    predictions["y_pred"] = (reference_scores >= config.DECISION_THRESHOLD).astype(int)
    predictions.to_csv(out_dir / "reference_predictions.csv", index=False)

    metadata = {
        "project": "DATAFIRST",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "smoke_run": smoke,
        "command": " ".join([Path(sys.executable).name, "-m", "src.run_experiments"] + (["--smoke"] if smoke else [])),
        "git_commit": _git_commit(),
        "git_working_tree_dirty": _git_dirty(),
        "dataset": {
            "source_url": config.DATASET_URL,
            "doi": "10.24432/C5HS5C",
            "license": "CC BY 4.0",
            "file": "data/raw/ai4i2020.csv",
            "sha256": config.RAW_SHA256,
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
        },
        "split": split,
        "split_rules": {
            "test_size": config.TEST_SIZE,
            "stratified": True,
            "random_state": config.RANDOM_STATE,
            "indices_file": "data/processed/split_indices.npz",
        },
        "features": {
            "numeric": config.NUMERIC_FEATURES,
            "categorical": config.CATEGORICAL_FEATURES,
            "category_levels": levels,
            "excluded": config.DROP_COLUMNS,
            "model_input_columns": preprocessing.design_matrix_columns(levels),
        },
        "model": {
            "type": "RandomForestClassifier",
            "hyperparameters": params,
            "decision_threshold": config.DECISION_THRESHOLD,
            "supports_native_nan": True,
            "model_seed_all_runs": config.RANDOM_STATE,
        },
        "corruption": {
            "mechanisms": ["missing", "noise", "combined"],
            "missing_definition": (
                "rate = fraction of numeric-feature cells in the training set set to NaN; "
                "5 numeric columns, so rate * 5 * n_train cells"
            ),
            "noise_definition": (
                "level = standard deviation of the added Gaussian noise as a fraction of "
                "the feature's own standard deviation in the clean training data; "
                "every numeric cell is perturbed"
            ),
            "missing_rates": missing_rates,
            "noise_levels": noise_levels,
            "combined": combined,
            "corruption_seeds": seeds,
            "values_floored_at_zero": True,
            "independent_per_column": True,
        },
        "remediation": {
            "imputation": "median, fitted on corrupted training data",
            "outlier_treatment": (
                f"clip to [Q1 - {config.IQR_K}*IQR, Q3 + {config.IQR_K}*IQR], "
                "fitted on corrupted training data"
            ),
            "applied_to_test_set": False,
            "diagnostic": (
                "Condition A_clip applies the same pipeline to clean training data, to test "
                "whether the treatment itself changes performance independently of corruption."
            ),
            "note": (
                "Test features are only structurally encoded (Type one-hot). The cleaning "
                "pipeline is fitted and applied on training data only, so the test set is "
                "byte-identical across A, B and C."
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": _environment_versions(),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    clip_record = runs.loc[runs["condition"] == "A_clip"].iloc[0].to_dict()

    if make_figures:
        print("writing figures")
        visualization.plot_class_distribution(frame, figures_dir)
        visualization.plot_feature_distributions(frame, figures_dir)
        visualization.plot_correlation_heatmap(frame, figures_dir)
        visualization.plot_features_by_failure(frame, figures_dir)
        visualization.plot_confusion_matrix(reference_record, figures_dir)
        visualization.plot_condition_comparison(summary, reference, out_dir=figures_dir)
        visualization.plot_missingness_curve(summary, "f1", figures_dir)
        visualization.plot_noise_curve(summary, "f1", figures_dir)
        visualization.plot_repetition_variability(runs, "f1", figures_dir)
        visualization.plot_recovery(paired, figures_dir)
        visualization.plot_clipping_diagnostic(reference_record, clip_record, figures_dir)

    return {
        "runs": runs,
        "summary": summary,
        "paired": paired,
        "reference": reference,
        "metadata": metadata,
        "out_dir": out_dir,
    }


def _print_headline(results: dict) -> None:
    reference = results["reference"]
    runs = results["runs"]
    print("\nReference (Experiment A):")
    for metric in evaluation.METRIC_COLUMNS:
        print(f"  {metric:<18}{reference[metric]:.4f}")

    table = (
        runs[runs["condition"].isin(["B", "C"])]
        .groupby(["mechanism", "missing_rate", "noise_level", "condition"], dropna=False)["f1"]
        .mean()
        .round(4)
    )
    clip = runs.loc[runs["condition"] == "A_clip"]
    if len(clip):
        row = clip.iloc[0]
        print(
            f"\nDiagnostic (clipping clean data): F1 {row['f1']:.4f} vs reference "
            f"{reference['f1']:.4f}; {int(row['n_values_clipped']):,} values clipped"
        )

    print("\nMean F1 by condition:")
    print(table.to_string())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the DATAFIRST experiment suite.")
    parser.add_argument("--smoke", action="store_true", help="fast, reduced run into results/smoke")
    parser.add_argument("--out-dir", type=Path, default=None, help="override the output folder")
    parser.add_argument("--no-figures", action="store_true", help="skip figure generation")
    args = parser.parse_args(argv)

    out_dir = args.out_dir or (config.RESULTS / "smoke" if args.smoke else config.RESULTS)
    results = run_experiment_suite(out_dir=out_dir, smoke=args.smoke, make_figures=not args.no_figures)

    _print_headline(results)
    print(f"\nresults written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
