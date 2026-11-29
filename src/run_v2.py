"""Run the V2 validation suite and write every V2 artefact.

    python -m src.run_v2            # full suite into results/v2
    python -m src.run_v2 --smoke    # reduced suite into results/v2_smoke

V2 does not modify V1. All output goes to a separate folder, and the frozen V1
artefacts under results/v1 are only read.

What it runs:

1. Majority-class baseline on the V1 test split.
2. Remediation ablation (none / impute / clip / both) on identical corrupted data.
3. Five additional train-test splits with the focused condition set.
4. Physical consistency diagnostics and a coupled-noise sensitivity experiment.
5. Threshold analysis with a training-only cross-validated threshold.
6. Descriptive statistics, including bootstrap intervals over the actual
   resampling unit.
7. Nine figures.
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

import pandas as pd

from src import (
    ablation,
    baselines,
    config,
    data_loader,
    evaluation,
    physics,
    preprocessing,
    robustness,
    statistics,
    thresholds,
    v2_visualization,
)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def _git_value(args: list[str]):
    try:
        return subprocess.run(
            ["git", *args], cwd=config.ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def _git_commit():
    return _git_value(["rev-parse", "HEAD"])


def _git_status() -> str:
    return _git_value(["status", "--porcelain"]) or ""


def _git_dirty():
    status = _git_value(["status", "--porcelain"])
    return None if status is None else bool(status)


def _environment() -> dict:
    packages = ["numpy", "pandas", "scikit-learn", "matplotlib", "jupyterlab", "ipykernel"]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": __import__("os").cpu_count(),
        "packages": {name: version(name) for name in packages},
    }


def _metadata(out_dir: Path, smoke: bool, settings: dict) -> dict:
    return {
        "project": "DATAFIRST",
        "version": "V2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "smoke_run": smoke,
        "source_commit": _git_commit(),
        "working_tree_dirty_before_run": _git_dirty(),
        "working_tree_status_before_run": _git_status()[:2000],
        "note": (
            "source_commit is the checked-out commit when the suite started. Result files "
            "created after this point are not part of that commit, which avoids circular metadata."
        ),
        "command": " ".join(
            [Path(sys.executable).name, "-m", "src.run_v2"] + (["--smoke"] if smoke else [])
        ),
        "environment": _environment(),
        "dataset": {
            "source_url": config.DATASET_URL,
            "doi": "10.24432/C5HS5C",
            "license": "CC BY 4.0",
            "file": "data/raw/ai4i2020.csv",
            "sha256": config.RAW_SHA256,
            "rows": 10_000,
            "columns": 14,
        },
        "v1": {
            "split_seed": config.RANDOM_STATE,
            "artefacts": "results/v1/",
            "frozen": True,
        },
        "settings": settings,
        "model": {
            "type": "RandomForestClassifier",
            "hyperparameters": config.RF_PARAMS,
            "decision_threshold_default": config.DECISION_THRESHOLD,
        },
    }


# ---------------------------------------------------------------------------
# Industrial counts
# ---------------------------------------------------------------------------
def _industrial_counts(ablation_runs: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """One identified representative run (seed 101), not averaged counts."""
    selected = [
        ("A original", "clean", "none"),
        ("B missing 20%", "missing_20", "none"),
        ("C missing 20% (impute + clip)", "missing_20", "both"),
        ("C missing 20% (impute only)", "missing_20", "impute"),
        ("B noise 20%", "noise_20", "none"),
        ("C noise 20% (impute + clip)", "noise_20", "both"),
        ("C noise 20% (clip only)", "noise_20", "clip"),
    ]
    rows = []
    for label, condition, arm in selected:
        # The clean condition has a single deterministic run; corrupted
        # conditions are represented by seed 101, which is identified in the
        # table rather than averaged.
        seed = 0 if condition == "clean" else 101
        subset = ablation_runs[
            (ablation_runs["condition"] == condition)
            & (ablation_runs["arm"] == arm)
            & (ablation_runs["corruption_seed"] == seed)
        ]
        if subset.empty:
            continue
        row = subset.iloc[0]
        missed = int(row["false_negatives"])
        false_alarms = int(row["false_positives"])
        rows.append(
            {
                "condition": label,
                "corruption_seed": int(row["corruption_seed"]),
                "test_failures": int(row["true_positives"] + row["false_negatives"]),
                "detected_failures": int(row["true_positives"]),
                "missed_failures": missed,
                "false_alarms": false_alarms,
                "correct_non_failures": int(row["true_negatives"]),
                "recall": float(row["recall"]),
                "precision": float(row["precision"]),
                "hypothetical_cost_usd": missed * config.COST_SCENARIO["missed_failure"]
                + false_alarms * config.COST_SCENARIO["false_alarm"],
                "cost_note": (
                    f"illustrative only: {config.COST_SCENARIO['missed_failure']} per missed "
                    f"failure, {config.COST_SCENARIO['false_alarm']} per false alarm"
                ),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "industrial_counts.csv", index=False)
    return table


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _statistics_table(
    v1_paired: pd.DataFrame,
    ablation_runs: pd.DataFrame,
    robustness_deltas: pd.DataFrame,
    threshold_results: pd.DataFrame,
) -> pd.DataFrame:
    frames = []

    frames.append(statistics.v1_paired_summary(v1_paired))

    # Ablation: each arm against none, per condition, over corruption seeds.
    delta_rows = []
    for condition, group in ablation_runs.groupby("condition"):
        base = group[group["arm"] == "none"].set_index("corruption_seed")["f1"]
        for arm in ["impute", "clip", "both"]:
            arm_rows = group[group["arm"] == arm]
            for _, row in arm_rows.iterrows():
                if row["corruption_seed"] in base.index:
                    delta_rows.append(
                        {
                            "condition": condition,
                            "arm": arm,
                            "corruption_seed": row["corruption_seed"],
                            "delta_f1": float(row["f1"] - base.loc[row["corruption_seed"]]),
                        }
                    )
    delta_frame = pd.DataFrame(delta_rows)
    for (condition, arm), group in delta_frame.groupby(["condition", "arm"]):
        row = statistics.summarise_with_interval(group["delta_f1"], f"ablation {condition} {arm}")
        row.update(
            {
                "analysis": "v2_ablation",
                "metric": "f1",
                "resampling_unit": "corruption_seed",
                "n_units": int(len(group)),
                "comparator": "arm minus none",
            }
        )
        frames.append(pd.DataFrame([row]))

    # Robustness: per split deltas, resampling unit = split.
    for comparison, group in robustness_deltas.groupby("comparison"):
        row = statistics.summarise_with_interval(group["delta_f1"], f"splits {comparison}")
        row.update(
            {
                "analysis": "v2_split_robustness",
                "metric": "f1",
                "resampling_unit": "split",
                "n_units": int(len(group)),
                "comparator": comparison,
            }
        )
        frames.append(pd.DataFrame([row]))

    # Threshold: change from default to selected threshold, per condition and seed.
    for condition, group in threshold_results.groupby("condition"):
        for metric in ["recall", "precision", "f1"]:
            row = statistics.summarise_with_interval(
                group[f"delta_{metric}"], f"threshold {condition} {metric}"
            )
            row.update(
                {
                    "analysis": "v2_threshold",
                    "metric": metric,
                    "resampling_unit": "corruption_seed",
                    "n_units": int(len(group)),
                    "comparator": "selected minus default 0.5",
                }
            )
            frames.append(pd.DataFrame([row]))

    table = pd.concat(frames, ignore_index=True)
    extra = [
        "analysis", "metric", "resampling_unit", "n_units", "comparator",
        "label", "n", "mean", "median", "std", "min", "max",
        "n_positive", "n_negative", "n_zero",
        "bootstrap_low", "bootstrap_high", "bootstrap_confidence",
    ]
    return table[[c for c in extra if c in table.columns]]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_v2(out_dir: Path | None = None, smoke: bool = False, make_figures: bool = True) -> dict:
    out_dir = Path(out_dir) if out_dir is not None else (
        config.RESULTS / "v2_smoke" if smoke else config.RESULTS_V2
    )
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_seeds = config.SPLIT_SEEDS_V2
    split_corruption_seeds = list(config.SPLIT_CORRUPTION_SEEDS)
    ablation_seeds = list(config.V2_CORRUPTION_SEEDS)
    folds = config.THRESHOLD_FOLDS
    if smoke:
        split_seeds = split_seeds[:1]
        split_corruption_seeds = split_corruption_seeds[:1]
        ablation_seeds = ablation_seeds[:1]
        folds = 3

    settings = {
        "split_seeds": split_seeds,
        "split_corruption_seeds": split_corruption_seeds,
        "ablation_seeds": ablation_seeds,
        "severe_missing_rate": config.SEVERE_MISSING_RATE,
        "severe_noise_level": config.SEVERE_NOISE_LEVEL,
        "threshold_folds": folds,
        "bootstrap": {
            "resamples": config.BOOTSTRAP_RESAMPLES,
            "seed": config.BOOTSTRAP_SEED,
        },
        "v1_split_seed": config.RANDOM_STATE,
        "arms": ablation.ARMS,
        "physical_mechanisms": ["independent", "coupled"],
    }

    metadata = _metadata(out_dir, smoke, settings)
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print("loading dataset")
    frame = data_loader.load_validated()

    # --- V1 split (seed 42) for baseline, ablation, thresholds, physics ---
    X_train, X_test, y_train, y_test, split = data_loader.get_train_test(frame)
    levels = preprocessing.fit_category_levels(X_train)
    X_test_encoded = preprocessing.encode_categorical(X_test, levels)

    print("1/7 majority-class baseline")
    majority = baselines.save_majority_baseline(y_test, out_dir / "majority_baseline.csv")

    print("2/7 remediation ablation")
    ablation_runs = ablation.run_ablation(
        X_train, y_train, X_test_encoded, y_test, levels, seeds=ablation_seeds
    )
    ablation_runs.to_csv(out_dir / "ablation_results.csv", index=False)
    ablation_summary = ablation.summarise_ablation(ablation_runs)
    ablation_summary.to_csv(out_dir / "ablation_summary.csv", index=False)

    print("3/7 multi-split robustness")
    robustness_runs = robustness.run_split_experiment(
        frame, split_seeds=split_seeds, corruption_seeds=split_corruption_seeds
    )
    robustness_runs.to_csv(out_dir / "robustness_results.csv", index=False)
    per_split = robustness.summarise_by_split(robustness_runs)
    across = robustness.summarise_across_splits(per_split)
    across.to_csv(out_dir / "robustness_summary.csv", index=False)
    split_deltas = robustness.build_deltas(per_split)
    split_deltas.to_csv(out_dir / "robustness_deltas.csv", index=False)
    directions = robustness.direction_counts(split_deltas)
    directions.to_csv(out_dir / "robustness_direction_counts.csv", index=False)

    print("4/7 physical consistency")
    diagnostics = physics.build_diagnostics_table(X_train)
    diagnostics.to_csv(out_dir / "physical_diagnostics.csv", index=False)
    coupled = physics.compare_noise_mechanisms(
        X_train, y_train, X_test_encoded, y_test, levels, seeds=ablation_seeds
    )
    coupled.to_csv(out_dir / "coupled_noise_results.csv", index=False)

    print("5/7 threshold analysis")
    threshold_results, curves = thresholds.run_threshold_experiment(
        X_train, y_train, X_test, y_test, levels, seeds=ablation_seeds
    )
    threshold_results.to_csv(out_dir / "threshold_results.csv", index=False)
    curves.to_csv(out_dir / "threshold_curves.csv", index=False)

    print("6/7 statistics and practical counts")
    v1_paired = pd.read_csv(config.PAIRED_DIFFERENCES)
    stats_table = _statistics_table(v1_paired, ablation_runs, split_deltas, threshold_results)
    stats_table.to_csv(out_dir / "statistics_summary.csv", index=False)
    industrial = _industrial_counts(ablation_runs, out_dir)

    all_runs = pd.concat(
        [
            ablation_runs.assign(analysis="ablation"),
            robustness_runs.assign(analysis="robustness"),
        ],
        ignore_index=True,
    )
    all_runs.to_csv(out_dir / "v2_runs.csv", index=False)

    if make_figures:
        print("7/7 figures")
        summary_v1 = pd.read_csv(config.SUMMARY_METRICS)
        reference_v1 = summary_v1[
            (summary_v1["condition"] == "A")
        ].iloc[0]
        reference = {m: reference_v1[f"mean_{m}"] for m in evaluation.METRIC_COLUMNS}

        v2_visualization.plot_accuracy_illusion(majority, summary_v1, figures_dir)
        v2_visualization.plot_detection_deterioration(reference, summary_v1, figures_dir)
        v2_visualization.plot_missingness_severity(summary_v1, figures_dir)
        v2_visualization.plot_noise_severity(summary_v1, figures_dir)
        v2_visualization.plot_matched_remediation(v1_paired, figures_dir)
        v2_visualization.plot_split_robustness(split_deltas, figures_dir)
        v2_visualization.plot_ablation(ablation_summary, figures_dir)
        v2_visualization.plot_curves(curves, figures_dir)
        v2_visualization.plot_physical_consistency(diagnostics, figures_dir)

    print("\nV2 headline")
    print(f"majority accuracy: {majority['accuracy']:.4f}  recall: {majority['recall']:.4f}")
    print(f"ablation runs: {len(ablation_runs)}  robustness runs: {len(robustness_runs)}")
    print("\ndirection counts across splits:")
    print(directions.to_string(index=False))
    print("\nablation mean F1:")
    print(
        ablation_summary.pivot(index="condition", columns="arm", values="mean_f1")
        .round(4)
        .to_string()
    )
    print("\nthreshold selection (mean over seeds):")
    print(
        threshold_results.groupby("condition")[
            ["selected_threshold", "default_recall", "selected_recall",
             "default_precision", "selected_precision", "delta_f1"]
        ].mean().round(4).to_string()
    )
    print(f"\nresults written to {out_dir}")

    return {
        "ablation": ablation_runs,
        "robustness": robustness_runs,
        "deltas": split_deltas,
        "thresholds": threshold_results,
        "statistics": stats_table,
        "industrial": industrial,
        "majority": majority,
        "out_dir": out_dir,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the DATAFIRST V2 validation suite.")
    parser.add_argument("--smoke", action="store_true", help="reduced run into results/v2_smoke")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    run_v2(out_dir=args.out_dir, smoke=args.smoke, make_figures=not args.no_figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
