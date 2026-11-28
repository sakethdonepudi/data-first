"""V2 figures: robustness, attribution and presentation.

The V1 figures are retained unchanged under `results/v1/figures/`. These are
new figures built from V2 results, plus improved views of V1 results where the
original figure did not make the point clearly. Every number comes from a
results file.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.visualization import COLORS, METRIC_LABELS, _apply_style, save


def _short_condition(row) -> str:
    if row["condition_id"] == "A":
        return "A original"
    if row["condition_id"] == "A_clip":
        return "A + clipping"
    if row["condition_id"] == "M_B":
        return "B missing 20%"
    if row["condition_id"] == "M_C":
        return "C imputed"
    if row["condition_id"] == "N_B":
        return "B noise 20%"
    if row["condition_id"] == "N_C":
        return "C clipped"
    return str(row["condition_id"])


# ---------------------------------------------------------------------------
# 1. The accuracy illusion
# ---------------------------------------------------------------------------
def plot_accuracy_illusion(
    majority: dict, summary: pd.DataFrame, out_dir=None
) -> list:
    _apply_style()

    def row_for(condition, mechanism=None, level=None):
        subset = summary[summary["condition"] == condition]
        if mechanism is not None:
            subset = subset[subset["mechanism"] == mechanism]
            column = "missing_rate" if mechanism == "missing" else "noise_level"
            subset = subset[np.isclose(subset[column].astype(float), level)]
        return subset.iloc[0]

    reference = row_for("A")
    missing = row_for("B", "missing", config.SEVERE_MISSING_RATE)
    imputed = row_for("C", "missing", config.SEVERE_MISSING_RATE)

    labels = ["Majority baseline\n(always 'no failure')", "A original", "B missing 20%", "C imputed"]
    accuracy = [
        majority["accuracy"],
        reference["mean_accuracy"],
        missing["mean_accuracy"],
        imputed["mean_accuracy"],
    ]
    recall = [
        majority["recall"],
        reference["mean_recall"],
        missing["mean_recall"],
        imputed["mean_recall"],
    ]
    f1 = [
        majority["f1"],
        reference["mean_f1"],
        missing["mean_f1"],
        imputed["mean_f1"],
    ]

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    positions = np.arange(len(labels))
    width = 0.26
    bars = [
        ("Accuracy", accuracy, COLORS["reference"]),
        ("Recall", recall, COLORS["corrupted"]),
        ("F1", f1, COLORS["remediated"]),
    ]
    for k, (name, values, color) in enumerate(bars):
        offset = (k - 1) * width
        ax.bar(positions + offset, values, width, label=name, color=color)
        for x, value in zip(positions + offset, values):
            ax.text(x, value + 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(positions, labels, fontsize=9)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.set_title("Accuracy says every model is fine. Recall says otherwise.", pad=30)
    ax.legend(ncol=3, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="x", visible=False)
    ax.text(
        0.02,
        0.62,
        "All four score 0.97-0.98 accuracy.\nOne detects nothing; the others\nmiss more than half the failures.",
        transform=ax.transAxes,
        fontsize=9,
        color="#3F464D",
        va="center",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#D9DEE3"},
    )
    fig.tight_layout()
    return save(fig, "v2_fig01_accuracy_illusion", out_dir)


# ---------------------------------------------------------------------------
# 2. Failure detection deterioration
# ---------------------------------------------------------------------------
def plot_detection_deterioration(reference: dict, summary: pd.DataFrame, out_dir=None) -> list:
    _apply_style()
    rows = []
    for mechanism, column, levels in (
        ("missing", "missing_rate", config.MISSING_RATES),
        ("noise", "noise_level", config.NOISE_LEVELS),
    ):
        for level in levels:
            subset = summary[
                (summary["condition"] == "B")
                & (summary["mechanism"] == mechanism)
                & np.isclose(summary[column].astype(float), level)
            ]
            row = subset.iloc[0]
            unit = "% cells" if mechanism == "missing" else "% of SD"
            rows.append(
                {
                    "label": f"{mechanism} {level:.0%} ({unit})",
                    "recall": row["mean_recall"],
                    "f1": row["mean_f1"],
                }
            )

    labels = [r["label"] for r in rows]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    width = 0.36
    ax.barh(positions + width / 2, [r["recall"] for r in rows], width,
            label="Recall", color=COLORS["corrupted"])
    ax.barh(positions - width / 2, [r["f1"] for r in rows], width,
            label="F1", color=COLORS["reference"])

    ax.axvline(reference["recall"], color=COLORS["corrupted"], linestyle="--", linewidth=1.1)
    ax.axvline(reference["f1"], color=COLORS["reference"], linestyle="--", linewidth=1.1)
    ax.text(reference["recall"], len(labels) - 0.4, " reference recall", fontsize=8,
            color=COLORS["corrupted"], va="bottom")
    ax.text(reference["f1"], len(labels) - 0.4, " reference F1", fontsize=8,
            color=COLORS["reference"], va="bottom")

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Score")
    ax.set_xlim(0, 0.72)
    ax.set_title("Damage lowers failure detection, not headline accuracy")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, "v2_fig02_detection_deterioration", out_dir)


# ---------------------------------------------------------------------------
# 3-4. Severity curves
# ---------------------------------------------------------------------------
def _severity_figure(summary, mechanism, column, x_label, title, name, out_dir=None) -> list:
    _apply_style()
    rows = summary[summary["mechanism"] == mechanism]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), sharex=True)
    for ax, metric in zip(axes, ["recall", "f1"]):
        for condition, color, label in (
            ("B", COLORS["corrupted"], "B corrupted"),
            ("C", COLORS["remediated"], "C remediated"),
        ):
            subset = rows[rows["condition"] == condition].sort_values(column)
            ax.errorbar(
                subset[column].astype(float) * 100,
                subset[f"mean_{metric}"],
                yerr=subset[f"std_{metric}"],
                marker="o",
                markersize=5,
                linewidth=1.8,
                capsize=3,
                color=color,
                label=label,
            )
        ax.set_title(METRIC_LABELS[metric], fontsize=11)
        ax.set_xlabel(x_label)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=12.5, y=1.0)
    fig.tight_layout()
    return save(fig, name, out_dir)


def plot_missingness_severity(summary, out_dir=None) -> list:
    return _severity_figure(
        summary,
        "missing",
        "missing_rate",
        "Share of numeric training cells removed (%)",
        "Missingness: imputation recovers recall and F1 as damage grows",
        "v2_fig03_missingness_severity",
        out_dir,
    )


def plot_noise_severity(summary, out_dir=None) -> list:
    return _severity_figure(
        summary,
        "noise",
        "noise_level",
        "Noise magnitude (% of feature SD)",
        "Measurement noise: clipping does not recover either metric",
        "v2_fig04_noise_severity",
        out_dir,
    )


# ---------------------------------------------------------------------------
# 5. Matched remediation effects
# ---------------------------------------------------------------------------
def plot_matched_remediation(paired: pd.DataFrame, out_dir=None) -> list:
    _apply_style()
    labels, groups = [], []
    for (mechanism, rate, level), group in paired.groupby(
        ["mechanism", "missing_rate", "noise_level"], dropna=False
    ):
        if mechanism == "missing":
            labels.append(f"missing {float(rate):.0%}")
        elif mechanism == "noise":
            labels.append(f"noise {float(level):.0%}")
        else:
            labels.append("combined 10%")
        groups.append(group["delta_f1"].to_numpy())

    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax.axhline(0, color="#3F464D", linewidth=0.9)
    for i, values in enumerate(groups):
        jitter = np.linspace(-0.08, 0.08, len(values))
        ax.scatter(np.full(len(values), i) + jitter, values, s=26,
                   color=COLORS["neutral"], alpha=0.75, edgecolor="white", linewidth=0.5,
                   zorder=3)
        ax.plot([i - 0.22, i + 0.22], [values.mean(), values.mean()],
                color=COLORS["corrupted"] if values.mean() < 0 else COLORS["remediated"],
                linewidth=2.2, zorder=4)

    ax.set_xticks(range(len(labels)), labels, rotation=18, ha="right")
    ax.set_ylabel("Change in F1 (C minus B)")
    ax.set_title("Each dot is one matched corrupted dataset; the bar is the mean")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "v2_fig05_matched_remediation", out_dir)


# ---------------------------------------------------------------------------
# 6. Across splits
# ---------------------------------------------------------------------------
def plot_split_robustness(deltas: pd.DataFrame, out_dir=None) -> list:
    _apply_style()
    comparisons = [
        ("imputation_under_missingness", "Imputation under missingness\n(C imputed minus B)"),
        ("clipping_under_noise", "Clipping under noise\n(C clipped minus B)"),
        ("clipping_on_clean_data", "Clipping on clean data\n(A clipped minus A)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.2), sharey=True)
    for ax, (comparison, title) in zip(axes, comparisons):
        subset = deltas[deltas["comparison"] == comparison].sort_values("split_seed")
        values = subset["delta_f1"].to_numpy()
        ax.axhline(0, color="#3F464D", linewidth=0.9)
        ax.scatter(np.arange(len(values)), values, s=42,
                   color=COLORS["remediated"] if values.mean() > 0 else COLORS["corrupted"],
                   zorder=3)
        ax.plot([-0.4, len(values) - 0.6], [values.mean(), values.mean()],
                linestyle="--", linewidth=1.2, color=COLORS["reference"])
        ax.set_xticks(range(len(values)), [str(int(s)) for s in subset["split_seed"]], rotation=40, fontsize=8)
        ax.set_title(title, fontsize=10)
        positives = int((values > 0).sum())
        negatives = int((values < 0).sum())
        ax.set_xlabel(f"{positives} up, {negatives} down of {len(values)} splits", fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Change in F1")
    fig.suptitle("Does the V1 direction survive five new splits?", fontsize=12.5, y=1.0)
    fig.tight_layout()
    return save(fig, "v2_fig06_split_robustness", out_dir)


# ---------------------------------------------------------------------------
# 7. Ablation
# ---------------------------------------------------------------------------
def plot_ablation(summary: pd.DataFrame, out_dir=None) -> list:
    _apply_style()
    conditions = [
        ("clean", "Clean control"),
        ("missing_20", "20% missing"),
        ("noise_20", "20% noise"),
        ("combined_10", "Combined 10%"),
    ]
    arms = [("none", "None", COLORS["neutral"]),
            ("impute", "Impute only", COLORS["reference"]),
            ("clip", "Clip only", COLORS["corrupted"]),
            ("both", "Impute + clip", COLORS["remediated"])]

    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    positions = np.arange(len(conditions))
    width = 0.2
    for k, (arm, label, color) in enumerate(arms):
        values, errors = [], []
        for condition, _ in conditions:
            subset = summary[(summary["condition"] == condition) & (summary["arm"] == arm)]
            values.append(subset["mean_f1"].iloc[0])
            errors.append(subset["std_f1"].iloc[0] if not np.isnan(subset["std_f1"].iloc[0]) else 0)
        ax.bar(positions + (k - 1.5) * width, values, width, yerr=errors, capsize=2,
               label=label, color=color,
               error_kw={"linewidth": 0.7, "ecolor": "#3F464D"})

    ax.set_xticks(positions, [label for _, label in conditions])
    ax.set_ylabel("F1")
    ax.set_ylim(0, 0.7)
    ax.set_title("Which preprocessing step changes performance, on identical corrupted data")
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "v2_fig07_ablation", out_dir)


# ---------------------------------------------------------------------------
# 8. PR and ROC curves
# ---------------------------------------------------------------------------
def plot_curves(curves: pd.DataFrame, out_dir=None) -> list:
    _apply_style()
    conditions = ["A", "M_B", "M_C", "N_B", "N_C"]
    colors = {
        "A": COLORS["reference"],
        "M_B": COLORS["corrupted"],
        "M_C": COLORS["remediated"],
        "N_B": "#8C6D31",
        "N_C": "#4C7A6B",
    }
    labels = {
        "A": "A original",
        "M_B": "B missing 20%",
        "M_C": "C imputed",
        "N_B": "B noise 20%",
        "N_C": "C clipped",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))
    for condition in conditions:
        pr = curves[(curves["condition_id"] == condition) & (curves["curve"] == "pr")]
        roc = curves[(curves["condition_id"] == condition) & (curves["curve"] == "roc")]
        axes[0].plot(pr["x"], pr["y"], color=colors[condition], linewidth=1.7, label=labels[condition])
        axes[1].plot(roc["x"], roc["y"], color=colors[condition], linewidth=1.7, label=labels[condition])

    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-recall")
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].set_title("ROC")
    axes[1].plot([0, 1], [0, 1], linestyle=":", color="#9AA0A6", linewidth=1)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7.5, loc="lower left")
    fig.suptitle("The models still rank failures well; the threshold decides how many are caught",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    return save(fig, "v2_fig08_pr_roc", out_dir)


# ---------------------------------------------------------------------------
# 9. Physical consistency
# ---------------------------------------------------------------------------
def plot_physical_consistency(diagnostics: pd.DataFrame, out_dir=None) -> list:
    _apply_style()
    labels = diagnostics["label"].tolist()
    positions = np.arange(len(labels))
    colors = [
        COLORS["reference"] if label == "clean"
        else (COLORS["corrupted"] if label.startswith("independent") else COLORS["remediated"])
        for label in labels
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.3))
    panels = [
        ("gap_sd", "Temperature gap SD (K)", "Shared ambient error preserves the gap"),
        ("power_share_outside_band", "Share outside 3.5–9 kW", "Independent noise invents out-of-band power"),
        ("corr_air_process", "Correlation(air, process temp)", "Temperature coupling under each mechanism"),
    ]
    for ax, (column, ylabel, title) in zip(axes, panels):
        ax.barh(positions, diagnostics[column], color=colors)
        ax.set_yticks(positions, labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", visible=False)

    fig.suptitle("Physical consistency: independent noise breaks what coupled noise preserves",
                 fontsize=12.5, y=1.0)
    fig.tight_layout()
    return save(fig, "v2_fig09_physical_consistency", out_dir)
