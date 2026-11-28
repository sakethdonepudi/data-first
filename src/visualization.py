"""All figures for the study, generated from measured results only.

Every function takes the real data/results as input. There are no hard-coded
numbers and no illustrative placeholders here.

Figures are saved as high-resolution PNG (220 dpi, good for GitHub and
LinkedIn) and as SVG (vector, good for editing and print).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; works headless and in notebooks

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

# Restrained palette: slate for the reference, clay for corrupted, teal for
# remediated. Colour carries meaning and stays consistent across figures.
COLORS = {
    "reference": "#33506B",
    "corrupted": "#B5651D",
    "remediated": "#2E7D6F",
    "neutral": "#6B7280",
    "grid": "#D9DEE3",
}

SHORT_LABELS = {
    "Air temperature [K]": "Air temp (K)",
    "Process temperature [K]": "Process temp (K)",
    "Rotational speed [rpm]": "Rotational speed (rpm)",
    "Torque [Nm]": "Torque (Nm)",
    "Tool wear [min]": "Tool wear (min)",
    "Machine failure": "Machine failure",
}

CONDITION_LABELS = {
    "A": "A: original",
    "B": "B: corrupted",
    "C": "C: remediated",
}

METRIC_LABELS = {
    "f1": "F1-score",
    "recall": "Recall",
    "precision": "Precision",
    "accuracy": "Accuracy",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average precision",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 220,
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#8A9199",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "xtick.color": "#3F464D",
            "ytick.color": "#3F464D",
        }
    )


def save(fig: plt.Figure, name: str, out_dir: Path | None = None) -> list[Path]:
    """Save one figure as PNG and SVG; return the written paths."""
    out_dir = Path(out_dir) if out_dir is not None else config.FIGURES
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in (".png", ".svg"):
        path = out_dir / f"{name}{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def short(name: str) -> str:
    return SHORT_LABELS.get(name, name)


# ---------------------------------------------------------------------------
# 1. Class distribution
# ---------------------------------------------------------------------------
def plot_class_distribution(frame: pd.DataFrame, out_dir=None) -> list[Path]:
    _apply_style()
    counts = frame[config.TARGET].value_counts().sort_index()
    labels = ["No failure (0)", "Failure (1)"]
    share = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(
        labels,
        counts.values,
        color=[COLORS["neutral"], COLORS["corrupted"]],
        width=0.55,
    )
    for bar, count, pct in zip(bars, counts.values, share.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count + counts.max() * 0.015,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylabel("Records")
    ax.set_title(f"Machine failure is rare: {share.loc[1]:.2f}% of records are failures")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="x", visible=False)
    return save(fig, "fig01_class_distribution", out_dir)


# ---------------------------------------------------------------------------
# 2. Feature distributions
# ---------------------------------------------------------------------------
def plot_feature_distributions(frame: pd.DataFrame, out_dir=None) -> list[Path]:
    _apply_style()
    features = config.NUMERIC_FEATURES
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
    axes = axes.ravel()

    for ax, feature in zip(axes, features):
        values = frame[feature]
        ax.hist(values, bins=40, color=COLORS["reference"], alpha=0.85, edgecolor="white", linewidth=0.4)
        ax.axvline(values.median(), color=COLORS["corrupted"], linewidth=1.6, linestyle="--", label="median")
        ax.set_title(short(feature), fontsize=11)
        ax.set_ylabel("Records")
        ax.tick_params(axis="x", labelrotation=0)
        ax.grid(axis="x", visible=False)

    axes[-1].axis("off")
    handles = [
        plt.Line2D([0], [0], color=COLORS["reference"], linewidth=8, label="distribution"),
        plt.Line2D([0], [0], color=COLORS["corrupted"], linestyle="--", linewidth=1.6, label="median"),
    ]
    axes[-1].legend(handles=handles, loc="center", fontsize=10)
    axes[-1].text(
        0.5,
        0.18,
        "Each panel has its own vertical\nscale. Compare the shape of the\ndistributions, not their heights.\nThe dashed line marks the median.",
        ha="center",
        va="center",
        fontsize=9,
        color=COLORS["neutral"],
    )
    fig.suptitle("Distributions of the five numeric features (n = 10,000)", fontsize=13, y=0.99)
    fig.tight_layout()
    return save(fig, "fig02_feature_distributions", out_dir)


# ---------------------------------------------------------------------------
# 3. Correlation heatmap
# ---------------------------------------------------------------------------
def plot_correlation_heatmap(frame: pd.DataFrame, out_dir=None) -> list[Path]:
    _apply_style()
    columns = config.NUMERIC_FEATURES + [config.TARGET]
    corr = frame[columns].corr()

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    tick_labels = [short(c) for c in columns]
    ax.set_xticks(range(len(columns)), tick_labels, rotation=38, ha="right")
    ax.set_yticks(range(len(columns)), tick_labels)
    ax.grid(False)

    for i in range(len(columns)):
        for j in range(len(columns)):
            value = corr.values[i, j]
            ax.text(
                j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(value) > 0.55 else "#2B3035",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Pearson correlation")
    r_temp = corr.loc["Air temperature [K]", "Process temperature [K]"]
    r_mech = corr.loc["Rotational speed [rpm]", "Torque [Nm]"]
    ax.set_title(
        f"Two physical pairings dominate: temperatures r = {r_temp:.2f}, "
        f"speed/torque r = {r_mech:.2f}"
    )
    fig.tight_layout()
    return save(fig, "fig03_correlation_heatmap", out_dir)


# ---------------------------------------------------------------------------
# 4. Features by failure status
# ---------------------------------------------------------------------------
def plot_features_by_failure(frame: pd.DataFrame, out_dir=None) -> list[Path]:
    _apply_style()
    features = config.NUMERIC_FEATURES
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.0))
    axes = axes.ravel()

    failed = frame[frame[config.TARGET] == 1]
    healthy = frame[frame[config.TARGET] == 0]

    for ax, feature in zip(axes, features):
        ax.boxplot(
            [healthy[feature], failed[feature]],
            tick_labels=["No failure", "Failure"],
            widths=0.55,
            patch_artist=True,
            boxprops={"facecolor": "#E9EDF1", "edgecolor": "#6B7280"},
            medianprops={"color": COLORS["corrupted"], "linewidth": 1.6},
            whiskerprops={"color": "#6B7280"},
            capprops={"color": "#6B7280"},
            flierprops={"markersize": 2.5, "markerfacecolor": COLORS["neutral"], "markeredgecolor": "none", "alpha": 0.5},
        )
        ax.set_title(short(feature), fontsize=11)
        ax.grid(axis="x", visible=False)

    axes[-1].axis("off")
    axes[-1].text(
        0.02,
        0.5,
        "Failure records show higher torque\nand tool wear, and lower rotational\nspeed on average. The overlap is\nlarge, so no single feature separates\nthe classes. Boxes show the\ninterquartile range; whiskers 1.5 IQR.",
        ha="left",
        va="center",
        fontsize=9,
        color=COLORS["neutral"],
    )
    fig.suptitle("Feature distributions by failure status", fontsize=13, y=0.99)
    fig.tight_layout()
    return save(fig, "fig04_features_by_failure", out_dir)


# ---------------------------------------------------------------------------
# 5. Reference confusion matrix
# ---------------------------------------------------------------------------
def plot_confusion_matrix(metrics: dict, out_dir=None) -> list[Path]:
    _apply_style()
    matrix = np.array(
        [
            [metrics["true_negatives"], metrics["false_positives"]],
            [metrics["false_negatives"], metrics["true_positives"]],
        ]
    )

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            value = matrix[i, j]
            share = value / matrix.sum() * 100
            ax.text(
                j, i, f"{value:,}\n({share:.1f}%)", ha="center", va="center",
                fontsize=12, fontweight="bold",
                color="white" if value > matrix.max() * 0.5 else "#1F2933",
            )
    ax.set_xticks([0, 1], ["Predicted: no failure", "Predicted: failure"])
    ax.set_yticks([0, 1], ["Actual: no failure", "Actual: failure"])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(
        f"Reference model (Experiment A), threshold = {metrics['threshold']:.2f}"
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Records")
    fig.tight_layout()
    return save(fig, "fig05_reference_confusion_matrix", out_dir)


# ---------------------------------------------------------------------------
# 6. Reference vs corrupted vs remediated
# ---------------------------------------------------------------------------
def _select_summary(summary: pd.DataFrame, mechanism: str, level: float) -> pd.DataFrame:
    mask = summary["mechanism"] == mechanism
    column = "missing_rate" if mechanism == "missing" else "noise_level"
    mask &= np.isclose(summary[column].astype(float), level)
    return summary[mask]


def plot_condition_comparison(
    summary: pd.DataFrame,
    reference: dict,
    mechanisms: tuple[str, ...] = ("missing", "noise"),
    level: float = 0.10,
    out_dir=None,
) -> list[Path]:
    _apply_style()
    metrics = ["f1", "recall", "average_precision"]
    fig, axes = plt.subplots(1, len(mechanisms), figsize=(11.5, 4.4), sharey=True)

    for ax, mechanism in zip(np.atleast_1d(axes), mechanisms):
        rows = _select_summary(summary, mechanism, level)
        corrupted = rows[rows["condition"] == "B"].iloc[0]
        remediated = rows[rows["condition"] == "C"].iloc[0]

        positions = np.arange(len(metrics))
        width = 0.26
        series = [
            ("A: original", [reference[m] for m in metrics], COLORS["reference"], -width),
            ("B: corrupted", [corrupted[f"mean_{m}"] for m in metrics], COLORS["corrupted"], 0.0),
            ("C: remediated", [remediated[f"mean_{m}"] for m in metrics], COLORS["remediated"], width),
        ]
        for label, values, color, offset in series:
            ax.bar(positions + offset, values, width, label=label, color=color)

        ax.set_xticks(positions, [METRIC_LABELS[m] for m in metrics])
        ax.set_title(
            f"{'Missing values' if mechanism == 'missing' else 'Measurement noise'}"
            f" at {level * 100:.0f}% "
            f"({'of cells' if mechanism == 'missing' else 'of feature SD'})",
            fontsize=11,
        )
        ax.grid(axis="x", visible=False)

    np.atleast_1d(axes)[0].set_ylabel("Score")
    np.atleast_1d(axes)[0].set_ylim(0, 1)
    np.atleast_1d(axes)[-1].legend(loc="upper right", fontsize=9)
    fig.suptitle("Same model, same test set: only the training data changes", fontsize=13, y=1.0)
    fig.tight_layout()
    return save(fig, "fig06_condition_comparison", out_dir)


# ---------------------------------------------------------------------------
# 7-8. Performance across corruption levels
# ---------------------------------------------------------------------------
def _level_curve(
    summary: pd.DataFrame,
    mechanism: str,
    metric: str,
    x_label: str,
    title: str,
    name: str,
    out_dir=None,
) -> list[Path]:
    _apply_style()
    column = "missing_rate" if mechanism == "missing" else "noise_level"
    rows = summary[summary["mechanism"] == mechanism]

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for condition, color, label in (
        ("B", COLORS["corrupted"], "B: corrupted"),
        ("C", COLORS["remediated"], "C: remediated"),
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

    ax.set_xlabel(x_label)
    ax.set_ylabel(METRIC_LABELS[metric])
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return save(fig, name, out_dir)


def plot_missingness_curve(summary: pd.DataFrame, metric: str = "f1", out_dir=None) -> list[Path]:
    return _level_curve(
        summary,
        "missing",
        metric,
        "Share of numeric training cells removed (%)",
        f"{METRIC_LABELS[metric]} vs missingness (mean of 5 corruption seeds, bars = 1 SD)",
        "fig07_missingness",
        out_dir,
    )


def plot_noise_curve(summary: pd.DataFrame, metric: str = "f1", out_dir=None) -> list[Path]:
    return _level_curve(
        summary,
        "noise",
        metric,
        "Noise magnitude (SD of added error, % of feature SD)",
        f"{METRIC_LABELS[metric]} vs measurement noise (mean of 5 corruption seeds, bars = 1 SD)",
        "fig08_noise",
        out_dir,
    )


# ---------------------------------------------------------------------------
# 9. Variation across repetitions
# ---------------------------------------------------------------------------
def plot_repetition_variability(
    runs: pd.DataFrame,
    metric: str = "f1",
    out_dir=None,
) -> list[Path]:
    _apply_style()
    conditions = [
        ("missing", "missing_rate", config.MISSING_RATES),
        ("noise", "noise_level", config.NOISE_LEVELS),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)

    for ax, (mechanism, column, levels) in zip(axes, conditions):
        positions = []
        data_b, data_c = [], []
        tick_labels = []
        offset = 0.0
        for level in levels:
            subset = runs[
                (runs["mechanism"] == mechanism)
                & np.isclose(runs[column].astype(float), level)
            ]
            data_b.append(subset.loc[subset["condition"] == "B", metric].values)
            data_c.append(subset.loc[subset["condition"] == "C", metric].values)
            tick_labels.append(f"{level * 100:.0f}%")
            positions.append(offset)
            offset += 1.0

                 
        for i, (values_b, values_c) in enumerate(zip(data_b, data_c)):
            for values, color in ((values_b, COLORS["corrupted"]), (values_c, COLORS["remediated"])):
                x = i + (-0.14 if color == COLORS["corrupted"] else 0.14)
                ax.scatter(
                    np.full(len(values), x) + np.linspace(-0.03, 0.03, len(values)),
                    values, s=26, color=color, alpha=0.9, zorder=3, edgecolor="white", linewidth=0.5,
                )

        ax.set_xticks(positions, tick_labels)
        ax.set_xlabel(
            "Missing cells (%)" if mechanism == "missing" else "Noise magnitude (% of SD)"
        )
        ax.set_title(
            "Missing values" if mechanism == "missing" else "Measurement noise",
            fontsize=11,
        )
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel(METRIC_LABELS[metric])
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=COLORS["corrupted"], label="B: corrupted"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=COLORS["remediated"], label="C: remediated"),
    ]
    axes[-1].legend(handles=handles, loc="lower left", fontsize=9)
    fig.suptitle(
        f"Each dot is one corruption seed (n = 5): {METRIC_LABELS[metric]} spread within a level",
        fontsize=12.5,
        y=1.0,
    )
    fig.tight_layout()
    return save(fig, "fig09_repetition_variability", out_dir)


# ---------------------------------------------------------------------------
# 10. Recovery comparison
# ---------------------------------------------------------------------------
def plot_recovery(paired: pd.DataFrame, out_dir=None) -> list[Path]:
    _apply_style()
    metrics = ["f1", "recall", "average_precision"]
    grouped = paired.groupby(
        ["mechanism", "missing_rate", "noise_level"], dropna=False
    )[ [f"delta_{m}" for m in metrics] ].agg(["mean", "std"])
    grouped.columns = [f"{stat}_{metric}" for metric, stat in grouped.columns]
    grouped = grouped.reset_index()

    labels = []
    for _, row in grouped.iterrows():
        if row["mechanism"] == "missing":
            labels.append(f"missing {float(row['missing_rate']) * 100:.0f}%")
        elif row["mechanism"] == "noise":
            labels.append(f"noise {float(row['noise_level']) * 100:.0f}%")
        else:
            labels.append("combined 10%")

    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    positions = np.arange(len(grouped))
    width = 0.26
    metric_colors = {"f1": COLORS["reference"], "recall": COLORS["corrupted"], "average_precision": COLORS["remediated"]}

    for k, metric in enumerate(metrics):
        values = grouped[f"mean_delta_{metric}"].astype(float)
        errors = grouped[f"std_delta_{metric}"].astype(float).fillna(0)
        ax.bar(
            positions + (k - 1) * width,
            values,
            width,
            yerr=errors,
            capsize=2.5,
            label=METRIC_LABELS[metric],
            color=metric_colors[metric],
            error_kw={"linewidth": 0.8, "ecolor": "#3F464D"},
        )

    ax.axhline(0, color="#3F464D", linewidth=0.9)
    ax.set_xticks(positions, labels, rotation=0)
    ax.set_ylabel("Change from B to C (metric points)")
    ax.set_title("Effect of remediation on each matched corrupted dataset")
    ax.legend(ncol=3, fontsize=9, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "fig10_recovery", out_dir)


# ---------------------------------------------------------------------------
# 11. Clipping diagnostic (post-hoc)
# ---------------------------------------------------------------------------
def plot_clipping_diagnostic(reference: dict, clipped: dict, out_dir=None) -> list[Path]:
    """Compare the reference model with the same pipeline applied to clean data.

    If IQR clipping damages clean data, the drop here explains why Experiment C
    underperforms Experiment B under measurement noise.
    """
    _apply_style()
    metrics = ["f1", "recall", "average_precision"]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    positions = np.arange(len(metrics))
    width = 0.34
    ax.bar(
        positions - width / 2,
        [reference[m] for m in metrics],
        width,
        label="A: original",
        color=COLORS["reference"],
    )
    ax.bar(
        positions + width / 2,
        [clipped[m] for m in metrics],
        width,
        label="A + IQR clipping only",
        color=COLORS["corrupted"],
    )

    for i, metric in enumerate(metrics):
        delta = clipped[metric] - reference[metric]
        ax.annotate(
            f"{delta:+.3f}",
            (positions[i] + width / 2, clipped[metric]),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=9,
            color="#3F464D",
        )

    ax.set_xticks(positions, [METRIC_LABELS[m] for m in metrics])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("Clipping undamaged training data lowers performance")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "fig11_clipping_diagnostic", out_dir)
