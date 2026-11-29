"""Shared configuration for the DATAFIRST study.

Every notebook and script imports paths, column lists, seeds and constants from
here, so that the three experimental conditions (A: original, B: corrupted,
C: remediated) use exactly the same feature set, target and random seed.

This module contains no modelling logic. It is only definitions.

Import it as `from src import config` with the repository root on sys.path.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
NOTEBOOKS = ROOT / "notebooks"
RESULTS = ROOT / "results"

# V1 artefacts are frozen. Nothing in V2 writes to these paths.
RESULTS_V1 = RESULTS / "v1"
FIGURES = RESULTS_V1 / "figures"

# Raw dataset. Downloaded, never edited. See src/data_loader.py.
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
RAW_DATA_FILE = DATA_RAW / "ai4i2020.csv"
RAW_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"

# Persisted split indices, so every experiment reuses the same rows.
SPLIT_FILE = DATA_PROCESSED / "split_indices.npz"

# Result artefacts produced by src/run_experiments.py (V1, frozen).
EXPERIMENT_RESULTS = RESULTS_V1 / "experiment_results.csv"
SUMMARY_METRICS = RESULTS_V1 / "summary_metrics.csv"
PAIRED_DIFFERENCES = RESULTS_V1 / "paired_differences.csv"
RUN_METADATA = RESULTS_V1 / "run_metadata.json"
REFERENCE_PREDICTIONS = RESULTS_V1 / "reference_predictions.csv"

# ---------------------------------------------------------------------------
# V2 robustness and validation (written by src/run_v2.py)
# ---------------------------------------------------------------------------
RESULTS_V2 = RESULTS / "v2"
V2_FIGURES = RESULTS_V2 / "figures"

V2_RUNS = RESULTS_V2 / "v2_runs.csv"
V2_METADATA = RESULTS_V2 / "run_metadata.json"
MAJORITY_BASELINE = RESULTS_V2 / "majority_baseline.csv"
ROBUSTNESS_RESULTS = RESULTS_V2 / "robustness_results.csv"
ROBUSTNESS_SUMMARY = RESULTS_V2 / "robustness_summary.csv"
ROBUSTNESS_DELTAS = RESULTS_V2 / "robustness_deltas.csv"
ABLATION_RESULTS = RESULTS_V2 / "ablation_results.csv"
ABLATION_SUMMARY = RESULTS_V2 / "ablation_summary.csv"
PHYSICAL_DIAGNOSTICS = RESULTS_V2 / "physical_diagnostics.csv"
COUPLED_NOISE_RESULTS = RESULTS_V2 / "coupled_noise_results.csv"
THRESHOLD_RESULTS = RESULTS_V2 / "threshold_results.csv"
THRESHOLD_CURVES = RESULTS_V2 / "threshold_curves.csv"
STATISTICS_SUMMARY = RESULTS_V2 / "statistics_summary.csv"
INDUSTRIAL_COUNTS = RESULTS_V2 / "industrial_counts.csv"

# Five additional stratified 80/20 splits, fixed before any V2 result was seen.
SPLIT_SEEDS_V2 = [2024, 2025, 2026, 2027, 2028]

# Corruption seeds for the multi-split experiment (runtime control) and for
# the ablation, threshold and physics analyses (five as in V1).
SPLIT_CORRUPTION_SEEDS = [101, 102]
V2_CORRUPTION_SEEDS = [101, 102, 103, 104, 105]

SEVERE_MISSING_RATE = 0.20
SEVERE_NOISE_LEVEL = 0.20

THRESHOLD_FOLDS = 5
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42

# Hypothetical operational costs for the illustrative scenario only. These are
# not data and must never be reported as savings.
COST_SCENARIO = {"missed_failure": 10_000, "false_alarm": 500}

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
TARGET = "Machine failure"

# ---------------------------------------------------------------------------
# Leakage prevention
# ---------------------------------------------------------------------------
# Columns that must NEVER be used as model inputs, and why:
#
#   UDI, Product ID  -> identifiers. They carry no predictive meaning; an
#                       identifier can only teach the model to memorise rows.
#   TWF, HDF, PWF,
#   OSF, RNF         -> failure-mode flags. These are recorded when a machine
#                       actually fails, and `Machine failure` is (mostly) the
#                       OR of these five flags. Feeding them in would hand the
#                       model the label in disguise.
DROP_COLUMNS = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# Numeric sensor / process features used as model inputs.
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Categorical feature: product quality variant (L / M / H).
# It is a real, pre-failure attribute of the product, so it is legitimate to use.
CATEGORICAL_FEATURES = ["Type"]

# ---------------------------------------------------------------------------
# Experimental constants (fixed for all three conditions)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Hyperparameters are frozen here so that Experiment A, B and C differ only in
# the data they see — never in the model.
RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 1,
    "class_weight": "balanced_subsample",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

# Fixed decision threshold for every run, so metrics are comparable.
DECISION_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Corruption settings (Experiment B)
# ---------------------------------------------------------------------------
# Missingness: rate = fraction of numeric-feature CELLS in the training set
# set to NaN. 0.10 means 10% of the 5 x n_train cells, not 10% of rows.
MISSING_RATES = [0.05, 0.10, 0.20]

# Measurement noise: level = standard deviation of the added Gaussian noise,
# expressed as a fraction of that feature's own standard deviation in the
# clean training data. 0.10 means sigma = 0.10 * std(feature).
# Every cell is perturbed; the level is a magnitude, not a proportion.
NOISE_LEVELS = [0.05, 0.10, 0.20]

# One combined condition (secondary analysis): both problems at once.
COMBINED_CORRUPTION = {"missing_rate": 0.10, "noise_level": 0.10}

# Each corruption condition is repeated with these seeds. The train/test split
# and the model seed stay fixed; only the simulated corruption changes.
CORRUPTION_SEEDS = [101, 102, 103, 104, 105]

# ---------------------------------------------------------------------------
# Remediation settings (Experiment C)
# ---------------------------------------------------------------------------
# Outlier bounds: Q1 - k*IQR and Q3 + k*IQR, fitted on the corrupted training
# data only. Values outside are clipped (winsorised), never dropped.
IQR_K = 1.5
