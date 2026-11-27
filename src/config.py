"""Shared configuration for the DATAFIRST study.

Every notebook imports paths, column lists and constants from here, so that the
three experimental conditions (A: original, B: corrupted, C: remediated) use
exactly the same feature set, target and random seed. If you change something
about the experiment design, change it here once — not in five notebooks.

This module contains no modelling logic. It is only definitions.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Path(__file__) is .../datafirst/src/config.py, so .parent.parent is the repo root.
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
NOTEBOOKS = ROOT / "notebooks"

# The raw file is not committed to Git (see .gitignore). Phase 2 will add a
# download + checksum step that writes it to this exact path.
RAW_DATA_FILE = DATA_RAW / "ai4i2020.csv"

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
#   OSF, RNF         -> failure-mode flags. These are recorded only when a
#                       machine actually fails, and `Machine failure` is
#                       literally the OR of these five flags. Feeding them in
#                       would hand the model the label in disguise.
DROP_COLUMNS = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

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
