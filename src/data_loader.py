"""Dataset acquisition, validation, feature selection and the fixed split.

The raw CSV is treated as read-only. Everything downstream reads it through
this module, so there is exactly one definition of "the data".

Typical use:

    from src import data_loader
    data_loader.download_dataset()          # once; verifies the checksum
    df = data_loader.load_raw()
    X_train, X_test, y_train, y_test, split = data_loader.get_train_test(df)
"""

from __future__ import annotations

import hashlib
import io
import zipfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

EXPECTED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

EXPECTED_ROWS = 10_000


class SchemaError(ValueError):
    """Raised when the dataset does not have the expected shape or columns."""


# ---------------------------------------------------------------------------
# Acquisition
# ---------------------------------------------------------------------------
def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(force: bool = False) -> Path:
    """Download the official UCI archive, extract the CSV and verify its hash.

    The file is downloaded to memory, then written to data/raw/. Nothing is
    overwritten unless `force=True` or the existing file fails the checksum.
    """
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)

    if config.RAW_DATA_FILE.exists() and not force:
        if sha256_of(config.RAW_DATA_FILE) == config.RAW_SHA256:
            return config.RAW_DATA_FILE
        raise SchemaError(
            "data/raw/ai4i2020.csv exists but its checksum does not match the "
            "published file. Re-run with force=True to replace it."
        )

    with urllib.request.urlopen(config.DATASET_URL, timeout=120) as response:
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        name = next(n for n in archive.namelist() if n.endswith("ai4i2020.csv"))
        csv_bytes = archive.read(name)

    config.RAW_DATA_FILE.write_bytes(csv_bytes)

    actual = sha256_of(config.RAW_DATA_FILE)
    if actual != config.RAW_SHA256:
        raise SchemaError(
            f"checksum mismatch after download: expected {config.RAW_SHA256}, got {actual}"
        )
    return config.RAW_DATA_FILE


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------
def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load the unchanged raw CSV.

    `encoding="utf-8-sig"` strips the byte-order mark at the start of the file,
    which would otherwise become part of the first column name ("\\ufeffUDI").

    Column names are cleaned of surrounding whitespace only; no other editing
    of the raw data happens here.
    """
    path = Path(path) if path is not None else config.RAW_DATA_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data_loader` to download it."
        )
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = [c.strip() for c in frame.columns]
    return frame


def validate_schema(frame: pd.DataFrame) -> list[str]:
    """Return a list of schema problems. An empty list means the data is valid.

    Checks are deliberately explicit rather than relying on a library, so that
    the assumptions behind the study are readable in one place.
    """
    problems: list[str] = []

    if frame.shape != (EXPECTED_ROWS, len(EXPECTED_COLUMNS)):
        problems.append(
            f"expected shape {(EXPECTED_ROWS, len(EXPECTED_COLUMNS))}, got {frame.shape}"
        )

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in frame.columns]
    extra_cols = [c for c in frame.columns if c not in EXPECTED_COLUMNS]
    if missing_cols:
        problems.append(f"missing columns: {missing_cols}")
    if extra_cols:
        problems.append(f"unexpected columns: {extra_cols}")

    if not problems:
        if not frame["UDI"].is_unique:
            problems.append("UDI is not unique")
        if sorted(frame["Type"].unique()) != ["H", "L", "M"]:
            problems.append(f"unexpected Type values: {sorted(frame['Type'].unique())}")
        if not set(frame[config.TARGET].unique()) <= {0, 1}:
            problems.append("target is not binary 0/1")
        for column in config.NUMERIC_FEATURES + [config.TARGET] + config.FAILURE_MODE_COLUMNS:
            if not pd.api.types.is_numeric_dtype(frame[column]):
                problems.append(f"{column} is not numeric")

    return problems


def load_validated(path: Path | None = None) -> pd.DataFrame:
    """Load the raw data and raise if any schema check fails."""
    frame = load_raw(path)
    problems = validate_schema(frame)
    if problems:
        raise SchemaError("dataset schema validation failed: " + "; ".join(problems))
    return frame


# ---------------------------------------------------------------------------
# Features and target
# ---------------------------------------------------------------------------
def make_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split the raw frame into model inputs X and target y.

    All leakage columns and the target are removed from X. Identifiers and
    failure-mode flags both live in config.DROP_COLUMNS, for different reasons.
    """
    features = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
    X = frame[features].copy()
    y = frame[config.TARGET].astype(int).copy()
    return X, y


# ---------------------------------------------------------------------------
# The fixed train/test split
# ---------------------------------------------------------------------------
def split_path_for_seed(seed: int = config.RANDOM_STATE) -> Path:
    """Where the split indices for a given seed live.

    Seed 42 is the original V1 split and keeps its original filename so that
    existing artefacts remain valid. Every other seed gets its own file.
    """
    if seed == config.RANDOM_STATE:
        return config.SPLIT_FILE
    return config.DATA_PROCESSED / f"split_indices_seed{seed}.npz"


def create_split(
    y: pd.Series,
    path: Path | None = None,
    force: bool = False,
    seed: int = config.RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Create (once) and persist a stratified train/test split.

    The split is saved as row positions, not as a copy of the data, so it stays
    valid even if the raw file is re-read. Every experiment loads these indices,
    which is what guarantees "the same rows" across conditions.

    `seed` selects the split. The default 42 is the V1 split; V2 uses additional
    predetermined seeds and stores each one separately.

    Returns positional indices (use `.iloc` with them).
    """
    path = Path(path) if path is not None else split_path_for_seed(seed)
    if path.exists() and not force:
        return load_split(path)

    positions = np.arange(len(y))
    train_pos, test_pos = train_test_split(
        positions,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=seed,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, train=train_pos, test=test_pos)
    return train_pos, test_pos


def load_split(path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load the persisted split indices."""
    path = Path(path) if path is not None else config.SPLIT_FILE
    with np.load(path) as stored:
        return stored["train"], stored["test"]


def get_train_test(
    frame: pd.DataFrame,
    path: Path | None = None,
    force: bool = False,
    seed: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict]:
    """Return X_train, X_test, y_train, y_test and a small split summary.

    The same positional indices are applied to X and y, so labels stay aligned.
    """
    X, y = make_features(frame)
    train_pos, test_pos = create_split(y, path=path, force=force, seed=seed)

    X_train = X.iloc[train_pos].reset_index(drop=True)
    X_test = X.iloc[test_pos].reset_index(drop=True)
    y_train = y.iloc[train_pos].reset_index(drop=True)
    y_test = y.iloc[test_pos].reset_index(drop=True)

    summary = {
        "n_total": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_positives": int(y_train.sum()),
        "test_positives": int(y_test.sum()),
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
    }
    return X_train, X_test, y_train, y_test, summary


if __name__ == "__main__":
    path = download_dataset()
    print(f"dataset ready: {path} ({path.stat().st_size:,} bytes)")
    frame = load_validated()
    print(f"validated: {frame.shape[0]:,} rows x {frame.shape[1]} columns")
