"""Categorical encoding and the Experiment C remediation pipeline.

Two different kinds of preprocessing live here:

1. `encode_categorical` — structural. The product type is text, and every model
   needs numbers. Applied identically in A, B and C, so it is not "cleaning".

2. `CleaningPipeline` — learned from data. Median imputation and IQR clipping
   both estimate parameters, so they must be fitted on training data only.
   This class exists so that "fitted on training data" is enforced by code
   rather than by discipline.
"""

from __future__ import annotations

import pandas as pd

from src import config


# ---------------------------------------------------------------------------
# Structural encoding (all conditions)
# ---------------------------------------------------------------------------
def fit_category_levels(X_train: pd.DataFrame) -> list[str]:
    """Learn the category vocabulary from training data only."""
    levels = sorted(X_train[config.CATEGORICAL_FEATURES[0]].unique())
    return [str(level) for level in levels]


def encode_categorical(X: pd.DataFrame, levels: list[str]) -> pd.DataFrame:
    """Replace the text `Type` column with one 0/1 column per known level.

    Unknown levels (which cannot occur in this dataset, but could in new data)
    become all-zero rows rather than an error. NaNs in numeric columns are
    preserved: Experiment B relies on the Random Forest handling them natively.
    """
    # float throughout: missing values (NaN) require it, and a single dtype
    # avoids surprises when the same frame is passed to different conditions.
    out = X[config.NUMERIC_FEATURES].astype(float).copy()
    column = config.CATEGORICAL_FEATURES[0]
    for level in levels:
        out[f"{column}_{level}"] = (X[column].astype(str) == level).astype(float)
    return out


def design_matrix_columns(levels: list[str]) -> list[str]:
    """Column order of the model input matrix."""
    column = config.CATEGORICAL_FEATURES[0]
    return config.NUMERIC_FEATURES + [f"{column}_{level}" for level in levels]


# ---------------------------------------------------------------------------
# Learned remediation (Experiment C)
# ---------------------------------------------------------------------------
class CleaningPipeline:
    """Median imputation followed by IQR clipping, fitted on training data.

    Parameters learned in `fit`
    ---------------------------
    medians_  : per-feature median of the training data (NaN ignored)
    lower_, upper_ : per-feature clip bounds, Q1 - k*IQR and Q3 + k*IQR

    Why clipping rather than dropping rows: deleting outliers would change the
    training sample size between conditions and could delete genuine precursors
    of failure. Clipping keeps every row and caps the influence of extreme
    values. It cannot, however, undo ordinary noise: a value that is 0.15 sigma
    away from the truth is simply a slightly wrong value, not an outlier.
    """

    def __init__(
        self,
        iqr_k: float = config.IQR_K,
        clip: bool = True,
        impute: bool = True,
    ) -> None:
        self.iqr_k = iqr_k
        self.clip = clip
        self.impute = impute
        self.medians_: pd.Series | None = None
        self.lower_: pd.Series | None = None
        self.upper_: pd.Series | None = None
        self.n_fitted_rows_: int | None = None

    def fit(self, X_train: pd.DataFrame) -> "CleaningPipeline":
        numeric = X_train[config.NUMERIC_FEATURES]
        self.medians_ = numeric.median()
        q1 = numeric.quantile(0.25)
        q3 = numeric.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = q1 - self.iqr_k * iqr
        self.upper_ = q3 + self.iqr_k * iqr
        self.n_fitted_rows_ = int(len(numeric))
        return self

    def transform(self, X: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
        """Apply imputation then clipping. Columns outside NUMERIC are untouched.

        If `report` is a dict, it is filled with counts of what was changed,
        which the experiment runner records as evidence of what happened.
        """
        if self.medians_ is None:
            raise RuntimeError("CleaningPipeline.transform called before fit")

        out = X.copy()
        numeric = out[config.NUMERIC_FEATURES]

        if self.impute:
            n_missing = int(numeric.isna().sum().sum())
            filled = numeric.fillna(self.medians_)
        else:
            # No imputation: NaN stays, so the forest handles it natively and
            # this arm isolates the effect of clipping alone.
            n_missing = 0
            filled = numeric

        if self.clip:
            below = filled.lt(self.lower_, axis=1)
            above = filled.gt(self.upper_, axis=1)
            filled = filled.clip(lower=self.lower_, upper=self.upper_, axis=1)
            n_clipped = int((below | above).sum().sum())
        else:
            n_clipped = 0

        out[config.NUMERIC_FEATURES] = filled

        if report is not None:
            report["n_missing_imputed"] = n_missing
            report["n_values_clipped"] = n_clipped
        return out

    def fit_transform(self, X_train: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train, report=report)

    def thresholds(self) -> pd.DataFrame:
        """Return the learned parameters as a readable table (for docs)."""
        return pd.DataFrame(
            {"median": self.medians_, "lower": self.lower_, "upper": self.upper_}
        )
