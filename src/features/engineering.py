"""Leakage-safe feature engineering as a Scikit-learn transformer.

The transformer is stateless (row-wise only), so it behaves identically for
batch training and single-row API inference. Imputation/scaling is left to the
downstream ColumnTransformer, which is fitted on train only.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ENGINEERED_NUMERIC_FEATURES = [
    "quiz1_missing",
    "quiz2_missing",
    "lms_logins_missing",
    "missing_quiz_count",
    "quiz_mean",
    "quiz_trend",
    "academic_avg",
    "attendance_academic_interaction",
]

REQUIRED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
OUTPUT_COLUMNS = NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _check_input(X) -> None:
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(X).__name__}")
    missing = [c for c in REQUIRED_COLUMNS if c not in X.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


class EarlyWarningFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds missingness flags and academic aggregates; ignores extra columns."""

    def fit(self, X, y=None):
        _check_input(X)
        self.is_fitted_ = True
        return self

    def transform(self, X) -> pd.DataFrame:
        check_is_fitted(self, "is_fitted_")
        _check_input(X)

        # Select only required columns -> new DataFrame (input is never mutated).
        df = X.loc[:, REQUIRED_COLUMNS].copy()

        # Coerce numerics (handles None / object dtype from single-row JSON requests).
        for col in NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col]).astype(float)
        # Normalise categorical missing values (None -> np.nan) for SimpleImputer.
        for col in CATEGORICAL_FEATURES:
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)

        df["quiz1_missing"] = df["quiz1"].isna().astype(int)
        df["quiz2_missing"] = df["quiz2"].isna().astype(int)
        df["lms_logins_missing"] = df["lms_logins"].isna().astype(int)
        df["missing_quiz_count"] = df["quiz1_missing"] + df["quiz2_missing"]

        df["quiz_mean"] = df[["quiz1", "quiz2"]].mean(axis=1, skipna=True)
        df["quiz_trend"] = (df["quiz2"] - df["quiz1"]).fillna(0.0)
        df["academic_avg"] = df[["quiz1", "quiz2", "assignment1"]].mean(axis=1, skipna=True)
        df["attendance_academic_interaction"] = (df["attendance_pre"] / 100.0) * df["academic_avg"]

        return df[OUTPUT_COLUMNS]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(OUTPUT_COLUMNS, dtype=object)
