import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    COHORT_COL,
    FAIRNESS_DROP_COLS,
    ID_COLS,
    LEAKAGE_COLS,
    NUMERIC_FEATURES,
    TARGET_COL,
)
from src.logger import get_logger

logger = get_logger(__name__)

RANGE_0_100_COLS = ["entry_test", "attendance_pre", "quiz1", "quiz2", "assignment1"]
NON_NEGATIVE_COLS = ["lms_logins"]
BINARY_COLS = ["scholarship"]

REQUIRED_COLS = list(
    dict.fromkeys(
        ID_COLS
        + [COHORT_COL, TARGET_COL]
        + NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + LEAKAGE_COLS
        + FAIRNESS_DROP_COLS
    )
)


def validate_raw_data(df: pd.DataFrame) -> None:
    """Validate the raw dataset. Raises ValueError listing all failed checks."""
    if df is None or df.empty:
        raise ValueError("Validation failed: DataFrame is empty.")

    errors: list[str] = []

    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    present = set(df.columns)

    if TARGET_COL in present:
        n_null = int(df[TARGET_COL].isna().sum())
        if n_null:
            errors.append(f"'{TARGET_COL}' has {n_null} null values")
        bad = set(df[TARGET_COL].dropna().unique()) - {0, 1}
        if bad:
            errors.append(f"'{TARGET_COL}' contains values outside {{0, 1}}: {sorted(bad)}")

    if COHORT_COL in present:
        n_null = int(df[COHORT_COL].isna().sum())
        if n_null:
            errors.append(f"'{COHORT_COL}' has {n_null} null values")

    for col in RANGE_0_100_COLS:
        if col in present:
            s = pd.to_numeric(df[col], errors="coerce").where(df[col].notna())
            if s.isna().sum() != df[col].isna().sum():
                errors.append(f"'{col}' contains non-numeric values")
                continue
            n_bad = int(((s < 0) | (s > 100)).sum())
            if n_bad:
                errors.append(f"'{col}' has {n_bad} values outside [0, 100]")

    for col in NON_NEGATIVE_COLS:
        if col in present:
            s = pd.to_numeric(df[col], errors="coerce").where(df[col].notna())
            if s.isna().sum() != df[col].isna().sum():
                errors.append(f"'{col}' contains non-numeric values")
                continue
            n_bad = int((s < 0).sum())
            if n_bad:
                errors.append(f"'{col}' has {n_bad} negative values")

    for col in BINARY_COLS:
        if col in present:
            bad = set(df[col].dropna().unique()) - {0, 1}
            if bad or df[col].isna().any():
                msg = f"'{col}' must be in {{0, 1}}"
                if bad:
                    msg += f"; found invalid values: {sorted(bad, key=str)}"
                if df[col].isna().any():
                    msg += f"; found {int(df[col].isna().sum())} nulls"
                errors.append(msg)

    if errors:
        msg = "Raw data validation failed:\n - " + "\n - ".join(errors)
        logger.error(msg)
        raise ValueError(msg)

    missing = df[[c for c in NUMERIC_FEATURES if c in df.columns]].isna().sum()
    missing = missing[missing > 0].to_dict()
    logger.info(
        "Validation passed | rows=%d | fail_rate=%.4f | missing_counts=%s",
        len(df),
        float(df[TARGET_COL].mean()),
        missing,
    )
