"""Early-warning workflow shared by the FastAPI service and the SSA dashboard.

``fetch_students`` is the single integration point for student records. Today it
reads the mock LMS SQLite table. Connecting a real university ERP/LMS only means
replacing that function with a client that returns the same columns
(``lms_db.LMS_STUDENT_COLUMNS``); the model, API and dashboard stay unchanged.
"""
from collections.abc import Callable

import pandas as pd

from src.config import CATEGORICAL_FEATURES, COURSE_COL, NUMERIC_FEATURES, STUDENT_ID_COL
from src.data import lms_db
from src.data.validate import BINARY_COLS, NON_NEGATIVE_COLS, RANGE_0_100_COLS
from src.logger import get_logger
from src.models.predict import EarlyWarningPredictor

logger = get_logger(__name__)

StudentSource = Callable[[str | None], pd.DataFrame]

PREDICTION_COLUMNS = ["fail_probability", "is_at_risk", "risk_tier", "top_reasons"]
INTERVENTION_FIELD_MAP = {
    "status": "intervention_status",
    "notes": "intervention_notes",
    "updated_at_utc": "intervention_updated_at_utc",
}
SCORING_REQUIRED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MAX_SCORING_ROWS = 5000


def fetch_students(course: str | None = None) -> pd.DataFrame:
    """Current-semester student records from the LMS (mock SQLite implementation)."""
    return lms_db.fetch_lms_students(course)


def audit_predictions(scored: pd.DataFrame) -> int:
    """Best-effort audit write: a monitoring failure must never block a prediction."""
    try:
        return lms_db.log_predictions_batch(scored)
    except Exception:
        logger.exception("Audit logging failed for %d predictions", len(scored))
        return 0


def merge_interventions(scored: pd.DataFrame) -> pd.DataFrame:
    """Left-join the latest advisor status/notes onto scored rows, preserving row order."""
    interventions = lms_db.get_interventions().rename(columns=INTERVENTION_FIELD_MAP)
    base = scored.drop(columns=[c for c in INTERVENTION_FIELD_MAP.values() if c in scored.columns])
    return base.merge(
        interventions, on=[STUDENT_ID_COL, COURSE_COL], how="left", validate="many_to_one"
    )


def run_lms_early_warning_scan(
    predictor: EarlyWarningPredictor,
    course: str | None = None,
    source: StudentSource | None = None,
) -> pd.DataFrame:
    """Fetch LMS records, score them, audit-log the results and attach advisor status.

    Rows come back sorted by ``fail_probability`` (highest risk first).
    """
    students = (source or fetch_students)(course)
    if students.empty:
        logger.info("LMS scan found no students (course=%s)", course or "ALL")
        return pd.DataFrame(
            columns=[*students.columns, *PREDICTION_COLUMNS, *INTERVENTION_FIELD_MAP.values()]
        )

    scored = predictor.predict_batch(students)
    audit_predictions(scored)
    result = merge_interventions(scored)
    logger.info(
        "LMS scan complete: course=%s students=%d at_risk=%d",
        course or "ALL", len(result), int(result["is_at_risk"].sum()),
    )
    return result


def prepare_scoring_frame(df: pd.DataFrame, max_rows: int = MAX_SCORING_ROWS) -> pd.DataFrame:
    """Validate an uploaded section roster before scoring.

    Raises ValueError naming every problem found. Blank cells are allowed (the
    pipeline imputes them); non-numeric or out-of-range values are not.
    """
    if df.empty:
        raise ValueError("The file has no data rows.")
    if len(df) > max_rows:
        raise ValueError(f"The file has {len(df)} rows; the limit is {max_rows}.")
    missing = [c for c in SCORING_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    errors: list[str] = []
    for col in NUMERIC_FEATURES:
        coerced = pd.to_numeric(out[col], errors="coerce")
        n_bad = int(coerced.isna().sum() - out[col].isna().sum())
        if n_bad:
            errors.append(f"'{col}' has {n_bad} non-numeric values")
        out[col] = coerced
    for col in (c for c in RANGE_0_100_COLS if c in out.columns):
        n_bad = int(((out[col] < 0) | (out[col] > 100)).sum())
        if n_bad:
            errors.append(f"'{col}' has {n_bad} values outside 0-100")
    for col in (c for c in NON_NEGATIVE_COLS if c in out.columns):
        n_bad = int((out[col] < 0).sum())
        if n_bad:
            errors.append(f"'{col}' has {n_bad} negative values")
    for col in (c for c in BINARY_COLS if c in out.columns):
        n_bad = int((out[col].notna() & ~out[col].isin([0, 1])).sum())
        if n_bad:
            errors.append(f"'{col}' has {n_bad} values other than 0 or 1")
    if errors:
        raise ValueError("; ".join(errors))
    return out


def score_uploaded_batch(predictor: EarlyWarningPredictor, df: pd.DataFrame) -> pd.DataFrame:
    """Validate, score and audit-log an uploaded roster. Sorted highest risk first."""
    scored = predictor.predict_batch(prepare_scoring_frame(df))
    audit_predictions(scored)
    return scored
