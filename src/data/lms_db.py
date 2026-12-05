"""SQLite persistence for the mock university LMS and the SSA advisor portal.

Tables
- ``lms_students``: mid-semester LMS records (pre-finals features only). The final
  outcome column is never copied in, so the mock LMS cannot leak the target.
- ``prediction_audit_logs``: one row per risk evaluation, for production monitoring.
- ``advisor_interventions``: the latest SSA follow-up action per (student, course).

Every call opens a short-lived connection to the module-level ``LMS_DB_PATH``. The
path is looked up at call time, so tests can monkeypatch it, and connections are
never shared, which keeps this safe under FastAPI's threadpool and Streamlit reruns.

Run ``python -m src.data.lms_db`` to create the schema and seed the mock LMS.
"""
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    COHORT_COL,
    COURSE_COL,
    DATA_PROCESSED_DIR,
    INTERVENTION_STATUSES,
    LMS_DB_PATH,
    NUMERIC_FEATURES,
    STUDENT_ID_COL,
)
from src.data.validate import BINARY_COLS
from src.logger import get_logger
from src.utils import to_python_scalar

logger = get_logger(__name__)

SQLITE_TIMEOUT_S = 10.0
SEED_CSV_NAME = "test.csv"  # 2024 holdout cohort stands in for the current semester
MAX_NOTES_CHARS = 2000

LMS_STUDENT_COLUMNS = [STUDENT_ID_COL, COURSE_COL, COHORT_COL, *NUMERIC_FEATURES]
AUDIT_LOG_COLUMNS = [
    "id",
    "predicted_at_utc",
    STUDENT_ID_COL,
    COURSE_COL,
    "fail_probability",
    "risk_tier",
    "is_at_risk",
    "top_reasons_json",
]
INTERVENTION_COLUMNS = [STUDENT_ID_COL, COURSE_COL, "status", "notes", "updated_at_utc"]


def _quoted(columns: list[str]) -> str:
    # Identifiers come from src.config, never from user input.
    return ", ".join(f'"{c}"' for c in columns)


def _lms_column_sql(col: str) -> str:
    if col in (STUDENT_ID_COL, COURSE_COL):
        return f'"{col}" TEXT NOT NULL'
    if col == COHORT_COL or col in BINARY_COLS:
        return f'"{col}" INTEGER'
    return f'"{col}" REAL'


def _schema_sql() -> str:
    lms_columns = ",\n    ".join(_lms_column_sql(c) for c in LMS_STUDENT_COLUMNS)
    statuses = ", ".join(f"'{s}'" for s in INTERVENTION_STATUSES)
    return f"""
CREATE TABLE IF NOT EXISTS lms_students (
    {lms_columns},
    PRIMARY KEY ("{STUDENT_ID_COL}", "{COURSE_COL}")
);

CREATE TABLE IF NOT EXISTS prediction_audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    predicted_at_utc TEXT NOT NULL,
    "{STUDENT_ID_COL}" TEXT,
    "{COURSE_COL}" TEXT,
    fail_probability REAL NOT NULL CHECK (fail_probability BETWEEN 0 AND 1),
    risk_tier TEXT NOT NULL,
    is_at_risk INTEGER NOT NULL CHECK (is_at_risk IN (0, 1)),
    top_reasons_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_audit_student_course
    ON prediction_audit_logs ("{STUDENT_ID_COL}", "{COURSE_COL}");

CREATE TABLE IF NOT EXISTS advisor_interventions (
    "{STUDENT_ID_COL}" TEXT NOT NULL,
    "{COURSE_COL}" TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ({statuses})),
    notes TEXT NOT NULL DEFAULT '',
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY ("{STUDENT_ID_COL}", "{COURSE_COL}")
);
"""


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """Commit on success, roll back on error, always close (Windows keeps open files locked)."""
    conn = sqlite3.connect(LMS_DB_PATH, timeout=SQLITE_TIMEOUT_S)
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _optional_str(value: Any) -> str | None:
    value = to_python_scalar(value)
    return None if value is None else str(value)


def _reasons_json(reasons: Any) -> str:
    if not isinstance(reasons, list):
        return "[]"
    clean = [{k: to_python_scalar(v) for k, v in r.items()} for r in reasons if isinstance(r, dict)]
    return json.dumps(clean, default=str)


def init_db() -> None:
    """Create the database file and all tables if they do not exist (idempotent)."""
    LMS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        conn.executescript(_schema_sql())
    logger.info("LMS database ready at %s", LMS_DB_PATH)


def seed_from_test_csv(csv_path: Path | None = None) -> int:
    """Populate ``lms_students`` from the 2024 test split if the table is empty.

    Returns the number of rows inserted (0 when the table already has data).
    Raises FileNotFoundError when the table is empty and the CSV is missing.
    """
    with _connect() as conn:
        existing = conn.execute("SELECT COUNT(*) FROM lms_students").fetchone()[0]
    if existing:
        logger.info("lms_students already holds %d rows; seed skipped", existing)
        return 0

    path = Path(csv_path) if csv_path is not None else DATA_PROCESSED_DIR / SEED_CSV_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Seed file not found: {path}. Run `python -m src.data.split` first.")

    df = pd.read_csv(path)
    missing = [c for c in LMS_STUDENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Seed file {path} is missing columns: {missing}")

    # Selecting LMS columns only drops the target, so outcomes never enter the LMS.
    records = df[LMS_STUDENT_COLUMNS]
    key = [STUDENT_ID_COL, COURSE_COL]
    n_dupes = int(records.duplicated(subset=key).sum())
    if n_dupes:
        logger.warning(
            "Dropping %d duplicate (%s, %s) rows from %s; keeping the last occurrence",
            n_dupes, STUDENT_ID_COL, COURSE_COL, path,
        )
        records = records.drop_duplicates(subset=key, keep="last")

    rows = [tuple(to_python_scalar(v) for v in row) for row in records.itertuples(index=False, name=None)]
    placeholders = ", ".join("?" * len(LMS_STUDENT_COLUMNS))
    # OR IGNORE: if the API and dashboard seed concurrently, the loser is a no-op.
    sql = f"INSERT OR IGNORE INTO lms_students ({_quoted(LMS_STUDENT_COLUMNS)}) VALUES ({placeholders})"
    with _connect() as conn:
        inserted = conn.executemany(sql, rows).rowcount
    logger.info("Seeded lms_students with %d rows from %s", inserted, path)
    return inserted


def fetch_lms_students(course: str | None = None) -> pd.DataFrame:
    """Return LMS student records (optionally for one course) as model-ready columns."""
    sql = f"SELECT {_quoted(LMS_STUDENT_COLUMNS)} FROM lms_students"
    params: tuple = ()
    if course is not None:
        sql += f' WHERE "{COURSE_COL}" = ?'
        params = (course,)
    sql += f' ORDER BY "{COURSE_COL}", "{STUDENT_ID_COL}"'

    with _connect() as conn:
        df = pd.read_sql_query(sql, conn, params=params)
    # SQLite NULLs can arrive as object/None; the pipeline expects numeric NaN.
    for col in [COHORT_COL, *NUMERIC_FEATURES]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    logger.info("Fetched %d LMS records (course=%s)", len(df), course or "ALL")
    return df


def log_predictions_batch(df_results: pd.DataFrame) -> int:
    """Append scored rows to ``prediction_audit_logs``. Returns the number of rows written."""
    required = ["fail_probability", "risk_tier", "is_at_risk"]
    missing = [c for c in required if c not in df_results.columns]
    if missing:
        raise ValueError(f"Cannot log predictions; missing columns: {missing}")
    if df_results.empty:
        return 0

    predicted_at = _utc_now()
    rows = [
        (
            predicted_at,
            _optional_str(rec.get(STUDENT_ID_COL)),
            _optional_str(rec.get(COURSE_COL)),
            float(rec["fail_probability"]),
            str(rec["risk_tier"]),
            int(bool(rec["is_at_risk"])),
            _reasons_json(rec.get("top_reasons")),
        )
        for rec in df_results.to_dict(orient="records")
    ]
    columns = _quoted(AUDIT_LOG_COLUMNS[1:])
    placeholders = ", ".join("?" * (len(AUDIT_LOG_COLUMNS) - 1))
    with _connect() as conn:
        conn.executemany(f"INSERT INTO prediction_audit_logs ({columns}) VALUES ({placeholders})", rows)
    logger.info("Logged %d predictions to prediction_audit_logs", len(rows))
    return len(rows)


def upsert_intervention(student_id: str, course: str, status: str, notes: str = "") -> dict:
    """Create or replace the advisor follow-up for (student_id, course); return the saved record."""
    student_id = str(student_id or "").strip()
    course = str(course or "").strip()
    notes = str(notes or "").strip()
    if not student_id or not course:
        raise ValueError("student_id and course are required")
    if status not in INTERVENTION_STATUSES:
        raise ValueError(f"Invalid status {status!r}; expected one of {list(INTERVENTION_STATUSES)}")
    if len(notes) > MAX_NOTES_CHARS:
        raise ValueError(f"notes must be at most {MAX_NOTES_CHARS} characters")

    record = {
        STUDENT_ID_COL: student_id,
        COURSE_COL: course,
        "status": status,
        "notes": notes,
        "updated_at_utc": _utc_now(),
    }
    sql = f"""
        INSERT INTO advisor_interventions ({_quoted(INTERVENTION_COLUMNS)}) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT ("{STUDENT_ID_COL}", "{COURSE_COL}") DO UPDATE SET
            status = excluded.status,
            notes = excluded.notes,
            updated_at_utc = excluded.updated_at_utc
    """
    with _connect() as conn:
        conn.execute(sql, tuple(record[c] for c in INTERVENTION_COLUMNS))
    # Notes are deliberately not logged: they may contain sensitive student details.
    logger.info("Intervention saved: student_id=%s course=%s status=%s", student_id, course, status)
    return record


def get_interventions() -> pd.DataFrame:
    """All advisor interventions, most recently updated first."""
    sql = f"SELECT {_quoted(INTERVENTION_COLUMNS)} FROM advisor_interventions ORDER BY updated_at_utc DESC"
    with _connect() as conn:
        return pd.read_sql_query(sql, conn)


def get_recent_audit_logs(limit: int = 100) -> pd.DataFrame:
    """The newest ``limit`` audit rows, newest first."""
    limit = int(limit)
    if limit < 1:
        raise ValueError("limit must be >= 1")
    sql = f"SELECT {_quoted(AUDIT_LOG_COLUMNS)} FROM prediction_audit_logs ORDER BY id DESC LIMIT ?"
    with _connect() as conn:
        df = pd.read_sql_query(sql, conn, params=(limit,))
    df["is_at_risk"] = df["is_at_risk"].astype(bool)
    return df


def main() -> None:
    init_db()
    inserted = seed_from_test_csv()
    logger.info("Mock LMS ready (%d new rows) at %s", inserted, LMS_DB_PATH)


if __name__ == "__main__":
    main()
