"""Mock LMS SQLite layer + LMS/SSA API endpoints, each test on a fresh temp DB."""
import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import (
    COHORT_COL,
    COURSE_COL,
    DATA_PROCESSED_DIR,
    NUMERIC_FEATURES,
    STUDENT_ID_COL,
    TARGET_COL,
    TEST_COHORTS,
)
from src.data import lms_db

SEED_CSV = DATA_PROCESSED_DIR / lms_db.SEED_CSV_NAME

pytestmark = pytest.mark.skipif(
    not SEED_CSV.exists(), reason="Processed splits not found; run `python -m src.data.split` first"
)

API_STUDENT = {
    "student_id": "S-AUDIT",
    "course": "MT-111",
    "entry_test": 35.0,
    "scholarship": 0,
    "attendance_pre": 40.0,
    "quiz1": None,
    "quiz2": None,
    "assignment1": 25.0,
    "lms_logins": 0.5,
}


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "university_lms.db"
    monkeypatch.setattr(lms_db, "LMS_DB_PATH", path)
    return path


@pytest.fixture
def seeded_db(db_path):
    lms_db.init_db()
    lms_db.seed_from_test_csv()
    return db_path


@pytest.fixture
def client(db_path):
    # Entering the context runs the lifespan: model load + init_db + seed into the temp DB.
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def expected_lms():
    """What the mock LMS should hold: the test split, one row per (student, course)."""
    return pd.read_csv(SEED_CSV).drop_duplicates([STUDENT_ID_COL, COURSE_COL], keep="last")


def _count(path, table: str) -> int:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ---------- SQLite layer ----------

def test_init_db_creates_tables_idempotently(db_path):
    lms_db.init_db()
    lms_db.init_db()
    with closing(sqlite3.connect(db_path)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"lms_students", "prediction_audit_logs", "advisor_interventions"} <= tables


def test_seed_populates_once_without_target(db_path, expected_lms):
    lms_db.init_db()
    assert lms_db.seed_from_test_csv() == len(expected_lms)
    assert lms_db.seed_from_test_csv() == 0  # table not empty -> no-op

    students = lms_db.fetch_lms_students()
    assert len(students) == len(expected_lms)
    assert list(students.columns) == lms_db.LMS_STUDENT_COLUMNS
    assert TARGET_COL not in students.columns
    assert set(students[COHORT_COL].unique()) <= set(TEST_COHORTS)
    assert not students.duplicated([STUDENT_ID_COL, COURSE_COL]).any()
    for col in ("quiz1", "quiz2", "lms_logins"):  # missing values survive the round trip
        assert int(students[col].isna().sum()) == int(expected_lms[col].isna().sum())


def test_fetch_filters_by_course(seeded_db, expected_lms):
    course = expected_lms[COURSE_COL].iloc[0]
    students = lms_db.fetch_lms_students(course)
    assert len(students) == int((expected_lms[COURSE_COL] == course).sum())
    assert (students[COURSE_COL] == course).all()
    assert lms_db.fetch_lms_students("ZZ-999").empty


def test_seed_missing_file_raises(db_path, tmp_path):
    lms_db.init_db()
    with pytest.raises(FileNotFoundError):
        lms_db.seed_from_test_csv(tmp_path / "missing.csv")


def test_upsert_intervention_inserts_then_updates(seeded_db):
    first = lms_db.upsert_intervention("S0336", "CS-101", "Contacted", "  Left voicemail ")
    assert first["notes"] == "Left voicemail"
    lms_db.upsert_intervention("S0336", "CS-101", "Meeting Scheduled", "Monday 10am")

    interventions = lms_db.get_interventions()
    assert len(interventions) == 1
    row = interventions.iloc[0]
    assert (row["status"], row["notes"]) == ("Meeting Scheduled", "Monday 10am")
    assert row["updated_at_utc"]


@pytest.mark.parametrize(
    "student_id,course,status,notes",
    [
        ("S0336", "CS-101", "Done", ""),
        ("", "CS-101", "Pending", ""),
        ("S0336", "CS-101", "Pending", "x" * (lms_db.MAX_NOTES_CHARS + 1)),
    ],
)
def test_upsert_intervention_rejects_bad_input(db_path, student_id, course, status, notes):
    lms_db.init_db()
    with pytest.raises(ValueError):
        lms_db.upsert_intervention(student_id, course, status, notes)
    assert lms_db.get_interventions().empty


def test_log_predictions_batch_round_trip(db_path):
    lms_db.init_db()
    reasons = [{"feature": "quiz1_missing", "label": "Quiz 1 was not taken",
                "impact": np.float64(0.41), "direction": "increases_risk"}]
    scored = pd.DataFrame(
        {
            STUDENT_ID_COL: ["S1", np.nan],  # uploads may lack IDs
            COURSE_COL: ["CS-101", "MT-111"],
            "fail_probability": [0.91, 0.12],
            "is_at_risk": np.array([True, False]),
            "risk_tier": ["HIGH", "LOW"],
            "top_reasons": [reasons, []],
        }
    )
    assert lms_db.log_predictions_batch(scored) == 2
    assert lms_db.log_predictions_batch(scored.iloc[0:0]) == 0

    logs = lms_db.get_recent_audit_logs(limit=10)
    assert len(logs) == 2
    assert logs["id"].is_monotonic_decreasing  # newest first
    by_course = logs.set_index(COURSE_COL)
    assert by_course.loc["CS-101", STUDENT_ID_COL] == "S1"
    assert pd.isna(by_course.loc["MT-111", STUDENT_ID_COL])
    assert bool(by_course.loc["CS-101", "is_at_risk"]) is True
    assert json.loads(by_course.loc["CS-101", "top_reasons_json"])[0]["impact"] == pytest.approx(0.41)
    assert len(lms_db.get_recent_audit_logs(limit=1)) == 1


# ---------- API: LMS sync ----------

def test_sync_and_predict_scores_full_lms_and_audits(client, db_path, expected_lms):
    resp = client.post("/lms/sync-and-predict")
    assert resp.status_code == 200
    body = resp.json()

    students = body["students"]
    assert body["course_filter"] is None
    assert body["total_students"] == len(students) == len(expected_lms)
    probs = [s["fail_probability"] for s in students]
    assert probs == sorted(probs, reverse=True)
    assert body["at_risk_count"] == sum(s["is_at_risk"] for s in students) > 0
    assert sum(body["risk_tier_counts"].values()) == body["total_students"]
    for s in students:
        assert set(s["lms_features"]) == set(NUMERIC_FEATURES)
        assert s["intervention_status"] is None
        if s["is_at_risk"]:
            assert len(s["top_reasons"]) > 0
    assert _count(db_path, "prediction_audit_logs") == len(expected_lms)


def test_sync_and_predict_course_filter(client, expected_lms):
    course = expected_lms[COURSE_COL].iloc[0]
    body = client.post("/lms/sync-and-predict", params={"course": course}).json()
    assert body["course_filter"] == course
    assert body["total_students"] == int((expected_lms[COURSE_COL] == course).sum())
    assert {s["course"] for s in body["students"]} == {course}


def test_sync_and_predict_unknown_course_returns_empty(client, db_path):
    resp = client.post("/lms/sync-and-predict", params={"course": "ZZ-999"})
    assert resp.status_code == 200
    body = resp.json()
    assert (body["total_students"], body["at_risk_count"], body["students"]) == (0, 0, [])
    assert _count(db_path, "prediction_audit_logs") == 0


# ---------- API: interventions ----------

def test_post_intervention_saved_and_merged_into_sync(client, db_path):
    top = client.post("/lms/sync-and-predict").json()["students"][0]
    key = {"student_id": top["student_id"], "course": top["course"]}

    resp = client.post("/interventions", json={**key, "status": "Contacted", "notes": "  Emailed student  "})
    assert resp.status_code == 200
    saved = resp.json()
    assert saved == {**key, "status": "Contacted", "notes": "Emailed student",
                     "updated_at_utc": saved["updated_at_utc"]}
    assert saved["updated_at_utc"]

    resp = client.post("/interventions", json={**key, "status": "Resolved", "notes": "Attending tutoring"})
    assert resp.status_code == 200
    assert _count(db_path, "advisor_interventions") == 1  # upsert, not a second row

    students = client.post("/lms/sync-and-predict").json()["students"]
    merged = next(s for s in students if (s["student_id"], s["course"]) == (key["student_id"], key["course"]))
    assert merged["intervention_status"] == "Resolved"
    assert merged["intervention_notes"] == "Attending tutoring"
    assert merged["intervention_updated_at_utc"]
    assert sum(s["intervention_status"] is not None for s in students) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"student_id": "S0336", "course": "CS-101", "status": "Done"},
        {"student_id": "S0336", "status": "Pending"},
        {"student_id": "   ", "course": "CS-101", "status": "Pending"},
        {"student_id": "S0336", "course": "CS-101", "status": "Pending",
         "notes": "x" * (lms_db.MAX_NOTES_CHARS + 1)},
    ],
)
def test_post_intervention_rejects_invalid_payload(client, db_path, payload):
    assert client.post("/interventions", json=payload).status_code == 422
    assert _count(db_path, "advisor_interventions") == 0


# ---------- API: audit logging on /predict endpoints ----------

def test_predict_endpoints_write_audit_logs(client, db_path):
    before = _count(db_path, "prediction_audit_logs")

    single = client.post("/predict", json=API_STUDENT).json()
    latest = lms_db.get_recent_audit_logs(limit=1).iloc[0]
    assert latest[STUDENT_ID_COL] == API_STUDENT["student_id"]
    assert latest[COURSE_COL] == API_STUDENT["course"]
    assert latest["risk_tier"] == single["risk_tier"]
    assert latest["fail_probability"] == pytest.approx(single["fail_probability"])
    assert json.loads(latest["top_reasons_json"]) == single["top_reasons"]

    batch = [API_STUDENT, {**API_STUDENT, "student_id": "S-AUDIT-2", "attendance_pre": 95.0}]
    assert client.post("/predict/batch", json={"students": batch}).status_code == 200
    assert _count(db_path, "prediction_audit_logs") == before + 1 + len(batch)


def test_audit_failure_does_not_block_prediction(client, monkeypatch):
    def broken(_df):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(lms_db, "log_predictions_batch", broken)
    assert client.post("/predict", json=API_STUDENT).status_code == 200
    assert client.post("/lms/sync-and-predict").status_code == 200
