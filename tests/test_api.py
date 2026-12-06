import pytest
from fastapi.testclient import TestClient

from src.api.main import app

HIGH_RISK_STUDENT = {
    "student_id": "S-HIGH",
    "course": "MT-111",
    "entry_test": 35.0,
    "scholarship": 0,
    "attendance_pre": 40.0,
    "quiz1": None,
    "quiz2": None,
    "assignment1": 25.0,
    "lms_logins": 0.5,
}

STRONG_STUDENT = {
    "student_id": "S-LOW",
    "course": "CS-101",
    "entry_test": 90.0,
    "scholarship": 1,
    "attendance_pre": 97.0,
    "quiz1": 88.0,
    "quiz2": 92.0,
    "assignment1": 90.0,
    "lms_logins": 25.0,
}

AVERAGE_STUDENT = {
    "student_id": "S-MID",
    "course": "PH-121",
    "entry_test": 60.0,
    "scholarship": 0,
    "attendance_pre": 72.0,
    "quiz1": 58.0,
    "quiz2": 55.0,
    "assignment1": 60.0,
    "lms_logins": 6.0,
}


@pytest.fixture(scope="module")
def client():
    # Context manager runs the lifespan, so the predictor is loaded.
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "logistic_regression"
    assert 0.20 <= body["optimal_threshold"] <= 0.65


def test_predict_high_risk(client):
    resp = client.post("/predict", json=HIGH_RISK_STUDENT)
    assert resp.status_code == 200
    body = resp.json()
    assert body["student_id"] == "S-HIGH"
    assert body["is_at_risk"] is True
    assert body["risk_tier"] == "HIGH"
    assert 0.0 <= body["fail_probability"] <= 1.0
    assert body["fail_probability"] >= body["threshold_used"]
    assert len(body["top_reasons"]) > 0
    for reason in body["top_reasons"]:
        assert set(reason) == {"feature", "label", "impact", "direction"}
        assert reason["direction"] in {"increases_risk", "decreases_risk"}


def test_predict_strong_student(client):
    resp = client.post("/predict", json=STRONG_STUDENT)
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_at_risk"] is False
    assert body["risk_tier"] == "LOW"


def test_predict_unseen_course_and_missing_optionals(client):
    payload = {k: v for k, v in AVERAGE_STUDENT.items() if k not in {"quiz1", "quiz2", "lms_logins", "student_id"}}
    payload["course"] = "AI-999"
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["student_id"] is None
    assert body["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}


@pytest.mark.parametrize(
    "field,value",
    [("attendance_pre", 150), ("scholarship", 5), ("entry_test", -1), ("course", "")],
)
def test_predict_rejects_invalid_input(client, field, value):
    resp = client.post("/predict", json={**STRONG_STUDENT, field: value})
    assert resp.status_code == 422


def test_predict_rejects_missing_required_field(client):
    payload = {k: v for k, v in STRONG_STUDENT.items() if k != "attendance_pre"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_batch_sorted_with_at_risk_count(client):
    students = [STRONG_STUDENT, AVERAGE_STUDENT, HIGH_RISK_STUDENT]
    resp = client.post("/predict/batch", json={"students": students})
    assert resp.status_code == 200
    body = resp.json()

    preds = body["predictions"]
    assert body["total_students"] == len(students) == len(preds)
    probs = [p["fail_probability"] for p in preds]
    assert probs == sorted(probs, reverse=True)
    assert preds[0]["student_id"] == "S-HIGH"
    assert preds[-1]["student_id"] == "S-LOW"
    assert {p["student_id"] for p in preds} == {s["student_id"] for s in students}
    assert body["at_risk_count"] == sum(p["is_at_risk"] for p in preds)
    assert body["at_risk_count"] >= 1


def test_predict_batch_matches_single_predictions(client):
    students = [STRONG_STUDENT, HIGH_RISK_STUDENT]
    batch = client.post("/predict/batch", json={"students": students}).json()["predictions"]
    by_id = {p["student_id"]: p["fail_probability"] for p in batch}
    for s in students:
        single = client.post("/predict", json=s).json()
        assert single["fail_probability"] == pytest.approx(by_id[s["student_id"]], abs=1e-4)


def test_predict_batch_rejects_empty_list(client):
    resp = client.post("/predict/batch", json={"students": []})
    assert resp.status_code == 422
