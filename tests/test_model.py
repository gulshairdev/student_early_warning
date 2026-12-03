import json

import pandas as pd
import pytest

from src.config import DATA_PROCESSED_DIR, METADATA_PATH, METRICS_PATH, MODEL_PATH, TARGET_COL
from src.models.predict import EarlyWarningPredictor
from src.models.train import SHAP_BACKGROUND_PATH, run_training

VALID_TIERS = {"LOW", "MEDIUM", "HIGH"}


@pytest.fixture(scope="module")
def metrics():
    return run_training()


@pytest.fixture(scope="module")
def predictor(metrics):
    return EarlyWarningPredictor()


@pytest.fixture(scope="module")
def test_df():
    return pd.read_csv(DATA_PROCESSED_DIR / "test.csv").drop(columns=[TARGET_COL])


def test_training_creates_artifacts(metrics):
    for path in (MODEL_PATH, METRICS_PATH, METADATA_PATH, SHAP_BACKGROUND_PATH):
        assert path.exists(), f"missing {path}"
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    for key in ("model_name", "trained_at_utc", "optimal_threshold", "train_rows",
                "test_rows", "feature_names", "target_col"):
        assert key in meta
    assert 0.20 <= meta["optimal_threshold"] <= 0.65


def test_holdout_quality_gates(metrics):
    holdout = metrics["holdout_2024"]
    assert holdout["roc_auc"] >= 0.75
    assert holdout["recall"] >= 0.60


def test_predict_one_valid_output(predictor):
    record = {
        "entry_test": 45.0, "scholarship": 0, "attendance_pre": 55.0,
        "quiz1": 30.0, "quiz2": 25.0, "assignment1": 35.0,
        "lms_logins": 1.0, "course": "CS-101",
    }
    res = predictor.predict_one(record)
    assert 0.0 <= res["fail_probability"] <= 1.0
    assert isinstance(res["is_at_risk"], bool)
    assert res["risk_tier"] in VALID_TIERS
    assert len(res["top_reasons"]) > 0
    for r in res["top_reasons"]:
        assert r["direction"] in {"increases_risk", "decreases_risk"}


def test_predict_one_missing_values_and_unseen_course(predictor):
    record = {
        "entry_test": 60.0, "scholarship": 1, "attendance_pre": 70.0,
        "quiz1": None, "quiz2": None, "assignment1": 50.0,
        "lms_logins": None, "course": "AI-999",
    }
    res = predictor.predict_one(record)
    assert 0.0 <= res["fail_probability"] <= 1.0
    assert isinstance(res["is_at_risk"], bool)
    assert res["risk_tier"] in VALID_TIERS
    assert len(res["top_reasons"]) > 0


def test_predict_batch_sorted(predictor, test_df):
    out = predictor.predict_batch(test_df)
    assert len(out) == len(test_df)
    probs = out["fail_probability"].tolist()
    assert probs == sorted(probs, reverse=True)
    assert {"is_at_risk", "risk_tier", "top_reasons"}.issubset(out.columns)
