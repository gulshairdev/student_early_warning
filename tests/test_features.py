import numpy as np
import pandas as pd
import pytest

from src.config import CATEGORICAL_FEATURES, DATA_PROCESSED_DIR, NUMERIC_FEATURES, TARGET_COL
from src.features.engineering import ENGINEERED_NUMERIC_FEATURES, EarlyWarningFeatureEngineer
from src.features.pipeline import build_preprocessing_pipeline, get_feature_names


@pytest.fixture
def toy_df():
    return pd.DataFrame(
        {
            "student_id": ["S1", "S2", "S3"],
            "cohort": [2022, 2022, 2023],
            "course": ["CS-101", "MT-111", "CS-101"],
            "entry_test": [70.0, 55.0, 60.0],
            "scholarship": [1, 0, 0],
            "attendance_pre": [80.0, 50.0, 100.0],
            "quiz1": [60.0, np.nan, 40.0],
            "quiz2": [80.0, np.nan, np.nan],
            "assignment1": [70.0, 30.0, 50.0],
            "lms_logins": [5.0, np.nan, 2.0],
            "failed": [0, 1, 1],
        }
    )


@pytest.fixture(scope="module")
def train_test():
    train_path = DATA_PROCESSED_DIR / "train.csv"
    test_path = DATA_PROCESSED_DIR / "test.csv"
    if not (train_path.exists() and test_path.exists()):
        pytest.skip("Processed splits not found; run `python -m src.data.split` first")
    return pd.read_csv(train_path), pd.read_csv(test_path)


@pytest.fixture(scope="module")
def fitted(train_test):
    train, _ = train_test
    pre = build_preprocessing_pipeline()
    pre.fit(train.drop(columns=[TARGET_COL]))
    return pre


def _api_row(**overrides) -> pd.DataFrame:
    payload = {
        "course": "CS-101",
        "entry_test": 65.0,
        "scholarship": 0,
        "attendance_pre": 75.0,
        "quiz1": 55.0,
        "quiz2": 60.0,
        "assignment1": 58.0,
        "lms_logins": 3.0,
    }
    payload.update(overrides)
    return pd.DataFrame([payload])


# ---------- EarlyWarningFeatureEngineer ----------

def test_engineered_values(toy_df):
    out = EarlyWarningFeatureEngineer().fit_transform(toy_df)

    assert list(out.columns) == NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    for col in ("student_id", "cohort", TARGET_COL):
        assert col not in out.columns

    # Row 0: both quizzes present
    r = out.iloc[0]
    assert (r.quiz1_missing, r.quiz2_missing, r.lms_logins_missing, r.missing_quiz_count) == (0, 0, 0, 0)
    assert r.quiz_mean == pytest.approx(70.0)
    assert r.quiz_trend == pytest.approx(20.0)
    assert r.academic_avg == pytest.approx(70.0)
    assert r.attendance_academic_interaction == pytest.approx(0.8 * 70.0)

    # Row 1: both quizzes NaN
    r = out.iloc[1]
    assert (r.quiz1_missing, r.quiz2_missing, r.lms_logins_missing, r.missing_quiz_count) == (1, 1, 1, 2)
    assert np.isnan(r.quiz_mean)
    assert r.quiz_trend == 0.0
    assert r.academic_avg == pytest.approx(30.0)
    assert r.attendance_academic_interaction == pytest.approx(0.5 * 30.0)

    # Row 2: only quiz2 missing
    r = out.iloc[2]
    assert (r.quiz1_missing, r.quiz2_missing, r.missing_quiz_count) == (0, 1, 1)
    assert r.quiz_mean == pytest.approx(40.0)
    assert r.quiz_trend == 0.0
    assert r.academic_avg == pytest.approx(45.0)
    assert r.attendance_academic_interaction == pytest.approx(45.0)

    flag_cols = ["quiz1_missing", "quiz2_missing", "lms_logins_missing", "missing_quiz_count"]
    assert all(pd.api.types.is_integer_dtype(out[c]) for c in flag_cols)


def test_transform_does_not_mutate_input(toy_df):
    snapshot = toy_df.copy(deep=True)
    EarlyWarningFeatureEngineer().fit_transform(toy_df)
    pd.testing.assert_frame_equal(toy_df, snapshot)


def test_feature_names_out_matches_transform(toy_df):
    fe = EarlyWarningFeatureEngineer().fit(toy_df)
    assert list(fe.get_feature_names_out()) == list(fe.transform(toy_df).columns)


def test_fit_rejects_missing_columns(toy_df):
    with pytest.raises(ValueError, match="Missing required columns"):
        EarlyWarningFeatureEngineer().fit(toy_df.drop(columns=["quiz1"]))


def test_fit_rejects_non_dataframe(toy_df):
    with pytest.raises(TypeError):
        EarlyWarningFeatureEngineer().fit(toy_df.to_numpy())


# ---------- Full preprocessing pipeline ----------

def test_pipeline_train_test_no_nans(train_test, fitted):
    train, test = train_test
    Xt_train = fitted.transform(train.drop(columns=[TARGET_COL]))
    Xt_test = fitted.transform(test.drop(columns=[TARGET_COL]))

    assert Xt_train.shape[0] == len(train)
    assert Xt_test.shape[0] == len(test)
    assert Xt_train.shape[1] == Xt_test.shape[1]
    assert not np.isnan(Xt_train).any()
    assert not np.isnan(Xt_test).any()


def test_single_row_inference_with_missing_values(fitted):
    row = _api_row(quiz1=None, quiz2=None, lms_logins=None)
    out = fitted.transform(row)
    assert out.shape == (1, len(get_feature_names(fitted)))
    assert not np.isnan(out).any()


def test_unseen_category_is_ignored(fitted):
    out = fitted.transform(_api_row(course="AI-999"))
    names = get_feature_names(fitted)
    course_idx = [i for i, n in enumerate(names) if n.startswith("course_")]
    assert course_idx
    assert not np.isnan(out).any()
    assert np.all(out[0, course_idx] == 0.0)


def test_get_feature_names(train_test, fitted):
    train, _ = train_test
    names = get_feature_names(fitted)
    Xt = fitted.transform(train.drop(columns=[TARGET_COL]).head(5))
    assert len(names) == Xt.shape[1]
    for col in NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES:
        assert col in names
    assert any(n.startswith("course_") for n in names)
    assert not any("__" in n for n in names)  # verbose prefixes disabled
