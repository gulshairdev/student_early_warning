import pytest

from src.config import (
    COHORT_COL,
    DATA_RAW_PATH,
    FAIRNESS_DROP_COLS,
    LEAKAGE_COLS,
    TEST_COHORTS,
    TRAIN_COHORTS,
)
from src.data.ingest import load_raw_data
from src.data.split import prepare_and_split_data
from src.data.validate import validate_raw_data


@pytest.fixture(scope="module")
def raw_df():
    return load_raw_data(DATA_RAW_PATH)


@pytest.fixture(scope="module")
def splits(raw_df, tmp_path_factory):
    import src.data.split as split_mod

    original = split_mod.DATA_PROCESSED_DIR
    split_mod.DATA_PROCESSED_DIR = tmp_path_factory.mktemp("processed")
    try:
        yield prepare_and_split_data(raw_df)
    finally:
        split_mod.DATA_PROCESSED_DIR = original


def test_load_and_validate_raw(raw_df):
    assert not raw_df.empty
    validate_raw_data(raw_df)


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "nope.csv")


def test_validate_empty(raw_df):
    with pytest.raises(ValueError, match="empty"):
        validate_raw_data(raw_df.iloc[0:0])


def test_validate_missing_column(raw_df):
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_raw_data(raw_df.drop(columns=["quiz1"]))


def test_validate_attendance_out_of_range(raw_df):
    bad = raw_df.copy()
    bad.loc[bad.index[0], "attendance_pre"] = 150
    with pytest.raises(ValueError, match="attendance_pre"):
        validate_raw_data(bad)


def test_validate_invalid_target(raw_df):
    bad = raw_df.copy()
    bad.loc[bad.index[0], "failed"] = 2
    with pytest.raises(ValueError, match="failed"):
        validate_raw_data(bad)


def test_validate_reports_all_failures(raw_df):
    bad = raw_df.copy()
    bad.loc[bad.index[0], "attendance_pre"] = 150
    bad.loc[bad.index[1], "failed"] = 2
    with pytest.raises(ValueError) as exc:
        validate_raw_data(bad)
    assert "attendance_pre" in str(exc.value) and "failed" in str(exc.value)


def test_no_leakage_or_region_columns(splits):
    for part in splits:
        for col in LEAKAGE_COLS + FAIRNESS_DROP_COLS + ["row_id"]:
            assert col not in part.columns
        assert "student_id" in part.columns


def test_no_student_overlap(splits):
    train, test = splits
    assert set(train["student_id"]).isdisjoint(set(test["student_id"]))


def test_temporal_split(splits):
    train, test = splits
    assert set(train[COHORT_COL].unique()) <= set(TRAIN_COHORTS)
    assert set(test[COHORT_COL].unique()) <= set(TEST_COHORTS)
    assert len(train) > 0 and len(test) > 0


def test_missing_values_preserved(raw_df, splits):
    train, test = splits
    assert len(train) + len(test) == len(raw_df[raw_df[COHORT_COL].isin(TRAIN_COHORTS + TEST_COHORTS)])
    for col in ("quiz1", "quiz2"):
        expected = int(raw_df[col].isna().sum())
        assert expected > 0
        assert int(train[col].isna().sum() + test[col].isna().sum()) == expected
