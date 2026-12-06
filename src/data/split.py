import pandas as pd

from src.config import (
    COHORT_COL,
    DATA_PROCESSED_DIR,
    FAIRNESS_DROP_COLS,
    LEAKAGE_COLS,
    TARGET_COL,
    TEST_COHORTS,
    TRAIN_COHORTS,
)
from src.data.ingest import load_raw_data
from src.logger import get_logger

logger = get_logger(__name__)

DROP_COLS = LEAKAGE_COLS + FAIRNESS_DROP_COLS + ["row_id"]


def prepare_and_split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop leakage/fairness/row_id columns and split temporally by cohort.

    `student_id` is retained for audit only. Missing values are left intact.
    """
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    train = df[df[COHORT_COL].isin(TRAIN_COHORTS)].reset_index(drop=True)
    test = df[df[COHORT_COL].isin(TEST_COHORTS)].reset_index(drop=True)

    if train.empty or test.empty:
        raise ValueError(
            f"Empty split: train={len(train)} rows, test={len(test)} rows"
        )

    overlap = set(train["student_id"]) & set(test["student_id"])
    assert not overlap, f"student_id overlap between train and test: {sorted(overlap)[:10]}"

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(DATA_PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(DATA_PROCESSED_DIR / "test.csv", index=False)

    for name, part in (("train", train), ("test", test)):
        logger.info(
            "%s split | rows=%d | fail_rate=%.4f",
            name,
            len(part),
            float(part[TARGET_COL].mean()),
        )
    return train, test


def main() -> None:
    df = load_raw_data()
    prepare_and_split_data(df)
    logger.info("Phase 2 pipeline complete. Files saved to %s", DATA_PROCESSED_DIR)


if __name__ == "__main__":
    main()
