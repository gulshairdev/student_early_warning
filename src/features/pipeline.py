"""Preprocessing pipeline: feature engineering -> impute/scale/encode."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, DATA_PROCESSED_DIR, NUMERIC_FEATURES, TARGET_COL
from src.features.engineering import ENGINEERED_NUMERIC_FEATURES, EarlyWarningFeatureEngineer
from src.logger import get_logger

logger = get_logger(__name__)


def build_preprocessing_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("feature_engineering", EarlyWarningFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def get_feature_names(fitted_preprocessor: Pipeline) -> list[str]:
    names = fitted_preprocessor.named_steps["column_transformer"].get_feature_names_out()
    return [str(n) for n in names]


def main() -> None:
    train = pd.read_csv(DATA_PROCESSED_DIR / "train.csv")
    test = pd.read_csv(DATA_PROCESSED_DIR / "test.csv")
    logger.info("Loaded train=%s test=%s", train.shape, test.shape)

    X_train = train.drop(columns=[TARGET_COL])
    X_test = test.drop(columns=[TARGET_COL])

    preprocessor = build_preprocessing_pipeline()
    Xt_train = preprocessor.fit_transform(X_train)  # fit on train ONLY
    Xt_test = preprocessor.transform(X_test)

    for name, arr in (("train", Xt_train), ("test", Xt_test)):
        n_nan = int(np.isnan(arr).sum())
        if n_nan:
            raise ValueError(f"{name}: {n_nan} NaNs remain after preprocessing")
        logger.info("Transformed %s shape=%s | NaNs=0", name, arr.shape)

    feature_names = get_feature_names(preprocessor)
    if len(feature_names) != Xt_train.shape[1]:
        raise ValueError("Feature name count does not match transformed column count")
    logger.info("Final features (%d): %s", len(feature_names), feature_names)
    logger.info("Phase 3 preprocessing pipeline verified.")


if __name__ == "__main__":
    main()
