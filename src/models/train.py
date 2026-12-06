"""Train, cross-validate, tune threshold (OOF only), evaluate on holdout once."""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    DATA_PROCESSED_DIR,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_COL,
)
from src.features.pipeline import build_preprocessing_pipeline, get_feature_names
from src.logger import get_logger

logger = get_logger(__name__)

N_SPLITS = 5
GROUP_COL = "student_id"
THRESHOLD_MIN, THRESHOLD_MAX, THRESHOLD_STEP = 0.20, 0.65, 0.01
SHAP_BACKGROUND_PATH = ARTIFACTS_DIR / "shap_background.joblib"
SHAP_BACKGROUND_ROWS = 200

# Columns never fed to the model (identifiers / split keys).
NON_FEATURE_COLS = [GROUP_COL, "cohort"]


def build_candidates(imbalance_ratio: float) -> dict:
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=imbalance_ratio,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }


def make_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [("preprocessor", build_preprocessing_pipeline()), ("classifier", clone(classifier))]
    )


def find_optimal_threshold(y_true, oof_proba) -> tuple[float, float]:
    thresholds = np.round(np.arange(THRESHOLD_MIN, THRESHOLD_MAX + 1e-9, THRESHOLD_STEP), 2)
    scores = [fbeta_score(y_true, oof_proba >= t, beta=2, zero_division=0) for t in thresholds]
    best = int(np.argmax(scores))  # first max -> lowest threshold on ties
    return float(thresholds[best]), float(scores[best])


def compute_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, pred, beta=2, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def cross_validate_candidate(name, classifier, X, y, groups):
    """Return OOF probabilities from StratifiedGroupKFold (grouped by student)."""
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    for fold, (tr, va) in enumerate(cv.split(X, y, groups), start=1):
        model = make_pipeline(classifier)
        model.fit(X.iloc[tr], y.iloc[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        logger.info("%s fold %d/%d done", name, fold, N_SPLITS)
    return oof


def run_training() -> dict:
    train = pd.read_csv(DATA_PROCESSED_DIR / "train.csv")
    test = pd.read_csv(DATA_PROCESSED_DIR / "test.csv")
    groups = train[GROUP_COL]
    y_train, y_test = train[TARGET_COL], test[TARGET_COL]
    X_train = train.drop(columns=[TARGET_COL])
    X_test = test.drop(columns=[TARGET_COL])
    logger.info("Loaded train=%s test=%s", train.shape, test.shape)

    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    imbalance_ratio = neg / pos
    logger.info("Class balance neg=%d pos=%d ratio=%.3f", neg, pos, imbalance_ratio)

    candidates = build_candidates(imbalance_ratio)
    cv_results, oof_store = {}, {}
    for name, clf in candidates.items():
        oof = cross_validate_candidate(name, clf, X_train, y_train, groups)
        thr, f2 = find_optimal_threshold(y_train, oof)
        cv_results[name] = {
            "cv_roc_auc": float(roc_auc_score(y_train, oof)),
            "cv_pr_auc": float(average_precision_score(y_train, oof)),
            "cv_f2": f2,
            "cv_threshold": thr,
        }
        oof_store[name] = oof
        logger.info(
            "CV %s | ROC-AUC=%.4f PR-AUC=%.4f F2=%.4f (thr=%.2f)",
            name, cv_results[name]["cv_roc_auc"], cv_results[name]["cv_pr_auc"], f2, thr,
        )

    best_name = max(
        cv_results, key=lambda n: (round(cv_results[n]["cv_pr_auc"], 6), cv_results[n]["cv_roc_auc"])
    )
    threshold, oof_f2 = find_optimal_threshold(y_train, oof_store[best_name])
    logger.info("Selected %s | threshold=%.2f (OOF F2=%.4f)", best_name, threshold, oof_f2)

    final_pipeline = make_pipeline(candidates[best_name])
    final_pipeline.fit(X_train, y_train)

    # Single holdout evaluation.
    test_proba = final_pipeline.predict_proba(X_test)[:, 1]
    holdout = compute_metrics(y_test, test_proba, threshold)
    for k, v in holdout.items():
        logger.info("Holdout %s: %s", k, v)

    feature_names = get_feature_names(final_pipeline.named_steps["preprocessor"])

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)
    background = X_train.sample(min(SHAP_BACKGROUND_ROWS, len(X_train)), random_state=RANDOM_STATE)
    joblib.dump(background.reset_index(drop=True), SHAP_BACKGROUND_PATH)

    metrics = {
        "model_name": best_name,
        "optimal_threshold": threshold,
        "cross_validation": cv_results,
        "oof_f2_at_threshold": oof_f2,
        "holdout_2024": holdout,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    metadata = {
        "model_name": best_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "optimal_threshold": threshold,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "feature_names": feature_names,
        "target_col": TARGET_COL,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved model, background, metrics and metadata to %s", ARTIFACTS_DIR)
    return metrics


if __name__ == "__main__":
    run_training()
