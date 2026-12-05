"""SHAP-based per-student explanations in advisor-friendly language."""
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.features.pipeline import get_feature_names
from src.logger import get_logger

logger = get_logger(__name__)

MAX_BACKGROUND_ROWS = 200

FEATURE_LABELS: dict[str, str] = {
    "entry_test": "Low entry test score",
    "scholarship": "Scholarship status",
    "attendance_pre": "Attendance before midterm",
    "quiz1": "Quiz 1 score",
    "quiz2": "Quiz 2 score",
    "assignment1": "Assignment 1 score",
    "lms_logins": "Low LMS (online portal) activity",
    "quiz1_missing": "Quiz 1 was not taken",
    "quiz2_missing": "Quiz 2 was not taken",
    "lms_logins_missing": "No LMS activity recorded",
    "missing_quiz_count": "Number of missed quizzes",
    "quiz_mean": "Average quiz score",
    "quiz_trend": "Change in quiz performance (Quiz 2 vs Quiz 1)",
    "academic_avg": "Overall academic average (quizzes and assignment)",
    "attendance_academic_interaction": "Combined attendance and academic performance",
}


def get_feature_label(feature_name: str) -> str:
    if feature_name in FEATURE_LABELS:
        return FEATURE_LABELS[feature_name]
    if feature_name.startswith("course_"):
        return f"Enrolled in course {feature_name[len('course_'):]}"
    return feature_name.replace("_", " ").capitalize()


def _positive_class_values(raw, n_features: int) -> np.ndarray:
    """Normalise SHAP output to a 2D (n_samples, n_features) array for class 1."""
    if hasattr(raw, "values"):  # shap.Explanation
        raw = raw.values
    if isinstance(raw, list):  # legacy: list of per-class arrays
        raw = raw[1] if len(raw) > 1 else raw[0]
    arr = np.asarray(raw)
    if arr.ndim == 3:  # (n_samples, n_features, n_classes)
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != n_features:
        raise ValueError(f"Unexpected SHAP output shape {arr.shape} for {n_features} features")
    return arr


class StudentRiskExplainer:
    def __init__(self, pipeline: Pipeline, X_background: pd.DataFrame):
        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        self.feature_names = get_feature_names(self.preprocessor)

        if len(X_background) > MAX_BACKGROUND_ROWS:
            X_background = X_background.sample(MAX_BACKGROUND_ROWS, random_state=RANDOM_STATE)
        background = self.preprocessor.transform(X_background)

        if isinstance(classifier, LogisticRegression):
            # Explicit masker so SHAP uses the full background (default caps at 100 rows).
            masker = shap.maskers.Independent(background, max_samples=len(background))
            self.explainer = shap.LinearExplainer(classifier, masker)
        elif isinstance(classifier, RandomForestClassifier) or type(classifier).__name__ == "XGBClassifier":
            self.explainer = shap.TreeExplainer(classifier, background)
        else:
            self.explainer = shap.Explainer(classifier.predict_proba, background)
        logger.info("Initialised %s for %s", type(self.explainer).__name__, type(classifier).__name__)

    def _shap_values(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.preprocessor.transform(X)
        try:
            raw = self.explainer.shap_values(Xt)
        except (AttributeError, TypeError):
            raw = self.explainer(Xt)
        return _positive_class_values(raw, len(self.feature_names))

    def explain_top_reasons(self, X_row: pd.DataFrame, top_k: int = 3) -> list[dict]:
        values = self._shap_values(X_row.iloc[[0]])[0]
        order = np.argsort(values)[::-1]
        selected = [i for i in order if values[i] > 0][:top_k]
        if len(selected) < top_k:
            chosen = set(selected)
            rest = [i for i in np.argsort(-np.abs(values)) if i not in chosen]
            selected += rest[: top_k - len(selected)]

        return [
            {
                "feature": self.feature_names[i],
                "label": get_feature_label(self.feature_names[i]),
                "impact": round(float(values[i]), 4),
                "direction": "increases_risk" if values[i] > 0 else "decreases_risk",
            }
            for i in selected
        ]
