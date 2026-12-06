"""Inference service: load artifacts once, score students, explain reasons."""
import json

import joblib
import pandas as pd

from src.config import ARTIFACTS_DIR, METADATA_PATH, MODEL_PATH
from src.logger import get_logger
from src.models.explain import StudentRiskExplainer

logger = get_logger(__name__)

SHAP_BACKGROUND_PATH = ARTIFACTS_DIR / "shap_background.joblib"


class EarlyWarningPredictor:
    def __init__(self) -> None:
        self.pipeline = joblib.load(MODEL_PATH)
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        self.threshold = float(metadata["optimal_threshold"])
        self.model_name = metadata["model_name"]
        background = joblib.load(SHAP_BACKGROUND_PATH)
        self.explainer = StudentRiskExplainer(self.pipeline, background)
        logger.info("Predictor ready: model=%s threshold=%.2f", self.model_name, self.threshold)

    @staticmethod
    def _assign_risk_tier(prob: float, threshold: float) -> str:
        if prob >= threshold:
            return "HIGH"
        if prob >= threshold * 0.65:
            return "MEDIUM"
        return "LOW"

    def predict_one(self, student_record: dict) -> dict:
        row = pd.DataFrame([student_record])
        prob = float(self.pipeline.predict_proba(row)[0, 1])
        tier = self._assign_risk_tier(prob, self.threshold)
        reasons = self.explainer.explain_top_reasons(row)
        logger.info("Prediction: prob=%.4f tier=%s top=%s", prob, tier, [r["feature"] for r in reasons])
        return {
            "fail_probability": round(prob, 4),
            "is_at_risk": bool(prob >= self.threshold),
            "risk_tier": tier,
            "threshold_used": self.threshold,
            "top_reasons": reasons,
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        probs = self.pipeline.predict_proba(df)[:, 1]
        out = df.copy()
        out["fail_probability"] = probs.round(4)
        out["is_at_risk"] = probs >= self.threshold
        out["risk_tier"] = [self._assign_risk_tier(p, self.threshold) for p in probs]
        out["top_reasons"] = [
            self.explainer.explain_top_reasons(df.iloc[[i]]) if probs[i] >= self.threshold else []
            for i in range(len(df))
        ]
        logger.info("Batch scored %d rows, %d flagged", len(out), int(out["is_at_risk"].sum()))
        return out.sort_values("fail_probability", ascending=False).reset_index(drop=True)
