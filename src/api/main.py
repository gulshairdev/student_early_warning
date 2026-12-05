"""FastAPI inference service for the Student Early Warning System.

Run locally:  uvicorn src.api.main:app --reload
"""
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    StudentFeaturesRequest,
)
from src.logger import get_logger
from src.models.predict import EarlyWarningPredictor

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load artifacts once. If they are missing, start in degraded mode so
    # /health can report the problem instead of the process crash-looping.
    try:
        app.state.predictor = EarlyWarningPredictor()
        logger.info("Model loaded at startup")
    except Exception:
        logger.exception("Failed to load model artifacts; API starting in degraded mode")
        app.state.predictor = None
    yield
    app.state.predictor = None
    logger.info("API shutdown complete")


app = FastAPI(title="Student Early Warning API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{latency_ms:.2f}"
    logger.info(
        "%s %s -> %d (%.2f ms)",
        request.method, request.url.path, response.status_code, latency_ms,
    )
    return response


def _get_predictor(request: Request) -> EarlyWarningPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not loaded")
    return predictor


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        return HealthResponse(
            status="degraded", model_loaded=False, model_name="unavailable", optimal_threshold=0.0
        )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=predictor.model_name,
        optimal_threshold=predictor.threshold,
    )


# Sync handlers: inference is CPU-bound, so FastAPI runs them in a threadpool
# instead of blocking the event loop.
@app.post("/predict", response_model=PredictionResponse)
def predict(payload: StudentFeaturesRequest, request: Request) -> PredictionResponse:
    predictor = _get_predictor(request)
    try:
        result = predictor.predict_one(payload.model_dump(exclude={"student_id"}))
    except Exception:
        logger.exception("Prediction failed for student_id=%s", payload.student_id)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Prediction failed")
    logger.info(
        "student_id=%s risk_tier=%s fail_probability=%.4f",
        payload.student_id, result["risk_tier"], result["fail_probability"],
    )
    return PredictionResponse(student_id=payload.student_id, **result)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest, request: Request) -> BatchPredictionResponse:
    predictor = _get_predictor(request)
    df = pd.DataFrame([s.model_dump() for s in payload.students])
    try:
        scored = predictor.predict_batch(df)  # already sorted by fail_probability desc
    except Exception:
        logger.exception("Batch prediction failed for %d students", len(df))
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Batch prediction failed")

    predictions = [
        PredictionResponse(
            student_id=None if pd.isna(row["student_id"]) else str(row["student_id"]),
            fail_probability=float(row["fail_probability"]),
            is_at_risk=bool(row["is_at_risk"]),
            risk_tier=row["risk_tier"],
            threshold_used=predictor.threshold,
            top_reasons=row["top_reasons"],
        )
        for row in scored.to_dict(orient="records")
    ]
    at_risk_count = sum(p.is_at_risk for p in predictions)
    logger.info("Batch: total=%d at_risk=%d", len(predictions), at_risk_count)
    return BatchPredictionResponse(
        total_students=len(predictions), at_risk_count=at_risk_count, predictions=predictions
    )
