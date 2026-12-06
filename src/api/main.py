"""FastAPI inference service for the Student Early Warning System.

Run locally:  uvicorn src.api.main:app --reload
"""
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    InterventionRequest,
    InterventionResponse,
    LMSStudentRiskItem,
    LMSSyncResponse,
    PredictionResponse,
    StudentFeaturesRequest,
)
from src.config import COHORT_COL, COURSE_COL, NUMERIC_FEATURES, RISK_TIERS, STUDENT_ID_COL
from src.data import lms_db
from src.logger import get_logger
from src.models.predict import EarlyWarningPredictor
from src.services import early_warning as ews
from src.utils import to_python_scalar

logger = get_logger(__name__)


def _init_storage() -> None:
    """Create the SQLite schema and seed the mock LMS. Failures are logged, not fatal."""
    try:
        lms_db.init_db()
    except Exception:
        logger.exception("Failed to initialise the LMS database; audit logging and LMS endpoints will fail")
        return
    try:
        lms_db.seed_from_test_csv()
    except FileNotFoundError as exc:
        logger.warning("Mock LMS not seeded: %s", exc)
    except Exception:
        logger.exception("Failed to seed the mock LMS")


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
    _init_storage()
    yield
    app.state.predictor = None
    logger.info("API shutdown complete")


app = FastAPI(title="Student Early Warning API", version="1.1.0", lifespan=lifespan)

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


def _to_lms_item(rec: dict) -> LMSStudentRiskItem:
    return LMSStudentRiskItem(
        student_id=str(rec[STUDENT_ID_COL]),
        course=str(rec[COURSE_COL]),
        cohort=to_python_scalar(rec.get(COHORT_COL)),
        fail_probability=float(rec["fail_probability"]),
        is_at_risk=bool(rec["is_at_risk"]),
        risk_tier=str(rec["risk_tier"]),
        top_reasons=rec["top_reasons"],
        lms_features={col: to_python_scalar(rec.get(col)) for col in NUMERIC_FEATURES},
        **{col: to_python_scalar(rec.get(col)) for col in ews.INTERVENTION_FIELD_MAP.values()},
    )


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
    ews.audit_predictions(
        pd.DataFrame([{STUDENT_ID_COL: payload.student_id, COURSE_COL: payload.course, **result}])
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
    ews.audit_predictions(scored)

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


@app.post("/lms/sync-and-predict", response_model=LMSSyncResponse)
def lms_sync_and_predict(
    request: Request,
    course: Annotated[
        str | None,
        Query(min_length=1, max_length=32, description="Only scan this course code, e.g. CS-101"),
    ] = None,
) -> LMSSyncResponse:
    """Pull current LMS records, score them, audit-log every result and return the
    early-warning queue (highest risk first) with each student's advisor status."""
    predictor = _get_predictor(request)
    try:
        results = ews.run_lms_early_warning_scan(predictor, course)
    except Exception:
        logger.exception("LMS sync failed (course=%s)", course)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "LMS sync and prediction failed")

    students = [_to_lms_item(rec) for rec in results.to_dict(orient="records")]
    tier_counts = dict.fromkeys(RISK_TIERS, 0)
    for s in students:
        tier_counts[s.risk_tier] = tier_counts.get(s.risk_tier, 0) + 1
    return LMSSyncResponse(
        synced_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        course_filter=course,
        model_name=predictor.model_name,
        threshold_used=predictor.threshold,
        total_students=len(students),
        at_risk_count=sum(s.is_at_risk for s in students),
        risk_tier_counts=tier_counts,
        students=students,
    )


@app.post("/interventions", response_model=InterventionResponse)
def save_intervention(payload: InterventionRequest) -> InterventionResponse:
    """Create or update an SSA advisor's follow-up for one student in one course."""
    try:
        record = lms_db.upsert_intervention(
            payload.student_id, payload.course, payload.status, payload.notes
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception:
        logger.exception("Failed to save intervention for student_id=%s", payload.student_id)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Failed to save intervention")
    return InterventionResponse(**record)
