"""Request/response contracts for the Student Early Warning API."""
from pydantic import BaseModel, Field


class StudentFeaturesRequest(BaseModel):
    student_id: str | None = Field(default=None, description="Optional student identifier for tracking")
    course: str = Field(..., min_length=1, examples=["CS-101"])
    entry_test: float = Field(..., ge=0, le=100)
    scholarship: int = Field(..., ge=0, le=1)
    attendance_pre: float = Field(..., ge=0, le=100)
    quiz1: float | None = Field(default=None, ge=0, le=100)
    quiz2: float | None = Field(default=None, ge=0, le=100)
    assignment1: float = Field(..., ge=0, le=100)
    lms_logins: float | None = Field(default=None, ge=0)


class ReasonItem(BaseModel):
    feature: str
    label: str
    impact: float
    direction: str


class PredictionResponse(BaseModel):
    student_id: str | None = None
    fail_probability: float
    is_at_risk: bool
    risk_tier: str
    threshold_used: float
    top_reasons: list[ReasonItem]


class BatchPredictionRequest(BaseModel):
    students: list[StudentFeaturesRequest] = Field(..., min_length=1, max_length=2000)


class BatchPredictionResponse(BaseModel):
    total_students: int
    at_risk_count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    optimal_threshold: float
