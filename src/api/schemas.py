"""Request/response contracts for the Student Early Warning API."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import INTERVENTION_STATUSES
from src.data.lms_db import MAX_NOTES_CHARS

# Literal over a tuple expands to Literal["Pending", "Contacted", ...] at runtime.
InterventionStatus = Literal[INTERVENTION_STATUSES]  # type: ignore[valid-type]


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


class LMSStudentRiskItem(BaseModel):
    student_id: str
    course: str
    cohort: int | None = None
    fail_probability: float
    is_at_risk: bool
    risk_tier: str
    top_reasons: list[ReasonItem]
    lms_features: dict[str, float | None] = Field(
        ..., description="Pre-finals LMS features the prediction was based on"
    )
    intervention_status: InterventionStatus | None = None
    intervention_notes: str | None = None
    intervention_updated_at_utc: str | None = None


class LMSSyncResponse(BaseModel):
    synced_at_utc: str
    course_filter: str | None
    model_name: str
    threshold_used: float
    total_students: int
    at_risk_count: int
    risk_tier_counts: dict[str, int]
    students: list[LMSStudentRiskItem]


class InterventionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    student_id: str = Field(..., min_length=1, max_length=64, examples=["S0336"])
    course: str = Field(..., min_length=1, max_length=32, examples=["CS-101"])
    status: InterventionStatus
    notes: str = Field(default="", max_length=MAX_NOTES_CHARS)


class InterventionResponse(BaseModel):
    student_id: str
    course: str
    status: InterventionStatus
    notes: str
    updated_at_utc: str
