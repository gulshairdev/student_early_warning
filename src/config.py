from pathlib import Path

# Base paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_PATH = ROOT_DIR / "data" / "raw" / "early_warning_students.csv"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
LOGS_DIR = ROOT_DIR / "logs"

# Model artifact paths
MODEL_PATH = ARTIFACTS_DIR / "early_warning_pipeline.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

# Target column
TARGET_COL = "failed"

# Identifier & time columns (never feed to model)
STUDENT_ID_COL = "student_id"
ID_COLS = ["row_id", STUDENT_ID_COL]
COHORT_COL = "cohort"
COURSE_COL = "course"

# STRICT LEAKAGE COLUMNS (post-midterm / post-intervention — MUST DROP)
LEAKAGE_COLS = ["attendance_after_midterm", "advisor_flag"]

# Fairness column (dropped from model inputs to prevent geographic bias)
FAIRNESS_DROP_COLS = ["region"]

# Valid early-warning input features (available BEFORE finals)
NUMERIC_FEATURES = [
    "entry_test",
    "scholarship",
    "attendance_pre",
    "quiz1",
    "quiz2",
    "assignment1",
    "lms_logins",
]

CATEGORICAL_FEATURES = [COURSE_COL]

# Temporal train/test split (no student overlap across cohorts)
TRAIN_COHORTS = [2022, 2023]
TEST_COHORTS = [2024]

# Training & decision settings
RANDOM_STATE = 42
DEFAULT_RISK_THRESHOLD = 0.50
RISK_TIERS = ("HIGH", "MEDIUM", "LOW")  # highest priority first

# Mock LMS + SSA portal persistence (SQLite; gitignored with data/processed/)
LMS_DB_PATH = DATA_PROCESSED_DIR / "university_lms.db"
INTERVENTION_STATUSES = ("Pending", "Contacted", "Meeting Scheduled", "Resolved")