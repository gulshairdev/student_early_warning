# Student Early Warning System

[![CI](https://github.com/gulshairdev/student_early_warning/actions/workflows/ci.yml/badge.svg)](https://github.com/gulshairdev/student_early_warning/actions/workflows/ci.yml)

Flags university students who are likely to fail a course **before the final exam**, explains why
in plain language, and gives Student Success (SSA) advisors a portal to act on the list and record
their follow-ups. It covers the full path: validated data, a leakage-safe model, a FastAPI service,
a Streamlit advisor portal, a SQLite audit trail, Docker and CI.

## Problem statement

Advisors usually learn that a student is failing when final grades are published, which is too late
to help. By mid-semester the LMS already holds useful signals: attendance, the first quizzes and
assignment, and how often the student logs in. The goal is to turn those signals into a short,
ranked outreach list each week.

Two constraints shape the design:

- **Only pre-finals data may be used.** Anything recorded after the warning window would make
  offline metrics look great and fail in production.
- **Missing a struggling student costs more than an extra check-in.** The decision threshold is
  tuned for recall (F2), and every flag comes with its top reasons so the advisor knows what to
  talk about.

The dataset (`data/raw/early_warning_students.csv`) has 1,517 enrollments: 500 students across
5 courses and 3 cohorts (2022–2024). The fail rate is 7–9% per cohort.

## Architecture

```
  OFFLINE TRAINING   python -m src.data.split  ->  python -m src.models.train
 +------------------------------------------------------------------------------------+
 | data/raw/early_warning_students.csv                                                |
 |   -> validate schema, ranges and target                       src/data/validate.py |
 |   -> drop leakage + fairness columns                          src/data/split.py    |
 |   -> temporal split: train 2022-2023 | holdout 2024 (no shared students)           |
 |   -> feature engineering, impute / scale / one-hot (fit on train only)             |
 |                                                                src/features/       |
 |   -> 5-fold StratifiedGroupKFold by student: LogReg vs RandomForest vs XGBoost     |
 |   -> select by CV PR-AUC, tune F2 threshold on out-of-fold scores, refit            |
 |   -> score the 2024 holdout exactly once                       src/models/train.py |
 +-----------------------------------------+------------------------------------------+
                                           |
                                           v
     artifacts/  early_warning_pipeline.joblib | model_metadata.json | metrics.json | shap_background.joblib
                                           |
                                           v
     EarlyWarningPredictor + SHAP explainer                        src/models/predict.py
                                           |                       src/models/explain.py
                                           v
     Early-warning service: fetch -> score -> audit -> merge advisor status
     fetch_students() is the only LMS integration point            src/services/early_warning.py
                  |                                       |
       +----------+-----------+              +------------+------------+
       | FastAPI  :8000       |              | Streamlit SSA portal    |
       | src/api/main.py      |              | dashboard/app.py :8501  |
       +----------+-----------+              +------------+------------+
                  |                                       |
                  +-------------------+-------------------+
                                      v
     SQLite  data/processed/university_lms.db                     src/data/lms_db.py
       lms_students | prediction_audit_logs | advisor_interventions
```

The API and the portal import the same predictor, service and database modules. The portal runs
standalone (no API server needed), and both front ends always use the same model and data.

## Leakage prevention and temporal validation

| Risk | Mitigation |
|---|---|
| Post-warning data | `attendance_after_midterm` is dropped. It is recorded after the point where an early warning is useful. |
| Human outcome proxy | `advisor_flag` is dropped. It records an earlier human judgment, so the model would learn to copy it. |
| Geographic bias | `region` is dropped from model inputs. |
| Identifiers | `row_id` is dropped. `student_id` and `cohort` are kept only for grouping, splitting and audit, never as features. |
| Future leaking into the past | Train on the 2022–2023 cohorts, evaluate on 2024. The split asserts that no student appears in both. |
| Same student in train and validation folds | Cross-validation uses `StratifiedGroupKFold` grouped by `student_id`, since a student takes several courses. |
| Preprocessing leakage | Imputation, scaling and encoding live inside the sklearn `Pipeline`, so they are refit on each training fold and on train only for the final model. |
| Threshold overfitting | The decision threshold is chosen on out-of-fold training predictions, never on the holdout. |
| Repeated holdout peeking | The 2024 holdout is scored exactly once, after model and threshold are fixed. |
| Target in production data | The mock LMS table stores features only; the `failed` column is never copied into it. |

Feature engineering is row-wise and stateless (missing-quiz flags, quiz mean and trend, academic
average, attendance × academics), so a single API request is transformed exactly like a training
batch.

## Model benchmark (5-fold grouped CV on 2022–2023)

PR-AUC is the selection metric because positives are rare (about 7% in training). ROC-AUC can look
strong on imbalanced data even when the top of the ranking is poor.

| Model | CV ROC-AUC | CV PR-AUC | CV F2 | F2-tuned threshold |
|---|---:|---:|---:|---:|
| **Logistic Regression (selected)** | **0.890** | **0.558** | **0.605** | 0.65 |
| Random Forest | 0.887 | 0.502 | 0.565 | 0.43 |
| XGBoost | 0.859 | 0.455 | 0.470 | 0.39 |

All three use class weighting for the imbalance. The simplest model won on PR-AUC and F2, and it
also gives exact, cheap SHAP explanations through `LinearExplainer`.

## 2024 holdout results

| Metric | Value |
|---|---:|
| ROC-AUC | **0.846** |
| PR-AUC | 0.488 (base rate 8.6%) |
| Recall | **69.8%** (30 of 43 failing students flagged) |
| Precision | 38.0% |
| F1 | 0.492 |
| F2 | 0.598 |

Confusion matrix at threshold 0.65: 408 true negatives, 49 false alarms, 13 missed, 30 caught.
That is about 1.6 extra check-ins for every student caught, which is acceptable when the
intervention is an advisor conversation rather than a penalty.

**Risk tiers.** `HIGH` means the score is at or above the threshold (0.65), so the student is
flagged for outreach. `MEDIUM` means the score is at least 65% of the threshold (≥ 0.4225), so the
student is worth monitoring. Everything else is `LOW`. Each flagged student gets the top 3 SHAP
reasons, for example "Quiz 2 was not taken" or "Attendance before midterm".

## SSA advisor portal

`streamlit run dashboard/app.py` opens **University SSA — Student Early Warning Portal**:

1. **LMS Sync & At-Risk Queue.** *Sync Latest LMS Data & Run Early Warning Scan* scores every LMS
   student and writes each result to the audit log. A course filter and tier filter narrow the
   view. KPI cards show total students, high risk, medium risk and interventions logged, above a
   color-coded queue sorted by risk. In the **Advisor Action Panel** an advisor picks a student,
   reads the top 3 SHAP reasons, sets the follow-up status (`Pending` / `Contacted` /
   `Meeting Scheduled` / `Resolved`) and saves notes to SQLite.
2. **What-If Intervention Simulator.** Sliders for attendance, Quiz 1, Quiz 2, Assignment 1 and LMS
   logins show the live before-and-after fail score and risk tier. Missing quizzes can be "completed"
   with an explicit opt-in. Simulations are never written to the audit log.
3. **Batch CSV Upload & Model Monitoring.** Upload a section roster (template provided). Rows are
   validated, scored, audit-logged and downloadable. The tab also shows holdout metrics and the CV
   benchmark from `artifacts/metrics.json`, plus the recent prediction audit log with its risk-tier
   distribution.

## API

Interactive docs are at `http://127.0.0.1:8000/docs`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Model status, name and threshold. Reports `degraded` instead of crashing if artifacts are missing. |
| `POST` | `/predict` | Score one student; returns probability, tier and top reasons. Audit-logged. |
| `POST` | `/predict/batch` | Score up to 2,000 students, sorted by risk. Audit-logged. |
| `POST` | `/lms/sync-and-predict?course=CS-101` | Pull students from the LMS (optional course filter), score, audit-log, merge advisor status and return the prioritized list. |
| `POST` | `/interventions` | Create or update an advisor follow-up for one student in one course. |

```bash
curl -X POST "http://127.0.0.1:8000/lms/sync-and-predict?course=MT-111"

curl -X POST http://127.0.0.1:8000/interventions \
  -H "Content-Type: application/json" \
  -d '{"student_id": "S0493", "course": "MT-111", "status": "Contacted", "notes": "Booked a tutoring slot"}'
```

Trimmed `/lms/sync-and-predict` response:

```json
{
  "course_filter": "MT-111",
  "model_name": "logistic_regression",
  "threshold_used": 0.65,
  "total_students": 99,
  "at_risk_count": 26,
  "risk_tier_counts": {"HIGH": 26, "MEDIUM": 4, "LOW": 69},
  "students": [
    {
      "student_id": "S0493",
      "course": "MT-111",
      "fail_probability": 0.9973,
      "is_at_risk": true,
      "risk_tier": "HIGH",
      "top_reasons": [
        {"feature": "attendance_pre", "label": "Attendance before midterm", "impact": 2.8158, "direction": "increases_risk"},
        {"feature": "missing_quiz_count", "label": "Number of missed quizzes", "impact": 2.6514, "direction": "increases_risk"},
        {"feature": "quiz2_missing", "label": "Quiz 2 was not taken", "impact": 1.7155, "direction": "increases_risk"}
      ],
      "lms_features": {"attendance_pre": 68.2, "quiz1": null, "quiz2": null, "assignment1": 66.1, "lms_logins": 5.6},
      "intervention_status": null
    }
  ]
}
```

Audit logging is best-effort: if the database is unavailable, predictions are still returned and
the failure is logged to `logs/app.log`.

## Data store

`src/data/lms_db.py` manages `data/processed/university_lms.db` (gitignored). Each call opens its
own short-lived connection, which keeps it safe under FastAPI's threadpool and Streamlit reruns.

| Table | Key | Contents |
|---|---|---|
| `lms_students` | `(student_id, course)` | Mid-semester LMS features. Seeded from the 2024 split when empty, without the target. |
| `prediction_audit_logs` | `id` | Timestamp, student, course, score, tier, flag and top reasons (JSON) for every evaluation. |
| `advisor_interventions` | `(student_id, course)` | Latest follow-up status (checked against the four allowed values), notes and update time. |

### Connecting a real university LMS or ERP

`fetch_students()` in `src/services/early_warning.py` is the single integration point. To go live,
replace its body with an ERP/LMS client that returns a DataFrame with the columns in
`lms_db.LMS_STUDENT_COLUMNS` (`student_id`, `course`, `cohort` and the seven model features). The
model, API endpoints and portal do not change. The audit and intervention tables can move to
Postgres by reimplementing the same `lms_db` functions.

## Local setup

Requires Python 3.12+.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe -m src.data.split     # rebuild data/processed/train.csv and test.csv
.\.venv\Scripts\python.exe -m src.models.train   # optional: retrain artifacts/ (trained artifacts are committed)
.\.venv\Scripts\python.exe -m src.data.lms_db    # optional: create and seed the mock LMS (API and portal do this on startup)

.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload   # API  -> http://127.0.0.1:8000/docs
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py      # Portal -> http://localhost:8501

.\.venv\Scripts\python.exe -m pytest -v
```

**macOS / Linux**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data.split
uvicorn src.api.main:app --reload
streamlit run dashboard/app.py
pytest -v
```

**Docker (API)**

```bash
docker build -t student-early-warning .
docker run --rm -p 8000:8000 -v "$(pwd)/data:/app/data" student-early-warning   # PowerShell: "${PWD}/data:/app/data"
```

The image is based on `python:3.12-slim`, runs as a non-root user (uid 10001) and has a `/health`
healthcheck. The volume keeps the audit log and interventions across restarts and supplies
`data/processed/test.csv` for seeding the mock LMS. Run `python -m src.data.split` on the host first.
On Linux the mounted directory must be writable by uid 10001.

## Tests and CI

56 pytest tests cover data validation and the temporal split, feature engineering, training
quality gates (holdout ROC-AUC ≥ 0.75, recall ≥ 0.60), inference, every API endpoint, the SQLite
layer, and audit-log persistence. Tests never touch tracked files: training writes to `tmp_path`,
and a session fixture in `tests/conftest.py` points the database at a temp file.

`.github/workflows/ci.yml` runs on every push and pull request. It installs dependencies,
rebuilds the processed splits from the tracked raw CSV and runs `pytest -v` on Python 3.12.

## Project structure

```
src/
  config.py                 paths, columns, cohorts, threshold settings, DB path
  data/                     ingest.py, validate.py, split.py, lms_db.py (SQLite layer)
  features/                 engineering.py (stateless transformer), pipeline.py
  models/                   train.py, predict.py (EarlyWarningPredictor), explain.py (SHAP)
  services/early_warning.py shared scan / audit / intervention workflow
  api/                      main.py (FastAPI), schemas.py (Pydantic contracts)
dashboard/app.py            Streamlit SSA advisor portal
artifacts/                  trained pipeline, metadata, metrics, SHAP background
tests/                      pytest suite
Dockerfile, .github/workflows/ci.yml, .streamlit/config.toml
```

## Limitations and responsible use

- **Scores are a ranking, not a calibrated probability.** The model is class-weighted, which
  pushes scores upward. Calibrate it (for example with `CalibratedClassifierCV`) before presenting
  "fail probability" as a literal chance.
- The F2-optimal threshold landed on the upper edge of the search grid (0.20–0.65). A future
  retrain should widen the grid.
- The holdout is one cohort with 43 failures, so the metrics have wide confidence intervals.
  Monitor recall on each new cohort.
- The API has no authentication and allows all CORS origins. Put it behind university SSO or an
  API gateway before it handles real student records.
- SQLite suits a single-node pilot. Use Postgres for multiple API instances.
- Flags are prompts for supportive outreach. They must not be used for grading, admissions or
  any punitive decision.
