"""University SSA — Student Early Warning Portal (Streamlit).

    streamlit run dashboard/app.py

Runs standalone. It imports the same backend modules as the FastAPI service
(EarlyWarningPredictor, src.data.lms_db, src.services.early_warning), so no API
server needs to be running and both front doors share one model and one database.
"""
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

# `streamlit run dashboard/app.py` puts dashboard/ on sys.path, not the project
# root. Add the root so the shared `src` package resolves.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import (  # noqa: E402
    CATEGORICAL_FEATURES,
    COURSE_COL,
    INTERVENTION_STATUSES,
    METADATA_PATH,
    METRICS_PATH,
    NUMERIC_FEATURES,
    RISK_TIERS,
    STUDENT_ID_COL,
    TEST_COHORTS,
    TRAIN_COHORTS,
)
from src.data import lms_db  # noqa: E402
from src.data.validate import RANGE_0_100_COLS  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.models.predict import EarlyWarningPredictor  # noqa: E402
from src.services import early_warning as ews  # noqa: E402
from src.utils import to_python_scalar  # noqa: E402

logger = get_logger("dashboard.app")

ALL_COURSES = "All courses"
NO_ACTION = "No action yet"
FLAGGED_TIERS = ("HIGH", "MEDIUM")
TIER_CELL = {  # (background, text): text contrast >= 7:1 on each background
    "HIGH": ("#FDE8E8", "#9B1C1C"),
    "MEDIUM": ("#FEF3C7", "#92400E"),
    "LOW": ("#E6F4EA", "#1E6B3A"),
}
TIER_BADGE = {"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}

# Features shown in tables and offered as What-If levers: the ones an advisor
# can help a student change before finals.
FEATURE_LABELS = {
    "attendance_pre": "Attendance",
    "quiz1": "Quiz 1",
    "quiz2": "Quiz 2",
    "assignment1": "Assignment 1",
    "lms_logins": "LMS logins",
}
FEATURE_UNITS = {"attendance_pre": "%"}
if not set(FEATURE_LABELS) <= set(NUMERIC_FEATURES):
    raise RuntimeError("FEATURE_LABELS must be a subset of config.NUMERIC_FEATURES")

st.set_page_config(
    page_title="SSA Early Warning Portal",
    page_icon=":material/school:",
    layout="wide",
)


# ---------------------------------------------------------------- resources

@st.cache_resource(show_spinner="Loading the early-warning model...")
def get_predictor() -> EarlyWarningPredictor:
    return EarlyWarningPredictor()


@st.cache_resource(show_spinner="Opening the LMS database...")
def bootstrap_storage() -> str | None:
    """Create tables and seed the mock LMS once per server process.

    Returns a warning message when the LMS could not be seeded, else None.
    """
    lms_db.init_db()
    try:
        lms_db.seed_from_test_csv()
    except FileNotFoundError as exc:
        logger.warning("Mock LMS not seeded: %s", exc)
        return str(exc)
    return None


@st.cache_data(ttl=300, show_spinner=False)
def lms_snapshot() -> pd.DataFrame:
    return ews.fetch_students()


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not read %s", path)
        return None


# ---------------------------------------------------------------- helpers

def pct(p: float) -> str:
    # Never show a rounded 0% or 100%: the model is never certain.
    if p >= 0.995:
        return ">99%"
    if p < 0.005:
        return "<1%"
    return f"{p:.0%}"


def tier_cell_style(tier: str) -> str:
    if tier not in TIER_CELL:
        return ""
    bg, fg = TIER_CELL[tier]
    return f"background-color: {bg}; color: {fg}; font-weight: 600;"


def first_reason(reasons) -> str:
    return reasons[0]["label"] if isinstance(reasons, list) and reasons else "—"


def feature_record(row: dict) -> dict:
    return {c: to_python_scalar(row.get(c)) for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES}


def student_label(row: dict) -> str:
    return (
        f"{row[STUDENT_ID_COL]} · {row[COURSE_COL]} · "
        f"{pct(row['fail_probability'])} {row['risk_tier'].title()}"
    )


def fmt_feature(col: str, value, compact: bool = False) -> str:
    """Compact (table) rounds to whole numbers; prose keeps the LMS's one decimal."""
    if compact:
        text = f"{value:.{1 if col == 'lms_logins' else 0}f}"
    else:
        text = f"{round(float(value), 1):g}"
    return f"{text}{FEATURE_UNITS.get(col, '')}"


def snapshot_line(row: dict) -> str:
    parts = []
    for col, label in FEATURE_LABELS.items():
        value = to_python_scalar(row.get(col))
        parts.append(f"{label} not recorded" if value is None else f"{label} {fmt_feature(col, value)}")
    return " · ".join(parts)


def explain(predictor: EarlyWarningPredictor, row: dict) -> list[dict]:
    reasons = row.get("top_reasons")
    if isinstance(reasons, list) and reasons:
        return reasons
    # Batch scoring only explains flagged students; explain the rest on demand.
    return predictor.explainer.explain_top_reasons(pd.DataFrame([feature_record(row)]))


def render_reasons(reasons: list[dict]) -> None:
    for i, r in enumerate(reasons[:3], start=1):
        effect = "raises risk" if r["direction"] == "increases_risk" else "lowers risk"
        st.markdown(f"**{i}. {r['label']}**  \n:gray[{effect} · SHAP impact {r['impact']:+.2f}]")


def tier_badge(tier: str, suffix: str = "") -> None:
    st.badge(f"{tier.title()} risk{suffix}", color=TIER_BADGE.get(tier, "gray"))


def risk_table(df: pd.DataFrame, include_follow_up: bool = False) -> None:
    """Color-coded, highest-risk-first table shared by the queue and batch views."""
    data: dict[str, pd.Series] = {}
    if STUDENT_ID_COL in df.columns:
        data["Student"] = df[STUDENT_ID_COL]
    data["Course"] = df[COURSE_COL]
    data["Risk"] = df["risk_tier"]
    data["Fail probability"] = df["fail_probability"] * 100
    data["Top risk reason"] = df["top_reasons"].map(first_reason)
    for col, label in FEATURE_LABELS.items():
        data[label] = df[col]
    if include_follow_up:
        data["Follow-up"] = df["intervention_status"].fillna(NO_ACTION)
    display = pd.DataFrame(data).reset_index(drop=True)

    number_formats = {
        label: (lambda v, c=col: fmt_feature(c, v, compact=True)) for col, label in FEATURE_LABELS.items()
    }
    styled = display.style.map(tier_cell_style, subset=["Risk"]).format(number_formats, na_rep="—")
    st.dataframe(
        styled,
        hide_index=True,
        placeholder="—",
        height=min(42 + 35 * len(display), 460),
        column_config={
            "Fail probability": st.column_config.ProgressColumn(
                "Fail probability", min_value=0, max_value=100, format="%.0f%%"
            ),
            "Top risk reason": st.column_config.TextColumn(width="large"),
        },
    )


# ---------------------------------------------------------------- tab 1

def run_scan(predictor: EarlyWarningPredictor) -> None:
    with st.spinner("Pulling LMS records and scoring every student..."):
        try:
            results = ews.run_lms_early_warning_scan(predictor)
        except Exception:
            logger.exception("Dashboard LMS scan failed")
            st.error("The scan failed. Details are in logs/app.log; try again once the issue is fixed.")
            return
        # The batch scorer explains only HIGH-risk rows; medium-risk students
        # are in the default queue too, so give them reasons as well.
        results = results.copy()
        results["top_reasons"] = [
            explain(predictor, rec) if rec["risk_tier"] == "MEDIUM" else rec["top_reasons"]
            for rec in results.to_dict(orient="records")
        ]
    st.session_state["scan"] = {
        "results": results,
        "at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
    }
    lms_snapshot.clear()


def render_queue_tab(predictor: EarlyWarningPredictor, storage_warning: str | None) -> None:
    lms = lms_snapshot()
    if lms.empty:
        st.warning(
            "The mock LMS has no student records yet. "
            + (storage_warning or "Run `python -m src.data.lms_db` to seed it."),
            icon=":material/warning:",
        )
        return

    courses = sorted(lms[COURSE_COL].dropna().unique().tolist())
    course_col, button_col = st.columns([1, 2], vertical_alignment="bottom")
    with course_col:
        course = st.selectbox("Course", [ALL_COURSES, *courses], key="queue_course")
    with button_col:
        if st.button(
            "Sync Latest LMS Data & Run Early Warning Scan", type="primary", icon=":material/sync:"
        ):
            run_scan(predictor)

    scan = st.session_state.get("scan")
    if scan is None:
        st.info(
            f"{len(lms):,} students across {len(courses)} courses are in the LMS. "
            "Sync to score them all; every scan is written to the prediction audit log.",
            icon=":material/info:",
        )
        return

    # Re-merge on every rerun so a saved follow-up shows up immediately.
    results = ews.merge_interventions(scan["results"])
    view = results if course == ALL_COURSES else results[results[COURSE_COL] == course]
    st.caption(
        f"Last scan {scan['at']} UTC · {len(results):,} students scored · "
        f"flag threshold {predictor.threshold:.0%} fail probability"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total students", f"{len(view):,}", border=True)
    k2.metric(
        "High risk", int((view["risk_tier"] == "HIGH").sum()), border=True,
        help=f"Fail probability at or above {predictor.threshold:.0%}: reach out now",
    )
    k3.metric(
        "Medium risk", int((view["risk_tier"] == "MEDIUM").sum()), border=True,
        help="Below the flag threshold but close to it: keep an eye on them",
    )
    k4.metric(
        "Interventions logged", int(view["intervention_status"].notna().sum()), border=True,
        help="Students in this view with a saved advisor follow-up",
    )

    tiers = st.segmented_control(
        "Show", RISK_TIERS, selection_mode="multi", default=list(FLAGGED_TIERS),
        format_func=lambda t: f"{t.title()} risk", key="queue_tiers",
    )
    queue = view[view["risk_tier"].isin(tiers or RISK_TIERS)]
    if queue.empty:
        st.info("No students in this course match the selected risk tiers.", icon=":material/filter_alt:")
        return
    risk_table(queue, include_follow_up=True)
    render_action_panel(predictor, queue)


def render_action_panel(predictor: EarlyWarningPredictor, queue: pd.DataFrame) -> None:
    st.subheader("Advisor action panel")
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash, icon=":material/check_circle:")

    rows = {(r[STUDENT_ID_COL], r[COURSE_COL]): r for r in queue.to_dict(orient="records")}
    selected = st.selectbox(
        "Student", list(rows), format_func=lambda k: student_label(rows[k]), key="action_student"
    )
    if selected is None:
        return
    row = rows[selected]
    sid, course = selected

    info_col, form_col = st.columns([3, 2], gap="large")
    with info_col:
        st.markdown(f"#### {sid} · {course}")
        tier_badge(row["risk_tier"], f" · {pct(row['fail_probability'])} fail probability")
        st.caption(snapshot_line(row))
        st.markdown("**Top 3 risk reasons (SHAP)**")
        render_reasons(explain(predictor, row))

    current_status = to_python_scalar(row.get("intervention_status"))
    current_notes = to_python_scalar(row.get("intervention_notes")) or ""
    with form_col:
        with st.form(key=f"iv_form_{sid}_{course}"):
            status = st.selectbox(
                "Follow-up status", INTERVENTION_STATUSES,
                index=INTERVENTION_STATUSES.index(current_status) if current_status in INTERVENTION_STATUSES else 0,
                key=f"iv_status_{sid}_{course}",
            )
            notes = st.text_area(
                "Advisor notes", value=current_notes, max_chars=lms_db.MAX_NOTES_CHARS,
                placeholder="e.g. Emailed the student and offered a tutoring slot on Tuesday",
                key=f"iv_notes_{sid}_{course}",
            )
            submitted = st.form_submit_button("Save follow-up", type="primary", icon=":material/save:")
        if current_status:
            updated = to_python_scalar(row.get("intervention_updated_at_utc")) or ""
            st.caption(f"Last saved {updated.replace('T', ' ')[:16]} UTC")

    if submitted:
        try:
            lms_db.upsert_intervention(sid, course, status, notes)
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Dashboard failed to save intervention for %s/%s", sid, course)
            st.error("The follow-up could not be saved. Details are in logs/app.log.")
        else:
            st.session_state["flash"] = f"Saved: {sid} ({course}) is now marked {status}."
            st.rerun()


# ---------------------------------------------------------------- tab 2

def what_if_slider(col: str, label: str, current, lms: pd.DataFrame, prefix: str):
    """Slider for one lever. Missing values (quiz not taken) need an explicit opt-in."""
    upper = 100.0 if col in RANGE_0_100_COLS else float(max(20, math.ceil(lms[col].max())))
    # LMS values carry one decimal; a coarser step would snap the slider off the real value.
    step, fmt = 0.1, "%.1f"
    if current is not None:
        return st.slider(label, 0.0, upper, float(current), step, format=fmt, key=f"{prefix}{col}")

    enabled = st.checkbox(f"Add {label} (not recorded yet)", key=f"{prefix}{col}_on")
    value = st.slider(
        label, 0.0, upper, float(lms[col].median()), step, format=fmt,
        key=f"{prefix}{col}", disabled=not enabled, label_visibility="collapsed",
    )
    return value if enabled else None


def describe_changes(baseline: dict, scenario: dict) -> list[str]:
    changes = []
    for col, label in FEATURE_LABELS.items():
        before, after = baseline[col], scenario[col]
        if before == after:
            continue
        if before is None:
            changes.append(f"{label} recorded at {fmt_feature(col, after)}")
        else:
            changes.append(f"{label} {fmt_feature(col, before)} → {fmt_feature(col, after)}")
    return changes


def render_what_if_tab(predictor: EarlyWarningPredictor) -> None:
    scan = st.session_state.get("scan")
    if scan is None:
        st.info(
            "Run the LMS scan on the first tab. The simulator works on the students it flags.",
            icon=":material/info:",
        )
        return
    results = scan["results"]
    flagged = results[results["risk_tier"].isin(FLAGGED_TIERS)]
    if flagged.empty:
        st.success("The latest scan flagged no high- or medium-risk students.", icon=":material/check_circle:")
        return

    rows = {(r[STUDENT_ID_COL], r[COURSE_COL]): r for r in flagged.to_dict(orient="records")}
    selected = st.selectbox(
        "Flagged student", list(rows), format_func=lambda k: student_label(rows[k]), key="wi_student"
    )
    if selected is None:
        return
    row = rows[selected]
    baseline = feature_record(row)
    prefix = f"wi_{selected[0]}_{selected[1]}_"
    lms = lms_snapshot()

    levers_col, result_col = st.columns([2, 3], gap="large")
    with levers_col:
        st.markdown("**What could this student change before finals?**")
        scenario = dict(baseline)
        for col, label in FEATURE_LABELS.items():
            scenario[col] = what_if_slider(col, label, baseline[col], lms, prefix)
        if st.button("Reset to current values", icon=":material/restart_alt:"):
            for key in [k for k in st.session_state if str(k).startswith(prefix)]:
                del st.session_state[key]
            st.rerun()

    # Simulations are hypothetical: they are deliberately NOT audit-logged.
    before = predictor.predict_one(baseline)
    after = predictor.predict_one(scenario)
    delta_pts = round((after["fail_probability"] - before["fail_probability"]) * 100)

    with result_col:
        m1, m2 = st.columns(2)
        m1.metric("Current fail probability", pct(before["fail_probability"]), border=True)
        m2.metric(
            "Simulated fail probability", pct(after["fail_probability"]), border=True,
            delta=f"{delta_pts:+d} pts" if delta_pts else None, delta_color="inverse",
        )
        with st.container(horizontal=True, vertical_alignment="center"):
            tier_badge(before["risk_tier"])
            st.markdown(":material/arrow_forward:")
            tier_badge(after["risk_tier"])

        changes = describe_changes(baseline, scenario)
        if changes:
            st.markdown("**Scenario:** " + "; ".join(changes) + ".")
        else:
            st.caption("Move a slider to see how the risk would change.")
        st.markdown("**Top reasons in this scenario**")
        render_reasons(after["top_reasons"])
        st.caption("Simulations change nothing in the LMS and are not written to the audit log.")


# ---------------------------------------------------------------- tab 3

def render_upload(predictor: EarlyWarningPredictor) -> None:
    st.subheader("Score a new section roster")
    st.caption(
        f"CSV columns: {', '.join(ews.SCORING_REQUIRED_COLUMNS)}. "
        f"`{STUDENT_ID_COL}` is optional. Blank quiz or LMS cells are fine; the model imputes them."
    )
    template = pd.DataFrame(columns=[STUDENT_ID_COL, *ews.SCORING_REQUIRED_COLUMNS]).to_csv(index=False)
    st.download_button(
        "Download CSV template", template, file_name="section_template.csv", mime="text/csv",
        icon=":material/download:",
    )
    upload = st.file_uploader("Section CSV", type=["csv"], max_upload_size=5, key="batch_upload")
    if upload is None:
        return

    # Score each file once; Streamlit reruns must not re-score or re-log it.
    cached = st.session_state.get("upload")
    if cached is None or cached["file_id"] != upload.file_id:
        cached = {"file_id": upload.file_id, "name": upload.name}
        try:
            raw = pd.read_csv(upload)
            with st.spinner(f"Scoring {upload.name}..."):
                cached["scored"] = ews.score_uploaded_batch(predictor, raw)
        except ValueError as exc:  # includes pandas parser and decode errors
            cached["error"] = str(exc)
        except Exception:
            logger.exception("Dashboard batch scoring failed for %s", upload.name)
            cached["error"] = "Unexpected error while scoring. Details are in logs/app.log."
        st.session_state["upload"] = cached

    if "error" in cached:
        st.error(f"Could not score {cached['name']}: {cached['error']}", icon=":material/error:")
        return
    scored = cached["scored"]
    n_high = int((scored["risk_tier"] == "HIGH").sum())
    n_medium = int((scored["risk_tier"] == "MEDIUM").sum())
    st.markdown(
        f"**{len(scored):,} students scored** from {cached['name']}: "
        f"{n_high} high risk, {n_medium} medium risk. Results were added to the audit log."
    )
    risk_table(scored)
    export = scored.copy()
    export["top_reasons"] = export["top_reasons"].map(
        lambda rs: "; ".join(r["label"] for r in rs) if isinstance(rs, list) else ""
    )
    st.download_button(
        "Download scored CSV", export.to_csv(index=False), mime="text/csv",
        file_name=f"scored_{Path(cached['name']).stem}.csv", icon=":material/download:",
    )


def render_model_card(predictor: EarlyWarningPredictor) -> None:
    st.subheader("Model performance")
    metrics, metadata = read_json(METRICS_PATH), read_json(METADATA_PATH) or {}
    if not metrics or "holdout_2024" not in metrics:
        st.warning(f"No holdout metrics found at {METRICS_PATH}. Train the model to create them.")
        return

    trained = str(metadata.get("trained_at_utc", ""))[:10] or "unknown date"
    st.caption(
        f"{predictor.model_name} · trained {trained} on {metadata.get('train_rows', '?')} rows "
        f"from cohorts {min(TRAIN_COHORTS)}–{max(TRAIN_COHORTS)} · evaluated once on "
        f"{metadata.get('test_rows', '?')} rows from {', '.join(map(str, TEST_COHORTS))} · "
        f"flag threshold {predictor.threshold:.2f}"
    )
    holdout = metrics["holdout_2024"]
    cols = st.columns(5)
    for col, (label, key, fmt) in zip(cols, [
        ("ROC-AUC", "roc_auc", "{:.3f}"), ("PR-AUC", "pr_auc", "{:.3f}"),
        ("Recall", "recall", "{:.1%}"), ("Precision", "precision", "{:.1%}"), ("F2", "f2", "{:.3f}"),
    ]):
        col.metric(label, fmt.format(holdout[key]), border=True)

    (tn, fp), (fn, tp) = holdout["confusion_matrix"]
    st.markdown(
        f"Of the **{tp + fn} students who failed** in the {', '.join(map(str, TEST_COHORTS))} holdout, "
        f"the model flagged **{tp}** before finals and missed {fn}. It also flagged {fp} of the "
        f"{tn + fp} students who passed: about {fp / max(tp, 1):.1f} false alarms for every "
        "student it caught, an acceptable cost when the intervention is an advisor check-in."
    )

    cv = pd.DataFrame(metrics.get("cross_validation", {})).T
    if not cv.empty:
        cv.index.name = "Model"
        cv = cv.rename(columns={
            "cv_roc_auc": "CV ROC-AUC", "cv_pr_auc": "CV PR-AUC", "cv_f2": "CV F2", "cv_threshold": "Tuned threshold",
        })
        cv.insert(0, "Selected", cv.index == metrics.get("model_name"))
        st.markdown("**Cross-validation benchmark** (5-fold, grouped by student, 2022–2023 only)")
        st.dataframe(cv.style.format(precision=3), column_config={"Selected": st.column_config.CheckboxColumn()})


def render_audit_log() -> None:
    st.subheader("Prediction audit log")
    limit_col, refresh_col = st.columns([1, 4], vertical_alignment="bottom")
    limit = limit_col.selectbox("Most recent", [500, 1000, 2500, 5000], index=1, key="audit_limit",
                                help="A full LMS scan writes one row per student")
    refresh_col.button("Refresh", icon=":material/refresh:")  # any click reruns the script

    logs = lms_db.get_recent_audit_logs(limit)
    if logs.empty:
        st.info("No predictions logged yet. Run a scan or score a file and they will appear here.")
        return
    # Newest batch first; inside a batch, highest risk first.
    logs = logs.sort_values(["predicted_at_utc", "fail_probability"], ascending=[False, False])
    st.caption(f"Summary covers the {len(logs):,} rows shown.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Evaluations shown", f"{len(logs):,}", border=True)
    m2.metric("Flagged high risk", f"{logs['is_at_risk'].mean():.1%}", border=True)
    m3.metric("Mean fail probability", f"{logs['fail_probability'].mean():.1%}", border=True)
    counts = logs["risk_tier"].value_counts().reindex(RISK_TIERS, fill_value=0)
    st.bar_chart(
        pd.DataFrame({"Risk tier": [t.title() for t in counts.index], "Predictions": counts.values}),
        x="Risk tier", y="Predictions", horizontal=True, sort=False, height=180,
        color=st.get_option("theme.primaryColor") or None,
    )

    display = pd.DataFrame({
        "Logged at (UTC)": logs["predicted_at_utc"].str.replace("T", " ").str[:19],
        "Student": logs[STUDENT_ID_COL].fillna("—"),
        "Course": logs[COURSE_COL].fillna("—"),
        "Risk": logs["risk_tier"],
        "Fail probability": logs["fail_probability"] * 100,
        "Top risk reason": logs["top_reasons_json"].map(lambda s: first_reason(json.loads(s))),
    })
    st.dataframe(
        display.style.map(tier_cell_style, subset=["Risk"]),
        hide_index=True, height=360,
        column_config={
            "Fail probability": st.column_config.ProgressColumn(
                "Fail probability", min_value=0, max_value=100, format="%.0f%%"
            ),
        },
    )


# ---------------------------------------------------------------- page

def main() -> None:
    st.title("University SSA — Student Early Warning Portal")
    try:
        predictor = get_predictor()
    except Exception:
        logger.exception("Dashboard could not load model artifacts")
        st.error(
            "The model could not be loaded. Train it with `python -m src.models.train`, then reload this page.",
            icon=":material/error:",
        )
        st.stop()
    try:
        storage_warning = bootstrap_storage()
    except Exception:
        logger.exception("Dashboard could not open the LMS database")
        st.error(
            "The LMS database could not be opened. Check that data/processed/ is writable, then reload.",
            icon=":material/error:",
        )
        st.stop()

    st.caption(
        "Pre-finals risk screening for Student Success advisors. Scores use only data available "
        "before the final exam: entry test, attendance, quizzes, first assignment and LMS activity."
    )
    queue_tab, what_if_tab, monitor_tab = st.tabs([
        ":material/sync: LMS Sync & At-Risk Queue",
        ":material/tune: What-If Intervention Simulator",
        ":material/monitoring: Batch CSV Upload & Model Monitoring",
    ])
    with queue_tab:
        render_queue_tab(predictor, storage_warning)
    with what_if_tab:
        render_what_if_tab(predictor)
    with monitor_tab:
        render_upload(predictor)
        st.divider()
        render_model_card(predictor)
        st.divider()
        render_audit_log()


main()
