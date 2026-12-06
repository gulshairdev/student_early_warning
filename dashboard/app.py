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

from dashboard import components as ui, styles as S  # noqa: E402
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
st.set_page_config(
    page_title="SSA Early Warning Portal",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)
ALL_STATUSES = "All"
EXPORT_COLUMNS = [
    "student_id", "course", "risk_tier", "fail_probability", "top_reason", "attendance_pre",
    "quiz1", "quiz2", "assignment1", "lms_logins", "followup_status",
]


def action_list_csv(queue: pd.DataFrame) -> str:
    """The filtered queue as an advisor action list."""
    export = pd.DataFrame({
        "student_id": queue[STUDENT_ID_COL],
        "course": queue[COURSE_COL],
        "risk_tier": queue["risk_tier"],
        "fail_probability": queue["fail_probability"],
        "top_reason": queue["top_reasons"].map(
            lambda rs: rs[0]["label"] if isinstance(rs, list) and rs else ""
        ),
    })
    for col in ("attendance_pre", "quiz1", "quiz2", "assignment1", "lms_logins"):
        export[col] = queue[col]
    export["followup_status"] = queue["intervention_status"].map(lambda s: to_python_scalar(s) or ui.NO_ACTION)
    return export[EXPORT_COLUMNS].to_csv(index=False)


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

def feature_record(row: dict) -> dict:
    return {c: to_python_scalar(row.get(c)) for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES}


def explain(predictor: EarlyWarningPredictor, row: dict) -> list[dict]:
    reasons = row.get("top_reasons")
    if isinstance(reasons, list) and reasons:
        return reasons
    # Batch scoring only explains flagged students; explain the rest on demand.
    return predictor.explainer.explain_top_reasons(pd.DataFrame([feature_record(row)]))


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
        "revision": st.session_state.get("scan", {}).get("revision", 0) + 1,
        "at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
    }
    lms_snapshot.clear()


def render_kpis(roster: pd.DataFrame, scored: bool, threshold: float) -> None:
    counts = roster["risk_tier"].value_counts() if scored else {}
    interventions = int(roster["intervention_status"].notna().sum()) if scored else None
    ui.kpi_cards([
        dict(label="Total students", value=f"{len(roster):,}", sub="In the selected course scope",
             icon="users", accent=S.ROYAL, tint="#DBEAFE"),
        dict(label="High risk", value=counts.get("HIGH", 0) if scored else "—",
             sub=f"Fail score at or above {threshold:.0%}", icon="alert", accent=S.CRIMSON, tint=S.TIER_TINT["HIGH"]),
        dict(label="Medium risk", value=counts.get("MEDIUM", 0) if scored else "—",
             sub="Students to monitor", icon="eye", accent=S.AMBER, tint=S.TIER_TINT["MEDIUM"]),
        dict(label="Interventions logged", value=interventions if scored else "—",
             sub="Students with a saved follow-up", icon="clipboard", accent=S.EMERALD, tint=S.TIER_TINT["LOW"]),
    ])


def render_overview(predictor: EarlyWarningPredictor, roster: pd.DataFrame, course: str) -> None:
    scan = st.session_state.get("scan")
    # A fresh join makes saved follow-ups visible without scoring the roster again.
    results = roster if scan is None else ews.merge_interventions(scan["results"])
    view = results if course == ALL_COURSES else results[results[COURSE_COL] == course]
    render_kpis(view, scan is not None, predictor.threshold)
    if scan is None or view.empty:
        with ui.card("overview-empty"):
            if view.empty:
                ui.empty_state("No students in this scope", "Sync again when the LMS has student records.")
            else:
                ui.empty_state("Ready for the first scan", "Use the sidebar to sync the LMS and build the advising queue.")
        return

    courses, distribution = st.columns([3, 2])
    with courses, ui.card("course-risk", "Course-Wise Risk", "Students by course and risk tier"):
        ui.plot(ui.course_risk_chart(view), "course_risk")
    with distribution, ui.card("risk-distribution", "Risk Distribution", "Share of students in each tier"):
        ui.plot(ui.risk_donut(view), "risk_distribution")

    with ui.card("queue", "Prioritized At-Risk Queue", "Highest fail score first. Select a row to open its dossier below."):
        tier_filter, student_search, status_filter = st.columns(3)
        tiers = tier_filter.segmented_control(
            "Risk tiers", RISK_TIERS, selection_mode="multi", default=list(ui.FLAGGED_TIERS),
            format_func=ui.tier_title, key="queue_tiers",
        )
        query = student_search.text_input(
            "Search Student ID", type="search", placeholder="e.g. S0445", live=True, key="queue_search",
        ).strip()
        followup = status_filter.selectbox(
            "Follow-up status", [ALL_STATUSES, ui.NO_ACTION, *INTERVENTION_STATUSES], key="queue_status",
        )
        included = tiers or RISK_TIERS
        queue = view[view["risk_tier"].isin(included)]
        if query:
            queue = queue[queue[STUDENT_ID_COL].str.contains(query, case=False, regex=False, na=False)]
        if followup != ALL_STATUSES:
            current = queue["intervention_status"].map(lambda s: to_python_scalar(s) or ui.NO_ACTION)
            queue = queue[current == followup]
        if queue.empty:
            st.info("No students match the current queue filters.")
            return
        st.download_button(
            "Download Advisor Action List (CSV)", action_list_csv(queue), mime="text/csv",
            file_name=f"ssa_action_list_{datetime.now(timezone.utc):%Y%m%d}.csv",
            icon=":material/download:", key="queue_export",
        )
        # Table selections use row positions. Reset them when the underlying queue changes.
        table_key = f"queue_{scan['revision']}_{course}_{'_'.join(included)}_{query.casefold()}_{followup}"
        selected = ui.risk_table(queue, key=table_key, selectable=True)
    row = selected or queue.iloc[0].to_dict()
    render_dossier(predictor, row, results[results[COURSE_COL] == row[COURSE_COL]])


def render_dossier(predictor: EarlyWarningPredictor, row: dict, cohort: pd.DataFrame) -> None:
    sid, course = row[STUDENT_ID_COL], row[COURSE_COL]
    enrollment = (sid, course)
    form_id = json.dumps(enrollment)
    reasons = explain(predictor, row)
    with ui.card("student-dossier", "Student Dossier"):
        ui.student_header(row)
        ui.profile_cards(row, cohort)
        st.markdown("**Top risk contributors (SHAP)**")
        if reasons:
            ui.plot(ui.shap_chart(reasons), "dossier_shap")
        else:
            st.caption("No individual risk contributors are available for this score.")
        ui.next_step_callout(reasons)

    outreach, follow_up = st.columns(2, gap="large")
    with outreach, ui.card("outreach", "1-Click Outreach Message"):
        if st.button("Generate outreach message", icon=":material/edit_note:"):
            st.session_state["outreach_student"] = enrollment
        if st.session_state.get("outreach_student") == enrollment:
            drafts = ui.draft_outreach(row, reasons)
            st.caption("Personalize the bracketed fields before sending.")
            email, whatsapp = st.tabs(["Email", "WhatsApp"])
            email.code(drafts["email"], language=None, wrap_lines=True)
            whatsapp.code(drafts["whatsapp"], language=None, wrap_lines=True)

    current_status = to_python_scalar(row.get("intervention_status"))
    current_notes = to_python_scalar(row.get("intervention_notes")) or ""
    with follow_up, ui.card("follow-up", "Advisor Follow-Up"):
        flash = st.session_state.pop("flash", None)
        if flash:
            st.success(flash, icon=":material/check_circle:")
        with st.form(key=f"iv_form_{form_id}"):
            status = st.selectbox(
                "Follow-up status", INTERVENTION_STATUSES,
                index=INTERVENTION_STATUSES.index(current_status) if current_status in INTERVENTION_STATUSES else 0,
                key=f"iv_status_{form_id}",
            )
            notes = st.text_area(
                "Advisor notes", value=current_notes, max_chars=lms_db.MAX_NOTES_CHARS,
                placeholder="e.g. Offered a tutoring session on Tuesday",
                key=f"iv_notes_{form_id}",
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
                st.session_state["flash"] = f"Saved follow-up for {sid} ({course}) as {status}."
                st.rerun()


def what_if_input(col: str, label: str, baseline: dict, lms: pd.DataFrame, prefix: str, defaults: dict):
    current = baseline[col]
    observed = lms[col].dropna()
    # The minimum range leaves room for a scenario even if no logins were recorded.
    if col in RANGE_0_100_COLS:
        upper = 100.0
        step = 1.0
    else:
        highest = float(observed.max()) if not observed.empty else 0.0
        upper = float(max(20, math.ceil(highest), math.ceil(current or 0)))
        step = 0.5
    key = f"{prefix}{col}"
    defaults[key] = current
    if current is None:
        defaults[key + "_on"] = False
        enabled = st.checkbox(f"Add {label} (not recorded yet)", key=key + "_on")
        # Suggest the cohort median only after the advisor opts in to a hypothetical value.
        if not enabled:
            st.session_state[key] = None
        elif st.session_state.get(key) is None:
            st.session_state[key] = round(float(observed.median()), 1) if not observed.empty else 0.0
    else:
        enabled = True
        st.session_state.setdefault(key, current)
    value = st.number_input(
        label, min_value=0.0, max_value=upper, step=step, format="%.1f",
        value=None, placeholder="Not recorded", key=key, disabled=not enabled, required=enabled,
    )
    return value if enabled else None


def describe_changes(baseline: dict, scenario: dict) -> list[str]:
    changes = []
    for col, label in ui.FEATURE_LABELS.items():
        before, after = baseline[col], scenario[col]
        if before != after:
            changes.append(f"{label} {ui.fmt_feature(col, before)} → {ui.fmt_feature(col, after)}")
    return changes


def render_what_if_tab(predictor: EarlyWarningPredictor) -> None:
    st.subheader("What-If Simulator")
    scan = st.session_state.get("scan")
    if scan is None:
        ui.empty_state("Run an LMS scan", "Sync the LMS to simulate changes for a flagged student.")
        return
    results = scan["results"]
    flagged = results[results["risk_tier"].isin(ui.FLAGGED_TIERS)]
    if flagged.empty:
        ui.empty_state("No flagged students", "The latest scan found no high- or medium-risk students.")
        return
    rows = {(r[STUDENT_ID_COL], r[COURSE_COL]): r for r in flagged.to_dict(orient="records")}
    selected = st.selectbox(
        "Flagged student", list(rows), format_func=lambda k: ui.student_label(rows[k]), key="wi_student"
    )
    if selected is None:
        return

    baseline = feature_record(rows[selected])
    scenario = baseline.copy()
    prefix = f"wi_{selected[0]}_{selected[1]}_"
    defaults = {}
    lms = lms_snapshot()
    levers, result = st.columns([2, 3], gap="large")
    with levers, ui.card("sim-inputs", "Scenario inputs"):
        for col, label in ui.FEATURE_LABELS.items():
            scenario[col] = what_if_input(col, label, baseline, lms, prefix, defaults)
        st.button(
            "Reset to current values", icon=":material/restart_alt:",
            on_click=st.session_state.update, args=(defaults,),
        )

    # Direct inference keeps hypothetical changes out of the audit log.
    before = predictor.predict_one(baseline)
    after = predictor.predict_one(scenario)
    with result, ui.card("sim-result", "Current and simulated fail probability"):
        ui.probability_compare(before, after)
        # The predictor assigns MEDIUM starting at 65% of its HIGH threshold.
        ui.plot(ui.risk_gauge(after["fail_probability"], before["fail_probability"],
                              predictor.threshold * 0.65, predictor.threshold), "sim_gauge")
        changes = describe_changes(baseline, scenario)
        st.caption(" · ".join(changes) if changes else "Adjust an input to compare the scenario with the LMS record.")
        if after["top_reasons"]:
            st.markdown("**Top reasons in this scenario**")
            ui.plot(ui.shap_chart(after["top_reasons"]), "sim_shap")
        st.caption("Only the simulated score changes. The LMS record and prediction history are preserved.")


def render_upload(predictor: EarlyWarningPredictor) -> None:
    st.caption(
        f"Required CSV columns include {', '.join(ews.SCORING_REQUIRED_COLUMNS)}. "
        f"You may include `{STUDENT_ID_COL}` for identification. The model imputes blank numeric cells."
    )
    template = pd.DataFrame(columns=[STUDENT_ID_COL, *ews.SCORING_REQUIRED_COLUMNS]).to_csv(index=False)
    st.download_button(
        "Download CSV template", template, file_name="section_template.csv", mime="text/csv",
        icon=":material/download:",
    )
    upload = st.file_uploader("Section CSV", type=["csv"], max_upload_size=5, key="batch_upload")
    if upload is None:
        return

    # Score each file once so widget reruns do not duplicate its audit rows.
    cached = st.session_state.get("upload")
    if cached is None or cached["file_id"] != upload.file_id:
        cached = {"file_id": upload.file_id, "name": upload.name}
        try:
            upload.seek(0)
            raw = pd.read_csv(upload)
            with st.spinner("Scoring section roster..."):
                cached["scored"] = ews.score_uploaded_batch(predictor, raw)
        except ValueError as exc:
            cached["error"] = str(exc)
        except Exception:
            logger.exception("Dashboard batch scoring failed for %s", upload.name)
            cached["error"] = "Roster scoring failed. See logs/app.log for details."
        st.session_state["upload"] = cached

    if "error" in cached:
        st.error(f"Could not score {cached['name']}. {cached['error']}", icon=":material/error:")
        return
    scored = cached["scored"]
    n_high = int((scored["risk_tier"] == "HIGH").sum())
    n_medium = int((scored["risk_tier"] == "MEDIUM").sum())
    st.write(f"{len(scored):,} students scored · {n_high:,} high risk · {n_medium:,} medium risk")
    ui.risk_table(scored, key="batch_roster", follow_up=False)
    export = scored.copy()
    export["top_reasons"] = export["top_reasons"].map(
        lambda rs: "; ".join(r["label"] for r in rs) if isinstance(rs, list) else ""
    )
    st.download_button(
        "Download scored CSV", export.to_csv(index=False), mime="text/csv",
        file_name=f"scored_{Path(cached['name']).stem}.csv", icon=":material/download:",
    )


def render_model_card(predictor: EarlyWarningPredictor) -> None:
    metrics, metadata = read_json(METRICS_PATH), read_json(METADATA_PATH) or {}
    if not metrics or "holdout_2024" not in metrics:
        st.warning(f"No holdout metrics found at {METRICS_PATH}. Train the model to create them.")
        return
    trained = str(metadata.get("trained_at_utc", ""))[:10] or "unknown date"
    holdout_years = ", ".join(map(str, TEST_COHORTS))
    st.caption(
        f"{predictor.model_name} · trained {trained} using {metadata.get('train_rows', '?')} rows "
        f"from {min(TRAIN_COHORTS)}–{max(TRAIN_COHORTS)} · evaluated on "
        f"{metadata.get('test_rows', '?')} holdout rows from {holdout_years} · "
        f"flag threshold {predictor.threshold:.0%}"
    )
    holdout = metrics["holdout_2024"]
    ui.kpi_cards([
        {"label": label, "value": format(holdout[key], fmt), "accent": S.ROYAL}
        for label, key, fmt in [
            ("ROC-AUC", "roc_auc", ".3f"), ("PR-AUC", "pr_auc", ".3f"), ("Recall", "recall", ".1%"),
            ("Precision", "precision", ".1%"), ("F2", "f2", ".3f"),
        ]
    ], compact=True)

    (tn, fp), (fn, tp) = holdout["confusion_matrix"]
    st.write(
        f"Of the {tp + fn} students who failed in the {holdout_years} holdout, the model flagged {tp} "
        f"before finals and missed {fn}. It also flagged {fp} of the {tn + fp} students who passed."
    )
    cv = pd.DataFrame(metrics.get("cross_validation", {})).T
    if not cv.empty:
        cv.index.name = "Model"
        cv = cv.rename(columns={
            "cv_roc_auc": "CV ROC-AUC", "cv_pr_auc": "CV PR-AUC",
            "cv_f2": "CV F2", "cv_threshold": "Tuned threshold",
        })
        cv.insert(0, "Selected", cv.index == metrics.get("model_name"))
        st.markdown("**Cross-validation benchmark**")
        st.caption(f"Five folds grouped by student across the {min(TRAIN_COHORTS)}–{max(TRAIN_COHORTS)} cohorts.")
        st.dataframe(cv.style.format(precision=3), column_config={"Selected": st.column_config.CheckboxColumn()})


def render_audit_log() -> None:
    limit_col, refresh_col = st.columns([1, 4], vertical_alignment="bottom")
    limit = limit_col.selectbox(
        "Most recent predictions", [500, 1000, 2500, 5000], index=1, key="audit_limit",
        help="A full LMS scan writes one row per student.",
    )
    refresh_col.button("Refresh", icon=":material/refresh:")
    logs = lms_db.get_recent_audit_logs(limit)
    if logs.empty:
        ui.empty_state("No predictions logged", "Run an LMS scan or upload a roster to see the scoring history.")
        return
    logs = logs.sort_values(["predicted_at_utc", "fail_probability"], ascending=[False, False])
    ui.kpi_cards([
        {"label": "Evaluations shown", "value": f"{len(logs):,}", "accent": S.ROYAL},
        {"label": "Flagged high risk", "value": f"{logs['is_at_risk'].mean():.1%}", "accent": S.CRIMSON},
        {"label": "Mean fail probability", "value": f"{logs['fail_probability'].mean():.1%}", "accent": S.AMBER},
    ], compact=True)
    ui.plot(ui.audit_chart(logs), "audit_history")
    display = pd.DataFrame({
        "Logged at (UTC)": logs["predicted_at_utc"].str.replace("T", " ").str[:19],
        "Student": logs[STUDENT_ID_COL].fillna("—"),
        "Course": logs[COURSE_COL].fillna("—"),
        "Risk": logs["risk_tier"].map(ui.tier_title),
        "Fail probability": logs["fail_probability"] * 100,
        "Top risk reason": logs["top_reasons_json"].map(
            lambda s: next((r["label"] for r in json.loads(s)), "—")
        ),
    })
    st.dataframe(
        display, hide_index=True, height=360,
        column_config={
            "Fail probability": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.2f%%"),
        },
    )


def render_governance(predictor: EarlyWarningPredictor) -> None:
    st.subheader("Batch Roster & Model Governance")
    with ui.card("upload", "Score a section roster"):
        render_upload(predictor)
    with ui.card("model", "Model performance"):
        render_model_card(predictor)
    with ui.card("audit", "Prediction audit log"):
        render_audit_log()


def main() -> None:
    S.inject_global_css()
    try:
        predictor = get_predictor()
    except Exception:
        logger.exception("Dashboard could not load model artifacts")
        st.error("The model could not be loaded. Train it with `python -m src.models.train`, then reload.")
        st.stop()
    try:
        storage_warning = bootstrap_storage()
    except Exception:
        logger.exception("Dashboard could not open the LMS database")
        st.error("The LMS database could not be opened. Check that data/processed/ is writable, then reload.")
        st.stop()

    overview, simulator, governance = (
        "LMS Overview & At-Risk Queue", "What-If Simulator", "Batch Roster & Model Governance"
    )
    with st.sidebar:
        ui.sidebar_brand()
        ui.sidebar_label("Workspace")
        page = st.radio("Workspace", [overview, simulator, governance], label_visibility="collapsed", key="workspace")
        ui.sidebar_label("LMS sync")
        if st.button("Sync Latest LMS Data & Run Early Warning Scan", type="primary", icon=":material/sync:"):
            run_scan(predictor)
        scan = st.session_state.get("scan")
        last_sync = scan["at"] if scan is not None else None
        ui.sidebar_status(predictor.model_name, predictor.threshold, last_sync, len(scan["results"]) if scan else 0)
        course = ALL_COURSES
        if page == overview:
            roster = scan["results"] if scan is not None else lms_snapshot()
            courses = sorted(roster[COURSE_COL].dropna().unique())
            course = st.selectbox("Course", [ALL_COURSES, *courses], key="queue_course")

    ui.hero(predictor.model_name, predictor.threshold, last_sync, course)
    if storage_warning:
        st.warning(storage_warning)
    if page == overview:
        render_overview(predictor, roster, course)
    elif page == simulator:
        render_what_if_tab(predictor)
    else:
        render_governance(predictor)


main()
