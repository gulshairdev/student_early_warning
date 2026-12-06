"""Headless smoke tests for the SSA portal (dashboard/app.py) via Streamlit AppTest.

Each test points the SQLite layer at its own temp file, so scans, audit rows and
saved follow-ups never touch data/processed/university_lms.db.
"""
import html
import io
import json
import math
import re

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard.components import course_risk_chart, risk_donut
from src.config import COURSE_COL, DATA_PROCESSED_DIR, ROOT_DIR, STUDENT_ID_COL
from src.data import lms_db

APP_PATH = ROOT_DIR / "dashboard" / "app.py"
OVERVIEW, SIMULATOR, GOVERNANCE = (
    "LMS Overview & At-Risk Queue", "What-If Simulator", "Batch Roster & Model Governance"
)

pytestmark = pytest.mark.skipif(
    not (DATA_PROCESSED_DIR / lms_db.SEED_CSV_NAME).exists(),
    reason="Processed splits not found; run `python -m src.data.split` first",
)


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(lms_db, "LMS_DB_PATH", tmp_path / "university_lms.db")
    # Cached resources outlive a script run; clear them so the app bootstraps this test's DB.
    st.cache_data.clear()
    st.cache_resource.clear()
    yield AppTest.from_file(str(APP_PATH), default_timeout=120)
    st.cache_data.clear()
    st.cache_resource.clear()


def assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def page_html(at: AppTest) -> str:
    return "\n".join(h.value for h in at.get("html"))


def kpis(at: AppTest) -> dict[str, str]:
    pairs = re.findall(r'ssa-kpi-label">([^<]+)</span>.*?ssa-kpi-value">([^<]+)<', page_html(at))
    return {html.unescape(k): html.unescape(v) for k, v in pairs}


def scan(at: AppTest):
    next(b for b in at.sidebar.button if b.label.startswith("Sync Latest LMS Data")).click().run()
    assert_clean(at)
    return at.session_state["scan"]["results"]


def test_boot_scan_renders_kpis_queue_and_dossier(app):
    at = app.run()
    assert_clean(at)
    assert "Student Early Warning" in page_html(at)
    assert "Ready for the first scan" in page_html(at)
    assert kpis(at)["High risk"] == "—"  # nothing scored yet

    results = scan(at)
    tiers = results["risk_tier"].value_counts()
    assert kpis(at) == {
        "Total students": f"{len(results):,}",
        "High risk": str(tiers.get("HIGH", 0)),
        "Medium risk": str(tiers.get("MEDIUM", 0)),
        "Interventions logged": "0",
    }
    assert len(at.get("plotly_chart")) == 3  # course risk, distribution, dossier SHAP

    queue = at.dataframe[0].value  # default filter: high and medium risk
    assert len(queue) == tiers.get("HIGH", 0) + tiers.get("MEDIUM", 0)
    assert queue["Fail score"].is_monotonic_decreasing
    top = results.iloc[0]
    sid, course = top[STUDENT_ID_COL], top[COURSE_COL]
    assert f"{sid} · {course}" in page_html(at)  # dossier opens on the riskiest student

    next(b for b in at.button if b.label == "Generate outreach message").click().run()
    assert_clean(at)
    assert [t.label for t in at.tabs] == ["Email", "WhatsApp"]
    email = at.code[0].value
    assert email.startswith(f"Subject: Checking in about {course}") and sid in email
    assert "risk" not in email.lower()  # drafts never label the student

    form_id = json.dumps([sid, course])
    at.selectbox(key=f"iv_status_{form_id}").set_value("Contacted")
    at.text_area(key=f"iv_notes_{form_id}").input("Called the student")
    next(b for b in at.button if b.label == "Save follow-up").click().run()
    assert_clean(at)
    assert kpis(at)["Interventions logged"] == "1"

    # Every write landed in the temp DB.
    assert len(lms_db.get_recent_audit_logs(10_000)) == len(results)
    saved = lms_db.get_interventions().iloc[0]
    assert (saved[STUDENT_ID_COL], saved["status"], saved["notes"]) == (sid, "Contacted", "Called the student")


def test_views_switch_cleanly(app):
    at = app.run()
    results = scan(at)
    workspace = at.sidebar.radio(key="workspace")

    workspace.set_value(SIMULATOR).run()
    assert_clean(at)
    assert [s.value for s in at.subheader] == [SIMULATOR]
    assert len(at.get("plotly_chart")) >= 1  # probability gauge

    at.sidebar.radio(key="workspace").set_value(GOVERNANCE).run()
    assert_clean(at)
    assert [s.value for s in at.subheader] == [GOVERNANCE]
    assert {"ROC-AUC", "Recall", "Evaluations shown"} <= kpis(at).keys()
    assert len(at.dataframe[-1].value) == min(len(results), 1000)  # audit log, default limit

    at.sidebar.radio(key="workspace").set_value(OVERVIEW).run()
    assert_clean(at)
    assert not at.subheader
    assert len(at.dataframe) == 1 and "Student Dossier" in page_html(at)


def test_queue_search_filters_students_and_updates_dossier(app):
    at = app.run()
    scan(at)
    queue = at.dataframe[0].value
    indicators = kpis(at)
    sid = queue["Student"].iat[-1]
    assert at.text_input(key="queue_search").proto.HasField("live_debounce_ms")
    for query in (sid[:-1], sid):
        at.text_input(key="queue_search").input(f"  {query.lower()}  ").run()
        assert_clean(at)
        expected = queue[queue["Student"].str.contains(query, regex=False)]
        actual = at.dataframe[0].value
        assert actual[["Student", "Course"]].equals(expected[["Student", "Course"]].reset_index(drop=True))
        assert f"{expected.iloc[0]['Student']} · {expected.iloc[0]['Course']}" in page_html(at)
        assert kpis(at) == indicators

    at.text_input(key="queue_search").input(".*").run()  # search terms are literal
    assert_clean(at)
    assert not at.dataframe
    assert "No students match" in at.info[0].value
    assert "Student Dossier" not in page_html(at)

    at.text_input(key="queue_search").input("").run()
    assert_clean(at)
    assert at.dataframe[0].value["Student"].equals(queue["Student"])


def test_simulator_numeric_inputs_and_reset(app):
    at = app.run()
    results = scan(at)
    flagged = results[results["risk_tier"].isin(("HIGH", "MEDIUM"))]
    student = flagged[flagged["quiz1"].isna()].iloc[0]
    at.sidebar.radio(key="workspace").set_value(SIMULATOR).run()
    at.selectbox(key="wi_student").set_value((student[STUDENT_ID_COL], student[COURSE_COL])).run()
    assert_clean(at)

    fields = {"Attendance": "attendance_pre", "Quiz 1": "quiz1", "Quiz 2": "quiz2",
              "Assignment 1": "assignment1", "LMS logins": "lms_logins"}
    baseline = {label: None if pd.isna(student[col]) else student[col] for label, col in fields.items()}
    assert not at.slider
    assert {box.label: box.value for box in at.number_input} == baseline
    max_logins = max(20, math.ceil(results["lms_logins"].max()))
    for box in at.number_input:
        assert box.min == 0.0 and box.format == "%.1f"
        assert box.step == (0.5 if box.label == "LMS logins" else 1.0)
        assert box.max == (max_logins if box.label == "LMS logins" else 100.0)
        assert box.disabled == (baseline[box.label] is None)

    assert "Add Quiz 1 (not recorded yet)" in [check.label for check in at.checkbox]
    for check in at.checkbox:
        check.check()
    at.run()
    assert_clean(at)
    edits = {label: 87.3 for label in fields}
    edits["LMS logins"] = 10.5
    for box in at.number_input:
        assert not box.disabled
        box.set_value(edits[box.label])
    at.run()
    assert_clean(at)
    assert {box.label: box.value for box in at.number_input} == edits
    gauge = json.loads(at.get("plotly_chart")[0].proto.spec)["data"][0]
    assert gauge["value"] != gauge["delta"]["reference"]

    next(b for b in at.button if b.label == "Reset to current values").click().run()
    assert_clean(at)
    assert {box.label: box.value for box in at.number_input} == baseline
    assert all(not check.value for check in at.checkbox)
    assert all(box.disabled == (baseline[box.label] is None) for box in at.number_input)
    gauge = json.loads(at.get("plotly_chart")[0].proto.spec)["data"][0]
    assert gauge["value"] == gauge["delta"]["reference"]
    assert len(lms_db.get_recent_audit_logs(10_000)) == len(results)


def test_course_chart_matches_donut_order_and_hides_small_counts():
    cohort = pd.DataFrame({COURSE_COL: ["CS-101"] * 7, "risk_tier": ["MEDIUM"] * 3 + ["HIGH"] * 4})
    bars = course_risk_chart(cohort)
    tiers = [trace.name for trace in bars.data]
    assert tiers == list(risk_donut(cohort).data[0].labels) == ["High risk", "Medium risk", "Low risk"]
    assert bars.layout.legend.traceorder == "normal"
    assert [list(trace.y) for trace in bars.data] == [[4], [3], [0]]
    assert [list(trace.text) for trace in bars.data] == [["4"], [""], [""]]

EXPORT_LABEL = "Download Advisor Action List (CSV)"


def test_followup_filter_and_action_list_download(app):
    at = app.run()
    scan(at)
    queue = at.dataframe[0].value
    first, second = queue.iloc[0], queue.iloc[1]
    # Seed two saved follow-ups, then re-render so the queue picks them up.
    lms_db.upsert_intervention(first["Student"], first["Course"], "Contacted", "")
    lms_db.upsert_intervention(second["Student"], second["Course"], "Resolved", "")
    at.run()
    assert_clean(at)

    box = at.selectbox(key="queue_status")
    assert box.options == ["All", "No action yet", "Pending", "Contacted", "Meeting Scheduled", "Resolved"]
    assert len(at.dataframe[0].value) == len(queue)

    box.set_value("Contacted").run()
    assert_clean(at)
    filtered = at.dataframe[0].value
    assert list(filtered["Student"]) == [first["Student"]]
    assert list(filtered["Follow-up"]) == [["Contacted"]]

    at.selectbox(key="queue_status").set_value("No action yet").run()
    assert_clean(at)
    assert len(at.dataframe[0].value) == len(queue) - 2

    at.selectbox(key="queue_status").set_value("Pending").run()
    assert_clean(at)
    assert not at.dataframe
    assert "No students match" in at.info[0].value
    assert not [d for d in at.get("download_button") if d.label == EXPORT_LABEL]

    at.selectbox(key="queue_status").set_value("All").run()
    assert_clean(at)
    assert len([d for d in at.get("download_button") if d.label == EXPORT_LABEL]) == 1


def test_action_list_csv_content(app, monkeypatch):
    sent = {}
    real = st.download_button

    def capture(label, data=None, *args, **kwargs):
        if label == EXPORT_LABEL:
            sent.update(data=data, file_name=kwargs.get("file_name"))
        return real(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    at = app.run()
    scan(at)
    target = at.dataframe[0].value.iloc[0]
    lms_db.upsert_intervention(target["Student"], target["Course"], "Meeting Scheduled", "")
    at.run()
    at.selectbox(key="queue_status").set_value("Meeting Scheduled").run()
    assert_clean(at)

    exported = pd.read_csv(io.StringIO(sent["data"]))
    assert list(exported.columns) == [
        "student_id", "course", "risk_tier", "fail_probability", "top_reason", "attendance_pre",
        "quiz1", "quiz2", "assignment1", "lms_logins", "followup_status",
    ]
    assert len(exported) == 1
    assert exported.iloc[0][["student_id", "course", "followup_status"]].tolist() == [
        target["Student"], target["Course"], "Meeting Scheduled"
    ]
    assert re.fullmatch(r"ssa_action_list_\d{8}\.csv", sent["file_name"])


def test_next_step_and_delta_pill():
    from dashboard.components import delta_pill, next_step_text

    assert next_step_text([{"feature": "attendance_pre", "direction": "increases_risk"}]).startswith("Attendance")
    assert next_step_text([{"feature": "quiz1_missing", "direction": "decreases_risk"},
                           {"feature": "lms_logins", "direction": "increases_risk"}]).startswith("LMS")
    assert "-54.2% risk reduction" in delta_pill(0.8, 0.258)
    assert "+12.0% risk increase" in delta_pill(0.3, 0.42)
    assert "No change" in delta_pill(0.3, 0.3)
