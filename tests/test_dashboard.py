"""Headless smoke tests for the SSA portal (dashboard/app.py) via Streamlit AppTest.

Each test points the SQLite layer at its own temp file, so scans, audit rows and
saved follow-ups never touch data/processed/university_lms.db.
"""
import html
import json
import re

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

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
    assert [s.label for s in at.slider][0] == "Attendance"
    assert len(at.get("plotly_chart")) >= 1  # probability gauge
    at.slider[0].set_value(100.0).run()
    assert_clean(at)
    assert any(c.value.startswith("Attendance ") and "→ 100%" in c.value for c in at.caption)

    at.sidebar.radio(key="workspace").set_value(GOVERNANCE).run()
    assert_clean(at)
    assert [s.value for s in at.subheader] == [GOVERNANCE]
    assert {"ROC-AUC", "Recall", "Evaluations shown"} <= kpis(at).keys()
    assert len(at.dataframe[-1].value) == min(len(results), 1000)  # audit log, default limit

    at.sidebar.radio(key="workspace").set_value(OVERVIEW).run()
    assert_clean(at)
    assert not at.subheader
    assert len(at.dataframe) == 1 and "Student Dossier" in page_html(at)
