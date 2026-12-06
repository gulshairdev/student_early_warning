"""View building blocks for the SSA portal.

HTML cards, Plotly figures, the risk table and the outreach drafter. Everything
here takes plain data (DataFrames, dicts, numbers) and never touches the model
or the database, so views stay thin and these pieces stay easy to reason about.
"""
import html
from collections.abc import Sequence
from urllib.parse import quote

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import styles as S
from src.config import COURSE_COL, INTERVENTION_STATUSES, RISK_TIERS, STUDENT_ID_COL
from src.data.validate import RANGE_0_100_COLS
from src.utils import to_python_scalar

NO_ACTION = "No action yet"
FLAGGED_TIERS = ("HIGH", "MEDIUM")

# The features an advisor can help a student change before finals.
FEATURE_LABELS = {
    "attendance_pre": "Attendance",
    "quiz1": "Quiz 1",
    "quiz2": "Quiz 2",
    "assignment1": "Assignment 1",
    "lms_logins": "LMS logins",
}
PROFILE_LABELS = {**FEATURE_LABELS, "attendance_pre": "Attendance %", "lms_logins": "Weekly LMS logins"}
FEATURE_UNITS = {"attendance_pre": "%"}

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


# ------------------------------------------------------------------ formatting

def esc(value) -> str:
    return html.escape(str(value), quote=True)


def pct2(p: float) -> str:
    return f"{p * 100:.2f}%"


def tier_title(tier: str) -> str:
    return f"{tier.title()} risk"


def fmt_feature(col: str, value) -> str:
    value = to_python_scalar(value)
    if value is None:
        return "Not recorded"
    return f"{round(float(value), 1):g}{FEATURE_UNITS.get(col, '')}"


def student_label(row: dict) -> str:
    return f"{row[STUDENT_ID_COL]} · {row[COURSE_COL]} · {pct2(row['fail_probability'])} {row['risk_tier'].title()}"


# ------------------------------------------------------------------ icons
# Lucide icon geometry (ISC licence), drawn at one stroke weight.
_ICONS = {
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
             '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
             '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "eye": '<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>',
    "clipboard": '<rect width="8" height="4" x="8" y="2" rx="1" ry="1"/>'
                 '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/>'
                 '<path d="m9 14 2 2 4-4"/>',
    "cap": '<path d="M22 10 12 5 2 10l10 5 10-5Z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/><path d="M22 10v6"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "arrow": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
}


# st.html sanitizes with DOMPurify's HTML-only profile, which strips inline <svg>.
# Each icon is therefore a data-URI CSS mask painted with currentColor.
_ICON_URIS = {
    name: "data:image/svg+xml," + quote(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>',
        safe="",
    )
    for name, paths in _ICONS.items()
}


def icon(name: str, size: int = 18) -> str:
    return (
        f'<span class="ssa-icon" aria-hidden="true" '
        f"style=\"--icon:url('{_ICON_URIS[name]}');width:{size}px;height:{size}px\"></span>"
    )


# ------------------------------------------------------------------ cards & chrome

def card(key: str, title: str | None = None, subtitle: str | None = None):
    """A white elevated card (styled through its `st-key-card-*` class)."""
    container = st.container(key=f"card-{key}")
    if title:
        sub = f'<p class="ssa-card-sub">{esc(subtitle)}</p>' if subtitle else ""
        container.html(f'<div class="ssa-card-head"><div><p class="ssa-card-title">{esc(title)}</p>{sub}</div></div>')
    return container


def badge(text: str, tier: str | None = None) -> str:
    kind = {"HIGH": "is-high", "MEDIUM": "is-medium", "LOW": "is-low"}.get(tier or "", "is-neutral")
    return f'<span class="ssa-badge {kind}">{esc(text)}</span>'


def status_badge(status: str | None) -> str:
    status = status or NO_ACTION
    color = S.STATUS_COLORS.get(status, "#94A3B8")
    return (
        f'<span class="ssa-badge" style="background:{color}1F;color:#1E293B">'
        f'<span class="ssa-dot" style="background:{color}"></span>{esc(status)}</span>'
    )


def hero(model_name: str, threshold: float, last_sync: str | None, scope: str) -> None:
    if last_sync:
        sync = f'<span class="ssa-chip"><span class="ssa-dot"></span>Last LMS sync <b>{esc(last_sync)} UTC</b></span>'
    else:
        sync = '<span class="ssa-chip"><span class="ssa-dot is-idle"></span>Not synced this session</span>'
    st.html(
        '<div class="ssa-hero">'
        "<h1>University SSA — Student Early Warning &amp; Advising Portal</h1>"
        "<p>Pre-finals risk screening for Student Success advisors. Scores use only what the LMS knows "
        "before the final exam: entry test, attendance, quizzes, the first assignment and LMS activity.</p>"
        '<div class="ssa-hero-meta">'
        f'<span class="ssa-chip"><span class="ssa-dot"></span>Active model <b>{esc(model_name)}</b></span>'
        f'<span class="ssa-chip">Flag threshold <b>{threshold:.0%}</b></span>'
        f'<span class="ssa-chip">Scope <b>{esc(scope)}</b></span>'
        f"{sync}</div></div>"
    )


def sidebar_brand() -> None:
    st.html(
        '<div class="ssa-brand">'
        f'<div class="ssa-brand-mark">{icon("cap", 22)}</div>'
        '<div><div class="ssa-brand-name">SSA Advising Portal</div>'
        '<div class="ssa-brand-sub">Academic Early Warning System</div></div></div>'
    )


def sidebar_label(text: str) -> None:
    st.html(f'<div class="ssa-side-label">{esc(text)}</div>')


def sidebar_status(model_name: str, threshold: float, last_sync: str | None, students: int) -> None:
    rows = [
        ("Active model", model_name),
        ("Optimal threshold", f"{threshold:.0%}"),
        ("Last scan", f"{last_sync} UTC" if last_sync else "Not yet run"),
        ("Students scored", f"{students:,}" if students else "—"),
    ]
    # <wbr> lets identifiers such as logistic_regression wrap at the underscore.
    items = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v).replace('_', '_<wbr>')}</dd>" for k, v in rows)
    st.html(f'<div class="ssa-status"><dl>{items}</dl></div>')


def kpi_cards(items: Sequence[dict], compact: bool = False) -> None:
    """items: label, value, sub, accent, tint and optional icon."""
    cells = []
    for item in items:
        icon_html = f'<span class="ssa-kpi-icon">{icon(item["icon"])}</span>' if item.get("icon") else ""
        cells.append(
            f'<div class="ssa-kpi{" is-compact" if compact else ""}" '
            f'style="--accent:{item["accent"]};--tint:{item.get("tint", "#EFF6FF")}">'
            f'<div class="ssa-kpi-head"><span class="ssa-kpi-label">{esc(item["label"])}</span>{icon_html}</div>'
            f'<div class="ssa-kpi-value">{esc(item["value"])}</div>'
            f'<div class="ssa-kpi-sub">{esc(item.get("sub", ""))}</div></div>'
        )
    st.html(f'<div class="ssa-kpis{" is-compact" if compact else ""}">{"".join(cells)}</div>')


def empty_state(title: str, body: str) -> None:
    st.html(f'<div class="ssa-empty"><h3>{esc(title)}</h3><p>{esc(body)}</p></div>')


def student_header(row: dict) -> None:
    tier = row["risk_tier"]
    st.html(
        f'<p class="ssa-student-id">{esc(row[STUDENT_ID_COL])} · {esc(row[COURSE_COL])}</p>'
        f'<div class="ssa-row" style="margin-top:0.45rem">{badge(tier_title(tier), tier)}'
        f'{badge(pct2(row["fail_probability"]) + " fail score")}'
        f'{status_badge(to_python_scalar(row.get("intervention_status")))}</div>'
    )


def profile_cards(row: dict, cohort: pd.DataFrame) -> None:
    """Mini-cards for the advisor-actionable features, each against the cohort median."""
    cells = []
    for col, label in PROFILE_LABELS.items():
        value = to_python_scalar(row.get(col))
        median = float(cohort[col].median()) if col in cohort and cohort[col].notna().any() else None
        scale = 100.0 if col in RANGE_0_100_COLS else max(float(cohort[col].max() or 1), 1.0)
        if value is None:
            body = '<div class="ssa-mini-value is-missing">Not recorded</div><div class="ssa-track"></div>'
        else:
            fill = S.EMERALD if median is None or value >= median else S.AMBER
            width = max(0.0, min(100.0, value / scale * 100))
            body = (
                f'<div class="ssa-mini-value">{esc(fmt_feature(col, value))}</div>'
                f'<div class="ssa-track"><span style="width:{width:.1f}%;--fill:{fill}"></span></div>'
            )
        sub = f"Cohort median {fmt_feature(col, median)}" if median is not None else ""
        cells.append(
            f'<div class="ssa-mini"><div class="ssa-mini-label">{esc(label)}</div>{body}'
            f'<div class="ssa-mini-sub">{esc(sub)}</div></div>'
        )
    st.html(f'<div class="ssa-profile">{"".join(cells)}</div>')


def delta_pill(before_p: float, after_p: float) -> str:
    """Pill showing the change in fail score, in percentage points."""
    delta = (after_p - before_p) * 100
    if abs(delta) < 0.05:
        kind, text = "is-flat", "No change"
    elif delta < 0:
        kind, text = "is-down", f"{delta:.1f}% risk reduction"
    else:
        kind, text = "is-up", f"+{delta:.1f}% risk increase"
    return f'<span class="ssa-delta {kind}" title="Change in fail score, percentage points">{esc(text)}</span>'


# Risk-driver feature -> advisor action.
_NEXT_STEPS = {
    "attendance_pre": "Attendance recovery: agree an attendance plan and flag missed classes this week.",
    "attendance_academic_interaction": "Attendance recovery: agree an attendance plan and check coursework load.",
    "quiz1_missing": "Quiz makeup: arrange a makeup slot for the missing Quiz 1.",
    "quiz2_missing": "Quiz makeup: arrange a makeup slot for the missing Quiz 2.",
    "missing_quiz_count": "Quiz makeup: arrange makeup slots for the missing quizzes.",
    "quiz1": "Quiz makeup: offer a Quiz 1 review session or retake.",
    "quiz2": "Quiz makeup: offer a Quiz 2 review session or retake.",
    "quiz_mean": "Quiz makeup: offer review sessions and retakes where allowed.",
    "quiz_trend": "Quiz makeup: review recent quizzes and book a tutoring slot.",
    "assignment1": "Assignment support: review Assignment 1 feedback and plan the next submission.",
    "academic_avg": "Assignment support: review coursework feedback and book tutoring.",
    "lms_logins": "LMS re-engagement: send a nudge and walk through the course page together.",
    "lms_logins_missing": "LMS re-engagement: confirm portal access and send a nudge.",
}
_DEFAULT_NEXT_STEP = "Schedule a short check-in to find out what support would help most."


def next_step_text(reasons: list[dict]) -> str:
    driver = next((r for r in reasons if r.get("direction") == "increases_risk"), reasons[0] if reasons else None)
    return _NEXT_STEPS.get(driver["feature"], _DEFAULT_NEXT_STEP) if driver else _DEFAULT_NEXT_STEP


def next_step_callout(reasons: list[dict]) -> None:
    st.html(
        '<div class="ssa-callout"><span class="ssa-callout-label">Recommended Next Step</span>'
        f"<span>{esc(next_step_text(reasons))}</span></div>"
    )


def probability_compare(before: dict, after: dict) -> None:
    st.html(
        '<div class="ssa-compare">'
        f'<span class="ssa-compare-value is-before">{pct2(before["fail_probability"])}</span>'
        f'<span class="ssa-compare-arrow">{icon("arrow", 22)}</span>'
        f'<span class="ssa-compare-value">{pct2(after["fail_probability"])}</span>'
        f'{delta_pill(before["fail_probability"], after["fail_probability"])}</div>'
        f'<div class="ssa-row">{badge(tier_title(before["risk_tier"]), before["risk_tier"])}'
        f'<span class="ssa-compare-arrow">{icon("arrow", 16)}</span>'
        f'{badge(tier_title(after["risk_tier"]), after["risk_tier"])}</div>'
    )


# ------------------------------------------------------------------ plotly

def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=4, r=4, t=8, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=S.FONT_STACK, size=13, color=S.INK_MUTED),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=S.BORDER, font=dict(family=S.FONT_STACK, color=S.INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text="",
                    font=dict(color=S.INK_MUTED)),
    )
    return fig


def plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, key=key)


def course_risk_chart(results: pd.DataFrame) -> go.Figure:
    counts = (
        results.groupby([COURSE_COL, "risk_tier"]).size().unstack(fill_value=0)
        .reindex(columns=list(RISK_TIERS), fill_value=0)
    )
    counts = counts.sort_values(list(RISK_TIERS), ascending=False)  # most high-risk students first
    fig = go.Figure()
    for tier in RISK_TIERS:
        fig.add_bar(
            x=counts.index, y=counts[tier], name=tier_title(tier), marker_color=S.TIER_CHART[tier],
            text=[str(n) if n >= 4 else "" for n in counts[tier]],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#FFFFFF", size=12),
            hovertemplate=f"<b>%{{x}}</b><br>{tier_title(tier)}: %{{y}} students<extra></extra>",
        )
    fig.update_layout(
        barmode="stack", legend_traceorder="normal", bargap=0.38, uniformtext=dict(minsize=11, mode="hide")
    )
    # automargin keeps tick labels inside the figure; the tight default margins would clip them.
    fig.update_xaxes(showgrid=False, tickfont=dict(color=S.INK, size=13), automargin=True)
    fig.update_yaxes(gridcolor=S.BORDER, zeroline=False, title_text="Students", title_font=dict(size=12),
                     automargin=True)
    return _style(fig, 330)


def risk_donut(results: pd.DataFrame) -> go.Figure:
    counts = results["risk_tier"].value_counts().reindex(list(RISK_TIERS), fill_value=0)
    fig = go.Figure(go.Pie(
        labels=[tier_title(t) for t in counts.index], values=counts.values, hole=0.68, sort=False,
        direction="clockwise", marker=dict(colors=[S.TIER_CHART[t] for t in counts.index],
                                           line=dict(color="#FFFFFF", width=3)),
        textinfo="percent", textposition="inside", textfont=dict(color="#FFFFFF", size=12),
        hovertemplate="%{label}: %{value} students (%{percent})<extra></extra>",
    ))
    fig.add_annotation(
        text=f"<b>{int(counts.sum()):,}</b><br><span style='font-size:13px;color:{S.INK_SUBTLE}'>students</span>",
        showarrow=False, font=dict(size=30, color=S.INK, family=S.FONT_STACK),
    )
    fig.update_layout(uniformtext=dict(minsize=11, mode="hide"),
                      legend=dict(orientation="h", y=-0.08, yanchor="top", x=0.5, xanchor="center"))
    return _style(fig, 330)


def shap_chart(reasons: list[dict]) -> go.Figure:
    ordered = sorted(reasons, key=lambda r: r["impact"])  # largest bar on top
    colors = [S.CRIMSON if r["direction"] == "increases_risk" else S.EMERALD for r in ordered]
    fig = go.Figure(go.Bar(
        x=[r["impact"] for r in ordered], y=[r["label"] for r in ordered], orientation="h",
        marker=dict(color=colors, cornerradius=4), text=[f"{r['impact']:+.2f}" for r in ordered],
        textposition="outside", textfont=dict(color=S.INK, size=12), cliponaxis=False,
        hovertemplate="%{y}<br>SHAP impact %{x:+.3f}<extra></extra>",
    ))
    span = max((abs(r["impact"]) for r in reasons), default=1.0)
    fig.update_xaxes(gridcolor=S.BORDER, zeroline=True, zerolinecolor="#94A3B8",
                     range=[min(0, min(r["impact"] for r in reasons)) * 1.25 - 0.05, span * 1.25],
                     title_text="Contribution to risk (log-odds); red raises risk, green lowers it",
                     title_font=dict(size=12), automargin=True)
    fig.update_yaxes(automargin=True, tickfont=dict(color=S.INK, size=13))
    fig.update_layout(showlegend=False, bargap=0.35)
    return _style(fig, 70 + 46 * len(ordered))


def risk_gauge(after_p: float, before_p: float, medium_floor: float, threshold: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=after_p * 100,
        number=dict(suffix="%", valueformat=".2f", font=dict(size=38, color=S.INK, family=S.FONT_STACK)),
        delta=dict(reference=before_p * 100, valueformat=".2f", suffix=" pts", position="bottom",
                   increasing=dict(color=S.CRIMSON), decreasing=dict(color=S.EMERALD)),
        gauge=dict(
            axis=dict(range=[0, 100], ticksuffix="%", dtick=25, tickcolor=S.BORDER,
                      tickfont=dict(color=S.INK_SUBTLE, size=11)),
            bar=dict(color=S.INK, thickness=0.22),
            bgcolor="#FFFFFF", borderwidth=0,
            steps=[
                dict(range=[0, medium_floor * 100], color="#A7F3D0"),
                dict(range=[medium_floor * 100, threshold * 100], color="#FDE68A"),
                dict(range=[threshold * 100, 100], color="#FECACA"),
            ],
            threshold=dict(line=dict(color=S.CRIMSON, width=3), thickness=0.9, value=threshold * 100),
        ),
    ))
    _style(fig, 260)
    # Room for the 0% / 50% / 100% tick labels around the arc.
    fig.update_layout(margin=dict(l=36, r=36, t=28, b=8))
    return fig


def audit_chart(logs: pd.DataFrame) -> go.Figure:
    batches = logs.assign(batch=logs["predicted_at_utc"].str.replace("T", " ").str[:16])
    counts = (
        batches.groupby(["batch", "risk_tier"]).size().unstack(fill_value=0)
        .reindex(columns=list(RISK_TIERS), fill_value=0).sort_index()
    )
    fig = go.Figure()
    for tier in RISK_TIERS:
        fig.add_bar(x=counts.index, y=counts[tier], name=tier_title(tier), marker_color=S.TIER_CHART[tier],
                    hovertemplate=f"%{{x}} UTC<br>{tier_title(tier)}: %{{y}}<extra></extra>")
    fig.update_layout(barmode="stack", bargap=0.45)
    fig.update_xaxes(type="category", showgrid=False, title_text="Scoring run (UTC, by minute)",
                     title_font=dict(size=12), automargin=True)
    fig.update_yaxes(gridcolor=S.BORDER, zeroline=False, title_text="Predictions", title_font=dict(size=12),
                     automargin=True)
    return _style(fig, 280)


# ------------------------------------------------------------------ table

def risk_table(df: pd.DataFrame, key: str, follow_up: bool = True, selectable: bool = False) -> dict | None:
    """Prioritized risk table. Returns the selected row (as a dict) when selectable."""
    display = pd.DataFrame(index=df.index)
    if STUDENT_ID_COL in df.columns:
        display["Student"] = df[STUDENT_ID_COL]
    display["Course"] = df[COURSE_COL]
    display["Risk"] = df["risk_tier"].map(lambda t: [tier_title(t)])
    display["Fail score"] = df["fail_probability"].astype(float) * 100
    display["Top risk reason"] = df["top_reasons"].map(
        lambda rs: rs[0]["label"] if isinstance(rs, list) and rs else None
    )
    for col, label in FEATURE_LABELS.items():
        display[label] = df[col]
    if follow_up:
        display["Follow-up"] = df["intervention_status"].map(lambda s: [to_python_scalar(s) or NO_ACTION])
    display = display.reset_index(drop=True)

    statuses = [NO_ACTION, *INTERVENTION_STATUSES]
    config = {
        "Student": st.column_config.TextColumn(pinned=True),
        "Risk": st.column_config.MultiselectColumn(
            options=[tier_title(t) for t in RISK_TIERS], color=[S.TIER_CHART[t] for t in RISK_TIERS],
        ),
        "Fail score": st.column_config.ProgressColumn(
            min_value=0, max_value=100, format="%.2f%%", help="Model fail score for this course",
        ),
        "Top risk reason": st.column_config.TextColumn(width="medium"),
        "Attendance": st.column_config.NumberColumn(format="%.0f%%"),
        "Quiz 1": st.column_config.NumberColumn(format="%.0f", help="— means the quiz was not taken"),
        "Quiz 2": st.column_config.NumberColumn(format="%.0f", help="— means the quiz was not taken"),
        "Assignment 1": st.column_config.NumberColumn(format="%.0f"),
        "LMS logins": st.column_config.NumberColumn(format="%.1f"),
        "Follow-up": st.column_config.MultiselectColumn(
            options=statuses, color=[S.STATUS_COLORS[s] for s in statuses],
        ),
    }
    kwargs = dict(hide_index=True, placeholder="—", column_config=config,
                  height=min(40 + 35 * len(display), 470), key=key)
    if not selectable:
        st.dataframe(display, **kwargs)
        return None
    event = st.dataframe(display, on_select="rerun", selection_mode="single-row", **kwargs)
    rows = event.selection.rows if event is not None else []
    return df.iloc[rows[0]].to_dict() if rows else None


# ------------------------------------------------------------------ outreach

# feature -> (topic, email sentence, short phrase). One talking point per topic.
# Entry test, scholarship and course membership are deliberately never mentioned.
_TALKING_POINTS = {
    "attendance_pre": ("attendance", "Your class attendance before the midterm was {attendance_pre}.",
                       "attendance has dipped"),
    "quiz1_missing": ("quiz1", "Quiz 1 doesn't show as submitted yet.", "Quiz 1 isn't submitted yet"),
    "quiz2_missing": ("quiz2", "Quiz 2 doesn't show as submitted yet.", "Quiz 2 isn't submitted yet"),
    "missing_quiz_count": ("quizzes", "Some quizzes don't show as submitted yet.", "a quiz or two are missing"),
    "quiz1": ("quiz1", "Your Quiz 1 score was {quiz1}.", "Quiz 1 was a tough one"),
    "quiz2": ("quiz2", "Your Quiz 2 score was {quiz2}.", "Quiz 2 was a tough one"),
    "quiz_mean": ("quizzes", "Your quiz results so far have been lower than we'd hope.", "quiz scores have been low"),
    "quiz_trend": ("quizzes", "Your quiz results have been trending down.", "quiz scores are trending down"),
    "assignment1": ("assignment", "Assignment 1 came in at {assignment1}.", "Assignment 1 could use another look"),
    "academic_avg": ("coursework", "Your coursework average so far is below where we'd like it.",
                     "coursework has been a struggle"),
    "attendance_academic_interaction": ("coursework", "Attendance and coursework together suggest you could use support.",
                                        "classes have been hard to keep up with"),
    "lms_logins": ("lms", "We haven't seen much activity from you on the LMS portal recently.",
                   "you haven't been on the LMS much"),
    "lms_logins_missing": ("lms", "We don't see any recent activity from you on the LMS portal.",
                           "you haven't been on the LMS lately"),
}


def _talking_points(row: dict, reasons: list[dict], limit: int = 3) -> list[tuple[str, str]]:
    values = {col: fmt_feature(col, row.get(col)) for col in FEATURE_LABELS}
    points, topics = [], set()
    for r in reasons:
        entry = _TALKING_POINTS.get(r["feature"])
        if entry is None or r["direction"] != "increases_risk" or entry[0] in topics:
            continue
        topics.add(entry[0])
        points.append((entry[1].format(**values), entry[2]))
        if len(points) == limit:
            break
    return points


def draft_outreach(row: dict, reasons: list[dict]) -> dict[str, str]:
    """Supportive email and WhatsApp drafts built from the student's top risk drivers.

    The drafts never mention a model, a score or a "risk" label; advisors fill
    in the bracketed placeholders before sending.
    """
    course = row[COURSE_COL]
    points = _talking_points(row, reasons)
    if points:
        bullets = "\n".join(f"  - {sentence}" for sentence, _ in points)
        noticed = f"Looking at your progress in {course} so far, a few things stood out:\n{bullets}\n\n"
        shorts = [short for _, short in points]
        short = shorts[0] if len(shorts) == 1 else ", ".join(shorts[:-1]) + " and " + shorts[-1]
        whatsapp_middle = f"I noticed {short}. "
    else:
        noticed = f"I'd like to hear how {course} is going for you so far.\n\n"
        whatsapp_middle = f"I'd love to hear how {course} is going. "

    email = (
        f"Subject: Checking in about {course}\n\n"
        f"Dear [Student name] ({row[STUDENT_ID_COL]}),\n\n"
        "I'm [Your name] from the Student Success & Advising (SSA) office. I'm checking in with "
        f"students in {course} ahead of finals, and I'd like to help you finish the semester strong.\n\n"
        f"{noticed}"
        "None of this is final, and there is still plenty of time to turn things around. Could we meet "
        "for 15 minutes this week? Reply to this email or book a slot here: [booking link]. I can also "
        f"connect you with tutoring for {course}.\n\n"
        "Best regards,\n[Your name]\nStudent Success & Advising (SSA)"
    )
    whatsapp = (
        f"Hi [Student name], this is [Your name] from the SSA office. Just checking in on {course}: "
        f"{whatsapp_middle}Could we have a quick 15-minute chat this week? I can also set you up with "
        "tutoring. We're here to help."
    )
    return {"email": email, "whatsapp": whatsapp}
