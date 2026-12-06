"""Design tokens and global CSS for the SSA portal.

Colours mirror `.streamlit/config.toml`; keep the two in sync. Text colours are
picked for >= 4.5:1 contrast on the surface they sit on.
"""
from string import Template

import streamlit as st

# Shell
NAVY = "#0F172A"
NAVY_DEEP_BLUE = "#1E3A8A"
SLATE_BG = "#F1F5F9"
CARD_BG = "#FFFFFF"
CARD_INSET = "#F8FAFC"
BORDER = "#E2E8F0"

# Text
INK = "#0F172A"
INK_MUTED = "#475569"   # 7.6:1 on white
INK_SUBTLE = "#64748B"  # 4.8:1 on white

# KPI accents
ROYAL = "#1D4ED8"
CRIMSON = "#DC2626"
AMBER = "#D97706"
EMERALD = "#059669"

# Risk tiers: chart fills, badge tints and badge text
TIER_CHART = {"HIGH": "#DC2626", "MEDIUM": "#F59E0B", "LOW": "#10B981"}
TIER_TINT = {"HIGH": "#FEE2E2", "MEDIUM": "#FEF3C7", "LOW": "#D1FAE5"}
TIER_TEXT = {"HIGH": "#991B1B", "MEDIUM": "#92400E", "LOW": "#065F46"}

# Advisor follow-up statuses (table pills and badges)
STATUS_COLORS = {
    "No action yet": "#94A3B8",
    "Pending": "#F59E0B",
    "Contacted": "#3B82F6",
    "Meeting Scheduled": "#8B5CF6",
    "Resolved": "#10B981",
}

FONT_STACK = '"Source Sans Pro", "Source Sans 3", "Source Sans", -apple-system, "Segoe UI", Roboto, sans-serif'

_CSS = Template("""
<style>
/* ---------- workspace ---------- */
[data-testid="stAppViewContainer"] { background: $slate; }
[data-testid="stHeader"] { background: transparent; }
/* The fixed header (and the collapsed-sidebar hamburger) sits above the content; reserve its height. */
[data-testid="stMainBlockContainer"] { padding-top: 3.75rem; padding-bottom: 3rem; max-width: 1440px; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stDecoration"], footer {
  display: none !important;
}
::selection { background: #BFDBFE; color: $ink; }

/* ---------- cards: any container keyed "card-..." ---------- */
[class*="st-key-card-"] {
  background: $card; border: 1px solid $border; border-radius: 14px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08); padding: 1.1rem 1.25rem 1.25rem;
}
.ssa-card-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 1rem; }
.ssa-card-title { font-size: 1.075rem; font-weight: 700; color: $ink; margin: 0; line-height: 1.3; }
.ssa-card-sub { font-size: 0.875rem; color: $muted; margin: 0.2rem 0 0; line-height: 1.45; }

/* ---------- hero ---------- */
.ssa-hero {
  background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%); border-radius: 14px;
  padding: 1.5rem 1.75rem 1.35rem; box-shadow: 0 10px 24px -14px rgba(15, 23, 42, 0.55);
}
.ssa-hero h1 {
  color: #FFFFFF; font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em;
  line-height: 1.2; margin: 0 0 0.4rem; padding: 0; text-wrap: balance;
}
.ssa-hero p { color: #BFDBFE; margin: 0; font-size: 0.95rem; max-width: 75ch; line-height: 1.5; }
.ssa-hero-meta { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1rem; }
.ssa-chip {
  display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.3rem 0.75rem; border-radius: 999px;
  background: rgba(255, 255, 255, 0.10); border: 1px solid rgba(255, 255, 255, 0.18);
  color: #E2E8F0; font-size: 0.8rem; font-weight: 600; font-variant-numeric: tabular-nums;
}
.ssa-chip b { color: #FFFFFF; font-weight: 700; }
.ssa-dot { width: 0.5rem; height: 0.5rem; border-radius: 50%; background: #34D399; flex: none; }
.ssa-dot.is-idle { background: #FBBF24; }

/* ---------- icons: data-URI masks painted with the text colour (see components.icon) ---------- */
.ssa-icon {
  display: inline-block; flex: none; background-color: currentColor;
  -webkit-mask: var(--icon) center / contain no-repeat; mask: var(--icon) center / contain no-repeat;
}

/* ---------- KPI and metric cards ---------- */
.ssa-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; }
.ssa-kpis.is-compact { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
.ssa-kpi {
  position: relative; overflow: hidden; background: $card; border: 1px solid $border; border-radius: 14px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08); padding: 1.15rem 1.25rem 1rem;
}
.ssa-kpi::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 4px; background: var(--accent); }
.ssa-kpi-head { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; }
.ssa-kpi-label { color: $muted; font-size: 0.875rem; font-weight: 600; }
.ssa-kpi-icon {
  width: 2.25rem; height: 2.25rem; border-radius: 10px; display: grid; place-items: center;
  background: var(--tint); color: var(--accent); flex: none;
}
.ssa-kpi-value {
  font-size: 2.25rem; font-weight: 700; color: $ink; line-height: 1.1; margin-top: 0.4rem;
  letter-spacing: -0.02em; font-variant-numeric: tabular-nums;
}
.ssa-kpi-sub { font-size: 0.85rem; color: $muted; margin-top: 0.3rem; line-height: 1.4; }
.ssa-kpi.is-compact .ssa-kpi-value { font-size: 1.75rem; }

/* ---------- badges ---------- */
.ssa-badge {
  display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.2rem 0.65rem; border-radius: 999px;
  font-size: 0.8rem; font-weight: 700; line-height: 1.4; white-space: nowrap;
}
.ssa-badge.is-high { background: #FEE2E2; color: #991B1B; }
.ssa-badge.is-medium { background: #FEF3C7; color: #92400E; }
.ssa-badge.is-low { background: #D1FAE5; color: #065F46; }
.ssa-badge.is-neutral { background: #E2E8F0; color: #334155; }
.ssa-row { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; }

/* ---------- student profile ---------- */
.ssa-student-id { font-size: 1.35rem; font-weight: 700; color: $ink; margin: 0; letter-spacing: -0.01em; }
.ssa-profile { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 0.75rem; margin-top: 1rem; }
.ssa-mini { border: 1px solid $border; border-radius: 12px; padding: 0.8rem 0.95rem; background: $inset; }
.ssa-mini-label { font-size: 0.8rem; color: $muted; font-weight: 600; }
.ssa-mini-value { font-size: 1.5rem; font-weight: 700; color: $ink; margin-top: 0.15rem; font-variant-numeric: tabular-nums; }
.ssa-mini-value.is-missing { color: #B91C1C; font-size: 1.15rem; padding: 0.2rem 0; }
.ssa-track { height: 6px; border-radius: 999px; background: $border; margin-top: 0.5rem; overflow: hidden; }
.ssa-track > span { display: block; height: 100%; border-radius: 999px; background: var(--fill); }
.ssa-mini-sub { font-size: 0.78rem; color: $subtle; margin-top: 0.4rem; font-variant-numeric: tabular-nums; }

/* ---------- before / after ---------- */
.ssa-compare { display: flex; align-items: center; flex-wrap: wrap; gap: 0.75rem; margin: 0.25rem 0 0.5rem; }
.ssa-compare-value { font-size: 1.6rem; font-weight: 700; color: $ink; font-variant-numeric: tabular-nums; }
.ssa-compare-value.is-before { color: $subtle; }
.ssa-compare-arrow { color: $subtle; display: inline-flex; }
.ssa-delta { padding: 0.2rem 0.7rem; border-radius: 999px; font-size: 0.85rem; font-weight: 700; white-space: nowrap; }
.ssa-delta.is-down { background: #D1FAE5; color: #065F46; }
.ssa-delta.is-up { background: #FEE2E2; color: #991B1B; }
.ssa-delta.is-flat { background: #E2E8F0; color: #334155; }

/* ---------- next-step callout ---------- */
.ssa-callout {
  display: flex; flex-wrap: wrap; align-items: center; gap: 0.25rem 0.75rem; margin-top: 0.5rem;
  padding: 0.6rem 0.9rem; border-radius: 10px; background: #EFF6FF; border-left: 4px solid $royal;
  color: $ink; font-size: 0.92rem; line-height: 1.4;
}
.ssa-callout-label { font-weight: 700; color: #1E3A8A; white-space: nowrap; }

/* ---------- empty states ---------- */
.ssa-empty h3 { font-size: 1.15rem; font-weight: 700; color: $ink; margin: 0 0 0.35rem; padding: 0; }
.ssa-empty p { color: $muted; margin: 0; max-width: 70ch; line-height: 1.5; }

/* ---------- sidebar shell ---------- */
[data-testid="stSidebar"] { border-right: 1px solid #1E293B; }
[data-testid="stSidebarHeader"] { position: sticky; top: 0; z-index: 1; background: $navy; }
/* Streamlit 1.67 wraps the collapse button and puts the expand ID on the button itself. */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"], [data-testid="collapsedControl"] {
  visibility: visible !important; opacity: 1 !important;
  --ssa-menu-icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M3 5h18M3 12h18M3 19h18' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'/%3E%3C/svg%3E");
  &:is(button), & button {
    display: inline-grid; place-items: center; width: 2.5rem; height: 2.5rem;
    padding: 0; border-radius: 0.5rem; color: #F8FAFC; background: #1E293B;
    &:hover { background: #334155; }
    &:focus-visible { outline: 2px solid #60A5FA; outline-offset: 2px; }
    & > * { display: none; }
    &::before {
      content: ""; width: 1.25rem; height: 1.25rem; background: currentColor;
      mask: var(--ssa-menu-icon) center / contain no-repeat;
    }
  }
}
@media (max-width: 48rem) {
  [data-testid="stMainBlockContainer"] { padding-top: 4.5rem; padding-left: 1rem; padding-right: 1rem; }
  .ssa-hero { padding: 1.25rem 1.1rem 1.1rem; }
  .ssa-hero h1 { font-size: 1.4rem; }
}
.ssa-brand {
  display: flex; gap: 0.75rem; align-items: center; padding: 0.9rem 1rem; border-radius: 14px;
  background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.08);
}
.ssa-brand-mark {
  width: 2.5rem; height: 2.5rem; border-radius: 10px; background: $royal; color: #FFFFFF;
  display: grid; place-items: center; flex: none;
}
.ssa-brand-name { color: #F8FAFC; font-weight: 700; font-size: 1rem; line-height: 1.25; }
.ssa-brand-sub { color: #94A3B8; font-size: 0.8rem; line-height: 1.35; }
.ssa-side-label {
  color: #94A3B8; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  margin: 0.5rem 0 0.1rem;
}
.ssa-status {
  border-radius: 14px; background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.08);
  padding: 0.85rem 1rem; margin-top: 0.5rem;
}
.ssa-status dl { margin: 0; padding: 0; display: grid; grid-template-columns: auto 1fr; gap: 0.4rem 0.75rem; }
.ssa-status dt { color: #94A3B8; font-size: 0.8rem; }
.ssa-status dd { color: #F8FAFC; font-size: 0.8rem; font-weight: 600; margin: 0; text-align: right;
  font-variant-numeric: tabular-nums; white-space: nowrap; }

/* Keep the native radio input focusable. Only the nested, decorative circle is hidden. */
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { align-items: stretch; gap: 0.2rem; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] {
  margin: 0; padding: 0.6rem 0.9rem; border-radius: 999px; cursor: pointer;
  transition: background-color 150ms ease-out;
  & > div > div:first-child { display: none; }
  & p { color: #CBD5E1; font-size: 0.92rem; }
  &:hover { background: rgba(255, 255, 255, 0.06); }
  &[data-selected] { background: #2563EB; }
  &[data-selected] p { color: #FFFFFF; font-weight: 700; }
  &:has(input:focus-visible) { outline: 2px solid #60A5FA; outline-offset: 1px; }
}
</style>
""")


def inject_global_css() -> None:
    # Style-only st.html goes to Streamlit's event container, so it takes no layout space.
    st.html(
        _CSS.substitute(
            slate=SLATE_BG, navy=NAVY, card=CARD_BG, inset=CARD_INSET, border=BORDER,
            ink=INK, muted=INK_MUTED, subtle=INK_SUBTLE, royal=ROYAL,
        )
    )
