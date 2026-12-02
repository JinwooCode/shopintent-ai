"""ShopIntent AI: the app.

A multi-page Streamlit app over the artifacts the CrewAI Flow writes:
  Overview            KPIs, segments, the intervention plan and a campaign calculator
  Visit simulation    replay one completed test visit: score, drivers, decision, agent message, what-if
  Store floor         all test visits replayed one after another, the rule deciding on each, no LLM calls
  Session explorer    every scored test visit, filterable, exportable, one click into the simulation
  Customer insights   EDA of the dataset + the Insights Analyst agent's findings
  Cohort compare      two audiences side by side: behavior, predictions, the rule's decisions, outcomes
  Model performance   curves, calibration, segments, feature importance, model card
  Agents & pipeline   the Flow's last run, every gate, and all seven agents' outputs
  Data & contract     data quality checks and the documented dataset contract
  Settings            every rule from config.yaml, read-only, with what is locked by policy

Run from the project root:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="ShopIntent AI", page_icon="🛒", layout="wide",
                   initial_sidebar_state="expanded")

from app import ui  # noqa: E402
from app.llm_quota import load_secrets_into_env  # noqa: E402

load_secrets_into_env()
ui.inject_css()

VIEWS = Path(__file__).resolve().parent / "views"
nav = st.navigation({
    "Dashboard": [
        st.Page(VIEWS / "landing.py", title="Home", icon=":material/home:", default=True),
        st.Page(VIEWS / "overview.py", title="Overview", icon=":material/space_dashboard:", url_path="overview"),
        st.Page(VIEWS / "simulation.py", title="Visit simulation", icon=":material/play_circle:",
                url_path="simulation"),
        st.Page(VIEWS / "floor.py", title="Store floor", icon=":material/storefront:", url_path="floor"),
        st.Page(VIEWS / "sessions.py", title="Session explorer", icon=":material/table_rows:",
                url_path="sessions"),
    ],
    "Analysis": [
        st.Page(VIEWS / "insights.py", title="Customer insights", icon=":material/insights:",
                url_path="insights"),
        st.Page(VIEWS / "compare.py", title="Cohort compare", icon=":material/compare_arrows:",
                url_path="compare"),
        st.Page(VIEWS / "model.py", title="Model performance", icon=":material/monitoring:",
                url_path="model"),
    ],
    "Pipeline": [
        st.Page(VIEWS / "agents.py", title="Agents & pipeline", icon=":material/smart_toy:",
                url_path="agents"),
        st.Page(VIEWS / "data.py", title="Data & contract", icon=":material/fact_check:",
                url_path="data"),
        st.Page(VIEWS / "settings.py", title="Settings", icon=":material/lock:", url_path="settings"),
    ],
})

st.logo(str(Path(__file__).resolve().parent / "assets" / "logo.svg"), size="large")

nav.run()

with st.sidebar:
    cfg = ui.config()
    th = cfg["thresholds"]
    meta = ui.read_json("scientist_dir", "model_meta.json") or {}
    m = meta.get("test_metrics", {}).get("main", {})
    ui.html(f"""
<div class="side-card"><i></i><b>Simulation mode</b><br>Completed visits from the UCI Online Shoppers
dataset are replayed. Nothing here is live traffic.</div>
<div class="side-card"><b>Main model</b> · gradient boosting, no PageValues<br>
Test ROC-AUC <b>{m.get('roc_auc', 0):.2f}</b> · PR-AUC <b>{m.get('pr_auc', 0):.2f}</b><br>
<b>Fixed rule</b> · buyer ≥ {th['buyer_from']:.0%} · hesitant {th['unlikely_below']:.0%}–{th['buyer_from']:.0%}
· unlikely &lt; {th['unlikely_below']:.0%}</div>""")
