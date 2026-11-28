"""Shared building blocks for every page of the ShopIntent AI app.

Data loaders (cached), colors, copy, HTML components and the chart style live here so the
pages stay short and look like one product. Nothing in this module changes the model, the
thresholds or the rules: it only reads the artifacts the Flow wrote.
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src.tools.decision import decide
from src.tools.model_tools import CATEGORICAL
from src.utils import load_config, resolve

ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------- copy & colors
MONTH_ORDER = ["Feb", "Mar", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS = {"Jan": "January", "Feb": "February", "Mar": "March", "Apr": "April", "May": "May",
          "Jun": "June", "Jul": "July", "Aug": "August", "Sep": "September", "Oct": "October",
          "Nov": "November", "Dec": "December"}
VISITOR = {"Returning_Visitor": "Returning", "New_Visitor": "New", "Other": "Other"}

SEGMENTS = {
    "buyer": {"label": "Likely buyer", "color": "#059669", "soft": "#D1FAE5",
              "meaning": "This visit already looks like a purchase. Interrupting it adds nothing."},
    "hesitant": {"label": "Hesitant", "color": "#D97706", "soft": "#FEF3C7",
                 "meaning": "A real chance to buy, but undecided. This is the window where a nudge pays off."},
    "unlikely": {"label": "Unlikely to buy", "color": "#64748B", "soft": "#E2E8F0",
                 "meaning": "Most likely just browsing. An offer here would mostly be wasted spend."},
}
SEG_ORDER = ["buyer", "hesitant", "unlikely"]
ACTIONS = {
    "coupon": ("🎟️", "Offer a discount coupon",
               "Returning visitors already trust the store. A small incentive is often enough to close."),
    "chat": ("💬", "Invite to a live chat",
             "New visitors don't know the store yet. Help and reassurance come before discounts."),
    "none": ("✋", "No intervention",
             "Leave the visit alone. Spend the budget where it can change the outcome."),
}
ACTION_LABEL = {"coupon": "Coupon", "chat": "Live chat", "none": "No action"}
ACTION_COLOR = {"coupon": "#D97706", "chat": "#5B4CF0", "none": "#CBD5E1"}

# Chart colors: brand violet for the main model, orange for the PageValues comparison
INK, INK_2, GRID, AXIS = "#111827", "#6B7280", "#EEF0F6", "#CBD0DC"
MAIN, COMPARE, BASE = "#5B4CF0", "#f47230", "#9CA3AF"
BOUGHT, LEFT = "#059669", "#94A3B8"


# --------------------------------------------------------------------------- data
@st.cache_resource
def config() -> dict:
    return load_config()


def path(key: str, name: str) -> Path:
    return resolve(config()["paths"][key]) / name


@st.cache_resource
def models():
    """(main model, PageValues comparison model). Either is None when the file is missing."""
    out = []
    for name in ("model.pkl", "model_with_pagevalues.pkl"):
        p = path("scientist_dir", name)
        out.append(joblib.load(p) if p.exists() else None)
    return tuple(out)


@st.cache_data
def read_json(key: str, name: str) -> dict | list | None:
    p = path(key, name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def read_text(key: str, name: str) -> str | None:
    p = path(key, name)
    return p.read_text(encoding="utf-8") if p.exists() else None


@st.cache_data
def features() -> pd.DataFrame:
    df = pd.read_csv(path("scientist_dir", "features.csv"))
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    return df


@st.cache_data
def scored_test() -> pd.DataFrame:
    """The held-out test visits, scored by both models, with the fixed rule applied."""
    main, comp = models()
    cfg = config()
    test = features()
    test = test[test["split"] == "test"].reset_index(drop=True)
    test["proba"] = main.predict_proba(test)[:, 1]
    test["proba_pv"] = comp.predict_proba(test)[:, 1] if comp is not None else float("nan")
    dec = [decide(p, v, cfg) for p, v in zip(test["proba"], test["VisitorType"])]
    test["segment"] = [d["segment"] for d in dec]
    test["action"] = [d["intervention"] for d in dec]
    return test


def require_artifacts() -> None:
    """Stop the page with a clear message when the pipeline has not been run yet."""
    if models()[0] is None or not path("scientist_dir", "features.csv").exists():
        st.error("Model artifacts not found. Run `python -m src.flow` first.")
        st.stop()


def flow_run() -> dict | None:
    """Last Flow run summary (logs/ is not committed, so this is only there after a local run)."""
    p = resolve(config()["paths"]["log_dir"]) / "flow_last_run.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------------------- formatting
def pct(p: float, digits: int = 0) -> str:
    return "<1%" if 0 < p < 0.01 and digits == 0 else f"{p:.{digits}%}"


def html(block: str) -> None:
    """Render raw HTML. Lines are stripped so Markdown never mistakes indentation for code."""
    st.markdown("\n".join(line.strip() for line in block.splitlines() if line.strip()),
                unsafe_allow_html=True)


def esc(s) -> str:
    return escape(str(s))


# --------------------------------------------------------------------------- components
def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    html(f"""
<div class="ph">
<div class="ph-eyebrow">{eyebrow}</div>
<h1>{title}</h1>
<p>{subtitle}</p>
</div>""")


def section(title: str, hint: str = "") -> None:
    hint_html = f"<span>{hint}</span>" if hint else ""
    html(f'<div class="sec"><h3>{title}</h3>{hint_html}</div>')


def kpis(items: list[dict]) -> None:
    """items: dicts with label, value, and optional sub, tone (good | warn | bad | brand)."""
    def cell(i: dict) -> str:
        sub = f"<small>{i['sub']}</small>" if i.get("sub") else ""
        return (f'<div class="kc {i.get("tone", "")}"><span>{i["label"]}</span>'
                f'<b>{i["value"]}</b>{sub}</div>')
    cells = "".join(cell(i) for i in items)
    html(f'<div class="kg" style="--n:{len(items)}">{cells}</div>')


def chip(text: str, kind: str = "") -> str:
    return f'<span class="chip {kind}">{text}</span>'


def source_chip(meta: dict | None) -> str:
    """Where an agent text came from: the LLM (passed the gate) or the code fallback."""
    if not meta:
        return chip("not generated", "bad")
    if meta.get("source") == "agent":
        return chip(f"✓ Agent · {esc(meta.get('model', ''))} · passed the gate", "good")
    return chip("Fallback template · passed the gate", "")


def note(text: str) -> None:
    html(f'<div class="foot">{text}</div>')


def chart(c: alt.TopLevelMixin, height: int | None = None) -> None:
    """One look for every chart: recessive axes and grid, Inter, no chart border."""
    if height:
        c = c.properties(height=height)
    c = (c.configure(font="Inter, system-ui, sans-serif", background="transparent")
         .configure_view(strokeWidth=0)
         .configure_axis(labelColor=INK_2, titleColor=INK_2, gridColor=GRID, domainColor=AXIS,
                         tickColor=AXIS, labelFontSize=11, titleFontSize=11, titleFontWeight=600,
                         labelPadding=6, titlePadding=10, labelLimit=240)
         .configure_legend(labelColor=INK_2, titleColor=INK_2, labelFontSize=11, titleFontSize=11,
                           orient="top", direction="horizontal", symbolType="circle", title=None)
         .configure_title(color=INK, fontSize=13, anchor="start", fontWeight=700))
    st.altair_chart(c, width="stretch")


# --------------------------------------------------------------------------- CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button p, .stApp td, .stApp th {font-family: 'Inter', sans-serif;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px;}
@keyframes rise {from {opacity: 0; transform: translateY(8px);} to {opacity: 1; transform: none;}}
@keyframes sweep {from {transform: rotate(0deg);}}
@keyframes grow {from {width: 0;}}
@keyframes fade {from {opacity: 0;}}

/* sidebar */
section[data-testid="stSidebar"] {background: #111033; border-right: none;}
section[data-testid="stSidebar"] * {color: #C7D2FE;}
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {border-color: rgba(255,255,255,.08);}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {border-radius: 10px; margin: 1px 0;}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {background: rgba(255,255,255,.06);}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {background: rgba(109,91,255,.35);}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] span {color: #E0E7FF !important; font-weight: 500;}
section[data-testid="stSidebar"] header, section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {color: #818CF8 !important;
  font-size: .68rem !important; letter-spacing: .14em; text-transform: uppercase; font-weight: 700;}
.sb-brand {display: flex; align-items: center; gap: .7rem; padding: .2rem 0 1rem;}
.sb-brand .logo {width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; font-size: 1.2rem;
  background: linear-gradient(135deg, #6D5BFF, #4338CA); box-shadow: 0 6px 18px -6px rgba(109,91,255,.8);}
.sb-brand b {display: block; color: #fff !important; font-size: 1.02rem; font-weight: 800; letter-spacing: -.01em;}
.sb-brand small {color: #A5B4FC !important; font-size: .72rem;}
.side-card {background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08); border-radius: 12px;
  padding: .75rem .85rem; font-size: .78rem; line-height: 1.55; margin-top: .6rem;}
.side-card b {color: #fff !important;}
.side-card i {display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #34D399;
  box-shadow: 0 0 8px #34D399; margin-right: .4rem;}

/* page header */
.ph {margin: 0 0 1.2rem; animation: rise .4s ease-out;}
.ph-eyebrow {font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: #5B4CF0;}
.ph h1 {font-size: 2rem; font-weight: 800; letter-spacing: -.03em; margin: .25rem 0 .3rem; color: #111827; padding: 0;}
.ph p {color: #6B7280; font-size: 1rem; margin: 0; max-width: 760px;}
.sec {display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; margin: 1.8rem 0 .7rem;
  border-bottom: 1px solid #E6E8F0; padding-bottom: .45rem;}
.sec h3 {font-size: 1.05rem; font-weight: 750; color: #111827; margin: 0; padding: 0; letter-spacing: -.01em;}
.sec span {font-size: .8rem; color: #9CA3AF;}
.foot {font-size: .76rem; color: #9CA3AF; margin-top: .35rem;}

/* KPI grid */
.kg {display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: .8rem;}
.kc {background: #fff; border: 1px solid #E6E8F0; border-radius: 16px; padding: 1rem 1.1rem; position: relative;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 8px 24px -14px rgba(16,24,40,.10); animation: rise .45s ease-out both; overflow: hidden;}
.kc:before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: #E6E8F0;}
.kc.brand:before {background: #5B4CF0;} .kc.good:before {background: #059669;}
.kc.warn:before {background: #D97706;} .kc.bad:before {background: #DC2626;}
.kc span {display: block; font-size: .74rem; font-weight: 600; color: #6B7280; text-transform: uppercase; letter-spacing: .06em;}
.kc b {display: block; font-size: 1.75rem; font-weight: 800; color: #111827; letter-spacing: -.03em; margin: .25rem 0 .1rem; line-height: 1.15;}
.kc small {display: block; font-size: .76rem; color: #9CA3AF;}

/* generic card + chips */
.card {background: #fff; border: 1px solid #E6E8F0; border-radius: 18px; padding: 1.35rem 1.5rem;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 8px 24px -12px rgba(16,24,40,.08); animation: rise .45s ease-out both; height: 100%;}
.chip {display: inline-flex; align-items: center; gap: .3rem; font-size: .7rem; font-weight: 700; padding: .2rem .6rem;
  border-radius: 999px; background: #F1F2F7; color: #6B7280; white-space: nowrap;}
.chip.good {background: #D1FAE5; color: #047857;} .chip.bad {background: #FEE2E2; color: #B91C1C;}
.chip.warn {background: #FEF3C7; color: #B45309;} .chip.brand {background: #EEF0FF; color: #4338CA;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 16px;}
div[data-testid="stExpander"] {background: #fff; border-radius: 14px; border: 1px solid #E6E8F0;}
button[data-baseweb="tab"] p {font-weight: 600;}

/* segment tiles */
.seg {border-radius: 18px; padding: 1.2rem 1.3rem; background: #fff; border: 1px solid #E6E8F0; height: 100%;
  animation: rise .45s ease-out both; border-top: 5px solid var(--c);}
.seg .t {display: flex; justify-content: space-between; align-items: center;}
.seg .t b {font-size: .95rem; color: #111827;}
.seg .big {font-size: 2.1rem; font-weight: 800; letter-spacing: -.03em; color: #111827; margin: .5rem 0 0; line-height: 1;}
.seg .big small {font-size: .85rem; font-weight: 600; color: #6B7280; letter-spacing: 0; margin-left: .3rem;}
.seg .meter {height: 8px; background: #F1F2F7; border-radius: 4px; margin: .8rem 0 .9rem; overflow: hidden;}
.seg .meter div {height: 100%; background: var(--c); border-radius: 4px; animation: grow .8s ease-out;}
.seg .row {display: flex; justify-content: space-between; font-size: .84rem; color: #6B7280; padding: .22rem 0;}
.seg .row b {color: #111827;}
.seg .act {margin-top: .75rem; background: #F8F9FC; border-radius: 10px; padding: .55rem .7rem; font-size: .84rem; color: #374151;}

/* insight + agent cards */
.ins {background: #fff; border: 1px solid #E6E8F0; border-radius: 16px; padding: 1.1rem 1.2rem; height: 100%; animation: rise .45s ease-out both;}
.ins .n {font-size: .7rem; font-weight: 800; color: #5B4CF0; letter-spacing: .1em;}
.ins h4 {font-size: 1rem; font-weight: 750; color: #111827; margin: .3rem 0 .45rem; padding: 0; line-height: 1.35;}
.ins p {font-size: .86rem; color: #4B5563; line-height: 1.55; margin: 0 0 .6rem;}
.ins .do {font-size: .84rem; color: #1F2937; background: #F5F3FF; border-radius: 10px; padding: .55rem .7rem; line-height: 1.5;}
.ins .do b {color: #4338CA;}
.agent {background: #fff; border: 1px solid #E6E8F0; border-radius: 16px; padding: 1rem 1.15rem; margin-bottom: .7rem; animation: rise .45s ease-out both;}
.agent .top {display: flex; align-items: center; gap: .7rem;}
.agent .av {width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; font-size: 1.15rem; background: #EEF0FF; flex: none;}
.agent .top b {display: block; font-size: .98rem; color: #111827;}
.agent .top small {color: #6B7280; font-size: .78rem;}
.agent .io {display: grid; grid-template-columns: 1fr 1fr; gap: .5rem; margin: .8rem 0 .6rem;}
.agent .io div {background: #F8F9FC; border-radius: 10px; padding: .45rem .6rem; font-size: .76rem; color: #6B7280; min-width: 0;}
.agent .io code {font-size: .72rem; color: #4338CA; background: none; padding: 0; overflow-wrap: anywhere; white-space: normal;}
.agent .gate {font-size: .8rem; color: #374151; line-height: 1.5;}
.agent .chips {display: flex; gap: .4rem; flex-wrap: wrap; margin-top: .6rem;}

/* flow timeline */
.flow {display: flex; flex-wrap: wrap; gap: .35rem; align-items: center;}
.flow .st {font-size: .74rem; font-weight: 600; padding: .35rem .6rem; border-radius: 8px; background: #F1F2F7; color: #374151;
  border: 1px solid #E6E8F0; animation: fade .5s ease-out both;}
.flow .st.ok {background: #ECFDF5; border-color: #A7F3D0; color: #065F46;}
.flow .st.gate {background: #EEF0FF; border-color: #C7D2FE; color: #3730A3;}
.flow .st.fail {background: #FEE2E2; border-color: #FCA5A5; color: #991B1B;}
.flow .ar {color: #CBD0DC; font-size: .8rem;}

/* compare rows (buyer vs non-buyer) */
.vs {display: grid; grid-template-columns: 1.4fr 1fr 1fr 80px; gap: .6rem; align-items: center; padding: .6rem 0; border-bottom: 1px dashed #EEF0F6; font-size: .88rem;}
.vs:last-child {border-bottom: none;}
.vs.h {font-size: .7rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; color: #9CA3AF; border-bottom: 1px solid #EEF0F6;}
.vs .nm {font-weight: 600; color: #1F2937;}
.vs .b {color: #047857; font-weight: 700;} .vs .nb {color: #6B7280; font-weight: 600;}
.vs .x {text-align: right; font-weight: 800; color: #111827;}

/* checks */
.ck {display: flex; gap: .6rem; align-items: flex-start; padding: .45rem 0; font-size: .86rem; color: #374151; border-bottom: 1px dashed #EEF0F6;}
.ck:last-child {border-bottom: none;}
.ck i {font-style: normal; flex: none; width: 20px; height: 20px; border-radius: 50%; display: grid; place-items: center; font-size: .7rem; font-weight: 800;}
.ck i.ok {background: #D1FAE5; color: #047857;} .ck i.no {background: #FEE2E2; color: #B91C1C;}
.ck small {display: block; color: #9CA3AF; font-size: .76rem; margin-top: .1rem;}
.md-out {background: #fff; border: 1px solid #E6E8F0; border-radius: 16px; padding: .4rem 1.4rem 1rem;}

/* visit simulation (step labels, gauge, drivers, action, agent message, what-if) */
.hero {background: radial-gradient(1200px 300px at 0% 0%, #6D5BFF 0%, transparent 60%),
        linear-gradient(120deg, #1E1B4B 0%, #312E81 55%, #4338CA 100%);
       border-radius: 22px; padding: 2rem 2.2rem; color: #fff; position: relative; overflow: hidden;
       box-shadow: 0 20px 45px -20px rgba(49,46,129,.6); animation: rise .5s ease-out;}
.hero:after {content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
             border-radius: 50%; background: rgba(255,255,255,.06);}
.pill {display: inline-flex; align-items: center; gap: .45rem; font-size: .72rem; font-weight: 700;
       letter-spacing: .12em; text-transform: uppercase; padding: .32rem .75rem; border-radius: 999px;
       background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22);}
.pill i {width: 7px; height: 7px; border-radius: 50%; background: #34D399; box-shadow: 0 0 10px #34D399;}
.hero h1 {font-size: 2.35rem; font-weight: 800; letter-spacing: -.03em; margin: .8rem 0 .35rem; color: #fff;}
.hero p {font-size: 1.05rem; color: #C7D2FE; max-width: 640px; margin: 0;}
.stats {display: flex; gap: 2.2rem; margin-top: 1.5rem; flex-wrap: wrap;}
.stat b {display: block; font-size: 1.55rem; font-weight: 800; color: #fff; letter-spacing: -.02em;}
.stat span {font-size: .8rem; color: #A5B4FC;}
.label {font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
        color: #5B4CF0; margin: 1.9rem 0 .6rem; display: flex; align-items: center; gap: .55rem;}
.label em {font-style: normal; background: #5B4CF0; color: #fff; border-radius: 6px; padding: .05rem .42rem;}
.story {font-size: 1.12rem; line-height: 1.65; color: #1F2937; margin: 0 0 1.1rem;}
.journey {display: flex; height: 34px; border-radius: 10px; overflow: hidden; background: #EEF0F6;}
.journey div {display: flex; align-items: center; justify-content: center; font-size: .75rem;
              font-weight: 700; color: #fff; white-space: nowrap; overflow: hidden; animation: grow .8s ease-out;}
.legend {display: flex; gap: 1.1rem; font-size: .78rem; color: #6B7280; margin: .55rem 0 1.2rem; flex-wrap: wrap;}
.legend span:before {content: ""; display: inline-block; width: 9px; height: 9px; border-radius: 3px;
                     margin-right: .4rem; background: var(--c);}
.gauge-wrap {display: flex; flex-direction: column; align-items: center;}
.needle {transform-box: view-box; transform-origin: 120px 120px; animation: sweep 1.1s cubic-bezier(.2,.8,.2,1);}
.score {font-size: 3rem; font-weight: 800; letter-spacing: -.04em; line-height: 1; margin-top: -.6rem;}
.sub {color: #6B7280; font-size: .92rem; text-align: center; margin-top: .3rem;}
.badge {display: inline-block; font-weight: 700; font-size: .85rem; padding: .32rem .85rem; border-radius: 999px; margin-top: .8rem;}
.facts {display: grid; grid-template-columns: 1fr 1fr; gap: .7rem; margin-top: 1.1rem; width: 100%;}
.fact {background: #F8F9FC; border-radius: 12px; padding: .65rem .8rem; text-align: center;}
.fact b {display: block; font-size: 1.15rem; font-weight: 750;}
.fact span {font-size: .74rem; color: #6B7280;}
.driver {display: grid; grid-template-columns: 1.3fr 2fr 64px; gap: .8rem; align-items: center; padding: .55rem 0;
         border-bottom: 1px dashed #EEF0F6;}
.driver:last-child {border-bottom: none;}
.driver .name {font-weight: 600; font-size: .92rem; color: #1F2937;}
.driver .name small {display: block; font-weight: 400; color: #6B7280; font-size: .76rem; margin-top: .1rem;}
.track {position: relative; height: 10px; background: #F1F2F7; border-radius: 6px;}
.track:before {content: ""; position: absolute; left: 50%; top: -4px; bottom: -4px; width: 1px; background: #CBD0DC;}
.bar {position: absolute; top: 0; height: 100%; border-radius: 6px; animation: grow .8s ease-out;}
.delta {font-weight: 750; font-size: .9rem; text-align: right;}
.action {border-radius: 18px; padding: 1.5rem; color: #fff; position: relative; overflow: hidden; height: 100%;
         animation: rise .5s ease-out both;}
.action .icon {font-size: 2.6rem;}
.action h3 {color: #fff; font-size: 1.55rem; font-weight: 800; letter-spacing: -.02em; margin: .55rem 0 .4rem;}
.action p {color: rgba(255,255,255,.88); margin: 0 0 1rem;}
.rule {background: rgba(255,255,255,.14); border-radius: 12px; padding: .75rem .9rem; font-size: .83rem; color: #fff;}
.rule b {color: #fff;}
.note {font-size: .78rem; color: #9CA3AF; margin-top: .9rem;}
.cmp-title {font-size: .8rem; font-weight: 700; color: #374151; margin: .2rem 0 .3rem;}
.cmp {display: grid; grid-template-columns: 1.2fr 2fr 60px; gap: .9rem; align-items: center; padding: .5rem 0;}
.cmp .name {font-size: .86rem; font-weight: 600; color: #1F2937;}
.scale {position: relative; height: 8px; background: #F1F2F7; border-radius: 4px;}
.mk {position: absolute; top: -5px; width: 4px; height: 18px; border-radius: 2px; transform: translateX(-50%);}
.dot {position: absolute; top: 50%; width: 16px; height: 16px; border-radius: 50%; background: #5B4CF0;
      transform: translate(-50%, -50%); border: 3px solid #fff; box-shadow: 0 0 0 1px #5B4CF0, 0 2px 6px rgba(91,76,240,.5);
      animation: fade .7s ease-out both;}
.cmp .val {font-weight: 750; font-size: .92rem; text-align: right; color: #5B4CF0;}
.cmp-legend {display: flex; gap: 1.2rem; font-size: .75rem; color: #6B7280; margin-top: .5rem; flex-wrap: wrap;}
.cmp-legend span {display: inline-flex; align-items: center; gap: .4rem;}
.cmp-legend i {display: inline-block; width: 10px; height: 10px; border-radius: 50%;}
.cmp-legend u {display: inline-block; width: 4px; height: 12px; border-radius: 2px; text-decoration: none;}
.wi {display: flex; align-items: center; justify-content: space-around; gap: .6rem; text-align: center;}
.wi span {display: block; font-size: .72rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: #9CA3AF;}
.wi b {display: block; font-size: 2.6rem; font-weight: 800; letter-spacing: -.04em; line-height: 1.1;}
.wi .arrow {font-size: 1.6rem; color: #CBD0DC;}
.wi-delta {text-align: center; font-weight: 750; font-size: 1rem; margin: .7rem 0 .2rem;}
.wi-action {display: flex; align-items: center; gap: .8rem; background: #F8F9FC; border-radius: 12px;
            padding: .8rem 1rem; margin-top: 1rem;}
.wi-action .ic {font-size: 1.7rem;}
.wi-action b {display: block; font-size: 1rem;}
.wi-action small {color: #6B7280;}
.flip {display: inline-block; background: #5B4CF0; color: #fff; font-size: .7rem; font-weight: 700;
       padding: .15rem .5rem; border-radius: 999px; margin-left: .4rem; vertical-align: middle;}
.msg {border: 1px solid #E6E8F0; border-left: 5px solid var(--a); border-radius: 16px; padding: 1.2rem 1.4rem;
       background: #fff; max-width: 560px; animation: rise .45s ease-out both; margin: .4rem 0 .6rem;}
.msg-top {display: flex; align-items: center; gap: .6rem; font-size: 1.3rem;}
.msg h4 {margin: .6rem 0 .35rem; font-size: 1.2rem; font-weight: 800; color: #111827;}
.msg p {margin: 0 0 .9rem; color: #374151; line-height: 1.55;}
.src {font-size: .7rem; font-weight: 700; padding: .2rem .55rem; border-radius: 999px;}
.src.ok {background: #D1FAE5; color: #047857;} .src.fb {background: #F1F2F7; color: #6B7280;}
.code {display: inline-block; font-family: ui-monospace, monospace; font-weight: 800; font-size: 1.05rem;
       letter-spacing: .08em; border: 2px dashed var(--a); color: var(--a); border-radius: 10px;
       padding: .4rem .8rem; margin: 0 .8rem .9rem 0;}
.code small {display: block; font-family: 'Inter', sans-serif; font-size: .7rem; letter-spacing: 0; font-weight: 600;}
.cta {display: inline-block; background: var(--a); color: #fff; font-weight: 700; border-radius: 10px;
      padding: .55rem 1.1rem; font-size: .92rem;}

@media (max-width: 900px) {
.kg {grid-template-columns: repeat(2, minmax(0, 1fr));}
.vs {grid-template-columns: 1.2fr 1fr 1fr 60px;}
}
@media (max-width: 640px) {
.hero {padding: 1.5rem;} .hero h1 {font-size: 1.9rem;}
.driver {grid-template-columns: 1fr 1fr 58px;}
}
</style>
"""


def inject_css() -> None:
    html(CSS)
