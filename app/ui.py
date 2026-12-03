"""Shared building blocks for every page of the ShopIntent AI app.

Data loaders (cached), colors, copy, HTML components and the chart style live here so the
pages stay short and look like one product. Nothing in this module changes the model, the
thresholds or the rules: it only reads the artifacts the Flow wrote.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from html import escape
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from app.i18n import TDict, is_dark, is_he, t
from src.tools.decision import decide
from src.tools.model_tools import CATEGORICAL
from src.utils import load_config, resolve

ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------- copy & colors
# Labels are English; TDict and the classes below hand back the Hebrew text when Hebrew is on.
MONTH_ORDER = ["Feb", "Mar", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS = TDict({"Jan": "January", "Feb": "February", "Mar": "March", "Apr": "April", "May": "May",
                "Jun": "June", "Jul": "July", "Aug": "August", "Sep": "September", "Oct": "October",
                "Nov": "November", "Dec": "December"})
MONTHS_SHORT = TDict({"Jan": "Jan", "Feb": "Feb", "Mar": "Mar", "Apr": "Apr", "May": "May", "Jun": "Jun",
                      "Jul": "Jul", "Aug": "Aug", "Sep": "Sep", "Oct": "Oct", "Nov": "Nov", "Dec": "Dec"})
VISITOR = TDict({"Returning_Visitor": "Returning", "New_Visitor": "New", "Other": "Other"})
# English source text for "a returning visitor" style phrases (translate with t())
VISITOR_LONG = {"Returning_Visitor": "returning visitor", "New_Visitor": "new visitor", "Other": "visitor"}


class _Segments(dict):
    """Segment styles; label and meaning come back translated."""

    def __getitem__(self, key):
        d = dict(super().__getitem__(key))
        d["label"], d["meaning"] = t(d["label"]), t(d["meaning"])
        return d

    def values(self):
        return [self[k] for k in self]

    def items(self):
        return [(k, self[k]) for k in self]


class _Actions(dict):
    """Action cards: (icon, title, text), with title and text translated."""

    def __getitem__(self, key):
        icon, title, text = super().__getitem__(key)
        return icon, t(title), t(text)

    def values(self):
        return [self[k] for k in self]

    def items(self):
        return [(k, self[k]) for k in self]


SEGMENTS = _Segments({
    "buyer": {"label": "Likely buyer", "color": "#059669", "soft": "#D1FAE5",
              "meaning": "This visit already looks like a purchase. Interrupting it adds nothing."},
    "hesitant": {"label": "Hesitant", "color": "#D97706", "soft": "#FEF3C7",
                 "meaning": "A real chance to buy, but undecided. This is the window where a nudge pays off."},
    "unlikely": {"label": "Unlikely to buy", "color": "#64748B", "soft": "#E2E8F0",
                 "meaning": "Most likely just browsing. An offer here would mostly be wasted spend."},
})
SEG_ORDER = ["buyer", "hesitant", "unlikely"]
ACTIONS = _Actions({
    "coupon": ("🎟️", "Offer a discount coupon",
               "Returning visitors already trust the store. A small incentive is often enough to close."),
    "chat": ("💬", "Invite to a live chat",
             "New visitors don't know the store yet. Help and reassurance come before discounts."),
    "none": ("✋", "No intervention",
             "Leave the visit alone. Spend the budget where it can change the outcome."),
})
ACTION_LABEL = TDict({"coupon": "Coupon", "chat": "Live chat", "none": "No action"})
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
        st.error(t("Model artifacts not found. Run `python -m src.flow` first."))
        st.stop()


def flow_run() -> dict | None:
    """Last Flow run summary. logs/ is not committed, so a deployed app falls back to the snapshot of the
    last successful run in artifacts/ (marked with _snapshot=True)."""
    p = resolve(config()["paths"]["log_dir"]) / "flow_last_run.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    snap = resolve("artifacts") / "flow_last_run.json"
    if snap.exists():
        return {**json.loads(snap.read_text(encoding="utf-8")), "_snapshot": True}
    return None


# --------------------------------------------------------------------------- formatting
def pct(p: float, digits: int = 0) -> str:
    return "<1%" if 0 < p < 0.01 and digits == 0 else f"{p:.{digits}%}"


def html(block: str) -> None:
    """Render raw HTML. Lines are stripped so Markdown never mistakes indentation for code."""
    st.markdown("\n".join(line.strip() for line in block.splitlines() if line.strip()),
                unsafe_allow_html=True)


def esc(s) -> str:
    return escape(str(s))


def ltr(s) -> str:
    """Keep a number-like value (a sign, a range, an arrow between numbers) in left-to-right order, also
    inside Hebrew text."""
    return f'<span dir="ltr" style="unicode-bidi:isolate">{s}</span>'


# --------------------------------------------------------------------------- components
def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Every page's header: breadcrumb, title, subtitle and the status chips."""
    topbar(eyebrow, title, subtitle, status_chips())


def section(title: str, hint: str = "") -> None:
    hint_html = f"<span>{hint}</span>" if hint else ""
    html(f'<div class="sec"><h3>{title}</h3>{hint_html}</div>')


def kpis(items: list[dict]) -> None:
    """items: dicts with label, value, and optional sub, tone (good | warn | bad | brand). Rendered as v2 tiles."""
    tiles(items)


def chart_panel(title: str, hint: str, c, height: int | None = None, note_text: str = "") -> None:
    """A chart in its own card."""
    with panel(title, hint):
        chart(c, height)
        if note_text:
            note(note_text)


def chip(text: str, kind: str = "") -> str:
    return f'<span class="chip {kind}">{text}</span>'


def source_chip(meta: dict | None) -> str:
    """Where an agent text came from: the LLM (passed the gate) or the code fallback."""
    if not meta:
        return chip(t("not generated"), "bad")
    if meta.get("source") == "agent":
        return chip(t("✓ Agent · {model} · passed the gate", model=esc(meta.get("model", ""))), "good")
    return chip(t("Fallback template · passed the gate"), "")


def note(text: str) -> None:
    html(f'<div class="foot">{text}</div>')


def chart_colors() -> dict:
    """Axis, grid and text colors for charts in the current theme."""
    if is_dark():
        return {"ink": "#F1F5F9", "ink2": "#A3AEC2", "grid": "#222B42", "axis": "#3A4560", "card": "#131A2D"}
    return {"ink": INK, "ink2": INK_2, "grid": GRID, "axis": AXIS, "card": "#FFFFFF"}


def tc(key: str) -> str:
    """One chart color in the current theme: ink, ink2, grid, axis or card (the background, for outlines)."""
    return chart_colors()[key]


def chart(c: alt.TopLevelMixin, height: int | None = None) -> None:
    """One look for every chart: recessive axes and grid, Inter (Heebo for Hebrew), no chart border."""
    if height:
        c = c.properties(height=height)
    k = chart_colors()
    c = (c.configure(font="Inter, Heebo, system-ui, sans-serif", background="transparent")
         .configure_view(strokeWidth=0)
         .configure_axis(labelColor=k["ink2"], titleColor=k["ink2"], gridColor=k["grid"], domainColor=k["axis"],
                         tickColor=k["axis"], labelFontSize=11, titleFontSize=11, titleFontWeight=600,
                         labelPadding=6, titlePadding=10, labelLimit=240)
         .configure_legend(labelColor=k["ink2"], titleColor=k["ink2"], labelFontSize=11, titleFontSize=11,
                           orient="top", direction="horizontal", symbolType="circle", title=None)
         .configure_title(color=k["ink"], fontSize=13, anchor="start", fontWeight=700))
    st.altair_chart(c, width="stretch")


# --------------------------------------------------------------------------- dashboard v2 components
@contextmanager
def panel(title: str, hint: str = "", right: str = ""):
    """A white card with a title row; everything rendered inside the `with` lands in the card."""
    box = st.container(border=True)
    with box:
        sub = f'<p>{hint}</p>' if hint else ""
        html(f'<div class="pn-h"><div><h4>{title}</h4>{sub}</div><div class="pn-r">{right}</div></div>')
        yield box


def spark(values: list[float], color: str = MAIN, w: int = 96, h: int = 30) -> str:
    """Tiny inline sparkline (SVG) for a KPI tile, with the last point marked."""
    vals = [v for v in values if v == v]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1
    pts = [(i / (len(vals) - 1) * (w - 6) + 3, h - 4 - (v - lo) / rng * (h - 8)) for i, v in enumerate(vals)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"3,{h} " + line + f" {w - 3},{h}"
    lx, ly = pts[-1]
    return (f'<svg class="spk" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<polygon points="{area}" fill="{color}" opacity=".10"/>'
            f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3" fill="{color}" style="stroke:var(--card)" stroke-width="1.5"/></svg>')


def tiles(items: list[dict]) -> None:
    """KPI tiles v2. Each item: label, value, and optional sub, icon, delta (text), delta_tone
    (up | down | flat), spark (list of numbers), tone (brand | good | warn | bad)."""
    def cell(i: dict) -> str:
        delta = (f'<span class="dl {i.get("delta_tone", "flat")}">{i["delta"]}</span>' if i.get("delta") else "")
        sub = f'<small>{i["sub"]}</small>' if i.get("sub") else ""
        sp = spark(i["spark"], i.get("spark_color", MAIN)) if i.get("spark") else ""
        icon = f'<em>{i["icon"]}</em>' if i.get("icon") else ""
        return (f'<div class="tl {i.get("tone", "")}"><div class="tl-top">{icon}<span>{i["label"]}</span></div>'
                f'<div class="tl-mid"><b>{i["value"]}</b>{sp}</div><div class="tl-bot">{delta}{sub}</div></div>')
    html(f'<div class="tg" style="--n:{len(items)}">{"".join(cell(i) for i in items)}</div>')


def topbar(crumb: str, title: str, subtitle: str, right_html: str = "") -> None:
    """Page header v2: breadcrumb, title, subtitle, and status chips on the right."""
    html(f"""
<div class="tb"><div class="tb-l"><div class="tb-c">{crumb}</div><h1>{title}</h1><p>{subtitle}</p></div>
<div class="tb-r">{right_html}</div></div>""")


def status_chips() -> str:
    """Chips for the top bar: simulation mode, data date, pipeline state."""
    run = flow_run()
    out = [chip('<i class="live"></i>' + t("Simulation · completed visits"), "dark")]
    if run:
        ok = run["status"] == "success"
        out.append(chip(f'{"✓" if ok else "✕"} ' + t("Pipeline {date}", date=run["started_at"][:10]),
                        "good" if ok else "bad"))
    return "".join(out)


def sankey_svg(columns: list[list[tuple[str, str, float, str]]], links: list[tuple[str, str, float]],
               width: int = 1000, height: int = 340, unit: str = "visits", headers: list[str] | None = None,
               labels: bool = True, pad: int = 14) -> str:
    """A small Sankey diagram. columns: per column, nodes as (id, label, value, color), top to bottom.
    links: (source id, target id, value). Link ribbons take the source node's color.
    labels=False draws a bare illustration (no names, no numbers)."""
    node_w, top_pad, bottom_pad = 12, (30 if headers else 6), 6
    ncol = len(columns)
    xs = [round(i * (width - node_w - (150 if labels else 8)) / (ncol - 1)) + 4 for i in range(ncol)]
    total = max(sum(n[2] for n in col) for col in columns)
    max_nodes = max(len(col) for col in columns)
    scale = (height - top_pad - bottom_pad - pad * (max_nodes - 1)) / total
    pos = {}
    for ci, col in enumerate(columns):
        used = sum(n[2] for n in col) * scale + pad * (len(col) - 1)
        y = top_pad + (height - top_pad - bottom_pad - used) / 2
        for nid, label, val, color in col:
            h = max(val * scale, 2)
            pos[nid] = {"x": xs[ci], "y": y, "h": h, "c": color, "label": label, "v": val, "out": y, "in": y}
            y += h + pad
    unit = t(unit)
    paths = []
    for s, tgt, v in sorted(links, key=lambda lk: (pos[lk[0]]["y"], pos[lk[1]]["y"])):
        if v <= 0:
            continue
        a, b = pos[s], pos[tgt]
        w = v * scale
        x0, x1 = a["x"] + node_w, b["x"]
        y0, y1 = a["out"] + w / 2, b["in"] + w / 2
        a["out"] += w
        b["in"] += w
        mx = (x0 + x1) / 2
        paths.append(f'<path d="M{x0},{y0:.1f} C{mx},{y0:.1f} {mx},{y1:.1f} {x1},{y1:.1f}" stroke="{a["c"]}" '
                     f'stroke-width="{max(w, 1):.1f}" fill="none" opacity=".28" class="lk">'
                     f'<title>{a["label"]} → {b["label"]}: {v:,.0f} {unit}</title></path>')
    nodes = []
    for p in pos.values():
        ty = p["y"] + p["h"] / 2
        nodes.append(f'<rect x="{p["x"]}" y="{p["y"]:.1f}" width="{node_w}" height="{p["h"]:.1f}" rx="3" fill="{p["c"]}">'
                     f'<title>{p["label"]}: {p["v"]:,.0f} {unit}</title></rect>')
        if labels:
            nodes.append(f'<text x="{p["x"] + node_w + 8}" y="{ty - 2:.1f}" class="sk-l">{p["label"]}</text>'
                         f'<text x="{p["x"] + node_w + 8}" y="{ty + 12:.1f}" class="sk-v">{p["v"]:,.0f}</text>')
    heads = "".join(f'<text x="{x}" y="12" class="sk-h">{t(h).upper()}</text>' for x, h in zip(xs, headers or []))
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" class="sankey" role="img" '
            f'aria-label="{esc(t("Flow of {unit} through the decision", unit=unit))}">{heads}{"".join(paths)}{"".join(nodes)}</svg>')


# --------------------------------------------------------------------------- CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Heebo:wght@400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button p, .stApp td, .stApp th {font-family: 'Inter', 'Heebo', sans-serif;}
header[data-testid="stHeader"] {background: transparent;}
/* Streamlit adds a "link to heading" icon to every HTML heading; these headings are design, not docs */
[data-testid="stHeaderActionElements"] {display: none !important;}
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
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button {background: rgba(255,255,255,.05) !important;
  border-color: rgba(255,255,255,.12) !important;}
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button p {color: #A5B4FC !important;}
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"] {
  background: rgba(109,91,255,.45) !important; border-color: #7C6CFF !important;}
section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"] p {color: #fff !important;}
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label:has(input:not(:checked)) > div:first-of-type {
  background: rgba(255,255,255,.22) !important;}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {color: #A5B4FC !important;}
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
.ph-eyebrow {font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: var(--brand-text);}
.ph h1 {font-size: 2rem; font-weight: 800; letter-spacing: -.03em; margin: .25rem 0 .3rem; color: var(--ink); padding: 0;}
.ph p {color: var(--muted); font-size: 1rem; margin: 0; max-width: 760px;}
.sec {display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; margin: 1.8rem 0 .7rem;
  border-bottom: 1px solid var(--line); padding-bottom: .45rem;}
.sec h3 {font-size: 1.05rem; font-weight: 750; color: var(--ink); margin: 0; padding: 0; letter-spacing: -.01em;}
.sec span {font-size: .8rem; color: var(--faint);}
.foot {font-size: .76rem; color: var(--faint); margin-top: .35rem;}

/* KPI grid */
.kg {display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: .8rem;}
.kc {background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.1rem; position: relative;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 8px 24px -14px rgba(16,24,40,.10); animation: rise .45s ease-out both; overflow: hidden;}
.kc:before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--line);}
.kc.brand:before {background: #5B4CF0;} .kc.good:before {background: #059669;}
.kc.warn:before {background: #D97706;} .kc.bad:before {background: #DC2626;}
.kc span {display: block; font-size: .74rem; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: .06em;}
.kc b {display: block; font-size: 1.75rem; font-weight: 800; color: var(--ink); letter-spacing: -.03em; margin: .25rem 0 .1rem; line-height: 1.15;}
.kc small {display: block; font-size: .76rem; color: var(--faint);}

/* generic card + chips */
.card {background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: 1.35rem 1.5rem;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 8px 24px -12px rgba(16,24,40,.08); animation: rise .45s ease-out both; height: 100%;}
.chip {display: inline-flex; align-items: center; gap: .3rem; font-size: .7rem; font-weight: 700; padding: .2rem .6rem;
  border-radius: 999px; background: var(--soft); color: var(--muted); white-space: nowrap;}
.chip.good {background: #D1FAE5; color: #047857;} .chip.bad {background: #FEE2E2; color: #B91C1C;}
.chip.warn {background: #FEF3C7; color: #B45309;} .chip.brand {background: var(--brand-soft); color: var(--brand-ink);}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 16px;}
div[data-testid="stExpander"] {background: var(--card); border-radius: 14px; border: 1px solid var(--line);}
button[data-baseweb="tab"] p {font-weight: 600;}

/* segment tiles */
.seg {border-radius: 18px; padding: 1.2rem 1.3rem; background: var(--card); border: 1px solid var(--line); height: 100%;
  animation: rise .45s ease-out both; border-top: 5px solid var(--c);}
.seg .t {display: flex; justify-content: space-between; align-items: center;}
.seg .t b {font-size: .95rem; color: var(--ink);}
.seg .big {font-size: 2.1rem; font-weight: 800; letter-spacing: -.03em; color: var(--ink); margin: .5rem 0 0; line-height: 1;}
.seg .big small {font-size: .85rem; font-weight: 600; color: var(--muted); letter-spacing: 0; margin-left: .3rem;}
.seg .meter {height: 8px; background: var(--soft); border-radius: 4px; margin: .8rem 0 .9rem; overflow: hidden;}
.seg .meter div {height: 100%; background: var(--c); border-radius: 4px; animation: grow .8s ease-out;}
.seg .row {display: flex; justify-content: space-between; font-size: .84rem; color: var(--muted); padding: .22rem 0;}
.seg .row b {color: var(--ink);}
.seg .act {margin-top: .75rem; background: var(--soft); border-radius: 10px; padding: .55rem .7rem; font-size: .84rem; color: var(--ink-2);}

/* insight + agent cards */
.ins {background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 1.1rem 1.2rem; height: 100%; animation: rise .45s ease-out both;}
.ins .n {font-size: .7rem; font-weight: 800; color: var(--brand-text); letter-spacing: .1em;}
.ins h4 {font-size: 1rem; font-weight: 750; color: var(--ink); margin: .3rem 0 .45rem; padding: 0; line-height: 1.35;}
.ins p {font-size: .86rem; color: var(--ink-2); line-height: 1.55; margin: 0 0 .6rem;}
.ins .do {font-size: .84rem; color: var(--ink-2); background: var(--brand-soft); border-radius: 10px; padding: .55rem .7rem; line-height: 1.5;}
.ins .do b {color: var(--brand-ink);}
.agent {background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.15rem; margin-bottom: .7rem; animation: rise .45s ease-out both;}
.agent .top {display: flex; align-items: center; gap: .7rem;}
.agent .av {width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; font-size: 1.15rem; background: var(--brand-soft); flex: none;}
.agent .top b {display: block; font-size: .98rem; color: var(--ink);}
.agent .top small {color: var(--muted); font-size: .78rem;}
.agent .io {display: grid; grid-template-columns: 1fr; gap: .35rem; margin: .8rem 0 .6rem;}
.agent .io div {background: var(--soft); border-radius: 10px; padding: .45rem .6rem; font-size: .76rem; color: var(--muted); min-width: 0;}
.agent .io code {font-size: .72rem; color: var(--brand-ink); background: none; padding: 0; overflow-wrap: anywhere; white-space: normal;}
.agent .gate {font-size: .8rem; color: var(--ink-2); line-height: 1.5;}
.agent .chips {display: flex; gap: .4rem; flex-wrap: wrap; margin-top: .6rem;}

/* flow timeline */
.flow {display: flex; flex-wrap: wrap; gap: .35rem; align-items: center;}
.flow .st {font-size: .74rem; font-weight: 600; padding: .35rem .6rem; border-radius: 8px; background: var(--soft); color: var(--ink-2);
  border: 1px solid var(--line); animation: fade .5s ease-out both;}
.flow .st.ok {background: #ECFDF5; border-color: #A7F3D0; color: #065F46;}
.flow .st.gate {background: var(--brand-soft); border-color: var(--brand-line); color: var(--brand-ink);}
.flow .st.fail {background: #FEE2E2; border-color: #FCA5A5; color: #991B1B;}
.flow .ar {color: var(--axis); font-size: .8rem;}

/* compare rows (buyer vs non-buyer) */
.vs {display: grid; grid-template-columns: 1.4fr 1fr 1fr 80px; gap: .6rem; align-items: center; padding: .6rem 0; border-bottom: 1px dashed var(--line-2); font-size: .88rem;}
.vs:last-child {border-bottom: none;}
.vs.h {font-size: .7rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; color: var(--faint); border-bottom: 1px solid var(--line-2);}
.vs .nm {font-weight: 600; color: var(--ink-2);}
.vs .b {color: #047857; font-weight: 700;} .vs .nb {color: var(--muted); font-weight: 600;}
.vs .x {text-align: right; font-weight: 800; color: var(--ink);}

/* checks */
.ck {display: flex; gap: .6rem; align-items: flex-start; padding: .45rem 0; font-size: .86rem; color: var(--ink-2); border-bottom: 1px dashed var(--line-2);}
.ck:last-child {border-bottom: none;}
.ck i {font-style: normal; flex: none; width: 20px; height: 20px; border-radius: 50%; display: grid; place-items: center; font-size: .7rem; font-weight: 800;}
.ck i.ok {background: #D1FAE5; color: #047857;} .ck i.no {background: #FEE2E2; color: #B91C1C;}
.ck small {display: block; color: var(--faint); font-size: .76rem; margin-top: .1rem;}
.md-out {background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: .4rem 1.4rem 1rem;}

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
        color: var(--brand-text); margin: 1.9rem 0 .6rem; display: flex; align-items: center; gap: .55rem;}
.label em {font-style: normal; background: #5B4CF0; color: #fff; border-radius: 6px; padding: .05rem .42rem;}
.story {font-size: 1.12rem; line-height: 1.65; color: var(--ink-2); margin: 0 0 1.1rem;}
.journey {display: flex; height: 34px; border-radius: 10px; overflow: hidden; background: var(--line-2);}
.journey div {display: flex; align-items: center; justify-content: center; font-size: .75rem;
              font-weight: 700; color: #fff; white-space: nowrap; overflow: hidden; animation: grow .8s ease-out;}
.legend {display: flex; gap: 1.1rem; font-size: .78rem; color: var(--muted); margin: .55rem 0 1.2rem; flex-wrap: wrap;}
.legend span:before {content: ""; display: inline-block; width: 9px; height: 9px; border-radius: 3px;
                     margin-right: .4rem; background: var(--c);}
.gauge-wrap {display: flex; flex-direction: column; align-items: center;}
.needle {transform-box: view-box; transform-origin: 120px 120px; animation: sweep 1.1s cubic-bezier(.2,.8,.2,1);}
.score {font-size: 3rem; font-weight: 800; letter-spacing: -.04em; line-height: 1; margin-top: -.6rem;}
.sub {color: var(--muted); font-size: .92rem; text-align: center; margin-top: .3rem;}
.badge {display: inline-block; font-weight: 700; font-size: .85rem; padding: .32rem .85rem; border-radius: 999px; margin-top: .8rem;}
.facts {display: grid; grid-template-columns: 1fr 1fr; gap: .7rem; margin-top: 1.1rem; width: 100%;}
.fact {background: var(--soft); border-radius: 12px; padding: .65rem .8rem; text-align: center;}
.fact b {display: block; font-size: 1.15rem; font-weight: 750;}
.fact span {font-size: .74rem; color: var(--muted);}
.driver {display: grid; grid-template-columns: 1.3fr 2fr 64px; gap: .8rem; align-items: center; padding: .55rem 0;
         border-bottom: 1px dashed var(--line-2);}
.driver:last-child {border-bottom: none;}
.driver .name {font-weight: 600; font-size: .92rem; color: var(--ink-2);}
.driver .name small {display: block; font-weight: 400; color: var(--muted); font-size: .76rem; margin-top: .1rem;}
.track {position: relative; height: 10px; background: var(--soft); border-radius: 6px;}
.track:before {content: ""; position: absolute; left: 50%; top: -4px; bottom: -4px; width: 1px; background: var(--axis);}
.bar {position: absolute; top: 0; height: 100%; border-radius: 6px; animation: grow .8s ease-out;}
.delta {font-weight: 750; font-size: .9rem; text-align: right;}
.action {border-radius: 18px; padding: 1.5rem; color: #fff; position: relative; overflow: hidden; height: 100%;
         animation: rise .5s ease-out both;}
.action .icon {font-size: 2.6rem;}
.action h3 {color: #fff; font-size: 1.55rem; font-weight: 800; letter-spacing: -.02em; margin: .55rem 0 .4rem;}
.action p {color: rgba(255,255,255,.88); margin: 0 0 1rem;}
.rule {background: rgba(255,255,255,.14); border-radius: 12px; padding: .75rem .9rem; font-size: .83rem; color: #fff;}
.rule b {color: #fff;}
.note {font-size: .78rem; color: var(--faint); margin-top: .9rem;}
.cmp-title {font-size: .8rem; font-weight: 700; color: var(--ink-2); margin: .2rem 0 .3rem;}
.cmp {display: grid; grid-template-columns: 1.2fr 2fr 60px; gap: .9rem; align-items: center; padding: .5rem 0;}
.cmp .name {font-size: .86rem; font-weight: 600; color: var(--ink-2);}
.scale {position: relative; height: 8px; background: var(--soft); border-radius: 4px;}
.mk {position: absolute; top: -5px; width: 4px; height: 18px; border-radius: 2px; transform: translateX(-50%);}
.dot {position: absolute; top: 50%; width: 16px; height: 16px; border-radius: 50%; background: #5B4CF0;
      transform: translate(-50%, -50%); border: 3px solid var(--card); box-shadow: 0 0 0 1px #5B4CF0, 0 2px 6px rgba(91,76,240,.5);
      animation: fade .7s ease-out both;}
.cmp .val {font-weight: 750; font-size: .92rem; text-align: right; color: var(--brand-text);}
.cmp-legend {display: flex; gap: 1.2rem; font-size: .75rem; color: var(--muted); margin-top: .5rem; flex-wrap: wrap;}
.cmp-legend span {display: inline-flex; align-items: center; gap: .4rem;}
.cmp-legend i {display: inline-block; width: 10px; height: 10px; border-radius: 50%;}
.cmp-legend u {display: inline-block; width: 4px; height: 12px; border-radius: 2px; text-decoration: none;}
.wi {display: flex; align-items: center; justify-content: space-around; gap: .6rem; text-align: center;}
.wi span {display: block; font-size: .72rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: var(--faint);}
.wi b {display: block; font-size: 2.6rem; font-weight: 800; letter-spacing: -.04em; line-height: 1.1;}
.wi .arrow {font-size: 1.6rem; color: var(--axis);}
.wi-delta {text-align: center; font-weight: 750; font-size: 1rem; margin: .7rem 0 .2rem;}
.wi-action {display: flex; align-items: center; gap: .8rem; background: var(--soft); border-radius: 12px;
            padding: .8rem 1rem; margin-top: 1rem;}
.wi-action .ic {font-size: 1.7rem;}
.wi-action b {display: block; font-size: 1rem;}
.wi-action small {color: var(--muted);}
.flip {display: inline-block; background: #5B4CF0; color: #fff; font-size: .7rem; font-weight: 700;
       padding: .15rem .5rem; border-radius: 999px; margin-left: .4rem; vertical-align: middle;}
.msg {border: 1px solid var(--line); border-left: 5px solid var(--a); border-radius: 16px; padding: 1.2rem 1.4rem;
       background: var(--card); max-width: 560px; animation: rise .45s ease-out both; margin: .4rem 0 .6rem;}
.msg-top {display: flex; align-items: center; gap: .6rem; font-size: 1.3rem;}
.msg h4 {margin: .6rem 0 .35rem; font-size: 1.2rem; font-weight: 800; color: var(--ink);}
.msg p {margin: 0 0 .9rem; color: var(--ink-2); line-height: 1.55;}
.src {font-size: .7rem; font-weight: 700; padding: .2rem .55rem; border-radius: 999px;}
.src.ok {background: #D1FAE5; color: #047857;} .src.fb {background: var(--soft); color: var(--muted);}
.code {display: inline-block; font-family: ui-monospace, monospace; font-weight: 800; font-size: 1.05rem;
       letter-spacing: .08em; border: 2px dashed var(--a); color: var(--a); border-radius: 10px;
       padding: .4rem .8rem; margin: 0 .8rem .9rem 0;}
.code small {display: block; font-family: 'Inter', sans-serif; font-size: .7rem; letter-spacing: 0; font-weight: 600;}
.cta {display: inline-block; background: var(--a); color: #fff; font-weight: 700; border-radius: 10px;
      padding: .55rem 1.1rem; font-size: .92rem;}

/* ---------- v2: cards, tiles, top bar ---------- */
.stMainBlockContainer {max-width: 1320px;}
div[data-testid="stVerticalBlockBorderWrapper"] {background: var(--card); border: 1px solid var(--line) !important; border-radius: 18px !important;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 10px 30px -18px rgba(16,24,40,.16); animation: rise .45s ease-out both;}
.pn-h {display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; margin: .1rem 0 .2rem;}
.pn-h h4 {font-size: .98rem; font-weight: 750; color: var(--ink); margin: 0; padding: 0; letter-spacing: -.01em;}
.pn-h p {font-size: .8rem; color: var(--faint); margin: .15rem 0 0;}
.pn-r {display: flex; gap: .4rem; flex-wrap: wrap; justify-content: flex-end;}
.tb {display: flex; justify-content: space-between; align-items: flex-end; gap: 1.5rem; margin: 0 0 1.3rem; animation: rise .4s ease-out;}
.tb-c {font-size: .74rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: var(--brand-text);}
.tb h1 {font-size: 2.05rem; font-weight: 800; letter-spacing: -.035em; margin: .2rem 0 .3rem; color: var(--ink); padding: 0;}
.tb p {color: var(--muted); font-size: .98rem; margin: 0; max-width: 780px; line-height: 1.55;}
.tb-r {display: flex; gap: .45rem; flex-wrap: wrap; justify-content: flex-end; padding-bottom: .3rem;}
.chip.dark {background: #111033; color: #E0E7FF;}
.chip .live {display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #34D399; box-shadow: 0 0 8px #34D399;}
.tg {display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: .85rem; margin-bottom: .4rem;}
.tl {background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: 1rem 1.1rem .9rem; position: relative; overflow: hidden;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 10px 30px -18px rgba(16,24,40,.16); animation: rise .45s ease-out both;}
.tl:after {content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: var(--line);}
.tl.brand:after {background: linear-gradient(90deg, #7C6CFF, #4338CA);} .tl.good:after {background: #059669;}
.tl.warn:after {background: #D97706;} .tl.bad:after {background: #DC2626;}
.tl-top {display: flex; align-items: center; gap: .5rem;}
.tl-top em {font-style: normal; width: 26px; height: 26px; border-radius: 8px; background: var(--brand-soft); display: grid; place-items: center; font-size: .85rem;}
.tl-top span {font-size: .72rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .07em;}
.tl-mid {display: flex; align-items: flex-end; justify-content: space-between; gap: .5rem; margin: .45rem 0 .25rem;}
.tl-mid b {font-size: 1.85rem; font-weight: 800; color: var(--ink); letter-spacing: -.035em; line-height: 1.05; white-space: nowrap;}
.tl-bot {display: flex; align-items: center; gap: .45rem; flex-wrap: wrap;}
.tl-bot small {font-size: .76rem; color: var(--faint);}
.dl {font-size: .72rem; font-weight: 750; padding: .1rem .45rem; border-radius: 6px;}
.dl.up {background: #DCFCE7; color: #15803D;} .dl.down {background: #FEE2E2; color: #B91C1C;} .dl.flat {background: var(--soft); color: var(--muted);}
.sankey .sk-l {font-size: 12.5px; font-weight: 650; fill: var(--ink-2); paint-order: stroke; stroke: var(--card); stroke-width: 3.5px; stroke-linejoin: round;}
.sankey .sk-v {font-size: 11.5px; fill: var(--muted); font-variant-numeric: tabular-nums; paint-order: stroke; stroke: var(--card); stroke-width: 3.5px; stroke-linejoin: round;}
.sankey .sk-h {font-size: 10.5px; font-weight: 700; fill: var(--faint); letter-spacing: .1em;}
.sankey .lk {transition: opacity .15s;} .sankey .lk:hover {opacity: .55;}
.colhead {display: flex; justify-content: space-between; font-size: .7rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
  color: var(--faint); padding: 0 150px 0 0; margin: .2rem 0 .3rem;}
.callout {display: flex; gap: .8rem; align-items: flex-start; background: linear-gradient(135deg, var(--brand-soft), var(--brand-soft)); border: 1px solid var(--brand-line);
  border-radius: 14px; padding: .85rem 1rem; font-size: .9rem; color: var(--ink-brand); line-height: 1.55;}
.callout .ic {font-size: 1.2rem; line-height: 1.3;}
.callout b {color: var(--brand-ink);}
.pipe svg text {font-family: Inter, system-ui, sans-serif;}
.pipe .ln {font-size: 10.5px; font-weight: 800; fill: var(--faint); letter-spacing: .08em;}
.pipe .sep {stroke: var(--soft); stroke-width: 1;}
.pipe .ar {stroke: var(--axis); stroke-width: 1.6; fill: none;}
.pipe .nd rect {fill: var(--soft); stroke: var(--line); stroke-width: 1.2;}
.pipe .nd.agent rect {fill: var(--brand-soft); stroke: var(--brand-line);}
.pipe .nd.end rect {fill: #ECFDF5; stroke: #A7F3D0;}
.pipe .nd.fail rect {fill: #FEF2F2; stroke: #FCA5A5;}
.pipe .nd.na rect {fill: var(--card); stroke-dasharray: 4 3;}
.pipe .nl {font-size: 11.5px; font-weight: 650; fill: var(--ink);}
.pipe .ni {font-size: 11px; fill: #6366F1;}
.pipe .nd.tool .ni {fill: var(--muted);} .pipe .nd.end .ni {fill: #059669;}
.pipe .gt path {fill: #DCFCE7; stroke: #22C55E; stroke-width: 1.4;}
.pipe .gt.fail path {fill: #FEE2E2; stroke: #EF4444;}
.pipe .gt.na path {fill: var(--card); stroke: var(--axis); stroke-dasharray: 3 2;}
.pipe .gi {font-size: 12px; font-weight: 800; fill: #15803D; text-anchor: middle;}
.pipe .gt.fail .gi {fill: #B91C1C;}
.pipe .gl {font-size: 9.5px; fill: var(--muted); text-anchor: middle; font-family: ui-monospace, monospace !important;}
.pipe g {cursor: default;} .pipe g:hover rect, .pipe g:hover path {filter: brightness(.96);}
[data-testid="stSidebarHeader"] {padding-bottom: .4rem;}
[data-testid="stSidebarHeader"] img {height: 44px !important; max-width: 220px;}

@media (max-width: 900px) {
.tg {grid-template-columns: repeat(2, minmax(0, 1fr));}
.tb {flex-direction: column; align-items: flex-start;}
.colhead {padding-right: 0;}
.kg {grid-template-columns: repeat(2, minmax(0, 1fr));}
.vs {grid-template-columns: 1.2fr 1fr 1fr 60px;}
}
@media (max-width: 640px) {
.hero {padding: 1.5rem;} .hero h1 {font-size: 1.9rem;}
.driver {grid-template-columns: 1fr 1fr 58px;}
}
</style>
"""


# Neutral colors as CSS variables, so dark mode only swaps the values. Accent colors (segments, actions,
# brand gradients) stay the same in both themes.
THEME_VARS = {
    "light": {"--bg": "#F4F5FA", "--card": "#FFFFFF", "--soft": "#F4F5F9", "--line": "#E6E8F0",
              "--line-2": "#EEF0F6", "--brand-soft": "#EEF0FF", "--brand-line": "#C7D2FE", "--axis": "#CBD5E1",
              "--ink": "#111827", "--ink-2": "#374151", "--muted": "#6B7280", "--faint": "#9CA3AF",
              "--brand-ink": "#4338CA", "--brand-text": "#5B4CF0", "--ink-brand": "#1E1B4B"},
    "dark": {"--bg": "#0B1020", "--card": "#131A2D", "--soft": "#1A2238", "--line": "#273049",
             "--line-2": "#1F2840", "--brand-soft": "#221F4D", "--brand-line": "#3D3790", "--axis": "#3A4560",
             "--ink": "#F1F5F9", "--ink-2": "#CBD5E1", "--muted": "#94A3B8", "--faint": "#7A859C",
             "--brand-ink": "#A5B4FC", "--brand-text": "#8F84FF", "--ink-brand": "#E0E7FF"},
}

# Dark mode: Streamlit's own widgets are themed light by config, so they get matching colors here.
DARK_CSS = """
<style>
.stApp {background: var(--bg) !important; color: var(--ink-2);}
[data-testid="stMarkdownContainer"], [data-testid="stText"] {color: var(--ink-2);}
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] strong {color: var(--ink);}
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {color: var(--ink-2) !important;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: var(--muted) !important;}
[data-testid="stMarkdownContainer"] code {background: var(--soft); color: var(--brand-ink);}
button[data-testid^="stBaseButton-secondary"], [data-testid="stButtonGroup"] button,
[data-testid="stDownloadButton"] button {
  background: var(--card) !important; color: var(--ink-2) !important; border-color: var(--line) !important;}
[data-testid="stButtonGroup"] button p, [data-testid="stButtonGroup"] button span {color: inherit !important;}
button[data-testid^="stBaseButton-secondary"]:hover, [data-testid="stButtonGroup"] button:hover {
  border-color: #8F84FF !important; color: var(--ink) !important;}
[data-testid="stButtonGroup"] button[data-selected="true"], [data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"] {
  background: rgba(124,108,255,.20) !important; color: #D4CFFF !important; border-color: #7C6CFF !important;}
button[data-testid^="stBaseButton-secondary"]:disabled {opacity: .45;}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"],
.stNumberInput input, .stTextInput input, textarea {background: var(--soft) !important; color: var(--ink) !important;
  border-color: var(--line) !important;}
[data-baseweb="select"] *, [data-baseweb="input"] input {color: var(--ink) !important;}
/* Streamlit 1.67 draws selectboxes and multiselects with react-aria: the closed box is its role="group" */
.react-aria-ComboBox > [role="group"] {background: var(--soft) !important; border-color: var(--line) !important;}
.react-aria-ComboBox input, .react-aria-ComboBox button {color: var(--ink) !important;}
input::placeholder, textarea::placeholder {color: var(--faint) !important;}
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] {background: var(--soft) !important; color: var(--ink-2) !important;}
[data-baseweb="popover"] > div, [data-baseweb="popover"] ul, [data-baseweb="menu"], [role="listbox"] {
  background: var(--card) !important; color: var(--ink-2) !important;}
[role="option"] {color: var(--ink-2) !important;}
[role="option"]:hover, [role="option"][aria-selected="true"] {background: var(--soft) !important;}
[data-baseweb="tag"] {background: rgba(124,108,255,.25) !important;}
[data-baseweb="tag"] span {color: #E0E7FF !important;}
button[data-baseweb="tab"] p {color: var(--muted);}
button[data-baseweb="tab"][aria-selected="true"] p {color: var(--brand-text);}
[data-baseweb="tab-border"] {background: var(--line) !important;}
div[data-testid="stExpander"] details, div[data-testid="stExpander"] summary {background: var(--card); color: var(--ink-2);}
div[data-testid="stExpander"] summary:hover {color: var(--ink);}
[data-testid="stAlertContainer"] {background: rgba(148,163,184,.12) !important; color: var(--ink-2) !important;}
[data-testid="stAlertContainer"] p {color: var(--ink-2) !important;}
[data-testid="stDataFrame"] {filter: invert(.88) hue-rotate(180deg);}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"], [data-testid="stSliderThumbValue"] {color: var(--ink-2) !important;}
#vg-tooltip-element {background: var(--card) !important; color: var(--ink) !important; border-color: var(--line) !important;}
#vg-tooltip-element td.key {color: var(--muted) !important;}
[data-testid="stSpinner"] {color: var(--ink-2);}
div[data-testid="stVerticalBlockBorderWrapper"] {box-shadow: 0 1px 2px rgba(0,0,0,.3), 0 10px 30px -18px rgba(0,0,0,.6);}
.tl, .kc, .card {box-shadow: 0 1px 2px rgba(0,0,0,.3), 0 10px 30px -18px rgba(0,0,0,.6);}
.chip {background: var(--soft); color: var(--muted);}
.chip.good {background: rgba(16,185,129,.16); color: #6EE7B7;} .chip.bad {background: rgba(239,68,68,.16); color: #FCA5A5;}
.chip.warn {background: rgba(245,158,11,.16); color: #FCD34D;} .chip.brand {background: rgba(124,108,255,.18); color: #C7D2FE;}
.chip.dark {background: #2A2766; color: #E0E7FF;}
.dl.up {background: rgba(16,185,129,.16); color: #6EE7B7;} .dl.down {background: rgba(239,68,68,.16); color: #FCA5A5;}
.dl.flat {background: var(--soft); color: var(--muted);}
.ck i.ok {background: rgba(16,185,129,.18); color: #6EE7B7;} .ck i.no {background: rgba(239,68,68,.18); color: #FCA5A5;}
.flow .st.ok {background: rgba(16,185,129,.14); border-color: rgba(16,185,129,.35); color: #6EE7B7;}
.flow .st.fail {background: rgba(239,68,68,.14); border-color: rgba(239,68,68,.35); color: #FCA5A5;}
.src.ok {background: rgba(16,185,129,.16); color: #6EE7B7;}
.pipe .gt path {fill: rgba(34,197,94,.18);} .pipe .gi {fill: #6EE7B7;}
.pipe .nd.end rect {fill: rgba(16,185,129,.14); stroke: rgba(16,185,129,.4);}
.pipe .nd.fail rect {fill: rgba(239,68,68,.14);}
.cfg-b.lock {background: rgba(245,158,11,.16) !important; color: #FCD34D !important;}
.cfg-b.live, .cfg-ok i.y {background: rgba(16,185,129,.16) !important; color: #6EE7B7 !important;}
.cfg-ok i.n {background: rgba(239,68,68,.16) !important; color: #FCA5A5 !important;}
.cfg-tpl span {background: #E0E7FF !important; color: #111827 !important;}
</style>
"""

# Hebrew: the page reads right to left. Charts, tables, SVG drawings and scales keep left to right, the way
# numbers and axes are read in Hebrew too; text inside them still renders correctly.
RTL_CSS = """
<style>
.stMainBlockContainer, [data-testid="stSidebarUserContent"], [data-testid="stSidebarNav"], .lp {direction: rtl;}
.stApp [data-testid="stVegaLiteChart"], .stApp .vega-embed, [data-testid="stDataFrame"], .stApp svg,
.sf-bar, .cfg-scale, .cfg-ticks, .track, .scale, .journey, .meter, .lbar .tr, [data-testid="stSlider"] {direction: ltr;}
/* the toggle's knob slides with a left-to-right transform: keep the switch itself left to right */
[data-testid="stCheckbox"] label > div:first-of-type {direction: ltr;}
.tl-mid b, .cfg-v, .wi b, .score, .numbers b, .f-score b, .sf-p, .stat b {direction: ltr; unicode-bidi: isolate;}
.agent-text, .md-out, .ins p, .ins h4, .ins .do, .msg h4, .msg p, .f-msg h4, .f-msg p {unicode-bidi: plaintext;}
.tl-mid {flex-direction: row;}
.cc-t th, .cc-t td {text-align: left !important;}
.cc-t th:first-child, .cc-t td:first-child {text-align: right !important;}
.cfg-mx th {text-align: right !important;}
.vs .x, .sf-p, .delta, .cmp .val {text-align: left;}
.side-card i {margin-right: 0; margin-left: .4rem;}
.flip {margin-left: 0; margin-right: .4rem;}
.legend span:before {margin-right: 0; margin-left: .4rem;}
.trust span:before {margin-right: 0; margin-left: .4rem;}
.colhead {padding: 0 0 0 150px;}
.frame, .float, .pnode {text-align: right;}
</style>
"""


def inject_css() -> None:
    """The shared CSS, the theme's color variables, and the dark and right-to-left additions when they apply."""
    theme = THEME_VARS["dark" if is_dark() else "light"]
    html(CSS)
    html("<style>:root {" + " ".join(f"{k}: {v};" for k, v in theme.items()) + "}</style>")
    if is_dark():
        html(DARK_CSS)
    if is_he():
        html(RTL_CSS)
