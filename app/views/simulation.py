"""Visit simulation: replay one completed test visit, score it with the main model (no PageValues),
explain what drove the score, show the decision of the fixed rule, and let the intervention agent
write the message. The what-if lab re-scores an edited copy of the visit."""
from __future__ import annotations

import math
import os
from html import escape

import pandas as pd
import streamlit as st

from app import llm_quota, ui
from app.ui import ACTIONS, MONTHS, SEGMENTS, html, pct
from src.agents.intervention_agent import ACTIONS as ACTIONS_AGENT
from src.agents.intervention_agent import input_from_row, write_message
from src.tools.decision import decide
from src.tools.model_tools import CATEGORICAL, engineer_features

VISITOR = {"Returning_Visitor": "returning visitor", "New_Visitor": "new visitor", "Other": "visitor"}
VISITOR_FILTER = {"All": "All visitors", "Returning_Visitor": "Returning visitors",
                  "New_Visitor": "New visitors", "Other": "Other"}
# Factors used to explain a score: label -> columns swapped together for a "typical" visitor
FACTORS = {
    "Product browsing": ["ProductRelated", "ProductRelated_Duration"],
    "Exit rate of pages viewed": ["ExitRates"],
    "Bounce rate of pages viewed": ["BounceRates"],
    "Month of the visit": ["Month"],
    "Visitor type": ["VisitorType"],
    "Account & admin pages": ["Administrative", "Administrative_Duration"],
    "Information pages": ["Informational", "Informational_Duration"],
    "Holiday proximity": ["SpecialDay"],
    "Traffic source": ["TrafficType"],
    "Weekend visit": ["Weekend"],
}
# Metrics on the buyer / non-buyer comparison strip: column -> (label, formatter)
COMPARE = {
    "ProductRelated": ("Product pages", lambda v: f"{v:.0f}"),
    "ProductRelated_Duration": ("Time on product pages", lambda v: f"{v / 60:.1f}m"),
    "ExitRates": ("Exit rate · lower is better", lambda v: f"{v:.1%}"),
    "BounceRates": ("Bounce rate · lower is better", lambda v: f"{v:.1%}"),
}

ui.require_artifacts()
cfg = ui.config()
model = ui.models()[0]
meta = ui.read_json("scientist_dir", "model_meta.json") or {}
th = cfg["thresholds"]
lo, hi = th["unlikely_below"], th["buyer_from"]


@st.cache_data
def reference_values():
    df = ui.features()
    train = df[df["split"] == "train"]
    typical = {c: (train[c].mode()[0] if c in CATEGORICAL else float(train[c].median()))
               for cols in FACTORS.values() for c in cols}
    compare = {c: {"buyer": float(train.loc[train["Revenue"], c].median()),
                   "non": float(train.loc[~train["Revenue"], c].median()),
                   "max": float(train[c].quantile(0.95))}
               for c in COMPARE}
    return float(df["Revenue"].mean()), typical, compare


sessions = ui.scored_test()
base_rate, typical, compare = reference_values()
roc = meta.get("test_metrics", {}).get("main", {}).get("roc_auc", float("nan"))
peer_rate = sessions.groupby("segment")["Revenue"].mean().to_dict()
first_hesitant = next((i for i in range(len(sessions))
                       if sessions.at[i, "segment"] == "hesitant"
                       and sessions.at[i, "VisitorType"] == "Returning_Visitor"), 0)


def explain(row: pd.DataFrame, proba: float) -> list[tuple[str, float, list[str]]]:
    """Score impact of each factor: swap it for a typical visitor's value and re-score."""
    out = []
    for name, cols in FACTORS.items():
        alt = row.copy()
        for c in cols:
            alt[c] = typical[c]
        alt = engineer_features(alt)
        out.append((name, proba - float(model.predict_proba(alt)[:, 1][0]), cols))
    return sorted(out, key=lambda t: abs(t[1]), reverse=True)


def describe(cols: list[str], s: pd.Series) -> str:
    c = cols[0]
    if c == "ProductRelated":
        return (f"{int(s[c])} pages, {s['ProductRelated_Duration'] / 60:.0f} min "
                f"(typical {typical[c]:.0f} pages, {typical['ProductRelated_Duration'] / 60:.0f} min)")
    if c in ("Administrative", "Informational"):
        return f"{int(s[c])} pages (typical {typical[c]:.0f})"
    if c in ("ExitRates", "BounceRates"):
        return f"{s[c]:.1%} (typical {typical[c]:.1%})"
    if c == "Month":
        return f"{MONTHS.get(s[c], s[c])} (most common: {MONTHS.get(typical[c], typical[c])})"
    if c == "VisitorType":
        return VISITOR.get(s[c], s[c]).capitalize()
    if c == "SpecialDay":
        return "Close to a holiday" if s[c] > 0 else "Not near a holiday"
    if c == "Weekend":
        return "Yes" if s[c] else "No"
    return f"Source #{s[c]}"


def gauge_svg(p: float, color: str) -> str:
    cx, cy, r = 120, 120, 92

    def pt(v, rr=r):
        a = math.pi * (1 - v)
        return cx + rr * math.cos(a), cy - rr * math.sin(a)

    def tick(v):
        if v in (0, 1):  # ends: label just below the arc end
            x, y = pt(v)[0], cy + 16
        else:            # middle: label outside the arc
            x, y = pt(v, r + 20)
            y += 4
        return f'<text x="{x:.0f}" y="{y:.0f}" font-size="10" fill="#9CA3AF" text-anchor="middle">{v:.0%}</text>'

    def arc(v1, v2, col):
        (x1, y1), (x2, y2) = pt(v1), pt(v2)
        return (f'<path d="M {x1:.1f} {y1:.1f} A {r} {r} 0 0 1 {x2:.1f} {y2:.1f}" '
                f'stroke="{col}" stroke-width="18" fill="none" stroke-linecap="butt"/>')

    ticks = "".join(tick(v) for v in (0, lo, hi, 1))
    return f"""
<svg viewBox="0 0 240 142" width="100%" style="max-width:330px">
{arc(0, lo, "#E2E8F0")}{arc(lo, hi, "#FCD34D")}{arc(hi, 1, "#6EE7B7")}
{ticks}
<g class="needle" style="transform: rotate({min(max(p, 0), 1) * 180:.1f}deg)">
<line x1="{cx}" y1="{cy}" x2="{cx - r + 14}" y2="{cy}" stroke="#111827" stroke-width="4" stroke-linecap="round"/>
</g>
<circle cx="{cx}" cy="{cy}" r="9" fill="#111827"/><circle cx="{cx}" cy="{cy}" r="4" fill="{color}"/>
</svg>"""


# --------------------------------------------------------------------------- hero
html(f"""
<div class="hero">
<span class="pill"><i></i>Simulation mode · completed visits</span>
<h1>Visit simulation</h1>
<p>Replay a visit the model never saw, see how likely it is to end in a purchase, and whether the store should step in.</p>
<div class="stats">
<div class="stat"><b>{len(sessions):,}</b><span>unseen test visits</span></div>
<div class="stat"><b>{base_rate:.1%}</b><span>of visits end in a purchase</span></div>
<div class="stat"><b>{roc:.2f}</b><span>ROC-AUC on test data</span></div>
<div class="stat"><b>0</b><span>uses of PageValues</span></div>
</div>
</div>
""")

# --------------------------------------------------------------------------- step 1: pick
html('<div class="label"><em>1</em>Pick a visit</div>')
with st.container(border=True):
    c1, c2, c3 = st.columns([1.3, 1, 1])
    visitor_filter = c1.selectbox("Visitor type", list(VISITOR_FILTER), format_func=VISITOR_FILTER.get)
    pool = sessions if visitor_filter == "All" else sessions[sessions["VisitorType"] == visitor_filter]

    # The number input owns st.session_state.pick. Streamlit drops widget state when the user is on
    # another page, so the chosen visit is also kept in sim_visit (the session explorer sets it too).
    def _random_visit():
        st.session_state.pick = int(pool.sample(1).index[0])

    if "pick" not in st.session_state:
        st.session_state.pick = int(st.session_state.get("sim_visit", first_hesitant))
    if st.session_state.pick not in pool.index and st.session_state.get("last_filter", visitor_filter) != visitor_filter:
        st.session_state.pick = int(pool.index[0])
    st.session_state.last_filter = visitor_filter

    c2.number_input("Visit number", min_value=0, max_value=len(sessions) - 1, step=1, key="pick",
                    help="Visits from the held-out test set. The model never saw them during training.")
    c3.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    c3.button("🎲  Replay a random visit", width="stretch", type="primary", on_click=_random_visit)
    if st.session_state.pick not in pool.index:
        st.caption("This visit doesn't match the visitor filter. Showing it anyway.")

i = int(st.session_state.pick)
st.session_state.sim_visit = i
row = sessions.loc[[i], ui.features().columns]
s = row.iloc[0]
proba = float(sessions.at[i, "proba"])
result = decide(proba, s["VisitorType"], cfg)
seg = SEGMENTS[result["segment"]]
icon, action, why = ACTIONS[result["intervention"]]

# --------------------------------------------------------------------------- step 2 + 3
left, right = st.columns([1.45, 1], gap="medium")
with left:
    html('<div class="label"><em>2</em>What the visitor did</div>')
    extras = (["on a weekend"] if s["Weekend"] else []) + (["close to a holiday"] if s["SpecialDay"] > 0 else [])
    story = (f"A <b>{VISITOR.get(s['VisitorType'], 'visitor')}</b> spent <b>{s['TotalDuration'] / 60:.1f} minutes</b> "
             f"on the store in <b>{MONTHS.get(s['Month'], s['Month'])}</b>{', ' + ' and '.join(extras) if extras else ''}, "
             f"viewing <b>{int(s['TotalPages'])} pages</b>, <b>{int(s['ProductRelated'])}</b> of them product pages.")
    tot = max(s["TotalDuration"], 1e-9)
    parts = [("Account & admin", s["Administrative_Duration"], "#8B5CF6"),
             ("Information", s["Informational_Duration"], "#38BDF8"),
             ("Product", s["ProductRelated_Duration"], "#5B4CF0")]
    bars = "".join(f'<div style="width:{v / tot * 100:.2f}%;background:{c}">{f"{v / tot:.0%}" if v / tot > .08 else ""}</div>'
                   for _, v, c in parts if v > 0) or '<div style="width:100%;color:#6B7280">No time recorded</div>'
    legend = "".join(f'<span style="--c:{c}">{n} · {v / 60:.1f} min</span>' for n, v, c in parts)

    def at(v, top):  # position on a 0..top scale, clamped to the bar
        return min(max(v / top, 0), 1) * 100 if top > 0 else 0

    cmp_rows = []
    for col, (label, fmt) in COMPARE.items():
        c = compare[col]
        top = max(c["max"], c["buyer"], c["non"], 1e-9)
        cmp_rows.append(
            f'<div class="cmp"><div class="name">{label}</div><div class="scale">'
            f'<div class="mk" style="left:{at(c["non"], top):.1f}%;background:#94A3B8" title="Typical non-buyer: {fmt(c["non"])}"></div>'
            f'<div class="mk" style="left:{at(c["buyer"], top):.1f}%;background:#10B981" title="Typical buyer: {fmt(c["buyer"])}"></div>'
            f'<div class="dot" style="left:{at(s[col], top):.1f}%" title="This visit: {fmt(s[col])}"></div>'
            f'</div><div class="val">{fmt(s[col])}</div></div>')
    html(f"""
<div class="card">
<p class="story">{story}</p>
<div class="journey">{bars}</div>
<div class="legend">{legend}</div>
<div class="cmp-title">Compared with other visitors</div>
{''.join(cmp_rows)}
<div class="cmp-legend"><span><i style="background:#5B4CF0"></i>This visit</span>
<span><u style="background:#10B981"></u>Typical buyer</span>
<span><u style="background:#94A3B8"></u>Typical non-buyer</span></div>
</div>
""")

with right:
    html('<div class="label"><em>3</em>Purchase probability</div>')
    ratio = proba / base_rate
    if ratio >= 1.05:
        vs_big, vs_small = f"{ratio:.1f}×", "the average visitor's chance"
    elif ratio > .95:
        vs_big, vs_small = "≈ 1×", "same as the average visitor"
    elif ratio >= .1:
        vs_big, vs_small = f"{1 / ratio:.0f}× lower", "than the average visitor"
    else:
        vs_big, vs_small = "< 0.1×", "the average visitor's chance"
    html(f"""
<div class="card"><div class="gauge-wrap">
{gauge_svg(proba, seg['color'])}
<div class="score" style="color:{seg['color']}">{pct(proba)}</div>
<div class="sub">chance this visit ends in a purchase</div>
<span class="badge" style="color:{seg['color']};background:{seg['soft']}">{seg['label']}</span>
<div class="facts">
<div class="fact"><b>{vs_big}</b><span>{vs_small}</span></div>
<div class="fact"><b>{peer_rate.get(result['segment'], 0):.0%}</b><span>of {seg['label'].lower()} test visits actually bought</span></div>
</div>
</div></div>
""")

# --------------------------------------------------------------------------- step 4 + 5
left, right = st.columns([1.45, 1], gap="medium")
with left:
    html('<div class="label"><em>4</em>Why the model thinks so</div>')
    drivers = explain(row, proba)[:5]
    scale = max(abs(d) for _, d, _ in drivers) or 1
    lines = []
    for name, d, cols in drivers:
        w = abs(d) / scale * 50
        col = "#10B981" if d >= 0 else "#EF4444"
        pos = f"left:50%;width:{w:.1f}%" if d >= 0 else f"left:{50 - w:.1f}%;width:{w:.1f}%"
        lines.append(f'<div class="driver"><div class="name">{name}<small>{describe(cols, s)}</small></div>'
                     f'<div class="track"><div class="bar" style="{pos};background:{col}"></div></div>'
                     f'<div class="delta" style="color:{col}">{d * 100:+.1f} pts</div></div>')
    html(f"""
<div class="card">
{''.join(lines)}
<div class="note">Each factor was swapped for a typical visitor's value and the visit re-scored. Green raised the
purchase probability, red lowered it.</div>
</div>
""")

with right:
    html('<div class="label"><em>5</em>Recommended action</div>')
    grad = {"buyer": "linear-gradient(135deg,#047857,#10B981)",
            "hesitant": "linear-gradient(135deg,#B45309,#F59E0B)",
            "unlikely": "linear-gradient(135deg,#334155,#64748B)"}[result["segment"]]
    html(f"""
<div class="action" style="background:{grad}">
<div class="icon">{icon}</div>
<h3>{action}</h3>
<p>{why}</p>
<p>{seg['meaning']}</p>
<div class="rule"><b>Decision rule</b>, fixed before training:<br>
≥ {hi:.0%} likely buyer → no action<br>
{lo:.0%}–{hi:.0%} hesitant → coupon if returning, chat if new<br>
&lt; {lo:.0%} unlikely → no action</div>
</div>
""")

# --------------------------------------------------------------------------- step 5b: agent message
if result["intervention"] in ACTIONS_AGENT:
    html('<div class="label"><em>✍</em>What the visitor would see · written by the intervention agent</div>')
    agent_key = f"agent_msg_{i}"
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        c1.caption("The rule above already decided the action. The agent only writes the wording; the discount "
                   "and code come from config and are checked before anything is shown.")
        if c2.button("✍️  Write the message", key=f"btn_{i}", type="primary", width="stretch"):
            refused = llm_quota.take_llm_call(cfg) if os.getenv("OPENAI_API_KEY") else None
            with st.spinner("The agent is writing..."):
                st.session_state[agent_key] = write_message(input_from_row(i, s, proba, cfg), cfg,
                                                            use_llm=refused is None)
            st.session_state[f"{agent_key}_capped"] = refused
        if os.getenv("OPENAI_API_KEY"):
            c2.caption(f"{llm_quota.remaining(cfg)} AI-written messages left in this session")
        m = st.session_state.get(agent_key)
        capped = st.session_state.get(f"{agent_key}_capped")
        if m is not None:
            accent = "#B45309" if m.intervention == "coupon" else "#4338CA"
            code = (f'<div class="code">{m.coupon_code}<small>{m.discount_pct}% off · valid {m.valid_hours} h</small></div>'
                    if m.coupon_code else "")
            src = (f'<span class="src ok">Agent · {m.model} · {m.seconds:.1f}s · passed the gate</span>'
                   if m.source == "agent" else '<span class="src fb">Fallback template</span>')
            html(f"""
<div class="msg" style="--a:{accent}">
<div class="msg-top">{'🎟️' if m.intervention == 'coupon' else '💬'} {src}</div>
<h4>{escape(m.headline)}</h4>
<p>{escape(m.message)}</p>
{code}
<span class="cta">{escape(m.cta)}</span>
</div>
""")
            if capped:
                st.caption(f"Fallback template shown because {capped}. This public demo caps AI calls to "
                           "protect the API credit; the rule's decision is the same either way.")
            elif m.problems:
                st.caption("Why the fallback was used: " + "; ".join(p[:140] for p in m.problems))

# --------------------------------------------------------------------------- step 6: what-if lab
html('<div class="label"><em>6</em>What-if lab · change the visit, watch the decision</div>')
keys = {k: f"wi_{k}_{i}" for k in ("pp", "min", "exit", "month")}  # per-visit keys reset on a new visit


def _reset_what_if():
    for k in keys.values():
        st.session_state.pop(k, None)


left, right = st.columns([1.45, 1], gap="medium")
with left:
    with st.container(border=True):
        a, b = st.columns(2)
        pp = a.slider("Product pages viewed", 0, int(max(150, s["ProductRelated"] * 1.5)),
                      int(s["ProductRelated"]), key=keys["pp"])
        mins = b.slider("Minutes on product pages", 0.0, float(max(120.0, round(s["ProductRelated_Duration"] / 60 * 1.5))),
                        float(round(s["ProductRelated_Duration"] / 60, 1)), step=0.5, format="%.1f", key=keys["min"])
        a, b = st.columns(2)
        exit_rate = a.slider("Exit rate of pages viewed (%)", 0.0, 20.0, float(round(s["ExitRates"] * 100, 1)),
                             step=0.1, format="%.1f", key=keys["exit"],
                             help="Lower means the visitor stayed on pages that rarely end a visit.")
        month_opts = [m for m in MONTHS if m in set(sessions["Month"])]
        month = b.selectbox("Month", month_opts, index=month_opts.index(s["Month"]),
                            format_func=MONTHS.get, key=keys["month"])
        st.button("↺  Reset to the real visit", on_click=_reset_what_if)

alt = row.copy()
alt["ProductRelated"], alt["ProductRelated_Duration"] = pp, mins * 60
alt["ExitRates"], alt["Month"] = exit_rate / 100, month
p_alt = float(model.predict_proba(engineer_features(alt))[:, 1][0])
r_alt = decide(p_alt, s["VisitorType"], cfg)
seg_alt = SEGMENTS[r_alt["segment"]]
icon_alt, action_alt, _ = ACTIONS[r_alt["intervention"]]
d = (p_alt - proba) * 100
d_col = "#10B981" if d > 0.05 else "#EF4444" if d < -0.05 else "#9CA3AF"
flipped = '<span class="flip">decision changed</span>' if r_alt["intervention"] != result["intervention"] or \
    r_alt["segment"] != result["segment"] else ""

with right:
    html(f"""
<div class="card">
<div class="wi">
<div><span>Real visit</span><b style="color:{seg['color']}">{pct(proba)}</b>
<span class="badge" style="color:{seg['color']};background:{seg['soft']}">{seg['label']}</span></div>
<div class="arrow">→</div>
<div><span>What-if</span><b style="color:{seg_alt['color']}">{pct(p_alt)}</b>
<span class="badge" style="color:{seg_alt['color']};background:{seg_alt['soft']}">{seg_alt['label']}</span></div>
</div>
<div class="wi-delta" style="color:{d_col}">{d:+.1f} pts</div>
<div class="wi-action"><div class="ic">{icon_alt}</div>
<div><b>{action_alt}{flipped}</b><small>Action the rule would take for this version of the visit</small></div></div>
</div>
""")

# --------------------------------------------------------------------------- check
html('<div class="label"><em>✓</em>Check the model</div>')
with st.expander("🔍  Reveal what this visitor actually did"):
    if bool(s["Revenue"]):
        st.success("✅ This visitor **bought**.")
    else:
        st.info("This visitor **left without buying**.")
