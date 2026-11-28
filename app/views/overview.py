"""Overview: the held-out test set through the model and the fixed rule, at a glance.

Everything on this page follows the filter bar at the top."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app import ui
from app.ui import ACTION_COLOR, ACTION_LABEL, SEG_ORDER, SEGMENTS, html

ui.require_artifacts()
cfg = ui.config()
test_all = ui.scored_test()
ev = ui.read_json("scientist_dir", "evaluation.json") or {}
main_m = ev.get("test_metrics", {}).get("main", {})
th = cfg["thresholds"]
coupon_cfg = cfg["intervention_agent"]["coupon"]
months_all = [m for m in ui.MONTH_ORDER if m in set(test_all["Month"])]

ui.topbar("Dashboard · Overview", "Command center",
          f"{len(test_all):,} completed visits the model never saw, scored and passed through the fixed rule. "
          "Use the filters to look at one audience; every number and chart below follows them.",
          ui.status_chips())

# --------------------------------------------------------------------------- filter bar
with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.35, 2.2, 1.1, .55], vertical_alignment="bottom")
    vis = f1.pills("Visitor", list(ui.VISITOR), selection_mode="multi", format_func=ui.VISITOR.get, key="ov_vis")
    mon = f2.multiselect("Months", months_all, placeholder="All months", format_func=ui.MONTHS.get, key="ov_mon")
    day = f3.pills("Day", ["Weekday", "Weekend"], selection_mode="multi", key="ov_day")

    def _clear():
        for k in ("ov_vis", "ov_mon", "ov_day"):
            st.session_state.pop(k, None)

    f4.button("Reset", on_click=_clear, width="stretch", icon=":material/restart_alt:")

test = test_all
if vis:
    test = test[test["VisitorType"].isin(vis)]
if mon:
    test = test[test["Month"].isin(mon)]
if day and len(day) == 1:
    test = test[test["Weekend"].astype(bool) == (day[0] == "Weekend")]
filtered = len(test) < len(test_all)
if test.empty:
    st.info("No test visits match these filters.")
    st.stop()

# --------------------------------------------------------------------------- KPI tiles
by_m = (test.groupby("Month").agg(visits=("Revenue", "size"), actual=("Revenue", "mean"), pred=("proba", "mean"),
                                  act=("action", lambda a: (a != "none").mean()))
        .reindex([m for m in ui.MONTH_ORDER if m in set(test["Month"])]))
rate, rate_all = test["Revenue"].mean(), test_all["Revenue"].mean()
n_coupon, n_chat = int((test["action"] == "coupon").sum()), int((test["action"] == "chat").sum())
flagged = test["segment"] != "unlikely"
reach = test.loc[flagged, "Revenue"].sum() / max(test["Revenue"].sum(), 1)
gap = test["proba"].mean() - rate


def pp(x: float) -> str:
    return f"{x * 100:+.1f} pts"


ui.tiles([
    {"label": "Visits", "icon": "👥", "value": f"{len(test):,}", "tone": "brand",
     "sub": "of all test visits" if filtered else "held-out test set",
     "delta": f"{len(test) / len(test_all):.0%}" if filtered else None, "delta_tone": "flat",
     "spark": by_m["visits"].tolist()},
    {"label": "Purchase rate", "icon": "🛍️", "value": f"{rate:.1%}", "sub": "vs all test visits" if filtered else "actual",
     "delta": pp(rate - rate_all) if filtered else None,
     "delta_tone": "up" if rate - rate_all > .005 else "down" if rate - rate_all < -.005 else "flat",
     "spark": by_m["actual"].tolist(), "spark_color": ui.BOUGHT},
    {"label": "Mean predicted", "icon": "🎯", "value": f"{test['proba'].mean():.1%}", "sub": "gap to actual",
     "delta": pp(gap), "delta_tone": "flat" if abs(gap) < .02 else "down", "spark": by_m["pred"].tolist()},
    {"label": "Visits to act on", "icon": "⚡", "value": f"{n_coupon + n_chat:,}", "tone": "warn",
     "sub": f"{n_coupon} coupons · {n_chat} chats", "delta": f"{(n_coupon + n_chat) / len(test):.0%}", "delta_tone": "flat",
     "spark": by_m["act"].tolist(), "spark_color": "#D97706"},
    {"label": "Buyers in view", "icon": "🔭", "value": f"{reach:.0%}", "tone": "good",
     "sub": f"of buyers flagged in {flagged.mean():.0%} of visits",
     "delta": f"{reach / max(flagged.mean(), 1e-9):.1f}× lift", "delta_tone": "up"},
])

# --------------------------------------------------------------------------- decision flow (Sankey)
seg_n = test["segment"].value_counts()
act_n = test["action"].value_counts()
out_n = test["Revenue"].value_counts()
OUT = {True: ("Bought", ui.BOUGHT), False: ("Left without buying", "#CBD5E1")}
columns = [
    [("all", "All visits", len(test), "#312E81")],
    [(s, SEGMENTS[s]["label"], int(seg_n.get(s, 0)), SEGMENTS[s]["color"]) for s in SEG_ORDER if seg_n.get(s, 0)],
    [(f"a_{a}", ACTION_LABEL[a], int(act_n.get(a, 0)), ACTION_COLOR[a] if a != "none" else "#94A3B8")
     for a in ("coupon", "chat", "none") if act_n.get(a, 0)],
    [(f"o_{o}", OUT[o][0], int(out_n.get(o, 0)), OUT[o][1]) for o in (True, False) if out_n.get(o, 0)],
]
links = [("all", s, int(seg_n.get(s, 0))) for s in SEG_ORDER if seg_n.get(s, 0)]
links += [(s, f"a_{a}", int(n)) for (s, a), n in test.groupby(["segment", "action"]).size().items()]
links += [(f"a_{a}", f"o_{o}", int(n)) for (a, o), n in test.groupby(["action", "Revenue"]).size().items()]

with ui.panel("Decision flow", "visit → model segment → action the rule takes → what the visitor actually did · hover a band"):
    html(ui.sankey_svg(columns, links, height=350, headers=["Visits", "Model segment", "Action", "Outcome"]))
    hes = test[test["segment"] == "hesitant"]
    html(f"""<div class="callout"><div class="ic">💡</div><div>The rule acts on <b>{n_coupon + n_chat:,}</b> visits
({(n_coupon + n_chat) / len(test):.0%}). Among hesitant visits <b>{hes['Revenue'].mean():.0%}</b> bought without any help:
enough intent to be worth a nudge, not so much that the nudge is wasted. Likely buyers
(<b>{test.loc[test['segment'] == 'buyer', 'Revenue'].mean():.0%}</b> bought) and unlikely visitors
(<b>{test.loc[test['segment'] == 'unlikely', 'Revenue'].mean():.0%}</b>) are left alone.</div></div>"""
         if len(hes) else '<div class="callout"><div class="ic">💡</div><div>No hesitant visits in this view.</div></div>')

# --------------------------------------------------------------------------- segments
cols = st.columns(3, gap="medium")
seg_stats = (test.groupby("segment").agg(n=("Revenue", "size"), rate=("Revenue", "mean"), pred=("proba", "mean"))
             .reindex(SEG_ORDER).fillna(0))
action_text = {"buyer": "✋ No action: leave the visit alone",
               "hesitant": "🎟️ Coupon if returning · 💬 chat if new",
               "unlikely": "✋ No action: save the budget"}
rule_text = {"buyer": f"p ≥ {th['buyer_from']:.0%}", "hesitant": f"{th['unlikely_below']:.0%} ≤ p < {th['buyer_from']:.0%}",
             "unlikely": f"p < {th['unlikely_below']:.0%}"}
for col, seg in zip(cols, SEG_ORDER):
    s, r = SEGMENTS[seg], seg_stats.loc[seg]
    share = r["n"] / len(test)
    with col:
        html(f"""
<div class="seg" style="--c:{s['color']}">
<div class="t"><b>{s['label']}</b>{ui.chip(rule_text[seg], "")}</div>
<div class="big">{int(r['n']):,}<small>visits · {share:.0%}</small></div>
<div class="meter"><div style="width:{share * 100:.1f}%"></div></div>
<div class="row"><span>Actually bought</span><b>{r['rate']:.1%}</b></div>
<div class="row"><span>Model predicted (mean)</span><b>{r['pred']:.1%}</b></div>
<div class="act">{action_text[seg]}</div>
</div>""")

# --------------------------------------------------------------------------- gains + months
st.write("")
left, right = st.columns([1, 1.15], gap="medium")
with left:
    with ui.panel("Cumulative gains", "visits sorted by predicted probability, highest first"):
        g = test.sort_values("proba", ascending=False)
        cum = pd.DataFrame({"visits": np.arange(1, len(g) + 1) / len(g),
                            "buyers": g["Revenue"].cumsum().to_numpy() / max(g["Revenue"].sum(), 1)})
        idx = np.unique(np.linspace(0, len(cum) - 1, min(len(cum), 200)).astype(int))
        cum = pd.concat([pd.DataFrame({"visits": [0.0], "buyers": [0.0]}), cum.iloc[idx]])
        cum["series"] = "Model"
        diag = pd.DataFrame({"visits": [0, 1], "buyers": [0, 1], "series": ["Random"] * 2})
        enc = dict(x=alt.X("visits:Q", title="Share of visits contacted", axis=alt.Axis(format=".0%")),
                   y=alt.Y("buyers:Q", title="Share of buyers reached", axis=alt.Axis(format=".0%")),
                   color=alt.Color("series:N", scale=alt.Scale(domain=["Model", "Random"], range=[ui.MAIN, ui.BASE])),
                   strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=["Model", "Random"], range=[[1, 0], [4, 3]]),
                                             legend=None))
        area = alt.Chart(cum).mark_area(color=ui.MAIN, opacity=.08).encode(x="visits:Q", y="buyers:Q")
        lines = alt.Chart(pd.concat([cum, diag])).mark_line(strokeWidth=2).encode(
            **enc, tooltip=[alt.Tooltip("visits:Q", format=".0%", title="Visits"),
                            alt.Tooltip("buyers:Q", format=".0%", title="Buyers")])
        mark = pd.DataFrame({"visits": [flagged.mean()], "buyers": [reach],
                             "label": [f"segments ≥ {th['unlikely_below']:.0%}: {reach:.0%} of buyers"]})
        pt = alt.Chart(mark).mark_point(filled=True, size=110, color=ui.INK, stroke="#fff", strokeWidth=2).encode(
            x="visits:Q", y="buyers:Q")
        tx = alt.Chart(mark).mark_text(align="left", dx=9, dy=12, fontSize=11.5, fontWeight=600, color=ui.INK).encode(
            x="visits:Q", y="buyers:Q", text="label:N")
        ui.chart(area + lines + pt + tx, height=270)
with right:
    with ui.panel("Model vs reality", "by month · the two lines should move together"):
        long = by_m.reset_index().melt(id_vars=["Month", "visits"], value_vars=["actual", "pred"],
                                       var_name="series", value_name="rate")
        long["series"] = long["series"].map({"actual": "Actual purchase rate", "pred": "Mean predicted probability"})
        enc = dict(x=alt.X("Month:N", sort=ui.MONTH_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
                   y=alt.Y("rate:Q", title=None, axis=alt.Axis(format=".0%")),
                   color=alt.Color("series:N", scale=alt.Scale(range=[ui.BOUGHT, ui.MAIN])))
        tip = [alt.Tooltip("Month:N"), alt.Tooltip("series:N", title="Series"),
               alt.Tooltip("rate:Q", format=".1%", title="Rate"), alt.Tooltip("visits:Q", title="Test visits")]
        ui.chart(alt.Chart(long).mark_line(strokeWidth=2).encode(**enc)
                 + alt.Chart(long).mark_point(filled=True, size=70, stroke="#fff", strokeWidth=2).encode(**enc, tooltip=tip),
                 height=270)

# --------------------------------------------------------------------------- plan + opportunities
left, right = st.columns([1, 1.15], gap="medium")
with left:
    with ui.panel("Intervention plan", "what the rule does for each visitor type"):
        plan = (test.assign(visitor=test["VisitorType"].map(ui.VISITOR), act=test["action"].map(ACTION_LABEL))
                .groupby(["visitor", "act"]).size().rename("visits").reset_index())
        plan["share"] = plan["visits"] / plan.groupby("visitor")["visits"].transform("sum")
        order = [ACTION_LABEL[a] for a in ("coupon", "chat", "none")]
        ui.chart(alt.Chart(plan).mark_bar(cornerRadius=3, stroke="#fff", strokeWidth=2, size=30).encode(
            y=alt.Y("visitor:N", title=None, sort=["Returning", "New", "Other"]),
            x=alt.X("share:Q", title=None, stack="normalize", axis=alt.Axis(format=".0%")),
            color=alt.Color("act:N", scale=alt.Scale(domain=order, range=[ACTION_COLOR[a] for a in ("coupon", "chat", "none")])),
            order=alt.Order("act_order:Q"),
            tooltip=[alt.Tooltip("visitor:N", title="Visitor"), alt.Tooltip("act:N", title="Action"),
                     alt.Tooltip("visits:Q", title="Visits"), alt.Tooltip("share:Q", title="Share", format=".0%")],
        ).transform_calculate(act_order=f"indexof({order}, datum.act)"), height=170)
        ui.note("Only hesitant visits get an action: a coupon for returning visitors, a chat for new ones.")
with right:
    with ui.panel("Top opportunities", "hesitant visits closest to buying · open any of them in the Session explorer"):
        top = test[test["action"] != "none"].sort_values("proba", ascending=False).head(6)
        st.dataframe(pd.DataFrame({
            "Visit #": top.index, "Visitor": top["VisitorType"].map(ui.VISITOR), "Month": top["Month"],
            "Probability": top["proba"],
            "Action": top["action"].map(ACTION_LABEL)}), hide_index=True, width="stretch", height=250,
            column_config={"Probability": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0)})

# --------------------------------------------------------------------------- campaign calculator
coupon_rows = test[test["action"] == "coupon"]
chat_rows = test[test["action"] == "chat"]
base_c = float(coupon_rows["Revenue"].mean()) if len(coupon_rows) else 0.0
disc = coupon_cfg["discount_pct"] / 100
with ui.panel("Campaign calculator", "what the plan could be worth on these visits, under your assumptions",
              ui.chip("assumptions, not learned from data", "warn")):
    a, b = st.columns([1, 1.6], gap="large")
    with a:
        aov = st.number_input("Average order value", 1.0, 10_000.0, 80.0, 5.0, help="Your assumption, in your currency.")
        up_c = st.slider("Coupon uplift (pts)", 0.0, 20.0, 5.0, 0.5,
                         help="Assumed rise in the purchase chance of a hesitant returning visitor who gets a coupon.")
        up_ch = st.slider("Chat uplift (pts)", 0.0, 20.0, 3.0, 0.5,
                          help="Assumed rise in the purchase chance of a hesitant new visitor who is offered a chat.")
        chat_cost = st.number_input("Cost per chat", 0.0, 100.0, 1.5, 0.5, help="Agent time or tooling, per chat offered.")
    extra_c, extra_ch = len(coupon_rows) * up_c / 100, len(chat_rows) * up_ch / 100
    gain_c = extra_c * aov * (1 - disc)
    cannibal = len(coupon_rows) * base_c * aov * disc
    gain_ch = extra_ch * aov
    cost_ch = len(chat_rows) * chat_cost
    net = gain_c - cannibal + gain_ch - cost_ch
    break_even = base_c * disc / (1 - disc) * 100 if disc < 1 else float("inf")
    with b:
        steps = [("Coupon orders", gain_c), ("Chat orders", gain_ch), ("Discount on sure orders", -cannibal),
                 ("Chat cost", -cost_ch)]
        rows, run = [], 0.0
        for name, v in steps:
            rows.append({"step": name, "start": run, "end": run + v, "value": v,
                         "kind": "Gain" if v >= 0 else "Cost"})
            run += v
        rows.append({"step": "Net effect", "start": 0.0, "end": run, "value": run, "kind": "Net"})
        wf = pd.DataFrame(rows)
        bars = alt.Chart(wf).mark_bar(cornerRadius=3, size=46).encode(
            x=alt.X("step:N", sort=[r["step"] for r in rows], title=None, axis=alt.Axis(labelAngle=0, labelLimit=140)),
            y=alt.Y("start:Q", title=None), y2="end:Q",
            color=alt.Color("kind:N", scale=alt.Scale(domain=["Gain", "Cost", "Net"], range=[ui.BOUGHT, "#DC2626", ui.MAIN])),
            tooltip=[alt.Tooltip("step:N", title=""), alt.Tooltip("value:Q", format="+,.0f", title="Amount")])
        labels = alt.Chart(wf).mark_text(dy=-8, fontSize=11.5, fontWeight=700, color=ui.INK).encode(
            x=alt.X("step:N", sort=[r["step"] for r in rows]), y=alt.Y("top:Q"),
            text=alt.Text("value:Q", format="+,.0f")).transform_calculate(top="max(datum.start, datum.end)")
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=ui.AXIS).encode(y="y:Q")
        ui.chart(bars + labels + zero, height=290)
    html(f"""<div class="callout"><div class="ic">🧮</div><div><b>{extra_c + extra_ch:,.0f} extra orders, net {net:+,.0f}.</b>
The coupon needs at least <b>{break_even:.1f} pts</b> of uplift to pay for itself: {base_c:.0%} of the visits that get one would
buy anyway, and they take the {coupon_cfg['discount_pct']}% discount too. A coupon for <i>every</i> returning visitor here would
discount {int(test.loc[test['VisitorType'] == 'Returning_Visitor', 'Revenue'].sum()):,} orders that happen anyway; the rule
discounts {int(coupon_rows['Revenue'].sum()):,}. The dataset records no interventions, so the uplifts are yours to set.</div></div>""")
