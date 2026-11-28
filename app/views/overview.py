"""Overview: the whole test set through the fixed rule, at a glance."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import ui
from app.ui import ACTION_COLOR, ACTION_LABEL, SEG_ORDER, SEGMENTS, html

ui.require_artifacts()
cfg = ui.config()
test = ui.scored_test()
ev = ui.read_json("scientist_dir", "evaluation.json") or {}
main = ev.get("test_metrics", {}).get("main", {})
base = ev.get("baseline_purchase_rate", float(test["Revenue"].mean()))
run = ui.flow_run()
th = cfg["thresholds"]
coupon_cfg = cfg["intervention_agent"]["coupon"]

ui.page_header("Dashboard · simulation of completed visits", "Overview",
               f"All {len(test):,} held-out test visits scored by the main model and passed through the fixed "
               "decision rule. The model never saw these visits during training.")

# --------------------------------------------------------------------------- KPIs
n_coupon, n_chat = int((test["action"] == "coupon").sum()), int((test["action"] == "chat").sum())
if run:
    ok = sum(s["ok"] for s in run["steps"])
    health = {"label": "Pipeline", "value": f"{ok}/{len(run['steps'])}",
              "sub": f"steps passed · last run {run['started_at'][:10]}",
              "tone": "good" if run["status"] == "success" else "bad"}
else:
    health = {"label": "Pipeline", "value": "—", "sub": "run python -m src.flow to record a run"}
ui.kpis([
    {"label": "Test visits", "value": f"{len(test):,}", "sub": f"{int(test['Revenue'].sum())} ended in a purchase",
     "tone": "brand"},
    {"label": "Purchase rate", "value": f"{test['Revenue'].mean():.1%}", "sub": "actual, on the test set"},
    {"label": "Model PR-AUC", "value": f"{main.get('pr_auc', 0):.2f}",
     "sub": f"{main.get('pr_auc', 0) / base:.1f}× random ({base:.2f}) · ROC-AUC {main.get('roc_auc', 0):.2f}",
     "tone": "good"},
    {"label": "Visits to act on", "value": f"{n_coupon + n_chat:,}",
     "sub": f"{n_coupon} coupons · {n_chat} chats · {(n_coupon + n_chat) / len(test):.0%} of visits", "tone": "warn"},
    health,
])

# --------------------------------------------------------------------------- segments
ui.section("Segments", f"fixed thresholds · buyer ≥ {th['buyer_from']:.0%} · unlikely < {th['unlikely_below']:.0%}")
seg_stats = (test.groupby("segment")
             .agg(n=("Revenue", "size"), rate=("Revenue", "mean"), pred=("proba", "mean"))
             .reindex(SEG_ORDER).fillna(0))
action_text = {"buyer": "✋ No action: leave the visit alone",
               "hesitant": "🎟️ Coupon if returning · 💬 chat if new",
               "unlikely": "✋ No action: save the budget"}
cols = st.columns(3, gap="medium")
for col, seg in zip(cols, SEG_ORDER):
    s, r = SEGMENTS[seg], seg_stats.loc[seg]
    share = r["n"] / len(test)
    with col:
        html(f"""
<div class="seg" style="--c:{s['color']}">
<div class="t"><b>{s['label']}</b>{ui.chip(f"{share:.0%} of visits", "")}</div>
<div class="big">{int(r['n']):,}<small>visits</small></div>
<div class="meter"><div style="width:{share * 100:.1f}%"></div></div>
<div class="row"><span>Actually bought</span><b>{r['rate']:.1%}</b></div>
<div class="row"><span>Model predicted (mean)</span><b>{r['pred']:.1%}</b></div>
<div class="act">{action_text[seg]}</div>
</div>""")
ui.note("Actual and predicted rates agree within each segment, so the probabilities can be read as probabilities. "
        "The model is not tuned on the test set; the thresholds were set before training.")

# --------------------------------------------------------------------------- plan + months
left, right = st.columns([1, 1.25], gap="large")
with left:
    ui.section("Intervention plan", "what the rule does, by visitor type")
    plan = (test.assign(visitor=test["VisitorType"].map(ui.VISITOR), act=test["action"].map(ACTION_LABEL))
            .groupby(["visitor", "act"]).size().rename("visits").reset_index())
    plan["share"] = plan["visits"] / plan.groupby("visitor")["visits"].transform("sum")
    order = [ACTION_LABEL[a] for a in ("coupon", "chat", "none")]
    bars = alt.Chart(plan).mark_bar(cornerRadius=3, stroke="#fff", strokeWidth=2, size=34).encode(
        y=alt.Y("visitor:N", title=None, sort=["Returning", "New", "Other"]),
        x=alt.X("visits:Q", title="Test visits", stack="zero"),
        color=alt.Color("act:N", scale=alt.Scale(domain=order, range=[ACTION_COLOR[a] for a in ("coupon", "chat", "none")])),
        order=alt.Order("act_order:Q"),
        tooltip=[alt.Tooltip("visitor:N", title="Visitor"), alt.Tooltip("act:N", title="Action"),
                 alt.Tooltip("visits:Q", title="Visits"), alt.Tooltip("share:Q", title="Share of type", format=".0%")],
    ).transform_calculate(act_order=f"indexof({order}, datum.act)")
    ui.chart(bars, height=190)
    ui.note("Only hesitant visits get an action. Buyers and unlikely visitors are left alone by design.")

with right:
    ui.section("Does the model track reality?", "test set, by month")
    by_m = (test.groupby("Month").agg(actual=("Revenue", "mean"), predicted=("proba", "mean"), visits=("Revenue", "size"))
            .reindex([m for m in ui.MONTH_ORDER if m in set(test["Month"])]).reset_index())
    long = by_m.melt(id_vars=["Month", "visits"], value_vars=["actual", "predicted"], var_name="series", value_name="rate")
    long["series"] = long["series"].map({"actual": "Actual purchase rate", "predicted": "Mean predicted probability"})
    enc = dict(x=alt.X("Month:N", sort=ui.MONTH_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
               y=alt.Y("rate:Q", title=None, axis=alt.Axis(format=".0%")),
               color=alt.Color("series:N", scale=alt.Scale(range=[ui.BOUGHT, ui.MAIN])))
    tip = [alt.Tooltip("Month:N"), alt.Tooltip("series:N", title="Series"),
           alt.Tooltip("rate:Q", format=".1%", title="Rate"), alt.Tooltip("visits:Q", title="Test visits")]
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(**enc)
    pts = alt.Chart(long).mark_point(filled=True, size=70, stroke="#fff", strokeWidth=2).encode(**enc, tooltip=tip)
    ui.chart(lines + pts, height=230)

# --------------------------------------------------------------------------- campaign calculator
ui.section("Campaign calculator", "what the plan could be worth, under your assumptions")
html("""<div class="foot" style="margin:-.3rem 0 .8rem">The dataset records no interventions, so how much a coupon or a
chat raises the chance to buy cannot be learned from it. Enter your own assumptions; everything else below comes from the
scored test visits and from <code>config.yaml</code>.</div>""")
coupon_rows = test[test["action"] == "coupon"]
chat_rows = test[test["action"] == "chat"]
base_c = float(coupon_rows["Revenue"].mean()) if len(coupon_rows) else 0.0
base_ch = float(chat_rows["Revenue"].mean()) if len(chat_rows) else 0.0
disc = coupon_cfg["discount_pct"] / 100

with st.container(border=True):
    a, b, c, d = st.columns(4)
    aov = a.number_input("Average order value", 1.0, 10_000.0, 80.0, 5.0, help="Your assumption, in your currency.")
    up_c = b.slider("Coupon uplift (pts)", 0.0, 20.0, 5.0, 0.5,
                    help="Assumed rise in the purchase chance of a hesitant returning visitor who gets a coupon.")
    up_ch = c.slider("Chat uplift (pts)", 0.0, 20.0, 3.0, 0.5,
                     help="Assumed rise in the purchase chance of a hesitant new visitor who is offered a chat.")
    chat_cost = d.number_input("Cost per chat", 0.0, 100.0, 1.5, 0.5, help="Agent time or tooling, per chat offered.")

extra_c, extra_ch = len(coupon_rows) * up_c / 100, len(chat_rows) * up_ch / 100
gain_c = extra_c * aov * (1 - disc)
cannibal = len(coupon_rows) * base_c * aov * disc          # discount on orders that would happen anyway
gain_ch = extra_ch * aov
cost_ch = len(chat_rows) * chat_cost
net = gain_c - cannibal + gain_ch - cost_ch
break_even = base_c * disc / (1 - disc) * 100 if disc < 1 else float("inf")

ui.kpis([
    {"label": "Extra orders", "value": f"{extra_c + extra_ch:,.0f}",
     "sub": f"{extra_c:.0f} from coupons · {extra_ch:.0f} from chats", "tone": "brand"},
    {"label": "Extra revenue", "value": f"{gain_c + gain_ch:,.0f}", "sub": "after the coupon discount"},
    {"label": "Cost", "value": f"{cannibal + cost_ch:,.0f}",
     "sub": f"{cannibal:,.0f} discount on orders that happen anyway · {cost_ch:,.0f} chats"},
    {"label": "Net effect", "value": f"{net:+,.0f}", "sub": f"on {len(test):,} visits",
     "tone": "good" if net >= 0 else "bad"},
])
all_returning = test[test["VisitorType"] == "Returning_Visitor"]
html(f"""<div class="card" style="margin-top:.8rem">
<b>Break-even coupon uplift: {break_even:.1f} pts.</b> {base_c:.0%} of the visits that get a coupon would buy anyway, and
each of them also takes the {coupon_cfg['discount_pct']}% discount. Below that uplift the coupon loses money.<br>
<span style="color:#6B7280">Why targeting matters: a coupon for <i>every</i> returning visitor would discount
{int(all_returning['Revenue'].sum()):,} orders that happen anyway. The rule discounts {int(coupon_rows['Revenue'].sum()):,}.
</span></div>""")
