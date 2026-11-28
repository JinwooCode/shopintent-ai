"""Session explorer: every scored test visit, filterable and exportable, one click into the simulation."""
from __future__ import annotations

import streamlit as st

from app import ui
from app.ui import ACTION_LABEL, SEG_ORDER, SEGMENTS

ui.require_artifacts()
test = ui.scored_test()

ui.page_header("Dashboard · held-out test set", "Session explorer",
               "Filter the scored visits, sort by probability, export the list for a campaign, or open any "
               "visit in the simulation.")

# --------------------------------------------------------------------------- filters (one row)
with st.container(border=True):
    f1, f2, f3 = st.columns([1.4, 1.3, 1.1])
    segs = f1.pills("Segment", SEG_ORDER, selection_mode="multi", format_func=lambda s: SEGMENTS[s]["label"])
    acts = f2.pills("Action", list(ACTION_LABEL), selection_mode="multi", format_func=ACTION_LABEL.get)
    vis = f3.pills("Visitor", list(ui.VISITOR), selection_mode="multi", format_func=ui.VISITOR.get)
    f4, f5, f6 = st.columns([1.4, 1.3, 1.1])
    months = [m for m in ui.MONTH_ORDER if m in set(test["Month"])]
    mon = f4.multiselect("Month", months, placeholder="All months", format_func=ui.MONTHS.get)
    p_lo, p_hi = f5.slider("Purchase probability", 0.0, 1.0, (0.0, 1.0), 0.01, format="%.2f")
    outcome = f6.selectbox("Outcome", ["All", "Bought", "Did not buy"])
    st.caption("Nothing selected in a filter means no filter.")

view = test[test["proba"].between(p_lo, p_hi)]
for col, chosen in (("segment", segs), ("action", acts), ("VisitorType", vis), ("Month", mon)):
    if chosen:
        view = view[view[col].isin(chosen)]
if outcome != "All":
    view = view[view["Revenue"] == (outcome == "Bought")]

ui.kpis([
    {"label": "Visits shown", "value": f"{len(view):,}", "sub": f"of {len(test):,} test visits", "tone": "brand"},
    {"label": "Mean probability", "value": f"{view['proba'].mean():.1%}" if len(view) else "—", "sub": "predicted"},
    {"label": "Actually bought", "value": f"{view['Revenue'].mean():.1%}" if len(view) else "—",
     "sub": f"{int(view['Revenue'].sum())} visits"},
    {"label": "Coupons · chats", "value": f"{int((view['action'] == 'coupon').sum())} · {int((view['action'] == 'chat').sum())}",
     "sub": "actions the rule takes", "tone": "warn"},
])

# --------------------------------------------------------------------------- table
table = view.assign(
    visit=view.index,
    visitor=view["VisitorType"].map(ui.VISITOR),
    month=view["Month"],
    weekend=view["Weekend"].astype(bool),
    product_pages=view["ProductRelated"].astype(int),
    minutes=(view["TotalDuration"] / 60).round(1),
    exit_rate=(view["ExitRates"] * 100).round(2),
    probability=view["proba"],
    segment_label=view["segment"].map(lambda s: SEGMENTS[s]["label"]),
    action_label=view["action"].map(ACTION_LABEL),
    bought=view["Revenue"].astype(bool),
)[["visit", "visitor", "month", "weekend", "product_pages", "minutes", "exit_rate", "probability",
   "segment_label", "action_label", "bought"]].sort_values("probability", ascending=False)

st.write("")
c1, c2 = st.columns([3, 1])
c1.caption("Click a row to select it. Sorted by purchase probability, highest first.")
c2.download_button("⬇  Export CSV", table.to_csv(index=False).encode("utf-8"), "shopintent_visits.csv",
                   "text/csv", width="stretch")
event = st.dataframe(
    table, hide_index=True, height=480, width="stretch", on_select="rerun", selection_mode="single-row",
    column_config={
        "visit": st.column_config.NumberColumn("Visit #", format="%d"),
        "visitor": "Visitor", "month": "Month",
        "weekend": st.column_config.CheckboxColumn("Weekend"),
        "product_pages": st.column_config.NumberColumn("Product pages"),
        "minutes": st.column_config.NumberColumn("Minutes", format="%.1f"),
        "exit_rate": st.column_config.NumberColumn("Exit rate %", format="%.2f"),
        "probability": st.column_config.ProgressColumn("Purchase probability", format="percent",
                                                       min_value=0.0, max_value=1.0),
        "segment_label": "Segment", "action_label": "Action",
        "bought": st.column_config.CheckboxColumn("Bought"),
    })

rows = event.selection.rows if event and event.selection else []
if rows:
    visit = int(table.iloc[rows[0]]["visit"])
    r = test.loc[visit]
    with st.container(border=True):
        a, b = st.columns([3, 1])
        a.markdown(f"**Visit #{visit}** · {ui.VISITOR[r['VisitorType']].lower()} visitor in {ui.MONTHS[r['Month']]} · "
                   f"probability **{r['proba']:.1%}** · {SEGMENTS[r['segment']]['label']} · "
                   f"{ACTION_LABEL[r['action']]}")
        if b.button("Open in simulation →", type="primary", width="stretch"):
            st.session_state.sim_visit = visit
            st.session_state.pop("pick", None)
            st.session_state.pop("last_filter", None)
            st.switch_page("views/simulation.py")
