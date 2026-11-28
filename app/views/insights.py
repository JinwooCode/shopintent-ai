"""Customer insights: the EDA facts (Python) and the Insights Analyst agent's findings."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import ui
from app.ui import esc, html

stats = ui.read_json("analyst_dir", "eda_stats.json")
ins = ui.read_json("analyst_dir", "insights.json")
if not stats:
    st.error("eda_stats.json not found. Run `python -m src.flow` first.")
    st.stop()

ds = stats["dataset"]
rate = ds["purchase_rate"]
months = pd.DataFrame(stats["by_month"])
best, worst = months.loc[months["rate"].idxmax()], months.loc[months["rate"].idxmin()]
vt = pd.DataFrame(stats["by_visitor_type"])

ui.page_header("Analysis · Data Analyst crew", "Customer insights",
               f"What separates the {ds['buyers']:,} buyers from the other {ds['sessions'] - ds['buyers']:,} visits. "
               "Every number is computed by Python from the clean data. The agent only writes the findings, and the "
               "gate traces every number it uses back to these facts.")

ui.kpis([
    {"label": "Sessions", "value": f"{ds['sessions']:,}", "sub": f"{ds['columns']} columns, one year, one store", "tone": "brand"},
    {"label": "Purchase rate", "value": f"{rate:.1%}", "sub": f"{ds['buyers']:,} buyers"},
    {"label": "Best month", "value": f"{ui.MONTHS[best['group']]}", "sub": f"{best['rate']:.1%} buy · {best['sessions']:,} visits",
     "tone": "good"},
    {"label": "Weakest month", "value": f"{ui.MONTHS[worst['group']]}", "sub": f"{worst['rate']:.1%} buy · {worst['sessions']:,} visits",
     "tone": "bad"},
])


def rate_bars(df: pd.DataFrame, sort=None, height=220, horizontal=False) -> alt.Chart:
    """Purchase rate per group, with the overall rate as a dashed reference rule."""
    tip = [alt.Tooltip("group:N", title="Group"), alt.Tooltip("rate:Q", format=".1%", title="Purchase rate"),
           alt.Tooltip("sessions:Q", format=",", title="Sessions"), alt.Tooltip("buyers:Q", format=",", title="Buyers")]
    cat = alt.X("group:N", sort=sort, title=None, axis=alt.Axis(labelAngle=0)) if not horizontal else \
        alt.Y("group:N", sort=sort, title=None)
    val = alt.Y("rate:Q", title=None, axis=alt.Axis(format=".0%")) if not horizontal else \
        alt.X("rate:Q", title=None, axis=alt.Axis(format=".0%"))
    mark = {"color": ui.MAIN, "cornerRadiusEnd": 4, **({} if horizontal else {"size": 26})}
    bar = alt.Chart(df).mark_bar(**mark).encode(
        cat, val, tooltip=tip, opacity=alt.condition(alt.datum.rate >= rate, alt.value(1), alt.value(.55)))
    ref = pd.DataFrame({"rate": [rate]})
    rule = alt.Chart(ref).mark_rule(color=ui.INK_2, strokeDash=[4, 3]).encode(
        **({"y": "rate:Q"} if not horizontal else {"x": "rate:Q"}))
    return (bar + rule).properties(height=height)


# --------------------------------------------------------------------------- when
c1, c2 = st.columns([1.6, 1], gap="medium")
with c1:
    with ui.panel("When visitors buy", f"purchase rate by month · dashed line = overall {rate:.1%}"):
        ui.chart(rate_bars(months, sort=ui.MONTH_ORDER, height=230))
        vol = alt.Chart(months).mark_bar(color="#CBD5E1", cornerRadiusEnd=3, size=26).encode(
            x=alt.X("group:N", sort=ui.MONTH_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("sessions:Q", title="Sessions", axis=alt.Axis(tickCount=3)),
            tooltip=[alt.Tooltip("group:N", title="Month"), alt.Tooltip("sessions:Q", format=",", title="Sessions")])
        ui.chart(vol, height=80)
        ui.note("Top: purchase rate, faded below the overall rate. Bottom: how many sessions each month had. "
                "January and April are not in the data.")
with c2:
    with ui.panel("Who buys", "purchase rate by visitor type"):
        ui.chart(rate_bars(vt, sort=None, height=130, horizontal=True))
    with ui.panel("Weekend and holidays", "purchase rate"):
        wk = pd.DataFrame(stats["by_weekend"] + stats["by_special_day"])
        ui.chart(rate_bars(wk, sort=None, height=150, horizontal=True))
        ui.note("Visits close to a holiday convert far less: people browse for gifts early and buy later.")

c1, c2 = st.columns([1, 1], gap="medium")
with c1:
    ui.chart_panel("Traffic sources", "top 5 by volume · purchase rate",
                   rate_bars(pd.DataFrame(stats["top_traffic_sources"]), sort="-x", height=230, horizontal=True))
with c2:
    with ui.panel("Buyers vs non-buyers", "median per session"):
        unit = {"pages": lambda v: f"{v:.0f}", "min": lambda v: f"{v:.1f} min", "%": lambda v: f"{v:.1f}%"}
        rows = ['<div class="vs h"><div>Signal</div><div>Buyer</div><div>Non-buyer</div>'
                '<div style="text-align:right">Ratio</div></div>']
        for r in stats["buyer_vs_non_buyer"]:
            f = unit.get(r["unit"], str)
            b, n = r["buyer_median"], r["non_buyer_median"]
            ratio = "—" if n == 0 and b == 0 else ("∞" if n == 0 else f"{b / n:.1f}×")
            rows.append(f'<div class="vs"><div class="nm">{esc(r["label"])}</div><div class="b">{f(b)}</div>'
                        f'<div class="nb">{f(n)}</div><div class="x">{ratio}</div></div>')
        html("".join(rows))

# --------------------------------------------------------------------------- correlation
cor = pd.DataFrame(stats["correlation_with_revenue"])
cor["kind"] = cor["leaky"].map({True: "Leaks the answer (excluded)", False: "Used by the main model"})
cor["abs"] = cor["r"].abs()
ui.chart_panel(
    "Which signals move with buying", "Pearson r with Revenue · PageValues shown but excluded from the main model",
    alt.Chart(cor).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("feature:N", sort=cor.sort_values("abs", ascending=False)["feature"].tolist(), title=None,
                axis=alt.Axis(labelOverlap=False)),
        x=alt.X("r:Q", title="Correlation with a purchase"),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["Used by the main model", "Leaks the answer (excluded)"],
                                                  range=[ui.MAIN, ui.COMPARE])),
        tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("r:Q", format="+.3f"),
                 alt.Tooltip("kind:N", title="")]),
    height=300,
    note_text="PageValues is computed from the pages that led to a purchase, so it already contains the answer. "
              "Negative bars (exit and bounce rates) mean higher values go with fewer purchases.")

# --------------------------------------------------------------------------- agent findings
ui.section("Findings", "written by the Insights Analyst agent · every number traced by the gate")
if ins:
    d = ins["draft"]
    html(f'<div style="margin-bottom:.8rem">{ui.source_chip(ins)} '
         f'{ui.chip("reused draft · stats unchanged", "brand") if ins.get("reused") else ""}</div>')
    html(f'<div class="card" style="margin-bottom:1rem;font-size:.98rem;line-height:1.6;color:#1F2937">{esc(d["summary"])}</div>')
    items = d["insights"]
    for start in range(0, len(items), 3):
        cols = st.columns(3, gap="medium")
        for k, (col, it) in enumerate(zip(cols, items[start:start + 3]), start=start + 1):
            with col:
                html(f"""<div class="ins"><div class="n">INSIGHT {k:02d}</div><h4>{esc(it['title'])}</h4>
<p>{esc(it['finding'])}</p><div class="do"><b>Do:</b> {esc(it['action'])}</div></div>""")
        st.write("")
    if d.get("caveats"):
        with st.expander("Caveats the agent added"):
            for c in d["caveats"]:
                st.markdown(f"- {c}")
else:
    st.info("insights.json not found. Run `python -m src.flow`.")

report = ui.read_text("analyst_dir", "eda_report.html")
if report:
    st.download_button("⬇  Download the full EDA report (HTML)", report.encode("utf-8"), "eda_report.html", "text/html")
