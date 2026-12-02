"""Customer insights: the EDA facts (Python) and the Insights Analyst agent's findings."""
from __future__ import annotations

import re

import altair as alt
import pandas as pd
import streamlit as st

from app import ui
from app.i18n import is_he, t
from app.ui import esc, html

stats = ui.read_json("analyst_dir", "eda_stats.json")
ins = ui.read_json("analyst_dir", "insights.json")
if not stats:
    st.error(t("eda_stats.json not found. Run `python -m src.flow` first."))
    st.stop()


def glabel(g: str) -> str:
    """A group label from the EDA facts, in the current language."""
    m = re.fullmatch(r"Traffic source (\d+)", str(g))
    if m:
        return t("Traffic source {n}", n=m.group(1))
    if g in ui.MONTHS_SHORT:
        return ui.MONTHS_SHORT[g]
    return t(g)


def frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["label"] = df["group"].map(glabel)
    return df


ds = stats["dataset"]
rate = ds["purchase_rate"]
months = frame(stats["by_month"])
best, worst = months.loc[months["rate"].idxmax()], months.loc[months["rate"].idxmin()]
vt = frame(stats["by_visitor_type"])
month_sort = [ui.MONTHS_SHORT[m] for m in ui.MONTH_ORDER]

ui.page_header(t("Analysis · Data Analyst crew"), t("Customer insights"),
               t("What separates the {b} buyers from the other {o} visits. Every number is computed by Python from "
                 "the clean data. The agent only writes the findings, and the gate traces every number it uses back "
                 "to these facts.", b=f"{ds['buyers']:,}", o=f"{ds['sessions'] - ds['buyers']:,}"))

ui.kpis([
    {"label": t("Sessions"), "value": f"{ds['sessions']:,}",
     "sub": t("{n} columns, one year, one store", n=ds["columns"]), "tone": "brand"},
    {"label": t("Purchase rate"), "value": f"{rate:.1%}", "sub": t("{n} buyers", n=f"{ds['buyers']:,}")},
    {"label": t("Best month"), "value": ui.MONTHS[best["group"]],
     "sub": t("{r} buy · {n} visits", r=f"{best['rate']:.1%}", n=f"{best['sessions']:,}"), "tone": "good"},
    {"label": t("Weakest month"), "value": ui.MONTHS[worst["group"]],
     "sub": t("{r} buy · {n} visits", r=f"{worst['rate']:.1%}", n=f"{worst['sessions']:,}"), "tone": "bad"},
])


def rate_bars(df: pd.DataFrame, sort=None, height=220, horizontal=False) -> alt.Chart:
    """Purchase rate per group, with the overall rate as a dashed reference rule."""
    tip = [alt.Tooltip("label:N", title=t("Group")), alt.Tooltip("rate:Q", format=".1%", title=t("Purchase rate")),
           alt.Tooltip("sessions:Q", format=",", title=t("Sessions")),
           alt.Tooltip("buyers:Q", format=",", title=t("Buyers"))]
    cat = alt.X("label:N", sort=sort, title=None, axis=alt.Axis(labelAngle=0)) if not horizontal else \
        alt.Y("label:N", sort=sort, title=None)
    val = alt.Y("rate:Q", title=None, axis=alt.Axis(format=".0%")) if not horizontal else \
        alt.X("rate:Q", title=None, axis=alt.Axis(format=".0%"))
    mark = {"color": ui.MAIN, "cornerRadiusEnd": 4, **({} if horizontal else {"size": 26})}
    bar = alt.Chart(df).mark_bar(**mark).encode(
        cat, val, tooltip=tip, opacity=alt.condition(alt.datum.rate >= rate, alt.value(1), alt.value(.55)))
    ref = pd.DataFrame({"rate": [rate]})
    rule = alt.Chart(ref).mark_rule(color=ui.tc("ink2"), strokeDash=[4, 3]).encode(
        **({"y": "rate:Q"} if not horizontal else {"x": "rate:Q"}))
    return (bar + rule).properties(height=height)


# --------------------------------------------------------------------------- when
c1, c2 = st.columns([1.6, 1], gap="medium")
with c1:
    with ui.panel(t("When visitors buy"), t("purchase rate by month · dashed line = overall {r}", r=f"{rate:.1%}")):
        ui.chart(rate_bars(months, sort=month_sort, height=230))
        vol = alt.Chart(months).mark_bar(color="#CBD5E1", cornerRadiusEnd=3, size=26).encode(
            x=alt.X("label:N", sort=month_sort, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("sessions:Q", title=t("Sessions"), axis=alt.Axis(tickCount=3)),
            tooltip=[alt.Tooltip("label:N", title=t("Month")),
                     alt.Tooltip("sessions:Q", format=",", title=t("Sessions"))])
        ui.chart(vol, height=80)
        ui.note(t("Top: purchase rate, faded below the overall rate. Bottom: how many sessions each month had. "
                  "January and April are not in the data."))
with c2:
    with ui.panel(t("Who buys"), t("purchase rate by visitor type")):
        ui.chart(rate_bars(vt, sort=None, height=130, horizontal=True))
    with ui.panel(t("Weekend and holidays"), t("purchase rate")):
        wk = frame(stats["by_weekend"] + stats["by_special_day"])
        ui.chart(rate_bars(wk, sort=None, height=150, horizontal=True))
        ui.note(t("Visits close to a holiday convert far less: people browse for gifts early and buy later."))

c1, c2 = st.columns([1, 1], gap="medium")
with c1:
    ui.chart_panel(t("Traffic sources"), t("top 5 by volume · purchase rate"),
                   rate_bars(frame(stats["top_traffic_sources"]), sort="-x", height=230, horizontal=True))
with c2:
    with ui.panel(t("Buyers vs non-buyers"), t("median per session")):
        unit = {"pages": lambda v: f"{v:.0f}", "min": lambda v: t("{v} min", v=f"{v:.1f}"),
                "%": lambda v: f"{v:.1f}%"}
        rows = [f'<div class="vs h"><div>{t("Signal")}</div><div>{t("Buyer")}</div><div>{t("Non-buyer")}</div>'
                f'<div class="x">{t("Ratio")}</div></div>']
        for r in stats["buyer_vs_non_buyer"]:
            f = unit.get(r["unit"], str)
            b, n = r["buyer_median"], r["non_buyer_median"]
            ratio = "—" if n == 0 and b == 0 else ("∞" if n == 0 else ui.ltr(f"{b / n:.1f}×"))
            rows.append(f'<div class="vs"><div class="nm">{esc(t(r["label"]))}</div><div class="b">{f(b)}</div>'
                        f'<div class="nb">{f(n)}</div><div class="x">{ratio}</div></div>')
        html("".join(rows))

# --------------------------------------------------------------------------- correlation
cor = pd.DataFrame(stats["correlation_with_revenue"])
k_used, k_leak = t("Used by the main model"), t("Leaks the answer (excluded)")
cor["kind"] = cor["leaky"].map({True: k_leak, False: k_used})
cor["abs"] = cor["r"].abs()
ui.chart_panel(
    t("Which signals move with buying"),
    t("Pearson r with Revenue · PageValues shown but excluded from the main model"),
    alt.Chart(cor).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("feature:N", sort=cor.sort_values("abs", ascending=False)["feature"].tolist(), title=None,
                axis=alt.Axis(labelOverlap=False)),
        x=alt.X("r:Q", title=t("Correlation with a purchase")),
        color=alt.Color("kind:N", scale=alt.Scale(domain=[k_used, k_leak], range=[ui.MAIN, ui.COMPARE])),
        tooltip=[alt.Tooltip("feature:N", title=t("Feature")), alt.Tooltip("r:Q", format="+.3f"),
                 alt.Tooltip("kind:N", title=" ")]),
    height=300,
    note_text=t("PageValues is computed from the pages that led to a purchase, so it already contains the answer. "
                "Negative bars (exit and bounce rates) mean higher values go with fewer purchases."))

# --------------------------------------------------------------------------- agent findings
ui.section(t("Findings"), t("written by the Insights Analyst agent · every number traced by the gate"))
if ins:
    d = ins["draft"]
    reused = ui.chip(t("reused draft · stats unchanged"), "brand") if ins.get("reused") else ""
    html(f'<div style="margin-bottom:.8rem">{ui.source_chip(ins)} {reused}</div>')
    if is_he():
        ui.note(t("The agent writes its findings in English; they are shown exactly as written and checked by the gate."))
    # The agent's own text: shown as written (English), left to right
    html(f'<div class="card" dir="ltr" style="margin-bottom:1rem;font-size:.98rem;line-height:1.6;'
         f'color:var(--ink-2);text-align:left">{esc(d["summary"])}</div>')
    items = d["insights"]
    for start in range(0, len(items), 3):
        cols = st.columns(3, gap="medium")
        for k, (col, it) in enumerate(zip(cols, items[start:start + 3]), start=start + 1):
            with col:
                html(f"""<div class="ins"><div class="n">{t("INSIGHT {k}", k=f"{k:02d}")}</div>
<div dir="ltr" style="text-align:left"><h4>{esc(it['title'])}</h4>
<p>{esc(it['finding'])}</p><div class="do"><b>Do:</b> {esc(it['action'])}</div></div></div>""")
        st.write("")
    if d.get("caveats"):
        with st.expander(t("Caveats the agent added")):
            html('<div dir="ltr" style="text-align:left">'
                 + "".join(f"<p>• {esc(c)}</p>" for c in d["caveats"]) + "</div>")
else:
    st.info(t("insights.json not found. Run `python -m src.flow`."))

report = ui.read_text("analyst_dir", "eda_report.html")
if report:
    st.download_button("⬇  " + t("Download the full EDA report (HTML)"), report.encode("utf-8"), "eda_report.html",
                       "text/html")
