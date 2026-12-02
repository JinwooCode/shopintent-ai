"""Cohort compare: two audiences of held-out test visits side by side.

Build cohort A and cohort B from the same filters (or start from a preset), then compare their behavior, their
predicted probabilities, what the fixed rule does with them, and how they really ended. Read-only: it uses the
scored test set every other page uses and calls no LLM.
"""
from __future__ import annotations

import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app import ui
from app.i18n import t
from app.ui import ACTION_COLOR, SEGMENTS, esc, html, ltr

ui.require_artifacts()
cfg = ui.config()
th = cfg["thresholds"]
test = ui.scored_test()
MONTHS = [m for m in ui.MONTH_ORDER if m in set(test["Month"])]
COLOR = {"A": ui.MAIN, "B": ui.COMPARE}
MIN_N = 30

SEG_OPTS = ["buyer", "hesitant", "unlikely"]
DAY_OPTS = ["Weekday", "Weekend"]
OUT_OPTS = ["Bought", "Did not buy"]

# preset name -> (cohort A filters, cohort B filters); keys: vis, mon, day, seg, out
PRESETS = {
    "New vs returning": ({"vis": ["New_Visitor"]}, {"vis": ["Returning_Visitor"]}),
    "Weekday vs weekend": ({"day": ["Weekday"]}, {"day": ["Weekend"]}),
    "May vs November": ({"mon": ["May"]}, {"mon": ["Nov"]}),
    "Hesitant: new vs returning": ({"seg": ["hesitant"], "vis": ["New_Visitor"]},
                                   {"seg": ["hesitant"], "vis": ["Returning_Visitor"]}),
    "Buyers vs non-buyers": ({"out": ["Bought"]}, {"out": ["Did not buy"]}),
}
FIELDS = ("vis", "mon", "day", "seg", "out")
# Words for a cohort's name, built from its filters (English source text, translated with t())
SEG_WORDS = {"buyer": "likely buyers", "hesitant": "hesitant visitors", "unlikely": "unlikely to buy"}
VIS_WORDS = {"Returning_Visitor": "Returning visitors", "New_Visitor": "New visitors", "Other": "Other visitors"}
DAY_WORDS = {"Weekday": "weekdays", "Weekend": "weekends"}
OUT_WORDS = {"Bought": "bought", "Did not buy": "did not buy"}

ss = st.session_state


def _apply_preset(name: str) -> None:
    for side, spec in zip("AB", PRESETS[name]):
        for f in FIELDS:
            ss[f"cc_{side}_{f}"] = list(spec.get(f, []))


def _on_preset() -> None:
    if ss.get("cc_preset"):
        _apply_preset(ss.cc_preset)


def _swap() -> None:
    for f in FIELDS:
        ss[f"cc_A_{f}"], ss[f"cc_B_{f}"] = list(ss.get(f"cc_B_{f}", [])), list(ss.get(f"cc_A_{f}", []))
    ss.cc_preset = None


if "cc_A_vis" not in ss:
    ss.cc_preset = next(iter(PRESETS))
    _apply_preset(ss.cc_preset)


def cohort(side: str) -> pd.DataFrame:
    g = {f: ss.get(f"cc_{side}_{f}") or [] for f in FIELDS}
    df = test
    if g["vis"]:
        df = df[df["VisitorType"].isin(g["vis"])]
    if g["mon"]:
        df = df[df["Month"].isin(g["mon"])]
    if len(g["day"]) == 1:
        df = df[df["Weekend"].astype(bool) == (g["day"][0] == "Weekend")]
    if g["seg"]:
        df = df[df["segment"].isin(g["seg"])]
    if len(g["out"]) == 1:
        df = df[df["Revenue"].astype(bool) == (g["out"][0] == "Bought")]
    return df


def describe(side: str) -> str:
    """A short human name for a cohort, built from its filters."""
    g = {f: ss.get(f"cc_{side}_{f}") or [] for f in FIELDS}
    parts = []
    if g["seg"]:
        parts.append(" + ".join(t(SEG_WORDS[s]) for s in g["seg"]))
    if g["vis"]:
        parts.append(" + ".join(t(VIS_WORDS[v]).lower() for v in g["vis"]))
    if g["mon"]:
        parts.append(", ".join(ui.MONTHS_SHORT[m] for m in sorted(g["mon"], key=ui.MONTH_ORDER.index)))
    if len(g["day"]) == 1:
        parts.append(t(DAY_WORDS[g["day"][0]]))
    if len(g["out"]) == 1:
        parts.append(t(OUT_WORDS[g["out"][0]]))
    out = " · ".join(parts) or t("all test visits")
    return out[:1].upper() + out[1:]


def cohort_name(side: str) -> str:
    return t("Cohort {s}", s=side)


def pts(x: float) -> str:
    return t("{v} pts", v=ltr(f"{x:+.1f}"))


def pval() -> str:
    return ltr(f"p {'< 0.001' if p_value < .001 else f'= {p_value:.3f}'}")


# --------------------------------------------------------------------------- header + builders
ui.page_header(t("Analysis · held-out test set"), t("Cohort compare"),
               t("Put two audiences side by side: how they behave, what the model predicts for them, what the fixed "
                 "rule does with them, and how their visits really ended."))

html("""<style>
.cc-h{display:flex;align-items:center;gap:10px;margin:2px 0 6px}
.cc-h i{width:28px;height:28px;border-radius:8px;display:inline-flex;align-items:center;justify-content:center;
  color:#fff;font-style:normal;font-weight:800;font-size:14px;background:var(--c);flex:none}
.cc-h b{font-size:14px;color:var(--ink)}.cc-h span{font-size:12.5px;color:var(--muted)}
.cc-t{width:100%;border-collapse:separate;border-spacing:0;font-size:13px;border:none!important}
.cc-t th,.cc-t td{border-left:none!important;border-right:none!important;border-top:none!important;background:transparent!important}
.cc-t th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);font-weight:650;text-align:right;
  padding:8px 12px;border-bottom:1px solid var(--line-2)}
.cc-t th:first-child,.cc-t td:first-child{text-align:left}
.cc-t td{padding:9px 12px;border-bottom:1px solid var(--line-2);text-align:right;color:var(--ink-2);font-variant-numeric:tabular-nums}
.cc-t td.m{color:var(--ink);font-weight:600}.cc-t td.m small{display:block;font-weight:400;color:var(--muted);font-size:11.5px}
.cc-t td.hi{font-weight:750;color:var(--c)}
.cc-t tr.grp td{padding-top:14px;font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);font-weight:650;
  border-bottom:none}
.cc-d{display:inline-block;min-width:74px;padding:3px 8px;border-radius:99px;font-weight:650;font-size:12px;text-align:center;
  color:var(--c);background:color-mix(in srgb,var(--c) 11%,var(--card))}
.cc-d.flat{color:var(--muted);background:var(--soft)}
.cc-k{display:flex;flex-direction:column;gap:10px}
.cc-k div{display:flex;gap:12px;align-items:flex-start;font-size:13.5px;color:var(--ink-2);line-height:1.5}
.cc-k em{font-style:normal;flex:none;width:26px;height:26px;border-radius:8px;background:var(--brand-soft);display:inline-flex;
  align-items:center;justify-content:center;font-size:14px}
.cc-k b.a{color:var(--brand-text)}.cc-k b.b{color:#f47230}
</style>""")

with st.container(border=True):
    st.segmented_control(t("Start from a preset"), list(PRESETS), key="cc_preset", on_change=_on_preset,
                         format_func=t, width="stretch")

    builders = st.columns(2, gap="large")
    for side, col in zip("AB", builders):
        with col:
            html(f'<div class="cc-h" style="--c:{COLOR[side]}"><i>{side}</i><div><b>{cohort_name(side)}</b><br>'
                 f'<span>{esc(describe(side))}</span></div></div>')
            a, b = st.columns([1.15, 1])
            a.pills(t("Visitor"), list(ui.VISITOR), selection_mode="multi", format_func=ui.VISITOR.get,
                    key=f"cc_{side}_vis")
            b.pills(t("Day"), DAY_OPTS, selection_mode="multi", format_func=t, key=f"cc_{side}_day")
            st.pills(t("Segment"), SEG_OPTS, selection_mode="multi", format_func=lambda s: SEGMENTS[s]["label"],
                     key=f"cc_{side}_seg")
            a, b = st.columns([1.15, 1])
            a.multiselect(t("Months"), MONTHS, format_func=ui.MONTHS.get, placeholder=t("All months"),
                          key=f"cc_{side}_mon")
            b.pills(t("Outcome"), OUT_OPTS, selection_mode="multi", format_func=t, key=f"cc_{side}_out")
    c1, c2 = st.columns([4, 1], vertical_alignment="center")
    c1.caption(t("Nothing selected in a filter means no filter. Every number below is computed from the held-out "
                 "test visits."))
    c2.button(t("Swap A ⇄ B"), on_click=_swap, width="stretch", icon=":material/swap_horiz:")

A, B = cohort("A"), cohort("B")
nA, nB = len(A), len(B)
if not nA or not nB:
    st.info(t("Cohort {s} has no visits. Loosen its filters to compare.", s="A" if not nA else "B"))
    st.stop()

overlap = len(A.index.intersection(B.index))
if overlap:
    st.warning(t("{n} visits belong to both cohorts, so the comparison partly compares a group with itself.",
                 n=f"{overlap:,}"), icon=":material/join_inner:")
if min(nA, nB) < MIN_N:
    st.warning(t("Cohort {s} has only {n} visits. Treat its rates as rough.", s="A" if nA < nB else "B",
                 n=min(nA, nB)), icon=":material/warning:")


# --------------------------------------------------------------------------- metrics
def rate(df: pd.DataFrame, mask) -> float:
    return float(mask.mean()) if len(df) else float("nan")


def share_metrics(df: pd.DataFrame) -> dict:
    return {
        "bought": rate(df, df["Revenue"].astype(bool)),
        "proba": float(df["proba"].mean()),
        "buyer": rate(df, df["segment"] == "buyer"),
        "hesitant": rate(df, df["segment"] == "hesitant"),
        "unlikely": rate(df, df["segment"] == "unlikely"),
        "coupon": rate(df, df["action"] == "coupon"),
        "chat": rate(df, df["action"] == "chat"),
        "acted": rate(df, df["action"] != "none"),
        "weekend": rate(df, df["Weekend"].astype(bool)),
        "returning": rate(df, df["VisitorType"] == "Returning_Visitor"),
    }


def level_metrics(df: pd.DataFrame) -> dict:
    return {
        "pages": float(df["ProductRelated"].median()),
        "minutes": float(df["TotalDuration"].median() / 60),
        "sec_per_page": float(df["AvgSecondsPerProductPage"].median()),
        "exit": float(df["ExitRates"].mean() * 100),
        "bounce": float(df["BounceRates"].mean() * 100),
    }


sA, sB, lA, lB = share_metrics(A), share_metrics(B), level_metrics(A), level_metrics(B)

# z-test for the difference in purchase rate
pool = (A["Revenue"].sum() + B["Revenue"].sum()) / (nA + nB)
se = math.sqrt(pool * (1 - pool) * (1 / nA + 1 / nB)) if 0 < pool < 1 else 0
z = (sB["bought"] - sA["bought"]) / se if se else 0.0
p_value = math.erfc(abs(z) / math.sqrt(2)) if se else 1.0
# A cohort filtered on the outcome has its purchase rate fixed by definition: no test makes sense then
by_outcome = any(len(ss.get(f"cc_{s}_out") or []) == 1 for s in "AB")

ui.kpis([
    {"label": cohort_name("A"), "value": f"{nA:,}",
     "sub": t("visits · {p} of the test set", p=f"{nA / len(test):.0%}"), "tone": "brand"},
    {"label": cohort_name("B"), "value": f"{nB:,}",
     "sub": t("visits · {p} of the test set", p=f"{nB / len(test):.0%}"), "tone": "warn"},
    {"label": t("Purchase rate"), "value": f"{sA['bought']:.0%} → {sB['bought']:.0%}",
     "sub": ltr("A → B") + " · " + pts((sB["bought"] - sA["bought"]) * 100)},
    {"label": t("Rule acts on"), "value": f"{sA['acted']:.0%} → {sB['acted']:.0%}",
     "sub": ltr("A → B") + " · " + t("coupon or chat")},
    {"label": t("Is the gap real?"), "value": "—" if by_outcome else (t("Yes") if p_value < .05 else t("Not clear")),
     "sub": t("split by outcome, no test") if by_outcome else t("purchase rate") + " · " + pval(),
     "tone": "good" if p_value < .05 and not by_outcome else ""},
])


# --------------------------------------------------------------------------- key differences (code-written)
# metric -> (wording, statistic, number format)
LEVEL_NAMES = {"pages": ("product pages viewed", "median", "{:.0f}"),
               "minutes": ("minutes on the site", "median", "{:.1f}"),
               "sec_per_page": ("seconds per product page", "median", "{:.0f}"),
               "exit": ("exit rate", "mean", "{:.2f}%"),
               "bounce": ("bounce rate", "mean", "{:.2f}%")}


def tag(side: str) -> str:
    return f'<b class="{side.lower()}">{cohort_name(side)}</b>'


gap = (sB["bought"] - sA["bought"]) * 100
higher, lower = ("B", "A") if gap > 0 else ("A", "B")
rate_of = {"A": sA["bought"], "B": sB["bought"]}
key = []
if by_outcome:
    key.append(("🛒", t("These cohorts are split by outcome, so their purchase rates are fixed by definition. "
                        "Use the rest of the page to see how buyers and non-buyers differ.")))
elif abs(gap) < 0.05:
    key.append(("🛒", t("Both cohorts bought at the same rate, <b>{r}</b>.", r=f"{sA['bought']:.1%}")))
else:
    verdict = (t("a gap this size is very unlikely to be chance") if p_value < .001
               else t("a gap this size is unlikely to be chance") if p_value < .05
               else t("with cohorts this size, a gap like this could be chance"))
    key.append(("🛒", t("{hi} bought more often: <b>{rh}</b> vs <b>{rl}</b> for {lo}, {g} points apart. "
                        "Statistically, {verdict} ({p}).",
                        hi=tag(higher), rh=f"{rate_of[higher]:.1%}", rl=f"{rate_of[lower]:.1%}",
                        lo=cohort_name(lower), g=f"{abs(gap):.1f}", verdict=verdict, p=pval())))
key.append(("🎯", t("The model expected <b>{pa}</b> for A and <b>{pb}</b> for B; the actual rates were {ra} and {rb}.",
                    pa=f"{sA['proba']:.1%}", pb=f"{sB['proba']:.1%}", ra=f"{sA['bought']:.1%}",
                    rb=f"{sB['bought']:.1%}")))
key.append(("🎟️", t("The rule acts on <b>{aa}</b> of A ({ac} coupons, {ah} chats) and <b>{ba}</b> of B ({bc} coupons, "
                     "{bh} chats).", aa=f"{sA['acted']:.0%}", ac=f"{sA['coupon']:.0%}", ah=f"{sA['chat']:.0%}",
                     ba=f"{sB['acted']:.0%}", bc=f"{sB['coupon']:.0%}", bh=f"{sB['chat']:.0%}")))
rel = {k: (lB[k] / lA[k] if lA[k] > 0 else (np.inf if lB[k] > 0 else 1.0)) for k in lA}
k_big = max(rel, key=lambda k: abs(math.log(rel[k])) if 0 < rel[k] < np.inf else 0)
if 0 < rel[k_big] < np.inf and abs(math.log(rel[k_big])) > math.log(1.1):
    name, stat, fmt = LEVEL_NAMES[k_big]
    more = "B" if rel[k_big] > 1 else "A"
    other = "A" if more == "B" else "B"
    big, small = (lB[k_big], lA[k_big]) if more == "B" else (lA[k_big], lB[k_big])
    ratio = big / small
    how = f"{ratio:.1f}×" if ratio >= 1.5 else f"+{(ratio - 1) * 100:.0f}%"
    key.append(("🔍", t("The biggest behavior gap is in <b>{name}</b>: {stat} {big} for {more} vs {small} for {other} "
                        "({how}).", name=t(name), stat=t(stat), big=fmt.format(big), more=tag(more),
                        small=fmt.format(small), other=cohort_name(other), how=ltr(how))))

with ui.panel(t("Key differences"), t("written by code from the numbers below · no AI")):
    html('<div class="cc-k">' + "".join(f"<div><em>{i}</em><span>{s}</span></div>" for i, s in key) + "</div>")


# --------------------------------------------------------------------------- comparison table
def pct_row(name: str, hint: str, a: float, b: float) -> tuple:
    d = (b - a) * 100
    return name, hint, f"{a:.1%}", f"{b:.1%}", d, pts(d), a, b


def lvl_row(name: str, hint: str, a: float, b: float, fmt: str) -> tuple:
    d = (b / a - 1) * 100 if a else (0.0 if not b else float("inf"))
    dtxt = "—" if d == float("inf") else ltr(f"{d:+.0f}%")
    return name, hint, fmt.format(a), fmt.format(b), (0 if d == float("inf") else d), dtxt, a, b


lo_t, hi_t = f"{th['unlikely_below']:.0%}", f"{th['buyer_from']:.0%}"
groups = [
    (t("Outcome & prediction"), [
        pct_row(t("Bought"), t("recorded outcome"), sA["bought"], sB["bought"]),
        pct_row(t("Predicted probability"), t("mean, main model"), sA["proba"], sB["proba"]),
    ]),
    (t("Segments"), [
        pct_row(SEGMENTS["buyer"]["label"], ltr(f"p ≥ {hi_t}"), sA["buyer"], sB["buyer"]),
        pct_row(SEGMENTS["hesitant"]["label"], ltr(f"{lo_t} ≤ p < {hi_t}"), sA["hesitant"], sB["hesitant"]),
        pct_row(SEGMENTS["unlikely"]["label"], ltr(f"p < {lo_t}"), sA["unlikely"], sB["unlikely"]),
    ]),
    (t("What the rule does"), [
        pct_row(t("Coupon"), t("hesitant returning visitors"), sA["coupon"], sB["coupon"]),
        pct_row(t("Live chat"), t("hesitant new visitors"), sA["chat"], sB["chat"]),
        pct_row(t("Any action"), t("coupon or chat"), sA["acted"], sB["acted"]),
    ]),
    (t("Behavior"), [
        lvl_row(t("Product pages"), t("median per visit"), lA["pages"], lB["pages"], "{:.0f}"),
        lvl_row(t("Minutes on site"), t("median per visit"), lA["minutes"], lB["minutes"], "{:.1f}"),
        lvl_row(t("Seconds per product page"), t("median"), lA["sec_per_page"], lB["sec_per_page"], "{:.0f}"),
        lvl_row(t("Exit rate"), t("mean, %"), lA["exit"], lB["exit"], "{:.2f}%"),
        lvl_row(t("Bounce rate"), t("mean, %"), lA["bounce"], lB["bounce"], "{:.2f}%"),
    ]),
    (t("Who they are"), [
        pct_row(t("Returning visitors"), t("share"), sA["returning"], sB["returning"]),
        pct_row(t("Weekend visits"), t("share"), sA["weekend"], sB["weekend"]),
    ]),
]

trs = ""
for gname, rows in groups:
    trs += f'<tr class="grp"><td colspan="4">{gname}</td></tr>'
    for name, hint, a_txt, b_txt, d, d_txt, a, b in rows:
        hi_a = f' class="hi" style="--c:{COLOR["A"]}"' if a > b else ""
        hi_b = f' class="hi" style="--c:{COLOR["B"]}"' if b > a else ""
        flat = abs(d) < 0.5
        dc = "flat" if flat else ""
        dcol = COLOR["B"] if d > 0 else COLOR["A"]
        trs += (f'<tr><td class="m">{name}<small>{hint}</small></td><td{hi_a}>{a_txt}</td><td{hi_b}>{b_txt}</td>'
                f'<td><span class="cc-d {dc}" style="--c:{dcol}">{d_txt}</span></td></tr>')


def plain(s: str) -> str:
    """Text for the CSV: the left-to-right wrapper removed."""
    return s.replace('<span dir="ltr" style="unicode-bidi:isolate">', "").replace("</span>", "")


table_df = pd.DataFrame([{"group": g, "metric": r[0], "detail": plain(r[1]), "cohort_A": r[2], "cohort_B": r[3],
                          "difference_B_vs_A": plain(r[5])} for g, rows in groups for r in rows])

left, right = st.columns([1.15, 1], gap="medium")
with left:
    with ui.panel(t("Side by side"), t("the higher value is highlighted in its cohort's color · difference is B vs A")):
        html(f'<table class="cc-t"><tr><th>{t("Metric")}</th><th style="color:{COLOR["A"]}">A</th>'
             f'<th style="color:{COLOR["B"]}">B</th><th>{t("Difference")}</th></tr>{trs}</table>')
        st.download_button("⬇  " + t("Export comparison (CSV)"), table_df.to_csv(index=False).encode("utf-8-sig"),
                           "shopintent_cohort_compare.csv", "text/csv")

cA, cB = cohort_name("A"), cohort_name("B")
with right:
    # probability distribution
    bins = np.linspace(0, 1, 21)
    dist = []
    for side, df in (("A", A), ("B", B)):
        h, _ = np.histogram(df["proba"], bins=bins)
        dist += [{"cohort": cohort_name(side), "bin": float(bins[i]), "share": h[i] / len(df)} for i in range(len(h))]
    dist = pd.DataFrame(dist)
    area = alt.Chart(dist).mark_area(interpolate="step-after", opacity=.28, line=True).encode(
        x=alt.X("bin:Q", title=t("Purchase probability"), scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        y=alt.Y("share:Q", title=t("Share of the cohort"), axis=alt.Axis(format=".0%"), stack=None),
        color=alt.Color("cohort:N", scale=alt.Scale(domain=[cA, cB], range=[COLOR["A"], COLOR["B"]])),
        tooltip=[alt.Tooltip("cohort:N", title=t("Cohort")), alt.Tooltip("bin:Q", format=".0%", title=t("From")),
                 alt.Tooltip("share:Q", format=".1%", title=t("Share"))])
    rules = alt.Chart(pd.DataFrame({"t": [th["unlikely_below"], th["buyer_from"]]})).mark_rule(
        color=ui.tc("ink2"), strokeDash=[4, 3]).encode(x="t:Q")
    ui.chart_panel(t("Where the probabilities fall"),
                   t("share of each cohort per 5-point band · dashed = fixed thresholds"), area + rules, height=210)

    # decision mix
    def mix(df: pd.DataFrame, side: str) -> list[dict]:
        lab = np.where(df["action"] == "coupon", "Coupon",
                       np.where(df["action"] == "chat", "Live chat",
                                np.where(df["segment"] == "buyer", "Let them buy",
                                         np.where(df["segment"] == "unlikely", "Just browsing", "No action"))))
        s = pd.Series(lab).value_counts(normalize=True)
        return [{"cohort": cohort_name(side), "decision": t(k), "share": float(v)} for k, v in s.items()]

    order = [t(k) for k in ("Let them buy", "Coupon", "Live chat", "No action", "Just browsing")]
    colors = [SEGMENTS["buyer"]["color"], ACTION_COLOR["coupon"], ACTION_COLOR["chat"], "#FCD34D", "#CBD5E1"]
    mx = pd.DataFrame(mix(A, "A") + mix(B, "B"))
    mx["o"] = mx["decision"].map(order.index)
    bar = alt.Chart(mx).mark_bar(cornerRadius=3).encode(
        y=alt.Y("cohort:N", title=None, sort=[cA, cB], scale=alt.Scale(paddingInner=.35)),
        x=alt.X("share:Q", stack="normalize", title=None, axis=alt.Axis(format=".0%")),
        color=alt.Color("decision:N", scale=alt.Scale(domain=order, range=colors), sort=order,
                        legend=alt.Legend(columns=3, labelLimit=120)),
        order=alt.Order("o:Q"),
        tooltip=[alt.Tooltip("cohort:N", title=t("Cohort")), alt.Tooltip("decision:N", title=t("Decision")),
                 alt.Tooltip("share:Q", format=".1%", title=t("Share"))])
    ui.chart_panel(t("What the rule decides"), t("share of each cohort by decision"), bar.properties(height=alt.Step(42)))

# behavior profile (index vs all test visits)
FEATS = {"ProductRelated": "Product pages", "ProductRelated_Duration": "Time on product pages",
         "Administrative": "Account pages", "Informational": "Info pages", "TotalDuration": "Total time on site",
         "AvgSecondsPerProductPage": "Seconds per product page", "ExitRates": "Exit rate", "BounceRates": "Bounce rate",
         "SpecialDay": "Closeness to a holiday"}
base = test[list(FEATS)].mean()
prof = []
for side, df in (("A", A), ("B", B)):
    m = df[list(FEATS)].mean()
    for f, label in FEATS.items():
        prof.append({"feature": t(label), "cohort": cohort_name(side),
                     "index": (m[f] / base[f] * 100) if base[f] else 100, "mean": m[f]})
prof = pd.DataFrame(prof)
sort = [t(v) for v in FEATS.values()]
line = alt.Chart(prof).mark_rule(color=ui.tc("axis"), strokeWidth=3).encode(
    y=alt.Y("feature:N", sort=sort, title=None), x=alt.X("min(index):Q"), x2="max(index):Q")
dots = alt.Chart(prof).mark_circle(size=130, opacity=1).encode(
    y=alt.Y("feature:N", sort=sort, title=None),
    x=alt.X("index:Q", title=t("Index vs all test visits (100 = average)"), scale=alt.Scale(zero=False)),
    color=alt.Color("cohort:N", scale=alt.Scale(domain=[cA, cB], range=[COLOR["A"], COLOR["B"]])),
    tooltip=[alt.Tooltip("cohort:N", title=t("Cohort")), alt.Tooltip("feature:N", title=t("Behavior")),
             alt.Tooltip("index:Q", format=".0f", title=t("Index")),
             alt.Tooltip("mean:Q", format=",.3f", title=t("Mean"))])
avg = alt.Chart(pd.DataFrame({"x": [100]})).mark_rule(color=ui.tc("ink2"), strokeDash=[4, 3]).encode(x="x:Q")
ui.chart_panel(t("Behavior profile"), t("mean of each behavior as an index · 100 = the average test visit"),
               line + avg + dots, height=300,
               note_text=t("Read across a row: the further apart the two dots, the more the cohorts differ on that "
                           "behavior. Means are used here so small cohorts stay comparable; the table above uses "
                           "medians for pages and time."))
