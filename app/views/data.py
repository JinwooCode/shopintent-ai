"""Data & contract: the data quality checks and the documented dataset contract."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import ui
from app.i18n import is_he, t
from app.ui import esc, html

q = ui.read_json("analyst_dir", "data_quality.json")
contract = ui.read_json("analyst_dir", "dataset_contract.json")
ev = ui.read_json("scientist_dir", "evaluation.json") or {}
qr = ui.read_json("analyst_dir", "data_quality_report.json")
if not q or not contract:
    st.error(t("data_quality.json or dataset_contract.json not found. Run `python -m src.flow` first."))
    st.stop()
# Text the validation tools and the agents wrote (English) keeps its own direction
html("""<style>.st-key-contract_notes {direction: ltr; text-align: left;}</style>""")

raw = q["raw"]
ui.page_header(t("Pipeline · Data Analyst crew"), t("Data & contract"),
               t("{ds}. The tools validate and clean the raw CSV and decide whether it is ready. The contract is the "
                 "handoff the Data Scientist crew checks before training.", ds=contract["dataset"]))

ready = q["status"] == "ready"
ui.kpis([
    {"label": t("Verdict"), "value": t("Ready") if ready else t("Not ready"), "sub": t("decided by the validation tools"),
     "tone": "good" if ready else "bad"},
    {"label": t("Rows × columns"), "value": f"{raw['rows']:,} × {raw['columns']}",
     "sub": t("one row per completed session"), "tone": "brand"},
    {"label": t("Missing values"), "value": f"{sum(raw['missing_values'].values()) if raw['missing_values'] else 0}",
     "sub": t("across all columns")},
    {"label": t("Identical rows"), "value": f"{raw['duplicate_rows']}", "sub": t("kept: single-page bounces")},
    {"label": t("Purchase rate"), "value": f"{raw['positive_rate']:.1%}", "sub": t("imbalanced → stratified splits")},
])

c1, c2 = st.columns([1.15, 1], gap="large")
with c1:
    ui.section(t("Checks"), t("contract checks, then data sanity checks"))
    rows = [f'<div class="ck"><i class="ok">✓</i><span class="tool">{esc(c)}</span></div>' for c in q["contract_checks"]]
    rows += [f'<div class="ck"><i class="{"ok" if c["ok"] else "no"}">{"✓" if c["ok"] else "✕"}</i>'
             f'<div class="tool">{esc(c["check"])}<small>{esc(c["detail"])}</small></div></div>' for c in q["extra_checks"]]
    html(f'<div class="card" dir="ltr" style="text-align:left">{"".join(rows)}</div>')
with c2:
    ui.section(t("Cleaning actions"), "")
    acts = "".join(f'<div class="ck"><i class="ok">→</i><span class="tool">{esc(a)}</span></div>'
                   for a in q["cleaning_actions"])
    html(f'<div class="card" dir="ltr" style="text-align:left">{acts}</div>')
    if ev.get("split"):
        ui.section(t("Stratified split"), t("seed {s}", s=ev.get("seed")))
        names = {"train": t("Train"), "val": t("Validation"), "test": t("Test")}
        sp = pd.DataFrame([{"split": names.get(k, k.capitalize()), "sessions": v["sessions"],
                            "rate": v["purchase_rate"]} for k, v in ev["split"].items()])
        ui.chart(alt.Chart(sp).mark_bar(cornerRadiusEnd=4, color=ui.MAIN, size=20).encode(
            y=alt.Y("split:N", sort=None, title=None), x=alt.X("sessions:Q", title=t("Sessions"), axis=alt.Axis(tickCount=5)),
            tooltip=[alt.Tooltip("split:N", title=t("Split")), alt.Tooltip("sessions:Q", format=",", title=t("Sessions")),
                     alt.Tooltip("rate:Q", format=".1%", title=t("Purchase rate"))],
        ), height=120)
        ui.note(t("Every split keeps the {r} purchase rate. Thresholds were checked on validation; test was used once.",
                  r=f"{raw['positive_rate']:.1%}"))
if is_he():
    ui.note(t("The checks and cleaning actions are written by the validation tools, and the reports by the agents, "
              "in English, the language of the project's documentation."))

if qr:
    ui.section(t("Data quality report"), t("Data Validator agent"))
    d = qr["draft"]
    html(f'<div style="margin-bottom:.6rem">{ui.source_chip(qr)}</div>')
    html(f'<div class="card" dir="ltr" style="font-size:.95rem;line-height:1.6;text-align:left">{esc(d["summary"])}</div>')
    cols = st.columns(min(len(d["findings"]), 3) or 1, gap="medium")
    for k, f in enumerate(d["findings"]):
        with cols[k % len(cols)]:
            html(f"""<div class="ins" style="margin-top:.8rem"><div class="n">{t("FINDING {k}", k=f"{k + 1:02d}")}</div>
<div dir="ltr" style="text-align:left"><h4>{esc(f['title'])}</h4>
<p>{esc(f['detail'])}</p><div class="do"><b>Why it matters:</b> {esc(f['why_it_matters'])}</div></div></div>""")

# --------------------------------------------------------------------------- contract
ui.section(t("Dataset contract"), t("version {v} · documented by the Contract Author agent", v=contract["version"]))
docs = contract.get("column_docs", {})
excluded = set(contract.get("main_model_excluded_features", []))
target = contract["target"]["name"]
R_TARGET, R_EXCL, R_FEAT = t("Target"), t("Excluded (leaks the answer)"), t("Feature")
C_COL, C_ROLE, C_TYPE, C_RANGE = t("Column"), t("Role"), t("Type"), t("Range / values")
C_MEAN, C_HOW = t("Meaning"), t("How to use")
rows = []
for col, spec in contract["columns"].items():
    if "allowed_values" in spec:
        vals = spec["allowed_values"]
        rng = ", ".join(map(str, vals)) if len(vals) <= 10 else t("{n} codes ({a}–{b})", n=len(vals), a=vals[0], b=vals[-1])
    else:
        rng = f"{spec.get('min', '')} … {spec.get('max', '∞')}"
    role = R_TARGET if col == target else (R_EXCL if col in excluded else R_FEAT)
    rows.append({C_COL: col, C_ROLE: role, C_TYPE: spec["type"], C_RANGE: rng,
                 C_MEAN: docs.get(col, {}).get("meaning", ""), C_HOW: docs.get(col, {}).get("how_to_use", "")})
if target not in contract["columns"]:
    rows.append({C_COL: target, C_ROLE: R_TARGET, C_TYPE: contract["target"]["type"],
                 C_RANGE: "True / False", C_MEAN: docs.get(target, {}).get("meaning", ""),
                 C_HOW: docs.get(target, {}).get("how_to_use", "")})

f1, f2 = st.columns([2, 1])
query = f1.text_input(t("Search columns"), placeholder=t("e.g. duration, rate, visitor"), label_visibility="collapsed")
role_f = f2.selectbox(t("Role"), ["All roles", "Feature", "Target", "Excluded (leaks the answer)"], format_func=t,
                      label_visibility="collapsed")
tbl = pd.DataFrame(rows)
if query:
    m = tbl.apply(lambda r: query.lower() in " ".join(map(str, r.values)).lower(), axis=1)
    tbl = tbl[m]
if role_f != "All roles":
    tbl = tbl[tbl[C_ROLE] == t(role_f)]
st.dataframe(tbl, hide_index=True, width="stretch", height=min(42 + 35 * len(tbl), 680),
             column_config={C_MEAN: st.column_config.TextColumn(width="large"),
                            C_HOW: st.column_config.TextColumn(width="large")})

with st.expander(t("Assumptions and constraints in the contract")):
    with st.container(key="contract_notes"):
        for k in ("assumptions", "constraints"):
            items = contract.get(k) or []
            if items:
                st.markdown(f"**{k.capitalize()}**")
                for it in items:
                    st.markdown(f"- {it}")
    st.download_button("⬇  dataset_contract.json", ui.path("analyst_dir", "dataset_contract.json").read_bytes(),
                       "dataset_contract.json", "application/json")
