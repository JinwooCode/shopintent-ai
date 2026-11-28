"""Data & contract: the data quality checks and the documented dataset contract."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import ui
from app.ui import esc, html

q = ui.read_json("analyst_dir", "data_quality.json")
contract = ui.read_json("analyst_dir", "dataset_contract.json")
ev = ui.read_json("scientist_dir", "evaluation.json") or {}
qr = ui.read_json("analyst_dir", "data_quality_report.json")
if not q or not contract:
    st.error("data_quality.json or dataset_contract.json not found. Run `python -m src.flow` first.")
    st.stop()

raw = q["raw"]
ui.page_header("Pipeline · Data Analyst crew", "Data & contract",
               f"{contract['dataset']}. The tools validate and clean the raw CSV and decide whether it is ready. "
               "The contract is the handoff the Data Scientist crew checks before training.")

ready = q["status"] == "ready"
ui.kpis([
    {"label": "Verdict", "value": "Ready" if ready else "Not ready", "sub": "decided by the validation tools",
     "tone": "good" if ready else "bad"},
    {"label": "Rows × columns", "value": f"{raw['rows']:,} × {raw['columns']}", "sub": "one row per completed session",
     "tone": "brand"},
    {"label": "Missing values", "value": f"{sum(raw['missing_values'].values()) if raw['missing_values'] else 0}",
     "sub": "across all columns"},
    {"label": "Identical rows", "value": f"{raw['duplicate_rows']}", "sub": "kept: single-page bounces"},
    {"label": "Purchase rate", "value": f"{raw['positive_rate']:.1%}", "sub": "imbalanced → stratified splits"},
])

c1, c2 = st.columns([1.15, 1], gap="large")
with c1:
    ui.section("Checks", "contract checks, then data sanity checks")
    rows = [f'<div class="ck"><i class="ok">✓</i>{esc(c)}</div>' for c in q["contract_checks"]]
    rows += [f'<div class="ck"><i class="{"ok" if c["ok"] else "no"}">{"✓" if c["ok"] else "✕"}</i>'
             f'<div>{esc(c["check"])}<small>{esc(c["detail"])}</small></div></div>' for c in q["extra_checks"]]
    html(f'<div class="card">{"".join(rows)}</div>')
with c2:
    ui.section("Cleaning actions", "")
    acts = "".join(f'<div class="ck"><i class="ok">→</i>{esc(a)}</div>' for a in q["cleaning_actions"])
    html(f'<div class="card">{acts}</div>')
    if ev.get("split"):
        ui.section("Stratified split", f"seed {ev.get('seed')}")
        sp = pd.DataFrame([{"split": k.capitalize() if k != "val" else "Validation", "sessions": v["sessions"],
                            "rate": v["purchase_rate"]} for k, v in ev["split"].items()])
        ui.chart(alt.Chart(sp).mark_bar(cornerRadiusEnd=4, color=ui.MAIN, size=20).encode(
            y=alt.Y("split:N", sort=None, title=None), x=alt.X("sessions:Q", title="Sessions"),
            tooltip=["split:N", alt.Tooltip("sessions:Q", format=","), alt.Tooltip("rate:Q", format=".1%", title="Purchase rate")],
        ), height=120)
        ui.note("Every split keeps the 15.5% purchase rate. Thresholds were checked on validation; test was used once.")

if qr:
    ui.section("Data quality report", "Data Validator agent")
    d = qr["draft"]
    html(f'<div style="margin-bottom:.6rem">{ui.source_chip(qr)}</div>')
    html(f'<div class="card" style="font-size:.95rem;line-height:1.6">{esc(d["summary"])}</div>')
    cols = st.columns(min(len(d["findings"]), 3) or 1, gap="medium")
    for k, f in enumerate(d["findings"]):
        with cols[k % len(cols)]:
            html(f"""<div class="ins" style="margin-top:.8rem"><div class="n">FINDING {k + 1:02d}</div><h4>{esc(f['title'])}</h4>
<p>{esc(f['detail'])}</p><div class="do"><b>Why it matters:</b> {esc(f['why_it_matters'])}</div></div>""")

# --------------------------------------------------------------------------- contract
ui.section("Dataset contract", f"version {contract['version']} · documented by the Contract Author agent")
docs = contract.get("column_docs", {})
excluded = set(contract.get("main_model_excluded_features", []))
target = contract["target"]["name"]
rows = []
for col, spec in contract["columns"].items():
    if "allowed_values" in spec:
        vals = spec["allowed_values"]
        rng = ", ".join(map(str, vals)) if len(vals) <= 10 else f"{len(vals)} codes ({vals[0]}–{vals[-1]})"
    else:
        rng = f"{spec.get('min', '')} … {spec.get('max', '∞')}"
    role = "Target" if col == target else ("Excluded (leaks the answer)" if col in excluded else "Feature")
    rows.append({"Column": col, "Role": role, "Type": spec["type"], "Range / values": rng,
                 "Meaning": docs.get(col, {}).get("meaning", ""), "How to use": docs.get(col, {}).get("how_to_use", "")})
if target not in contract["columns"]:
    rows.append({"Column": target, "Role": "Target", "Type": contract["target"]["type"],
                 "Range / values": "True / False", "Meaning": docs.get(target, {}).get("meaning", ""),
                 "How to use": docs.get(target, {}).get("how_to_use", "")})

f1, f2 = st.columns([2, 1])
query = f1.text_input("Search columns", placeholder="e.g. duration, rate, visitor", label_visibility="collapsed")
role_f = f2.selectbox("Role", ["All roles", "Feature", "Target", "Excluded (leaks the answer)"], label_visibility="collapsed")
tbl = pd.DataFrame(rows)
if query:
    m = tbl.apply(lambda r: query.lower() in " ".join(map(str, r.values)).lower(), axis=1)
    tbl = tbl[m]
if role_f != "All roles":
    tbl = tbl[tbl["Role"] == role_f]
st.dataframe(tbl, hide_index=True, width="stretch", height=min(42 + 35 * len(tbl), 680),
             column_config={"Meaning": st.column_config.TextColumn(width="large"),
                            "How to use": st.column_config.TextColumn(width="large")})

with st.expander("Assumptions and constraints in the contract"):
    for k in ("assumptions", "constraints"):
        items = contract.get(k) or []
        if items:
            st.markdown(f"**{k.capitalize()}**")
            for it in items:
                st.markdown(f"- {it}")
    st.download_button("⬇  dataset_contract.json", ui.path("analyst_dir", "dataset_contract.json").read_bytes(),
                       "dataset_contract.json", "application/json")
