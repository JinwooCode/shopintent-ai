"""Model performance: test-set quality of the main model, the PageValues comparison, calibration,
segments, feature importance, and the Data Scientist crew's written outputs."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from app import ui
from app.ui import SEG_ORDER, SEGMENTS, esc, html

ui.require_artifacts()
cfg = ui.config()
ev = ui.read_json("scientist_dir", "evaluation.json")
imp = ui.read_json("scientist_dir", "feature_importance.json")
interp = ui.read_json("scientist_dir", "evaluation_interpretation.json")
feat_a = ui.read_json("scientist_dir", "features_analysis.json")
if not ev:
    st.error("evaluation.json not found. Run `python -m src.flow` first.")
    st.stop()

test = ui.scored_test()
tm = ev["test_metrics"]
main, comp = tm["main"], tm["comparison"]
base = ev["baseline_purchase_rate"]
th = ev["thresholds"]
MAIN_NAME, COMP_NAME = "Main model (no PageValues)", "Comparison (with PageValues)"

ui.page_header("Analysis · Data Scientist crew", "Model performance",
               f"{ev['selected_algorithm'].replace('_', ' ').capitalize()} chosen on validation PR-AUC, scored once on "
               f"{ev['split']['test']['sessions']:,} test visits. The PageValues model is shown only to measure what the "
               "leak is worth. It is never used for a decision.")

ui.kpis([
    {"label": "PR-AUC", "value": f"{main['pr_auc']:.3f}", "sub": f"{main['pr_auc'] / base:.1f}× the random {base:.3f}", "tone": "brand"},
    {"label": "ROC-AUC", "value": f"{main['roc_auc']:.3f}", "sub": "0.5 = random ranking"},
    {"label": "Brier score", "value": f"{main['brier']:.3f}", "sub": "lower is better · calibration + sharpness"},
    {"label": "Leak worth", "value": f"+{comp['pr_auc'] - main['pr_auc']:.2f}", "sub": f"PR-AUC with PageValues ({comp['pr_auc']:.2f})",
     "tone": "warn"},
    {"label": "Threshold checks", "value": f"{sum(c['ok'] for c in ev['threshold_checks'])}/{len(ev['threshold_checks'])}",
     "sub": "passed on validation", "tone": "good" if all(c["ok"] for c in ev["threshold_checks"]) else "bad"},
])


@st.cache_data
def curves(y: np.ndarray, p_main: np.ndarray, p_comp: np.ndarray):
    roc_rows, pr_rows = [], []
    for name, p in ((MAIN_NAME, p_main), (COMP_NAME, p_comp)):
        if np.isnan(p).all():
            continue
        fpr, tpr, _ = roc_curve(y, p)
        roc_rows.append(pd.DataFrame({"model": name, "fpr": fpr, "tpr": tpr}))
        prec, rec, _ = precision_recall_curve(y, p)
        pr_rows.append(pd.DataFrame({"model": name, "recall": rec, "precision": prec}))
    return pd.concat(roc_rows), pd.concat(pr_rows)


y = test["Revenue"].astype(int).to_numpy()
roc_df, pr_df = curves(y, test["proba"].to_numpy(), test["proba_pv"].to_numpy())
model_color = alt.Color("model:N", scale=alt.Scale(domain=[MAIN_NAME, COMP_NAME], range=[ui.MAIN, ui.COMPARE]))

tab_curves, tab_lift, tab_cal, tab_imp, tab_sel, tab_card = st.tabs(
    ["Ranking quality", "Business lift", "Calibration & segments", "Feature importance", "Model selection", "Model card"])

# --------------------------------------------------------------------------- business lift
with tab_lift:
    dec = test.assign(decile=pd.qcut(test["proba"].rank(method="first", ascending=False), 10, labels=False) + 1)
    lift = dec.groupby("decile").agg(rate=("Revenue", "mean"), visits=("Revenue", "size"),
                                     buyers=("Revenue", "sum"), p=("proba", "mean")).reset_index()
    lift["lift"] = lift["rate"] / base
    lift["label"] = lift["decile"].map(lambda d: f"Top {d * 10 - 9}–{d * 10}%")
    top_lift = lift.loc[0, "lift"]
    top2_share = lift.loc[:1, "buyers"].sum() / lift["buyers"].sum()
    c1, c2 = st.columns([1.25, 1], gap="medium")
    with c1:
        with ui.panel("Lift by decile", "test visits ranked by predicted probability, in 10 equal groups"):
            bars = alt.Chart(lift).mark_bar(cornerRadiusEnd=4, size=34).encode(
                x=alt.X("decile:O", title="Decile (1 = highest scores)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("lift:Q", title="Lift vs random"),
                color=alt.condition(alt.datum.lift >= 1, alt.value(ui.MAIN), alt.value("#CBD5E1")),
                tooltip=[alt.Tooltip("label:N", title="Visits"), alt.Tooltip("rate:Q", format=".1%", title="Bought"),
                         alt.Tooltip("lift:Q", format=".2f", title="Lift"), alt.Tooltip("buyers:Q", title="Buyers")])
            txt = alt.Chart(lift).mark_text(dy=-8, fontSize=11, fontWeight=700, color=ui.INK).encode(
                x="decile:O", y="lift:Q", text=alt.Text("lift:Q", format=".1f"))
            one = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color=ui.INK_2, strokeDash=[4, 3]).encode(y="y:Q")
            ui.chart(bars + txt + one, height=280)
            html(f"""<div class="callout"><div class="ic">📈</div><div>The top 10% of visits by score buy
<b>{top_lift:.1f}×</b> as often as a random visit, and the top 20% hold <b>{top2_share:.0%}</b> of all buyers.
Dashed line: no better than random.</div></div>""")
    with c2:
        with ui.panel("Segment × outcome", "test visits · what each segment actually did"):
            mat = (test.assign(seg=test["segment"].map(lambda s: SEGMENTS[s]["label"]),
                               out=np.where(test["Revenue"], "Bought", "Did not buy"))
                   .groupby(["seg", "out"]).size().rename("visits").reset_index())
            mat["share"] = mat["visits"] / mat.groupby("seg")["visits"].transform("sum")
            seg_order = [SEGMENTS[s]["label"] for s in SEG_ORDER]
            base_m = alt.Chart(mat).encode(
                x=alt.X("out:N", title=None, sort=["Bought", "Did not buy"], axis=alt.Axis(orient="top", labelAngle=0)),
                y=alt.Y("seg:N", title=None, sort=seg_order))
            heat = base_m.mark_rect(cornerRadius=6, stroke="#fff", strokeWidth=3).encode(
                color=alt.Color("share:Q", scale=alt.Scale(range=["#F1F0FF", "#4338CA"], domain=[0, 1]), legend=None),
                tooltip=[alt.Tooltip("seg:N", title="Segment"), alt.Tooltip("out:N", title="Outcome"),
                         alt.Tooltip("visits:Q", title="Visits"), alt.Tooltip("share:Q", format=".0%", title="Share of segment")])
            lbl = base_m.mark_text(fontSize=13, fontWeight=700).encode(
                text=alt.Text("visits:Q", format=","),
                color=alt.condition(alt.datum.share > .5, alt.value("#fff"), alt.value(ui.INK)))
            ui.chart(heat + lbl, height=240)
            ui.note("Darker = larger share of the segment. Read across a row: a segment's visits split by what happened.")

# --------------------------------------------------------------------------- curves
with tab_curves:
    c1, c2 = st.columns(2, gap="medium")
    with c1, ui.panel("Precision–recall", "how clean the flagged list is at each recall"):
        rand = alt.Chart(pd.DataFrame({"y": [base]})).mark_rule(color=ui.BASE, strokeDash=[4, 3]).encode(y="y:Q")
        pr = alt.Chart(pr_df).mark_line(strokeWidth=2, interpolate="step-after").encode(
            x=alt.X("recall:Q", title="Recall · share of buyers found", axis=alt.Axis(format=".0%")),
            y=alt.Y("precision:Q", title="Precision · share of flagged who buy", axis=alt.Axis(format=".0%"),
                    scale=alt.Scale(domain=[0, 1])),
            color=model_color, tooltip=["model:N", alt.Tooltip("recall:Q", format=".0%"),
                                        alt.Tooltip("precision:Q", format=".0%")])
        ui.chart(pr + rand, height=300)
        ui.note(f"Dashed line: random guessing ({base:.1%}, the purchase rate). PR-AUC is the area under each curve.")
    with c2, ui.panel("ROC", "true-positive rate against false-positive rate"):
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=ui.BASE, strokeDash=[4, 3]).encode(x="x:Q", y="y:Q")
        roc = alt.Chart(roc_df).mark_line(strokeWidth=2).encode(
            x=alt.X("fpr:Q", title="False-positive rate", axis=alt.Axis(format=".0%")),
            y=alt.Y("tpr:Q", title="True-positive rate", axis=alt.Axis(format=".0%")),
            color=model_color, tooltip=["model:N", alt.Tooltip("fpr:Q", format=".0%"), alt.Tooltip("tpr:Q", format=".0%")])
        ui.chart(roc + diag, height=300)
        ui.note(f"ROC-AUC {main['roc_auc']:.3f} for the main model, {comp['roc_auc']:.3f} with PageValues.")

    hist = test.assign(outcome=np.where(test["Revenue"], "Bought", "Did not buy"))
    bars = alt.Chart(hist).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2, stroke="#fff", strokeWidth=1).encode(
        x=alt.X("proba:Q", bin=alt.Bin(step=0.025), title="Predicted purchase probability", axis=alt.Axis(format=".0%")),
        y=alt.Y("count():Q", title="Test visits", stack="zero"),
        color=alt.Color("outcome:N", scale=alt.Scale(domain=["Bought", "Did not buy"], range=[ui.BOUGHT, ui.LEFT])),
        tooltip=[alt.Tooltip("outcome:N"), alt.Tooltip("count():Q", title="Visits")])
    rules = pd.DataFrame({"x": [th["unlikely_below"], th["buyer_from"]],
                          "label": [f"hesitant from {th['unlikely_below']:.0%}", f"buyer from {th['buyer_from']:.0%}"]})
    rl = alt.Chart(rules).mark_rule(color=ui.INK, strokeDash=[5, 3], strokeWidth=1.5).encode(x="x:Q")
    tx = alt.Chart(rules).mark_text(align="left", dx=5, dy=8, fontSize=11, fontWeight=600, color=ui.INK).encode(
        x="x:Q", y=alt.value(0), text="label:N")
    ui.chart_panel("Score distribution", "test visits by predicted probability, split by what actually happened",
                   bars + rl + tx, height=260,
                   note_text="The fixed thresholds split the visits into the three segments. Many buyers sit in the "
                             "hesitant band: the group where an intervention can still change the outcome.")

# --------------------------------------------------------------------------- calibration + segments
with tab_cal:
    c1, c2 = st.columns([1, 1.1], gap="medium")
    with c1, ui.panel("Calibration", "test visits in 10 equal groups by score"):
        cal = test.assign(bin=pd.qcut(test["proba"], 10, labels=False, duplicates="drop")).groupby("bin").agg(
            predicted=("proba", "mean"), actual=("Revenue", "mean"), visits=("Revenue", "size")).reset_index()
        top = float(max(cal["predicted"].max(), cal["actual"].max())) * 1.08
        diag = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(color=ui.BASE, strokeDash=[4, 3]).encode(
            x="x:Q", y="y:Q")
        enc = dict(x=alt.X("predicted:Q", title="Mean predicted", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, top])),
                   y=alt.Y("actual:Q", title="Actual purchase rate", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, top])))
        line = alt.Chart(cal).mark_line(color=ui.MAIN, strokeWidth=2).encode(**enc)
        pts = alt.Chart(cal).mark_point(filled=True, size=80, color=ui.MAIN, stroke="#fff", strokeWidth=2).encode(
            **enc, tooltip=[alt.Tooltip("predicted:Q", format=".1%"), alt.Tooltip("actual:Q", format=".1%"), "visits:Q"])
        ui.chart(diag + line + pts, height=300)
        ui.note("On the dashed diagonal, a predicted 30% means 30 of 100 such visitors buy.")
    with c2, ui.panel("Segments on validation and test", "the thresholds were checked on validation only"):
        rows = []
        for split in ("val", "test"):
            for r in ev[f"{split}_segments"]:
                rows.append({"Split": "Validation" if split == "val" else "Test",
                             "Segment": SEGMENTS[r["segment"]]["label"], "Visits": r["sessions"],
                             "Share": r["share"], "Actually bought": r["actual_purchase_rate"],
                             "Mean predicted": r["mean_predicted"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Share": st.column_config.NumberColumn(format="percent"),
            "Actually bought": st.column_config.NumberColumn(format="percent"),
            "Mean predicted": st.column_config.NumberColumn(format="percent")})
        checks = "".join(f'<div class="ck"><i class="{"ok" if c["ok"] else "no"}">{"✓" if c["ok"] else "✕"}</i>'
                         f'{esc(c["check"])}</div>' for c in ev["threshold_checks"])
        html(checks)

    vt = pd.DataFrame(ev["test_by_visitor_type"])
    vt["visitor"] = vt["visitor_type"].map(ui.VISITOR)
    with ui.panel("By visitor type", "test set"):
        st.dataframe(vt[["visitor", "sessions", "actual_purchase_rate", "mean_predicted", "share_hesitant"]],
                     hide_index=True, width="stretch", column_config={
                         "visitor": "Visitor", "sessions": "Visits",
                         "actual_purchase_rate": st.column_config.NumberColumn("Actually bought", format="percent"),
                         "mean_predicted": st.column_config.NumberColumn("Mean predicted", format="percent"),
                         "share_hesitant": st.column_config.NumberColumn("Share hesitant", format="percent")})

# --------------------------------------------------------------------------- importance
with tab_imp:
    if imp:
        fi = pd.DataFrame(imp["features"])
        fi["kind_label"] = np.where(fi["engineered"], "Engineered feature", "Original feature")
        fi["lo"], fi["hi"] = fi["importance"] - fi["importance_std"], fi["importance"] + fi["importance_std"]
        fi["direction"] = fi["direction_rho"].map(
            lambda r: "depends on the value" if pd.isna(r) else ("higher → more likely to buy" if r > 0 else "higher → less likely to buy"))
        order = fi.sort_values("importance", ascending=False)["feature"].tolist()
        enc_y = alt.Y("feature:N", sort=order, title=None)
        bars = alt.Chart(fi).mark_bar(cornerRadiusEnd=4, size=14).encode(
            y=enc_y, x=alt.X("importance:Q", title="Drop in PR-AUC"),
            color=alt.Color("kind_label:N", scale=alt.Scale(domain=["Original feature", "Engineered feature"],
                                                            range=[ui.MAIN, "#00b894"])),
            tooltip=["feature:N", alt.Tooltip("importance:Q", format=".4f"), alt.Tooltip("importance_std:Q", format=".4f", title="± std"),
                     alt.Tooltip("direction:N", title="Effect"), alt.Tooltip("kind_label:N", title="")])
        err = alt.Chart(fi).mark_rule(color=ui.INK_2).encode(y=enc_y, x="lo:Q", x2="hi:Q")
        ui.chart_panel("Permutation importance",
                       f"drop in validation PR-AUC when a feature is shuffled · {imp['n_repeats']} repeats",
                       bars + err, height=440,
                       note_text="Thin lines show ± one standard deviation over the repeats. Bars near zero, or "
                                 "crossing it, add nothing measurable on validation.")
    if feat_a:
        d = feat_a["draft"]
        ui.section("What the top features mean", "Feature Analyst agent")
        html(f'<div style="margin-bottom:.6rem">{ui.source_chip(feat_a)}</div>')
        st.markdown(d["summary"])
        cols = st.columns(len(d["top_features"][:5]) or 1, gap="small")
        for col, f in zip(cols, d["top_features"][:5]):
            with col:
                html(f"""<div class="ins"><div class="n">{esc(f['feature'])}</div>
<p style="margin-top:.4rem">{esc(f['what_it_measures'])}</p><div class="do"><b>Effect:</b> {esc(f['effect'])}</div>
<p style="margin-top:.6rem">{esc(f['business_meaning'])}</p></div>""")

# --------------------------------------------------------------------------- selection
with tab_sel:
    ui.section("Algorithm selection", f"on validation · selection metric: {ev['selection_metric'].replace('_', '-').upper()}")
    sel = pd.DataFrame(ev["selection"]).T.reset_index().rename(columns={"index": "algorithm"})
    sel["algorithm"] = sel["algorithm"].str.replace("_", " ").str.capitalize()
    sel["chosen"] = sel["algorithm"].str.lower() == ev["selected_algorithm"].replace("_", " ")
    st.dataframe(sel, hide_index=True, width="stretch", column_config={
        "algorithm": "Algorithm", "chosen": st.column_config.CheckboxColumn("Selected"),
        **{k: st.column_config.NumberColumn(k.upper().replace("_", "-"), format="%.3f") for k in sel.columns
           if k not in ("algorithm", "chosen")}})
    ui.section("Test set · main vs comparison", "scored once, after selection")
    tt = pd.DataFrame(tm).T.reset_index().rename(columns={"index": "model"})
    tt["model"] = tt["model"].map({"main": MAIN_NAME, "comparison": COMP_NAME})
    st.dataframe(tt, hide_index=True, width="stretch", column_config={
        "model": "Model", **{k: st.column_config.NumberColumn(k.upper().replace("_", "-"), format="%.3f")
                             for k in tt.columns if k != "model"}})
    ui.note("Metrics at 0.5 are shown for reference only. The app does not use 0.5 as a cut-off; the decision uses "
            "the fixed segments.")
    if interp:
        d = interp["draft"]
        ui.section("Interpretation", "Model Evaluator agent · the recommendation itself is fixed by a code rule")
        rec = d["recommendation"] == "keep_main_model"
        html(f'<div style="margin-bottom:.6rem">{ui.source_chip(interp)} '
             f'{ui.chip("✓ Keep the main model" if rec else "Investigate", "good" if rec else "bad")}</div>')
        html(f'<div class="card"><b>{esc(d["headline"])}</b><br><br>{esc(d["why_this_algorithm"])}<br><br>'
             f'<b>PageValues.</b> {esc(d["pagevalues_tradeoff"])}<br><br><b>For the store.</b> '
             f'{esc(d.get("meaning_for_the_store", ""))}</div>')
        if d.get("next_steps"):
            with st.expander("Next steps the agent suggests"):
                for s in d["next_steps"]:
                    st.markdown(f"- {s}")

# --------------------------------------------------------------------------- model card
with tab_card:
    card = ui.read_text("scientist_dir", "model_card.md")
    mc = ui.read_json("scientist_dir", "model_card.json")
    if card:
        html(f'<div style="margin-bottom:.6rem">{ui.source_chip(mc)}</div>')
        st.download_button("⬇  model_card.md", card.encode("utf-8"), "model_card.md", "text/markdown")
        with st.container(border=True):
            st.markdown(card)
    else:
        st.info("model_card.md not found. Run `python -m src.flow`.")
