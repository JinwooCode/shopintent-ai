"""Model performance: test-set quality of the main model, the PageValues comparison, calibration,
segments, feature importance, and the Data Scientist crew's written outputs."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from app import ui
from app.i18n import is_he, t
from app.ui import SEG_ORDER, SEGMENTS, esc, html

ui.require_artifacts()
cfg = ui.config()
ev = ui.read_json("scientist_dir", "evaluation.json")
imp = ui.read_json("scientist_dir", "feature_importance.json")
interp = ui.read_json("scientist_dir", "evaluation_interpretation.json")
feat_a = ui.read_json("scientist_dir", "features_analysis.json")
if not ev:
    st.error(t("evaluation.json not found. Run `python -m src.flow` first."))
    st.stop()

test = ui.scored_test()
tm = ev["test_metrics"]
main, comp = tm["main"], tm["comparison"]
base = ev["baseline_purchase_rate"]
th = ev["thresholds"]
MAIN_NAME, COMP_NAME = t("Main model (no PageValues)"), t("Comparison (with PageValues)")
BOUGHT, NOT = t("Bought"), t("Did not buy")
# The agents write in English: their text is shown as written, left to right
html("""<style>.st-key-agent_text, .st-key-model_card {direction: ltr; text-align: left;}</style>""")
if is_he():
    AGENT_NOTE = t("The agent writes its findings in English; they are shown exactly as written and checked by the gate.")

ui.page_header(t("Analysis · Data Scientist crew"), t("Model performance"),
               t("{algo} chosen on validation PR-AUC, scored once on {n} test visits. The PageValues model is shown "
                 "only to measure what the leak is worth. It is never used for a decision.",
                 algo=ev["selected_algorithm"].replace("_", " ").capitalize(), n=f"{ev['split']['test']['sessions']:,}"))

ui.kpis([
    {"label": "PR-AUC", "value": f"{main['pr_auc']:.3f}",
     "sub": t("{x}× the random {b}", x=f"{main['pr_auc'] / base:.1f}", b=f"{base:.3f}"), "tone": "brand"},
    {"label": "ROC-AUC", "value": f"{main['roc_auc']:.3f}", "sub": t("0.5 = random ranking")},
    {"label": t("Brier score"), "value": f"{main['brier']:.3f}", "sub": t("lower is better · calibration + sharpness")},
    {"label": t("Leak worth"), "value": f"+{comp['pr_auc'] - main['pr_auc']:.2f}",
     "sub": t("PR-AUC with PageValues ({v})", v=f"{comp['pr_auc']:.2f}"), "tone": "warn"},
    {"label": t("Threshold checks"),
     "value": f"{sum(c['ok'] for c in ev['threshold_checks'])}/{len(ev['threshold_checks'])}",
     "sub": t("passed on validation"), "tone": "good" if all(c["ok"] for c in ev["threshold_checks"]) else "bad"},
])


@st.cache_data
def curves(y: np.ndarray, p_main: np.ndarray, p_comp: np.ndarray, names: tuple[str, str]):
    roc_rows, pr_rows = [], []
    for name, p in ((names[0], p_main), (names[1], p_comp)):
        if np.isnan(p).all():
            continue
        fpr, tpr, _ = roc_curve(y, p)
        roc_rows.append(pd.DataFrame({"model": name, "fpr": fpr, "tpr": tpr}))
        prec, rec, _ = precision_recall_curve(y, p)
        pr_rows.append(pd.DataFrame({"model": name, "recall": rec, "precision": prec}))
    return pd.concat(roc_rows), pd.concat(pr_rows)


y = test["Revenue"].astype(int).to_numpy()
roc_df, pr_df = curves(y, test["proba"].to_numpy(), test["proba_pv"].to_numpy(), (MAIN_NAME, COMP_NAME))
model_color = alt.Color("model:N", scale=alt.Scale(domain=[MAIN_NAME, COMP_NAME], range=[ui.MAIN, ui.COMPARE]))

tab_curves, tab_lift, tab_cal, tab_imp, tab_sel, tab_card = st.tabs(
    [t("Ranking quality"), t("Business lift"), t("Calibration & segments"), t("Feature importance"),
     t("Model selection"), t("Model card")])

# --------------------------------------------------------------------------- business lift
with tab_lift:
    dec = test.assign(decile=pd.qcut(test["proba"].rank(method="first", ascending=False), 10, labels=False) + 1)
    lift = dec.groupby("decile").agg(rate=("Revenue", "mean"), visits=("Revenue", "size"),
                                     buyers=("Revenue", "sum"), p=("proba", "mean")).reset_index()
    lift["lift"] = lift["rate"] / base
    lift["label"] = lift["decile"].map(lambda d: t("Top {a}–{b}%", a=d * 10 - 9, b=d * 10))
    top_lift = lift.loc[0, "lift"]
    top2_share = lift.loc[:1, "buyers"].sum() / lift["buyers"].sum()
    c1, c2 = st.columns([1.25, 1], gap="medium")
    with c1:
        with ui.panel(t("Lift by decile"), t("test visits ranked by predicted probability, in 10 equal groups")):
            bars = alt.Chart(lift).mark_bar(cornerRadiusEnd=4, size=34).encode(
                x=alt.X("decile:O", title=t("Decile (1 = highest scores)"), axis=alt.Axis(labelAngle=0)),
                y=alt.Y("lift:Q", title=t("Lift vs random")),
                color=alt.condition(alt.datum.lift >= 1, alt.value(ui.MAIN), alt.value("#CBD5E1")),
                tooltip=[alt.Tooltip("label:N", title=t("Visits")), alt.Tooltip("rate:Q", format=".1%", title=BOUGHT),
                         alt.Tooltip("lift:Q", format=".2f", title=t("Lift")),
                         alt.Tooltip("buyers:Q", title=t("Buyers"))])
            txt = alt.Chart(lift).mark_text(dy=-8, fontSize=11, fontWeight=700, color=ui.tc("ink")).encode(
                x="decile:O", y="lift:Q", text=alt.Text("lift:Q", format=".1f"))
            one = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color=ui.tc("ink2"), strokeDash=[4, 3]).encode(y="y:Q")
            ui.chart(bars + txt + one, height=280)
            msg = t("The top 10% of visits by score buy <b>{x}×</b> as often as a random visit, and the top 20% hold "
                    "<b>{s}</b> of all buyers. Dashed line: no better than random.",
                    x=f"{top_lift:.1f}", s=f"{top2_share:.0%}")
            html(f'<div class="callout"><div class="ic">📈</div><div>{msg}</div></div>')
    with c2:
        with ui.panel(t("Segment × outcome"), t("test visits · what each segment actually did")):
            mat = (test.assign(seg=test["segment"].map(lambda s: SEGMENTS[s]["label"]),
                               out=np.where(test["Revenue"], BOUGHT, NOT))
                   .groupby(["seg", "out"]).size().rename("visits").reset_index())
            mat["share"] = mat["visits"] / mat.groupby("seg")["visits"].transform("sum")
            seg_order = [SEGMENTS[s]["label"] for s in SEG_ORDER]
            base_m = alt.Chart(mat).encode(
                x=alt.X("out:N", title=None, sort=[BOUGHT, NOT], axis=alt.Axis(orient="top", labelAngle=0)),
                y=alt.Y("seg:N", title=None, sort=seg_order))
            heat = base_m.mark_rect(cornerRadius=6, stroke=ui.tc("card"), strokeWidth=3).encode(
                color=alt.Color("share:Q", scale=alt.Scale(range=["#F1F0FF", "#4338CA"], domain=[0, 1]), legend=None),
                tooltip=[alt.Tooltip("seg:N", title=t("Segment")), alt.Tooltip("out:N", title=t("Outcome")),
                         alt.Tooltip("visits:Q", title=t("Visits")),
                         alt.Tooltip("share:Q", format=".0%", title=t("Share of segment"))])
            lbl = base_m.mark_text(fontSize=13, fontWeight=700).encode(
                text=alt.Text("visits:Q", format=","),
                color=alt.condition(alt.datum.share > .5, alt.value("#fff"), alt.value("#111827")))
            ui.chart(heat + lbl, height=240)
            ui.note(t("Darker = larger share of the segment. Read across a row: a segment's visits split by what "
                      "happened."))

# --------------------------------------------------------------------------- curves
with tab_curves:
    c1, c2 = st.columns(2, gap="medium")
    with c1, ui.panel(t("Precision–recall"), t("how clean the flagged list is at each recall")):
        rand = alt.Chart(pd.DataFrame({"y": [base]})).mark_rule(color=ui.BASE, strokeDash=[4, 3]).encode(y="y:Q")
        pr = alt.Chart(pr_df).mark_line(strokeWidth=2, interpolate="step-after").encode(
            x=alt.X("recall:Q", title=t("Recall · share of buyers found"), axis=alt.Axis(format=".0%")),
            y=alt.Y("precision:Q", title=t("Precision · share of flagged who buy"), axis=alt.Axis(format=".0%"),
                    scale=alt.Scale(domain=[0, 1])),
            color=model_color, tooltip=[alt.Tooltip("model:N", title=t("Model")),
                                        alt.Tooltip("recall:Q", format=".0%", title="Recall"),
                                        alt.Tooltip("precision:Q", format=".0%", title="Precision")])
        ui.chart(pr + rand, height=300)
        ui.note(t("Dashed line: random guessing ({b}, the purchase rate). PR-AUC is the area under each curve.",
                  b=f"{base:.1%}"))
    with c2, ui.panel("ROC", t("true-positive rate against false-positive rate")):
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=ui.BASE, strokeDash=[4, 3]).encode(
            x="x:Q", y="y:Q")
        roc = alt.Chart(roc_df).mark_line(strokeWidth=2).encode(
            x=alt.X("fpr:Q", title=t("False-positive rate"), axis=alt.Axis(format=".0%")),
            y=alt.Y("tpr:Q", title=t("True-positive rate"), axis=alt.Axis(format=".0%")),
            color=model_color, tooltip=[alt.Tooltip("model:N", title=t("Model")),
                                        alt.Tooltip("fpr:Q", format=".0%", title="FPR"),
                                        alt.Tooltip("tpr:Q", format=".0%", title="TPR")])
        ui.chart(roc + diag, height=300)
        ui.note(t("ROC-AUC {m} for the main model, {c} with PageValues.", m=f"{main['roc_auc']:.3f}",
                  c=f"{comp['roc_auc']:.3f}"))

    hist = test.assign(outcome=np.where(test["Revenue"], BOUGHT, NOT))
    bars = alt.Chart(hist).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2, stroke=ui.tc("card"), strokeWidth=1).encode(
        x=alt.X("proba:Q", bin=alt.Bin(step=0.025), title=t("Predicted purchase probability"), axis=alt.Axis(format=".0%")),
        y=alt.Y("count():Q", title=t("Test visits"), stack="zero"),
        color=alt.Color("outcome:N", scale=alt.Scale(domain=[BOUGHT, NOT], range=[ui.BOUGHT, ui.LEFT])),
        tooltip=[alt.Tooltip("outcome:N", title=t("Outcome")), alt.Tooltip("count():Q", title=t("Visits"))])
    rules = pd.DataFrame({"x": [th["unlikely_below"], th["buyer_from"]],
                          "label": [t("hesitant from {v}", v=f"{th['unlikely_below']:.0%}"),
                                    t("buyer from {v}", v=f"{th['buyer_from']:.0%}")]})
    rl = alt.Chart(rules).mark_rule(color=ui.tc("ink"), strokeDash=[5, 3], strokeWidth=1.5).encode(x="x:Q")
    tx = alt.Chart(rules).mark_text(align="left", dx=5, dy=8, fontSize=11, fontWeight=600, color=ui.tc("ink")).encode(
        x="x:Q", y=alt.value(0), text="label:N")
    ui.chart_panel(t("Score distribution"), t("test visits by predicted probability, split by what actually happened"),
                   bars + rl + tx, height=260,
                   note_text=t("The fixed thresholds split the visits into the three segments. Many buyers sit in the "
                               "hesitant band: the group where an intervention can still change the outcome."))

# --------------------------------------------------------------------------- calibration + segments
with tab_cal:
    c1, c2 = st.columns([1, 1.1], gap="medium")
    with c1, ui.panel(t("Calibration"), t("test visits in 10 equal groups by score")):
        cal = test.assign(bin=pd.qcut(test["proba"], 10, labels=False, duplicates="drop")).groupby("bin").agg(
            predicted=("proba", "mean"), actual=("Revenue", "mean"), visits=("Revenue", "size")).reset_index()
        top = float(max(cal["predicted"].max(), cal["actual"].max())) * 1.08
        diag = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(color=ui.BASE, strokeDash=[4, 3]).encode(
            x="x:Q", y="y:Q")
        enc = dict(x=alt.X("predicted:Q", title=t("Mean predicted"), axis=alt.Axis(format=".0%"),
                           scale=alt.Scale(domain=[0, top])),
                   y=alt.Y("actual:Q", title=t("Actual purchase rate"), axis=alt.Axis(format=".0%"),
                           scale=alt.Scale(domain=[0, top])))
        line = alt.Chart(cal).mark_line(color=ui.MAIN, strokeWidth=2).encode(**enc)
        dots = alt.Chart(cal).mark_point(filled=True, size=80, color=ui.MAIN, stroke=ui.tc("card"), strokeWidth=2).encode(
            **enc, tooltip=[alt.Tooltip("predicted:Q", format=".1%", title=t("Mean predicted")),
                            alt.Tooltip("actual:Q", format=".1%", title=t("Actual purchase rate")),
                            alt.Tooltip("visits:Q", title=t("Visits"))])
        ui.chart(diag + line + dots, height=300)
        ui.note(t("On the dashed diagonal, a predicted 30% means 30 of 100 such visitors buy."))
    with c2, ui.panel(t("Segments on validation and test"), t("the thresholds were checked on validation only")):
        c_split, c_seg, c_vis = t("Split"), t("Segment"), t("Visits")
        c_share, c_bought, c_pred = t("Share"), t("Actually bought"), t("Mean predicted")
        rows = []
        for split in ("val", "test"):
            for r in ev[f"{split}_segments"]:
                rows.append({c_split: t("Validation") if split == "val" else t("Test"),
                             c_seg: SEGMENTS[r["segment"]]["label"], c_vis: r["sessions"],
                             c_share: r["share"], c_bought: r["actual_purchase_rate"],
                             c_pred: r["mean_predicted"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            c_share: st.column_config.NumberColumn(format="percent"),
            c_bought: st.column_config.NumberColumn(format="percent"),
            c_pred: st.column_config.NumberColumn(format="percent")})
        checks = "".join(f'<div class="ck"><i class="{"ok" if c["ok"] else "no"}">{"✓" if c["ok"] else "✕"}</i>'
                         f'{esc(t(c["check"]))}</div>' for c in ev["threshold_checks"])
        html(checks)

    vt = pd.DataFrame(ev["test_by_visitor_type"])
    vt["visitor"] = vt["visitor_type"].map(ui.VISITOR.get)
    with ui.panel(t("By visitor type"), t("test set")):
        st.dataframe(vt[["visitor", "sessions", "actual_purchase_rate", "mean_predicted", "share_hesitant"]],
                     hide_index=True, width="stretch", column_config={
                         "visitor": t("Visitor"), "sessions": t("Visits"),
                         "actual_purchase_rate": st.column_config.NumberColumn(t("Actually bought"), format="percent"),
                         "mean_predicted": st.column_config.NumberColumn(t("Mean predicted"), format="percent"),
                         "share_hesitant": st.column_config.NumberColumn(t("Share hesitant"), format="percent")})

# --------------------------------------------------------------------------- importance
with tab_imp:
    if imp:
        fi = pd.DataFrame(imp["features"])
        k_orig, k_eng = t("Original feature"), t("Engineered feature")
        fi["kind_label"] = np.where(fi["engineered"], k_eng, k_orig)
        fi["lo"], fi["hi"] = fi["importance"] - fi["importance_std"], fi["importance"] + fi["importance_std"]
        fi["direction"] = fi["direction_rho"].map(
            lambda r: t("depends on the value") if pd.isna(r) else
            (t("higher → more likely to buy") if r > 0 else t("higher → less likely to buy")))
        order = fi.sort_values("importance", ascending=False)["feature"].tolist()
        enc_y = alt.Y("feature:N", sort=order, title=None)
        bars = alt.Chart(fi).mark_bar(cornerRadiusEnd=4, size=14).encode(
            y=enc_y, x=alt.X("importance:Q", title=t("Drop in PR-AUC")),
            color=alt.Color("kind_label:N", scale=alt.Scale(domain=[k_orig, k_eng], range=[ui.MAIN, "#00b894"])),
            tooltip=[alt.Tooltip("feature:N", title=t("Feature")),
                     alt.Tooltip("importance:Q", format=".4f", title=t("Importance")),
                     alt.Tooltip("importance_std:Q", format=".4f", title="± std"),
                     alt.Tooltip("direction:N", title=t("Effect")), alt.Tooltip("kind_label:N", title=" ")])
        err = alt.Chart(fi).mark_rule(color=ui.tc("ink2")).encode(y=enc_y, x="lo:Q", x2="hi:Q")
        ui.chart_panel(t("Permutation importance"),
                       t("drop in validation PR-AUC when a feature is shuffled · {n} repeats", n=imp["n_repeats"]),
                       bars + err, height=440,
                       note_text=t("Thin lines show ± one standard deviation over the repeats. Bars near zero, or "
                                   "crossing it, add nothing measurable on validation."))
    if feat_a:
        d = feat_a["draft"]
        ui.section(t("What the top features mean"), t("Feature Analyst agent"))
        html(f'<div style="margin-bottom:.6rem">{ui.source_chip(feat_a)}</div>')
        if is_he():
            ui.note(AGENT_NOTE)
        with st.container(key="agent_text"):
            st.markdown(d["summary"])
            cols = st.columns(len(d["top_features"][:5]) or 1, gap="small")
            for col, f in zip(cols, d["top_features"][:5]):
                with col:
                    html(f"""<div class="ins" dir="ltr" style="text-align:left"><div class="n">{esc(f['feature'])}</div>
<p style="margin-top:.4rem">{esc(f['what_it_measures'])}</p><div class="do"><b>Effect:</b> {esc(f['effect'])}</div>
<p style="margin-top:.6rem">{esc(f['business_meaning'])}</p></div>""")

# --------------------------------------------------------------------------- selection
with tab_sel:
    ui.section(t("Algorithm selection"),
               t("on validation · selection metric: {m}", m=ev["selection_metric"].replace("_", "-").upper()))
    sel = pd.DataFrame(ev["selection"]).T.reset_index().rename(columns={"index": "algorithm"})
    sel["algorithm"] = sel["algorithm"].str.replace("_", " ").str.capitalize()
    sel["chosen"] = sel["algorithm"].str.lower() == ev["selected_algorithm"].replace("_", " ")
    st.dataframe(sel, hide_index=True, width="stretch", column_config={
        "algorithm": t("Algorithm"), "chosen": st.column_config.CheckboxColumn(t("Selected")),
        **{k: st.column_config.NumberColumn(k.upper().replace("_", "-"), format="%.3f") for k in sel.columns
           if k not in ("algorithm", "chosen")}})
    ui.section(t("Test set · main vs comparison"), t("scored once, after selection"))
    tt = pd.DataFrame(tm).T.reset_index().rename(columns={"index": "model"})
    tt["model"] = tt["model"].map({"main": MAIN_NAME, "comparison": COMP_NAME})
    st.dataframe(tt, hide_index=True, width="stretch", column_config={
        "model": t("Model"), **{k: st.column_config.NumberColumn(k.upper().replace("_", "-"), format="%.3f")
                                for k in tt.columns if k != "model"}})
    ui.note(t("Metrics at 0.5 are shown for reference only. The app does not use 0.5 as a cut-off; the decision uses "
              "the fixed segments."))
    if interp:
        d = interp["draft"]
        ui.section(t("Interpretation"), t("Model Evaluator agent · the recommendation itself is fixed by a code rule"))
        rec = d["recommendation"] == "keep_main_model"
        html(f'<div style="margin-bottom:.6rem">{ui.source_chip(interp)} '
             f'{ui.chip(t("✓ Keep the main model") if rec else t("Investigate"), "good" if rec else "bad")}</div>')
        if is_he():
            ui.note(AGENT_NOTE)
        html(f'<div class="card" dir="ltr" style="text-align:left"><b>{esc(d["headline"])}</b><br><br>'
             f'{esc(d["why_this_algorithm"])}<br><br>'
             f'<b>PageValues.</b> {esc(d["pagevalues_tradeoff"])}<br><br><b>For the store.</b> '
             f'{esc(d.get("meaning_for_the_store", ""))}</div>')
        if d.get("next_steps"):
            with st.expander(t("Next steps the agent suggests")):
                html('<div dir="ltr" style="text-align:left">'
                     + "".join(f"<p>• {esc(s)}</p>" for s in d["next_steps"]) + "</div>")

# --------------------------------------------------------------------------- model card
with tab_card:
    card = ui.read_text("scientist_dir", "model_card.md")
    mc = ui.read_json("scientist_dir", "model_card.json")
    if card:
        html(f'<div style="margin-bottom:.6rem">{ui.source_chip(mc)}</div>')
        if is_he():
            ui.note(t("The model card is written in English, the language of the project's documentation."))
        st.download_button("⬇  model_card.md", card.encode("utf-8"), "model_card.md", "text/markdown")
        with st.container(border=True, key="model_card"):
            st.markdown(card)
    else:
        st.info(t("model_card.md not found. Run `python -m src.flow`."))
