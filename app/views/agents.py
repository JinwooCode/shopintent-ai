"""Agents & pipeline: the Flow's last run, every gate, and the outputs of all seven agents."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import ui
from app.i18n import is_he, t
from app.ui import esc, html

# Each agent: crew, icon, role, input, output files, the gate that checks it, the json with its metadata
AGENTS = [
    {"crew": "Data Analyst", "name": "Data Validator", "icon": "🧪", "key": "analyst_dir", "meta": "data_quality_report.json",
     "md": "data_quality.md", "input": "data_quality.json", "gate": "validator_gate",
     "checks": "Verdict must equal the tools' verdict, one explanation per cleaning action, every number traced."},
    {"crew": "Data Analyst", "name": "Contract Author", "icon": "📜", "key": "analyst_dir", "meta": "contract_docs.json",
     "md": "dataset_contract.md", "input": "dataset_contract.json", "gate": "contract_gate",
     "checks": "Machine-checked part of the contract unchanged; every column documented; PageValues and target described right."},
    {"crew": "Data Analyst", "name": "Insights Analyst", "icon": "💡", "key": "analyst_dir", "meta": "insights.json",
     "md": "insights.md", "input": "eda_stats.json", "gate": "insights_gate",
     "checks": "Every number traced to the EDA facts; PageValues kept out; invented numbers rejected."},
    {"crew": "Data Scientist", "name": "Feature Analyst", "icon": "🧭", "key": "scientist_dir", "meta": "features_analysis.json",
     "md": "features.md", "input": "feature_importance.json", "gate": "feature_gate",
     "checks": "Importance reproducible; top-5 order, engineered verdicts and directions match the code."},
    {"crew": "Data Scientist", "name": "Model Evaluator", "icon": "⚖️", "key": "scientist_dir",
     "meta": "evaluation_interpretation.json", "md": "evaluation_interpretation.md", "input": "evaluation.json",
     "gate": "evaluator_gate",
     "checks": "Recommendation fixed by a code rule; never claims the thresholds were tuned; numbers traced."},
    {"crew": "Data Scientist", "name": "Model Card", "icon": "🪪", "key": "scientist_dir", "meta": "model_card.json",
     "md": "model_card.md", "input": "evaluation.json", "gate": "model_card_gate",
     "checks": "All brief sections present; quotes the main model's PR-AUC, never the PageValues one."},
    {"crew": "In the app", "name": "Intervention", "icon": "✍️", "key": "agents_dir", "meta": "intervention_samples.json",
     "md": None, "input": "visit + rule decision", "gate": "intervention_gate",
     "checks": "Acts only after the rule; refuses buyer/unlikely visits; discount and code fixed by config."},
]
CREW_TITLE = {"Data Analyst": "Data Analyst crew", "Data Scientist": "Data Scientist crew", "In the app": "In the app"}

run = ui.flow_run()
steps = {s["name"]: s for s in run["steps"]} if run else {}

ui.page_header(t("Pipeline · CrewAI Flow"), t("Agents & pipeline"),
               t("Python tools do all the computing. Each agent explains or writes, and has a contract, a validation "
                 "gate and a fallback. No agent can change the model, the thresholds or the rule."))
# The agents write in English: their documents are shown as written, left to right
html("""<style>[class*="st-key-agent_doc"], [class*="st-key-gate_log"] {direction: ltr; text-align: left;}</style>""")

# --------------------------------------------------------------------------- run summary
metas = {a["name"]: ui.read_json(a["key"], a["meta"]) for a in AGENTS}


def source_of(a: dict) -> str | None:
    m = metas[a["name"]]
    if isinstance(m, list):  # intervention samples: one entry per message
        return "agent" if m and all(x.get("source") == "agent" for x in m) else ("fallback" if m else None)
    return m.get("source") if m else None


n_llm = sum(source_of(a) == "agent" for a in AGENTS)
gates = [s for s in steps.values() if s["name"].endswith("_gate")]
status = {"success": "Success", "failed": "Failed"}
ui.kpis([
    {"label": t("Last run"), "value": t(status.get(run["status"], run["status"].capitalize())) if run else "—",
     "sub": (run["started_at"].replace("T", " ")[:16] + " UTC"
             + (" · " + t("recorded run") if run.get("_snapshot") else "")) if run else t("no run found"),
     "tone": ("good" if run and run["status"] == "success" else "bad") if run else ""},
    {"label": t("Steps"), "value": f"{sum(s['ok'] for s in steps.values())}/{len(steps)}" if run else "—",
     "sub": t("{n} s in total", n=f"{sum(s['seconds'] for s in steps.values()):.1f}") if run else ""},
    {"label": t("Gates passed"), "value": f"{sum(g['ok'] for g in gates)}/{len(gates)}" if run else "—",
     "sub": t("each blocks the next stage on failure"), "tone": "good" if run else ""},
    {"label": t("Agents"), "value": "7", "sub": t("3 analyst · 3 scientist · 1 in the app"), "tone": "brand"},
    {"label": t("Written by the LLM"), "value": f"{n_llm}/7", "sub": t("the rest use their checked fallback")},
])

# --------------------------------------------------------------------------- flow strip
# Lanes of the Flow: (step name, kind, label). kind: tool | agent | gate | end. Gate labels are code names.
LANES = [
    ("Data Analyst crew", [("analyst_stage", "tool", "Clean + contract"), ("validator_stage", "agent", "Data Validator"),
                           ("validator_gate", "gate", "data_ok"), ("contract_stage", "agent", "Contract Author"),
                           ("contract_gate", "gate", "contract_ok"), ("insights_stage", "agent", "Insights Analyst"),
                           ("insights_gate", "gate", "insights_ok"), ("handoff_gate", "gate", "handoff_ok")]),
    ("Data Scientist crew", [("scientist_stage", "tool", "Train + evaluate"), ("feature_stage", "agent", "Feature Analyst"),
                             ("feature_gate", "gate", "features_ok"), ("evaluator_stage", "agent", "Model Evaluator"),
                             ("evaluator_gate", "gate", "eval_ok"), ("model_card_stage", "agent", "Model Card"),
                             ("model_card_gate", "gate", "card_ok"), ("app_gate", "gate", "ready")]),
    ("App", [("intervention_stage", "agent", "Intervention"), ("intervention_gate", "gate", "agent_ok"),
             ("finish", "end", "Ready to serve")]),
]


def pipeline_svg() -> str:
    W, row_h, x0, top = 1000, 92, 150, 18
    widths = {"tool": 126, "agent": 124, "gate": 34, "end": 118}
    gap = 16
    out, prev_end = [], None
    for li, (lane, items) in enumerate(LANES):
        cy = top + li * row_h + 30
        out.append(f'<text x="0" y="{cy + 4}" class="ln">{t(lane).upper()}</text>')
        out.append(f'<line x1="0" y1="{cy + 40}" x2="{W}" y2="{cy + 40}" class="sep"/>' if li < len(LANES) - 1 else "")
        x = x0
        for k, (name, kind, label) in enumerate(items):
            s = steps.get(name)
            state = "fail" if s and not s["ok"] else "ok" if (s or (name == "finish" and run and run["status"] == "success")) else "na"
            w = widths[kind]
            if k == 0 and prev_end is not None:   # elbow connector from the previous lane
                px, py = prev_end
                mid = cy - row_h / 2 + 6
                out.append(f'<path d="M{px},{py} V{mid} H{x - 8} V{cy - 6}" class="ar" marker-end="url(#tip)"/>')
            elif k > 0:
                out.append(f'<line x1="{x - gap + 2}" y1="{cy}" x2="{x - 3}" y2="{cy}" class="ar" marker-end="url(#tip)"/>')
            word = t("passed") if state == "ok" else t("FAILED") if state == "fail" else t("not run")
            tip = f"{name}: {word}"
            if s:
                tip += f' · {s["seconds"]:.2f}s · ' + " | ".join(s["details"])[:400]
            if kind == "gate":
                cx = x + w / 2
                # two gates in a row: put the second label above the diamond so the labels never collide
                label_y = cy - 22 if k > 0 and items[k - 1][1] == "gate" else cy + 30
                out.append(f'<g class="gt {state}"><title>{esc(tip)}</title><path d="M{cx},{cy - 15} L{cx + 15},{cy} '
                           f'L{cx},{cy + 15} L{cx - 15},{cy} Z"/><text x="{cx}" y="{cy + 4}" class="gi">'
                           f'{"✓" if state == "ok" else "✕" if state == "fail" else "·"}</text>'
                           f'<text x="{cx}" y="{label_y}" class="gl">{label}</text></g>')
            else:
                icon = {"tool": "⚙", "agent": "✦", "end": "★"}[kind]
                out.append(f'<g class="nd {kind} {state}"><title>{esc(tip)}</title><rect x="{x}" y="{cy - 17}" width="{w}" '
                           f'height="34" rx="9"/><text x="{x + 12}" y="{cy + 4}" class="ni">{icon}</text>'
                           f'<text x="{x + 26}" y="{cy + 4}" class="nl">{esc(t(label))}</text></g>')
            x += w + gap
        prev_end = (x - gap - widths[items[-1][1]] / 2, cy + 16)
    h = top + len(LANES) * row_h - 18
    return (f'<div class="pipe"><svg viewBox="0 0 {W} {h}" width="100%"><defs><marker id="tip" viewBox="0 0 10 10" refX="8" '
            f'refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="#94A3B8"/></marker></defs>{"".join(out)}</svg></div>')


with ui.panel(t("The Flow"), t("hover any step for its timing and what the gate checked · a failed gate stops the run"),
              ui.chip("⚙ " + t("tool"), "") + ui.chip("✦ " + t("agent"), "brand") + ui.chip("◆ " + t("gate"), "good")):
    html(pipeline_svg())
    if not run:
        st.info(t("No Flow run recorded yet. Run `python -m src.flow` to record one; the agent outputs below come from "
                  "the committed artifacts."))
    elif run.get("_snapshot"):
        st.caption(t("Showing the last successful Flow run, recorded when the artifacts below were produced "
                     "(`artifacts/flow_last_run.json`). Run `python -m src.flow` locally for a fresh run."))

# --------------------------------------------------------------------------- agent cards
ui.section(t("The agents"), t("input → output · what the gate checks · where the text came from"))
for crew in ("Data Analyst", "Data Scientist", "In the app"):
    crew_agents = [a for a in AGENTS if a["crew"] == crew]
    html(f'<div style="font-size:.78rem;font-weight:700;color:var(--muted);letter-spacing:.08em;text-transform:uppercase;'
         f'margin:.6rem 0 .4rem">{t(CREW_TITLE[crew])}</div>')
    cols = st.columns(3, gap="medium")
    for col, a in zip(cols, crew_agents):
        g = steps.get(a["gate"])
        src = source_of(a)
        m = metas[a["name"]]
        model_name = (m[0].get("model") if isinstance(m, list) and m else (m or {}).get("model", "")) if m else ""
        out = a["md"] or a["meta"]
        gate_chip = ui.chip("◆ " + t("gate passed"), "good") if g and g["ok"] else \
            ui.chip("◆ " + t("gate failed"), "bad") if g else ui.chip("◆ " + t("gate: no local run"), "")
        src_chip = ui.chip(f"LLM · {esc(model_name)}", "brand") if src == "agent" else \
            ui.chip(t("fallback"), "warn") if src else ui.chip(t("not generated"), "bad")
        reused = ui.chip(t("reused"), "") if isinstance(m, dict) and m.get("reused") else ""
        with col:
            html(f"""<div class="agent"><div class="top"><div class="av">{a['icon']}</div>
<div><b>{t(a['name'])}</b><small>{t(CREW_TITLE[a['crew']])}</small></div></div>
<div class="io"><div>{t("in")}&nbsp; <code>{esc(a['input'] if a['input'].endswith('.json') else t(a['input']))}</code></div><div>{t("out")} <code>{esc(out)}</code></div></div>
<div class="gate">{esc(t(a['checks']))}</div>
<div class="chips">{gate_chip}{src_chip}{reused}</div></div>""")

# --------------------------------------------------------------------------- outputs
ui.section(t("Agent outputs"), t("exactly what each agent wrote, after the gate"))
if is_he():
    ui.note(t("The agents write in English, the language of the project's documentation; their text is shown exactly "
              "as written."))
tabs = st.tabs([f"{a['icon']} {t(a['name'])}" for a in AGENTS])
for tab, a in zip(tabs, AGENTS):
    with tab:
        g = steps.get(a["gate"])
        if g:
            word = t("passed") if g["ok"] else t("FAILED")
            with st.expander(t("Gate `{g}` · {w} · {s} s", g=a["gate"], w=word, s=f"{g['seconds']:.2f}"), expanded=False):
                checks = "".join(f'<div class="ck"><i class="{"ok" if g["ok"] else "no"}">{"✓" if g["ok"] else "✕"}</i>'
                                 f'{esc(d)}</div>' for d in g["details"])
                with st.container(key=f"gate_log_{a['gate']}"):
                    html(f'<div dir="ltr" style="text-align:left">{checks}</div>')
        if a["md"]:
            text = ui.read_text(a["key"], a["md"])
            if text:
                c1, c2 = st.columns([4, 1])
                c1.caption(f"artifacts/{'analyst' if a['key'] == 'analyst_dir' else 'scientist'}/{a['md']}")
                c2.download_button("⬇  " + t("Download"), text.encode("utf-8"), a["md"], "text/markdown",
                                   key=f"dl_{a['md']}", width="stretch")
                with st.container(border=True, key=f"agent_doc_{a['gate']}"):
                    st.markdown(text)
            else:
                st.info(t("{f} not found. Run `python -m src.flow`.", f=a["md"]))
        else:
            samples = metas[a["name"]] or []
            st.caption(t("The Flow runs the agent on the first coupon visit and the first chat visit of the test set. "
                         "Try it on any visit in the Visit simulation."))
            cols = st.columns(max(len(samples), 1), gap="medium")
            for col, m in zip(cols, samples):
                accent = "#B45309" if m["intervention"] == "coupon" else "#4338CA"
                code = (f'<div class="code">{esc(m["coupon_code"])}<small>{m["discount_pct"]}% off · valid '
                        f'{m["valid_hours"]} h</small></div>' if m.get("coupon_code") else "")
                src = (f'<span class="src ok" dir="auto">{t("Agent · {model} · {s}s", model=esc(m["model"]), s=f"{m["seconds"]:.1f}")}</span>'
                       if m["source"] == "agent" else f'<span class="src fb" dir="auto">{t("Fallback template")}</span>')
                with col:
                    html(f"""<div class="msg" dir="ltr" style="--a:{accent}">
<div class="msg-top">{'🎟️' if m['intervention'] == 'coupon' else '💬'} {src}
<span class="chip" dir="auto">{t("test visit #{n}", n=m['session_id'])}</span></div>
<h4>{esc(m['headline'])}</h4><p>{esc(m['message'])}</p>{code}<span class="cta">{esc(m['cta'])}</span></div>""")

# --------------------------------------------------------------------------- full log
if run:
    ui.section(t("Run log"), t("every step with its timing and details"))
    c_step, c_ok, c_sec, c_det = t("Step"), t("Passed"), t("Seconds"), t("Details")
    log = pd.DataFrame([{c_step: s["name"], c_ok: s["ok"], c_sec: s["seconds"],
                         c_det: " · ".join(s["details"])} for s in run["steps"]])
    st.dataframe(log, hide_index=True, width="stretch",
                 column_config={c_ok: st.column_config.CheckboxColumn(),
                                c_sec: st.column_config.NumberColumn(format="%.2f"),
                                c_det: st.column_config.TextColumn(width="large")})
