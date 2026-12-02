"""Settings: every rule the app runs on, read straight from config.yaml and shown read-only.

The page cannot change anything. Thresholds, intervention rules, the coupon terms and the PageValues exclusion
are locked by policy: they were fixed in advance and the thresholds were validated on the validation split only.
Changing any of them means a pull request (and, for the flow, the thresholds or the agent's permissions, the
supervisor's approval), never a click in the app.
"""
from __future__ import annotations

import hashlib

import streamlit as st

from app import ui
from app.llm_quota import remaining
from app.ui import ACTION_LABEL, SEGMENTS, esc, html
from src.tools.decision import intervention

cfg = ui.config()
th = cfg["thresholds"]
ev = ui.read_json("scientist_dir", "evaluation.json") or {}
meta = ui.read_json("scientist_dir", "model_meta.json") or {}
cfg_path = ui.ROOT / "src" / "config.yaml"
cfg_bytes = cfg_path.read_bytes()
fingerprint = hashlib.sha256(cfg_bytes).hexdigest()[:12]

LOCK = '<span class="cfg-b lock">🔒 Locked by policy</span>'
CONF = '<span class="cfg-b conf">⚙ Set in config</span>'
LIVE = '<span class="cfg-b live">● Live value</span>'

html("""<style>
.cfg-banner{display:flex;gap:16px;align-items:center;padding:16px 20px;border-radius:14px;margin-bottom:14px;
  background:linear-gradient(90deg,#EEF2FF,#F5F3FF);border:1px solid #C7D2FE}
.cfg-banner .ic{font-size:26px}.cfg-banner b{color:#1E1B4B;font-size:15px}
.cfg-banner p{margin:2px 0 0;color:#4338CA;font-size:13px;line-height:1.5}
.cfg-banner code{background:#fff;border:1px solid #C7D2FE;border-radius:6px;padding:1px 6px;font-size:12px;color:#3730A3}
.cfg-rows{display:flex;flex-direction:column}
.cfg-row{display:grid;grid-template-columns:minmax(180px,1.1fr) minmax(160px,.9fr) 150px;gap:16px;align-items:center;
  padding:12px 2px;border-top:1px solid #F1F3F8}
.cfg-row:first-child{border-top:none}
.cfg-n{font-size:13.5px;color:#111827;font-weight:650;line-height:1.35}
.cfg-d{margin-top:3px;font-size:12px;color:#6B7280;line-height:1.45}
.cfg-mx td,.cfg-mx th{border-left:none!important;border-right:none!important;border-top:none!important;background:transparent!important}
.cfg-mx{border:none!important}
.cfg-v{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;color:#111827;background:#F8FAFC;
  border:1px solid #E5E7EB;border-radius:8px;padding:6px 10px;justify-self:start}
.cfg-b{justify-self:end;font-size:11px;font-weight:650;padding:4px 9px;border-radius:99px;white-space:nowrap}
.cfg-b.lock{background:#FEF3C7;color:#92400E}.cfg-b.conf{background:#EEF2FF;color:#4338CA}
.cfg-b.live{background:#D1FAE5;color:#065F46}
.cfg-mx{width:100%;border-collapse:separate;border-spacing:0;font-size:13px}
.cfg-mx th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#6B7280;font-weight:650;text-align:left;
  padding:8px 10px;border-bottom:1px solid #EEF0F6}
.cfg-mx td{padding:10px;border-bottom:1px solid #F1F3F8}
.cfg-mx td.s{font-weight:650;color:#111827}.cfg-mx td.s small{display:block;font-weight:400;color:#6B7280;font-size:11.5px}
.cfg-a{display:inline-block;padding:4px 10px;border-radius:99px;font-weight:600;font-size:12px;
  color:var(--c);background:color-mix(in srgb,var(--c) 12%,#fff)}
.cfg-scale{position:relative;height:34px;margin:6px 0 26px;border-radius:10px;overflow:hidden;display:flex}
.cfg-scale div{display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:650;color:#fff}
.cfg-ticks{position:relative;height:0}
.cfg-ticks span{position:absolute;top:-22px;transform:translateX(-50%);font-size:11px;color:#6B7280;font-weight:600}
.cfg-ok{display:flex;gap:10px;align-items:flex-start;padding:7px 0;font-size:13px;color:#111827}
.cfg-ok i{font-style:normal;width:20px;height:20px;border-radius:99px;display:inline-flex;align-items:center;
  justify-content:center;font-size:11px;flex:none}
.cfg-ok i.y{background:#D1FAE5;color:#065F46}.cfg-ok i.n{background:#FEE2E2;color:#991B1B}
.cfg-tpl{border:1px solid #EEF0F6;border-radius:12px;padding:14px 16px;background:#FCFCFE}
.cfg-tpl small{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#6B7280;font-weight:650}
.cfg-tpl .h{margin:6px 0 4px;font-size:14px;font-weight:700;color:#111827}
.cfg-tpl .m{margin:0 0 10px;font-size:13px;color:#374151;line-height:1.5}
.cfg-tpl span{display:inline-block;background:#111827;color:#fff;border-radius:8px;padding:5px 12px;font-size:12px;font-weight:600}
.cfg-who{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}
.cfg-who div{border:1px solid #EEF0F6;border-radius:12px;padding:14px 16px;border-top:3px solid var(--c)}
.cfg-who b{font-size:13.5px;color:#111827}.cfg-who p{margin:6px 0 0;font-size:12.5px;color:#4B5563;line-height:1.5}
</style>""")


def rows(items: list[tuple[str, str, str, str]]) -> None:
    """items: (setting, what it means, value, badge html)."""
    out = "".join(f'<div class="cfg-row"><div><div class="cfg-n">{esc(name)}</div><div class="cfg-d">{desc}</div></div>'
                  f'<div class="cfg-v">{esc(value)}</div>{badge}</div>' for name, desc, value, badge in items)
    html(f'<div class="cfg-rows">{out}</div>')


# --------------------------------------------------------------------------- header
ui.page_header("Pipeline · configuration", "Settings",
               "Every rule the app runs on, read directly from the configuration file. Nothing on this page can be "
               "edited here: the decision policy was fixed in advance, and changes go through a reviewed pull request.")

html(f"""<div class="cfg-banner"><div class="ic">🔒</div><div><b>Read-only by design</b>
<p>The thresholds, intervention rules and coupon terms are policy, not preferences. They live in <code>src/config.yaml</code>,
and the thresholds were validated on the validation split only. Configuration fingerprint <code>{fingerprint}</code>.</p></div></div>""")

c1, c2 = st.columns([4, 1], vertical_alignment="center")
c1.caption("🔒 Locked by policy: may change only with the supervisor's approval. ⚙ Set in config: an operational "
           "setting, changed through a pull request. ● Live value: measured right now.")
c2.download_button("⬇  config.yaml", cfg_bytes, "config.yaml", "text/yaml", width="stretch")

tab_policy, tab_model, tab_agent, tab_usage, tab_change = st.tabs(
    ["Decision policy", "Model", "Intervention agent", "Usage & cost", "Change control"])

# --------------------------------------------------------------------------- decision policy
with tab_policy:
    lo, hi = th["unlikely_below"], th["buyer_from"]
    with ui.panel("Purchase probability segments", "how a probability becomes a segment"):
        html(f"""<div class="cfg-scale">
<div style="width:{lo:.0%};background:{SEGMENTS['unlikely']['color']}">Unlikely</div>
<div style="width:{hi - lo:.0%};background:{SEGMENTS['hesitant']['color']}">Hesitant</div>
<div style="width:{1 - hi:.0%};background:{SEGMENTS['buyer']['color']}">Likely buyer</div></div>
<div class="cfg-ticks"><span style="left:0%;transform:none">0%</span><span style="left:{lo:.0%}">{lo:.0%}</span>
<span style="left:{hi:.0%}">{hi:.0%}</span><span style="left:100%;transform:translateX(-100%)">100%</span></div>""")
        rows([
            ("Likely buyer from", "A visit at or above this probability is treated as a likely buyer.",
             f"p ≥ {hi:.2f}", LOCK),
            ("Unlikely below", "A visit below this probability is treated as unlikely to buy.", f"p < {lo:.2f}", LOCK),
            ("Hesitant", "Everything in between: the only segment where an intervention can pay off.",
             f"{lo:.2f} ≤ p < {hi:.2f}", LOCK),
        ])

    with ui.panel("Intervention rules", "what the rule does for each segment and visitor type"):
        vtypes = list(ui.VISITOR)
        head = "".join(f"<th>{ui.VISITOR[v]} visitor</th>" for v in vtypes)
        body = ""
        for seg in ("buyer", "hesitant", "unlikely"):
            cells = ""
            for v in vtypes:
                act = intervention(seg, v, cfg["interventions"])
                color = ui.ACTION_COLOR[act] if act != "none" else "#64748B"
                cells += f'<td><span class="cfg-a" style="--c:{color}">{ACTION_LABEL[act]}</span></td>'
            body += (f'<tr><td class="s">{SEGMENTS[seg]["label"]}<small>{esc(SEGMENTS[seg]["meaning"])}</small></td>'
                     f'{cells}</tr>')
        html(f'<table class="cfg-mx"><tr><th>Segment</th>{head}</tr>{body}</table>')
        ui.note("Each cell is computed by the same function the pipeline uses, so this table cannot drift from "
                "the real behavior. 🔒 Locked by policy.")

    if ev.get("threshold_checks") or ev.get("val_segments"):
        with ui.panel("How the thresholds were validated", "validation split only · the test split was not used"):
            a, b = st.columns([1, 1.3], gap="large")
            with a:
                html("".join(f'<div class="cfg-ok"><i class="{"y" if c["ok"] else "n"}">{"✓" if c["ok"] else "✕"}</i>'
                             f'{esc(c["check"])}</div>' for c in ev.get("threshold_checks", [])))
            with b:
                vs = ev.get("val_segments", [])
                if vs:
                    trs = "".join(
                        f'<tr><td class="s">{SEGMENTS[s["segment"]]["label"]}</td><td>{s["sessions"]:,}</td>'
                        f'<td>{s["share"]:.0%}</td><td>{s["mean_predicted"]:.1%}</td>'
                        f'<td><b>{s["actual_purchase_rate"]:.1%}</b></td></tr>' for s in vs)
                    html('<table class="cfg-mx"><tr><th>Segment</th><th>Visits</th><th>Share</th>'
                         f'<th>Predicted</th><th>Actually bought</th></tr>{trs}</table>')

# --------------------------------------------------------------------------- model
with tab_model:
    mm, cm = cfg["models"]["main"], cfg["models"]["comparison"]
    main_meta = meta.get("main_model", {})
    with ui.panel("Main model", "the model every page of the app uses"):
        rows([
            ("Model", "The model that scores every visit in the app.", mm["name"], CONF),
            ("Algorithm", "Chosen on validation PR-AUC.", main_meta.get("algorithm", ev.get("selected_algorithm", "—")),
             CONF),
            ("Excluded features", "PageValues is recorded too close to checkout, so it gives the answer away. "
             "The main model never sees it.", ", ".join(mm["drop_features"]) or "none", LOCK),
            ("Features used", "Behavior, time on site, month, visitor type and technical fields.",
             f"{len(main_meta.get('numeric_features', [])) + len(main_meta.get('categorical_features', []))} features",
             CONF),
            ("Comparison model", "With PageValues. Shown only in the evaluation, never used for a decision.",
             cm["name"], LOCK),
        ])
    with ui.panel("Data and reproducibility", "how the data were split"):
        sp = cfg["split"]
        rows([
            ("Target", "What the model predicts: did the visit end in a purchase.", cfg["target"], CONF),
            ("Random seed", "The same seed gives the same split and the same model.", str(cfg["seed"]), CONF),
            ("Split", "Train / validation / test, stratified so each keeps the same purchase rate.",
             f"{1 - sp['test_size'] - sp['val_size']:.0%} / {sp['val_size']:.0%} / {sp['test_size']:.0%}", CONF),
            ("Raw data", "The UCI Online Shoppers Purchasing Intention dataset.", cfg["paths"]["raw_data"], CONF),
        ])

# --------------------------------------------------------------------------- intervention agent
with tab_agent:
    ia = cfg["intervention_agent"]
    cp, lim, llm = ia["coupon"], ia["limits"], cfg["llm"]
    with ui.panel("What the agent may do", "it writes the wording after the rule has decided, nothing more"):
        rows([
            ("Agent enabled", "When off, every visit gets the fallback template.", "on" if ia["enabled"] else "off",
             CONF),
            ("Runs after", "The model scores, the rule decides, and only then does the agent write.",
             "coupon / chat decisions only", LOCK),
            ("Coupon discount", "Fixed here. The agent may not change it, and the gate checks it.",
             f"{cp['discount_pct']}%", LOCK),
            ("Coupon code prefix", "Every code starts with this prefix.", cp["code_prefix"], LOCK),
            ("Coupon valid for", "How long a coupon stays valid.", f"{cp['valid_hours']} hours", LOCK),
        ])
    with ui.panel("Language model", "used only to write the message"):
        rows([
            ("Provider · model", "Small and inexpensive; structured output works reliably.",
             f"{llm['provider']} · {llm['model']}", CONF),
            ("Temperature", "How varied the wording is. The decision itself is never random.",
             str(llm["temperature"]), CONF),
            ("Timeout", "After this, the fallback template is used.", f"{llm['timeout_seconds']} s", CONF),
        ])
    with ui.panel("Validation gate limits", "a message longer than these fails the gate"):
        rows([
            ("Headline", "Maximum characters.", str(lim["headline_max_chars"]), CONF),
            ("Message", "Maximum characters.", str(lim["message_max_chars"]), CONF),
            ("Button text", "Maximum characters.", str(lim["cta_max_chars"]), CONF),
        ])
    with ui.panel("Fallback templates", "what a visitor sees when the agent fails or a usage cap is reached"):
        fill = {"discount": cp["discount_pct"], "code": f"{cp['code_prefix']}-XXXX", "hours": cp["valid_hours"],
                "store": ia["store_name"]}
        cols = st.columns(2, gap="medium")
        for col, kind in zip(cols, ("coupon", "chat")):
            t = ia["fallback"][kind]
            with col:
                html(f'<div class="cfg-tpl"><small>{ACTION_LABEL[kind]}</small><div class="h">{esc(t["headline"])}</div>'
                     f'<div class="m">{esc(t["message"].format(**fill))}</div><span>{esc(t["cta"])}</span></div>')
        ui.note("The coupon code is shown here with a placeholder suffix.")

# --------------------------------------------------------------------------- usage
with tab_usage:
    app_cfg = cfg.get("app", {})
    with ui.panel("AI usage caps", "protect the API credit on the public app · cost only, the decision is unaffected"):
        rows([
            ("Per browser session", "AI-written messages one visitor can request.",
             f"{app_cfg.get('llm_per_session', 5)} messages", CONF),
            ("Per day, whole app", "Shared by all visitors. Resets at midnight UTC.",
             f"{app_cfg.get('llm_per_day', 100)} messages", CONF),
            ("Left in this session", "After the cap, visitors see the fallback template.",
             f"{remaining(cfg)} messages", LIVE),
        ])
    with ui.panel("Pages that never call the AI", "free to use as much as you like"):
        ui.note("Overview, Store floor, Session explorer, Customer insights, Model performance, Agents & pipeline, "
                "Data & contract and Settings only read files the pipeline wrote. Only the “Write the message” button "
                "in the Visit simulation calls the language model.")

# --------------------------------------------------------------------------- change control
with tab_change:
    with ui.panel("Who may change what", "every change is a pull request; some also need approval"):
        html(f"""<div class="cfg-who">
<div style="--c:#D97706"><b>🔒 Needs the supervisor's approval</b><p>The flow of the pipeline, the thresholds, the
intervention rules, and what the agent is allowed to do (including the coupon terms).</p></div>
<div style="--c:#5B4CF0"><b>⚙ Pull request</b><p>Operational settings: the language model, temperature, timeout,
message limits, fallback wording and usage caps.</p></div>
<div style="--c:#059669"><b>✓ No change to the rules</b><p>New pages and views that only read what the pipeline wrote,
like this one.</p></div></div>""")
    with ui.panel("This configuration", "use the fingerprint to confirm two copies are identical"):
        rows([
            ("File", "The single source of every setting on this page.", "src/config.yaml", CONF),
            ("Fingerprint", "First 12 characters of the file's SHA-256 hash.", fingerprint, LIVE),
            ("Size", "Bytes on disk.", f"{len(cfg_bytes):,} bytes", LIVE),
        ])
