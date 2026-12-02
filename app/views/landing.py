"""Landing page: what ShopIntent AI is, shown like a product site, with a live preview of the dashboard.

Every number on this page is read from the artifacts, and the preview uses a real test visit and the
message the intervention agent actually wrote for it."""
from __future__ import annotations

import streamlit as st

from app import ui
from app.i18n import href, is_dark, is_he, switch_href, t
from app.ui import ACTION_COLOR, ACTION_LABEL, SEG_ORDER, SEGMENTS, esc, html

ui.require_artifacts()
cfg = ui.config()
test = ui.scored_test()
ev = ui.read_json("scientist_dir", "evaluation.json") or {}
stats = ui.read_json("analyst_dir", "eda_stats.json") or {}
samples = ui.read_json("agents_dir", "intervention_samples.json") or []
run = ui.flow_run()
try:  # the address the visitor actually used: the public domain when deployed, localhost when run locally
    from urllib.parse import urlparse
    app_host = urlparse(st.context.url).netloc or "localhost:8501"
except Exception:
    app_host = "localhost:8501"
main_m = ev.get("test_metrics", {}).get("main", {})
comp_m = ev.get("test_metrics", {}).get("comparison", {})
base = ev.get("baseline_purchase_rate", float(test["Revenue"].mean()))
th = cfg["thresholds"]
sessions = stats.get("dataset", {}).get("sessions", 12330)

# A real visit for the hero preview: the coupon visit the agent wrote for in the last Flow run
coupon = next((m for m in samples if m.get("intervention") == "coupon"), None)
vid = coupon["session_id"] if coupon and coupon["session_id"] in test.index else int(
    test.index[(test["action"] == "coupon")][0])
v = test.loc[vid]
seg = SEGMENTS[v["segment"]]
flagged = test["segment"] != "unlikely"
reach = test.loc[flagged, "Revenue"].sum() / max(test["Revenue"].sum(), 1)
n_act = int((test["action"] != "none").sum())

# --------------------------------------------------------------------------- page-only CSS
html("""
<style>
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
header[data-testid="stHeader"] {display: none !important;}
.stApp {background: var(--bg);}
.stMainBlockContainer, .block-container {max-width: 100% !important; padding: 0 !important;}
.stMain {padding: 0 !important;}
div[data-testid="stVerticalBlock"] {gap: 0 !important;}
.lp {font-family: 'Inter', sans-serif; color: var(--ink); overflow: hidden;}
.lp a {text-decoration: none !important;}
.lp-w {max-width: 1180px; margin: 0 auto; padding: 0 28px;}
/* nav */
.lp-nav {position: sticky; top: 0; z-index: 20; backdrop-filter: saturate(180%) blur(12px);
  background: rgba(251,251,254,.78); border-bottom: 1px solid rgba(15,23,42,.06);}
.lp-nav .lp-w {display: flex; align-items: center; justify-content: space-between; height: 68px;}
.lp-brand {display: flex; align-items: center; gap: .6rem; font-weight: 800; font-size: 1.08rem; letter-spacing: -.02em; color: var(--ink) !important;}
.lp-brand i {width: 32px; height: 32px; border-radius: 9px; display: grid; place-items: center; font-style: normal;
  background: linear-gradient(135deg, #7C6CFF, #4338CA); color: #fff; font-size: 1rem; box-shadow: 0 6px 16px -6px rgba(91,76,240,.7);}
.lp-links {display: flex; gap: 1.8rem;}
.lp-links a {color: var(--ink-2) !important; font-size: .92rem; font-weight: 550;}
.lp-links a:hover {color: var(--ink) !important;}
.btn {display: inline-flex; align-items: center; gap: .5rem; font-weight: 650; font-size: .95rem; border-radius: 12px;
  padding: .72rem 1.25rem; transition: transform .15s, box-shadow .15s;}
.btn:hover {transform: translateY(-1px);}
.btn.pri {background: #0F172A; color: #fff !important; box-shadow: 0 10px 24px -10px rgba(15,23,42,.6);}
.btn.vio {background: linear-gradient(135deg, #6D5BFF, #4338CA); color: #fff !important; box-shadow: 0 12px 28px -10px rgba(91,76,240,.8);}
.btn.ghost {background: var(--card); color: var(--ink) !important; border: 1px solid var(--line);}
.btn.sm {padding: .5rem .95rem; font-size: .86rem; border-radius: 10px;}
/* hero */
.lp-hero {position: relative; padding: 76px 0 40px;}
.lp-hero:before {content: ""; position: absolute; inset: -200px -10% auto -10%; height: 760px; z-index: 0;
  background: radial-gradient(600px 300px at 15% 30%, rgba(124,108,255,.20), transparent 70%),
              radial-gradient(520px 280px at 85% 20%, rgba(16,185,129,.13), transparent 70%),
              radial-gradient(700px 320px at 60% 75%, rgba(245,158,11,.10), transparent 70%);}
.lp-hero:after {content: ""; position: absolute; inset: 0; z-index: 0; opacity: .5;
  background-image: linear-gradient(rgba(15,23,42,.05) 1px, transparent 1px), linear-gradient(90deg, rgba(15,23,42,.05) 1px, transparent 1px);
  background-size: 44px 44px; mask-image: radial-gradient(ellipse at 50% 20%, #000 20%, transparent 70%);
  -webkit-mask-image: radial-gradient(ellipse at 50% 20%, #000 20%, transparent 70%);}
.lp-hero .lp-w {position: relative; z-index: 1; text-align: center;}
.eyebrow {display: inline-flex; align-items: center; gap: .55rem; font-size: .8rem; font-weight: 650; color: var(--brand-ink);
  background: var(--card); border: 1px solid var(--brand-line); border-radius: 999px; padding: .38rem .9rem .38rem .45rem;
  box-shadow: 0 4px 14px -8px rgba(67,56,202,.4); animation: rise .5s ease-out both;}
.eyebrow b {background: #4338CA; color: #fff; border-radius: 999px; padding: .12rem .55rem; font-size: .7rem; letter-spacing: .04em;}
.lp h1.hd {font-size: clamp(2.6rem, 5.6vw, 4.4rem); line-height: 1.03; font-weight: 850; letter-spacing: -.045em;
  margin: 1.3rem auto 1.1rem; max-width: 900px; color: var(--ink); padding: 0; animation: rise .6s ease-out both;}
.lp h1.hd span {background: linear-gradient(100deg, #6D5BFF 10%, #4338CA 45%, #059669 95%);
  -webkit-background-clip: text; background-clip: text; color: transparent;}
.lp .sub {font-size: 1.2rem; line-height: 1.6; color: var(--ink-2); max-width: 680px; margin: 0 auto 2rem; animation: rise .7s ease-out both;}
.ctas {display: flex; gap: .8rem; justify-content: center; flex-wrap: wrap; animation: rise .8s ease-out both;}
.trust {display: flex; gap: 1.6rem; justify-content: center; flex-wrap: wrap; margin-top: 1.6rem; font-size: .84rem; color: var(--muted);}
.trust span:before {content: "✓"; color: #059669; font-weight: 800; margin-right: .4rem;}
/* product preview */
.shot {position: relative; max-width: 1080px; margin: 56px auto 0; animation: rise 1s ease-out both;}
.frame {background: var(--card); border-radius: 18px; border: 1px solid var(--line); overflow: hidden; text-align: left;
  box-shadow: 0 50px 100px -30px rgba(30,27,75,.35), 0 30px 60px -30px rgba(0,0,0,.25);}
.bar3 {display: flex; align-items: center; gap: .45rem; padding: .7rem 1rem; background: var(--soft); border-bottom: 1px solid var(--line);}
.bar3 i {width: 11px; height: 11px; border-radius: 50%; background: var(--line);}
.bar3 i:nth-child(1) {background: #FCA5A5;} .bar3 i:nth-child(2) {background: #FCD34D;} .bar3 i:nth-child(3) {background: #86EFAC;}
.bar3 span {margin-left: .8rem; font-size: .74rem; color: var(--faint); background: var(--card); border: 1px solid var(--line); border-radius: 7px; padding: .2rem .8rem;}
.app {display: grid; grid-template-columns: 172px 1fr; min-height: 420px;}
.app .sb {background: #111033; padding: 1rem .8rem; display: flex; flex-direction: column; gap: .3rem;}
.app .sb b {color: #fff; font-size: .82rem; margin-bottom: .6rem; display: flex; align-items: center; gap: .45rem;}
.app .sb b i {width: 20px; height: 20px; border-radius: 6px; background: linear-gradient(135deg,#7C6CFF,#4338CA); display: inline-block;}
.app .sb small {color: #818CF8; font-size: .56rem; letter-spacing: .14em; font-weight: 700; margin: .5rem 0 .15rem .3rem;}
.app .sb span {color: #C7D2FE; font-size: .72rem; padding: .32rem .5rem; border-radius: 7px;}
.app .sb span.on {background: rgba(109,91,255,.35); color: #fff;}
.app .mn {padding: 1.1rem 1.3rem; background: var(--bg);}
.app .mn h5 {margin: 0 0 .8rem; font-size: 1.05rem; font-weight: 800; letter-spacing: -.02em; color: var(--ink); padding: 0;}
.pv-kpi {display: grid; grid-template-columns: repeat(4, 1fr); gap: .6rem; margin-bottom: .7rem;}
.pv-kpi div {background: var(--card); border: 1px solid var(--line); border-top: 3px solid var(--c, var(--line)); border-radius: 11px; padding: .55rem .7rem;}
.pv-kpi small {display: block; font-size: .56rem; font-weight: 700; color: var(--muted); letter-spacing: .07em; text-transform: uppercase;}
.pv-kpi b {font-size: 1.15rem; font-weight: 800; letter-spacing: -.03em; color: var(--ink);}
.mpanel {background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: .6rem .8rem;}
.mpanel h6 {margin: 0 0 .2rem; font-size: .72rem; font-weight: 750; color: var(--ink); padding: 0;}
.mpanel .sankey .sk-l {font-size: 15px;} .mpanel .sankey .sk-v {font-size: 14px;} .mpanel .sankey .sk-h {font-size: 12px;}
.float {position: absolute; background: var(--card); border: 1px solid var(--line); border-radius: 16px; text-align: left;
  box-shadow: 0 30px 60px -20px rgba(30,27,75,.35); animation: bob 6s ease-in-out infinite;}
@keyframes bob {0%,100% {transform: translateY(0);} 50% {transform: translateY(-8px);}}
.f-msg {right: -46px; bottom: -96px; width: 300px; padding: 1rem 1.1rem; border-left: 4px solid #B45309;}
.f-msg .tag {font-size: .64rem; font-weight: 750; color: #047857; background: #D1FAE5; border-radius: 999px; padding: .15rem .5rem;}
.f-msg h4 {margin: .5rem 0 .3rem; font-size: .95rem; font-weight: 800; color: var(--ink); padding: 0; line-height: 1.3;}
.f-msg p {margin: 0 0 .6rem; font-size: .76rem; color: var(--ink-2); line-height: 1.5;}
.f-msg code {font-weight: 800; font-size: .78rem; color: #B45309; border: 1.5px dashed #B45309; border-radius: 7px; padding: .15rem .45rem; background: var(--card);}
.f-score {left: -50px; top: 268px; width: 210px; padding: .9rem 1rem; animation-delay: -3s;}
.f-score small {display: block; font-size: .64rem; font-weight: 700; color: var(--muted); letter-spacing: .08em; text-transform: uppercase;}
.f-score b {display: block; font-size: 2.1rem; font-weight: 850; letter-spacing: -.04em; line-height: 1.1; margin: .2rem 0;}
.f-score .meter {height: 7px; border-radius: 4px; background: linear-gradient(90deg, var(--line) 0 20%, #FCD34D 20% 50%, #6EE7B7 50%); position: relative; margin: .5rem 0 .55rem;}
.f-score .meter i {position: absolute; top: -4px; width: 4px; height: 15px; border-radius: 2px; background: #0F172A;}
.f-score span {font-size: .72rem; font-weight: 700; padding: .2rem .55rem; border-radius: 999px;}
/* sections */
.lp-sec {padding: 110px 0 20px;}
.kicker {font-size: .78rem; font-weight: 750; letter-spacing: .14em; text-transform: uppercase; color: var(--brand-text); text-align: center;}
.lp h2 {font-size: clamp(1.9rem, 3.4vw, 2.7rem); font-weight: 820; letter-spacing: -.035em; line-height: 1.12; text-align: center;
  margin: .6rem auto .8rem; max-width: 760px; color: var(--ink); padding: 0;}
.lp .lead {text-align: center; color: var(--muted); font-size: 1.08rem; line-height: 1.6; max-width: 640px; margin: 0 auto 3rem;}
.numbers {display: grid; grid-template-columns: repeat(4, 1fr); gap: 0; margin-top: 120px; border: 1px solid var(--line);
  border-radius: 20px; background: var(--card); overflow: hidden; box-shadow: 0 20px 40px -30px rgba(15,23,42,.25);}
.numbers div {padding: 1.6rem 1.5rem; border-right: 1px solid var(--line);}
.numbers div:last-child {border-right: none;}
.numbers b {display: block; font-size: 2.3rem; font-weight: 850; letter-spacing: -.045em; color: var(--ink); line-height: 1.1;}
.numbers b em {font-style: normal; background: linear-gradient(100deg, #6D5BFF, #4338CA); -webkit-background-clip: text; background-clip: text; color: transparent;}
.numbers span {font-size: .88rem; color: var(--muted); line-height: 1.45; display: block; margin-top: .3rem;}
.steps {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.1rem; position: relative;}
.steps:before {content: ""; position: absolute; top: 31px; left: 12%; right: 12%; height: 2px;
  background: repeating-linear-gradient(90deg, var(--brand-line) 0 8px, transparent 8px 16px);}
.step {position: relative; text-align: center; padding: 0 .4rem;}
.step i {display: grid; place-items: center; width: 62px; height: 62px; margin: 0 auto 1.1rem; border-radius: 18px; font-style: normal;
  font-size: 1.5rem; background: var(--card); border: 1px solid var(--brand-line); box-shadow: 0 12px 26px -14px rgba(67,56,202,.55); position: relative;}
.step i u {position: absolute; top: -8px; right: -8px; text-decoration: none; font-size: .68rem; font-weight: 800; color: #fff;
  background: #4338CA; width: 22px; height: 22px; border-radius: 50%; display: grid; place-items: center;}
.step h4 {font-size: 1.05rem; font-weight: 780; margin: 0 0 .4rem; color: var(--ink); padding: 0;}
.step p {font-size: .9rem; color: var(--muted); line-height: 1.55; margin: 0;}
.step code {font-size: .78rem; background: var(--brand-soft); color: var(--brand-ink); border-radius: 6px; padding: .1rem .35rem;}
.feats {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.1rem;}
.feat {display: block; background: var(--card); border: 1px solid var(--line); border-radius: 20px; padding: 1.4rem 1.4rem 1.2rem; color: inherit !important;
  transition: transform .2s, box-shadow .2s, border-color .2s; position: relative; overflow: hidden;}
.feat:hover {transform: translateY(-4px); box-shadow: 0 26px 50px -28px rgba(30,27,75,.45); border-color: var(--brand-line);}
.feat .ill {height: 112px; border-radius: 14px; margin-bottom: 1.1rem; display: grid; place-items: center; overflow: hidden;
  background: linear-gradient(160deg, var(--brand-soft), var(--brand-soft));}
.feat h4 {font-size: 1.05rem; font-weight: 780; margin: 0 0 .35rem; color: var(--ink); padding: 0;}
.feat p {font-size: .9rem; color: var(--muted); line-height: 1.55; margin: 0 0 .8rem;}
.feat .go {font-size: .85rem; font-weight: 700; color: var(--brand-ink);}
.feat:hover .go {text-decoration: underline;}
.trustgrid {display: grid; grid-template-columns: 1.05fr 1fr; gap: 1.4rem; align-items: stretch;}
.tcard {background: #0F0E2E; color: #E0E7FF; border-radius: 24px; padding: 2rem 2rem 1.6rem; position: relative; overflow: hidden;}
.tcard:before {content: ""; position: absolute; right: -80px; top: -80px; width: 260px; height: 260px; border-radius: 50%;
  background: radial-gradient(circle, rgba(124,108,255,.45), transparent 70%);}
.tcard h3 {color: #fff; font-size: 1.5rem; font-weight: 800; letter-spacing: -.03em; margin: 0 0 1.2rem; padding: 0; position: relative;}
.tcard .row {display: flex; gap: .9rem; padding: .85rem 0; border-top: 1px solid rgba(255,255,255,.08); position: relative;}
.tcard .row i {font-style: normal; flex: none; width: 34px; height: 34px; border-radius: 10px; background: rgba(255,255,255,.08); display: grid; place-items: center;}
.tcard .row b {display: block; color: #fff; font-size: .95rem; margin-bottom: .15rem;}
.tcard .row span {font-size: .86rem; color: #A5B4FC; line-height: 1.5;}
.leak {background: var(--card); border: 1px solid var(--line); border-radius: 24px; padding: 1.8rem 2rem;}
.leak h3 {font-size: 1.25rem; font-weight: 800; letter-spacing: -.02em; margin: 0 0 .4rem; padding: 0; color: var(--ink);}
.leak p {color: var(--muted); font-size: .92rem; line-height: 1.55; margin: 0 0 1.3rem;}
.lbar {margin: .9rem 0;}
.lbar div.t {display: flex; justify-content: space-between; font-size: .85rem; font-weight: 650; color: var(--ink-2); margin-bottom: .35rem;}
.lbar div.t b {font-weight: 800; color: var(--ink);}
.lbar .tr {height: 14px; background: var(--soft); border-radius: 8px; overflow: hidden;}
.lbar .tr i {display: block; height: 100%; border-radius: 8px; animation: grow 1.2s ease-out both;}
.leak .note2 {font-size: .8rem; color: var(--faint); margin-top: 1rem; line-height: 1.5;}
.pipeline {display: flex; align-items: stretch; gap: .7rem; flex-wrap: wrap; justify-content: center;}
.pnode {flex: 1 1 170px; max-width: 230px; background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: 1.1rem 1.1rem 1rem; text-align: left;}
.pnode small {font-size: .68rem; font-weight: 750; letter-spacing: .1em; color: var(--faint); text-transform: uppercase;}
.pnode h5 {font-size: 1rem; font-weight: 780; margin: .3rem 0 .5rem; padding: 0; color: var(--ink);}
.pnode .ag {display: flex; flex-wrap: wrap; gap: .3rem;}
.pnode .ag span {font-size: .72rem; font-weight: 650; background: var(--brand-soft); color: var(--brand-ink); border-radius: 999px; padding: .18rem .55rem;}
.pnode .ag span.g {background: #DCFCE7; color: #15803D;}
.parrow {align-self: center; color: #A5B4FC; font-size: 1.3rem; font-weight: 800;}
.final {margin: 110px auto 0; border-radius: 30px; padding: 64px 40px; text-align: center; position: relative; overflow: hidden;
  background: radial-gradient(700px 300px at 20% 0%, rgba(124,108,255,.55), transparent 60%),
              radial-gradient(600px 300px at 90% 100%, rgba(16,185,129,.35), transparent 60%), #0F0E2E;}
.final h2 {color: #fff; margin-top: 0;}
.final p {color: #C7D2FE; font-size: 1.1rem; margin: 0 auto 2rem; max-width: 560px; line-height: 1.6;}
.final .btn.ghost {background: rgba(255,255,255,.08); color: #fff !important; border-color: rgba(255,255,255,.2);}
.foot2 {margin-top: 70px; border-top: 1px solid var(--line); padding: 28px 0 40px;}
.foot2 .lp-w {display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap; font-size: .84rem; color: var(--faint);}
.foot2 a {color: var(--muted) !important; font-weight: 600;}
@media (max-width: 980px) {
  .lp-links {display: none;} .f-msg, .f-score {display: none;} .app {grid-template-columns: 1fr;} .app .sb {display: none;}
  .numbers, .steps, .feats, .trustgrid {grid-template-columns: 1fr 1fr;} .steps:before {display: none;}
}
@media (max-width: 640px) {.numbers, .steps, .feats, .trustgrid {grid-template-columns: 1fr;} .pv-kpi {grid-template-columns: 1fr 1fr;}}
</style>
""")

# Dark mode: the few landing colors that are not theme variables
if is_dark():
    html("""<style>
.lp-nav {background: rgba(11,16,32,.82) !important; border-bottom-color: rgba(255,255,255,.06) !important;}
.lp-hero:after {background-image: linear-gradient(rgba(255,255,255,.04) 1px, transparent 1px),
  linear-gradient(90deg, rgba(255,255,255,.04) 1px, transparent 1px) !important;}
.btn.pri {background: #E0E7FF !important; color: #111827 !important;}
.pnode .ag span.g, .f-msg .tag {background: rgba(16,185,129,.16) !important; color: #6EE7B7 !important;}
.f-score .meter i {background: #F1F5F9 !important;}
.frame, .float, .feat:hover {box-shadow: 0 40px 80px -30px rgba(0,0,0,.7) !important;}
</style>""")
if is_he():
    html("""<style>
.numbers div {border-right: none !important; border-left: 1px solid var(--line);}
.numbers div:last-child {border-left: none;}
.lp h1.hd, .lp h2 {letter-spacing: -.01em;}
.f-msg {direction: ltr; text-align: left;}
.trust span:before {margin-right: 0; margin-left: .4rem;}
.eyebrow {padding: .38rem .45rem .38rem .9rem;}
</style>""")

# --------------------------------------------------------------------------- data for the preview
seg_n = test["segment"].value_counts()
act_n = test["action"].value_counts()
out_n = test["Revenue"].value_counts()
OUT = {True: (t("Bought"), ui.BOUGHT), False: (t("Left"), "#CBD5E1")}
columns = [
    [("all", t("Visits"), len(test), "#312E81")],
    [(s, SEGMENTS[s]["label"], int(seg_n.get(s, 0)), SEGMENTS[s]["color"]) for s in SEG_ORDER if seg_n.get(s, 0)],
    [(f"a_{a}", ACTION_LABEL[a], int(act_n.get(a, 0)), ACTION_COLOR[a] if a != "none" else "#94A3B8")
     for a in ("coupon", "chat", "none") if act_n.get(a, 0)],
    [(f"o_{o}", OUT[o][0], int(out_n.get(o, 0)), OUT[o][1]) for o in (True, False) if out_n.get(o, 0)],
]
links = [("all", s, int(seg_n.get(s, 0))) for s in SEG_ORDER if seg_n.get(s, 0)]
links += [(s, f"a_{a}", int(n)) for (s, a), n in test.groupby(["segment", "action"]).size().items()]
links += [(f"a_{a}", f"o_{o}", int(n)) for (a, o), n in test.groupby(["action", "Revenue"]).size().items()]
mini_sankey = ui.sankey_svg(columns, links, width=1000, height=300,
                            headers=["Visits", "Segment", "Action", "Outcome"])

msg_html = ""
if coupon:  # the agent's own message: written in English for the store's visitors, so it stays English
    msg_html = f"""<div class="float f-msg"><span class="tag" dir="auto">✦ {t("Written by the intervention agent · passed the gate")}</span>
<h4>{esc(coupon['headline'])}</h4><p>{esc(coupon['message'][:150])}{'…' if len(coupon['message']) > 150 else ''}</p>
<code>{esc(coupon['coupon_code'])}</code> <span style="font-size:.7rem;color:var(--muted)">{coupon['discount_pct']}% · {coupon['valid_hours']} h</span></div>"""

gates = sum(1 for s in (run or {}).get("steps", []) if s["name"].endswith("_gate") and s["ok"])
gate_total = sum(1 for s in (run or {}).get("steps", []) if s["name"].endswith("_gate")) or 9


def mini_bars(vals: list[float], color: str) -> str:
    top = max(vals) or 1
    w = 220 / len(vals)
    bars = "".join(f'<rect x="{i * w + 3:.1f}" y="{86 - v / top * 70:.1f}" width="{w - 6:.1f}" height="{v / top * 70:.1f}" '
                   f'rx="3" fill="{color}" opacity="{.45 + .55 * v / top:.2f}"/>' for i, v in enumerate(vals))
    return f'<svg viewBox="0 0 220 90" width="80%">{bars}</svg>'


month_rates = [r["rate"] for r in stats.get("by_month", [])] or [0.1, 0.2]
imp = (ui.read_json("scientist_dir", "feature_importance.json") or {}).get("features", [])[:6]
illus = {
    "overview": ui.sankey_svg([[("a", "", 6, "#312E81")], [("b", "", 1, "#059669"), ("c", "", 2, "#D97706"), ("d", "", 3, "#64748B")]],
                              [("a", "b", 1), ("a", "c", 2), ("a", "d", 3)], width=260, height=96,
                              labels=False, pad=6).replace(
        'class="sankey"', 'class="sankey" style="width:72%"'),
    "simulation": """<svg viewBox="0 0 220 110" width="62%"><path d="M30 100 A80 80 0 0 1 190 100" style="stroke:var(--line)" stroke-width="16" fill="none"/>
<path d="M30 100 A80 80 0 0 1 63 37" style="stroke:var(--axis)" stroke-width="16" fill="none"/><path d="M63 37 A80 80 0 0 1 110 20" stroke="#FCD34D" stroke-width="16" fill="none"/>
<path d="M110 20 A80 80 0 0 1 190 100" stroke="#6EE7B7" stroke-width="16" fill="none"/><line x1="110" y1="100" x2="62" y2="58" style="stroke:var(--ink)" stroke-width="5" stroke-linecap="round"/>
<circle cx="110" cy="100" r="9" style="fill:var(--ink)"/></svg>""",
    "sessions": "".join([f'<div style="width:78%;height:12px;margin:5px 0;border-radius:6px;background:linear-gradient(90deg,#5B4CF0 {p}%,var(--brand-line) {p}%)"></div>'
                         for p in (82, 71, 64, 52, 40)]),
    "insights": mini_bars(month_rates, "#5B4CF0"),
    "model": """<svg viewBox="0 0 220 100" width="70%"><line x1="10" y1="92" x2="210" y2="8" style="stroke:var(--axis)" stroke-dasharray="5 4" stroke-width="2"/>
<path d="M10 92 C30 40 60 25 110 15 S190 9 210 8" stroke="#5B4CF0" stroke-width="3.5" fill="none"/>
<path d="M10 92 C15 30 40 12 110 9 S190 8 210 8" stroke="#f47230" stroke-width="2.5" fill="none" opacity=".7"/></svg>""",
    "agents": f"""<svg viewBox="0 0 240 70" width="86%"><g font-family="Inter, Heebo" font-size="10" font-weight="700">
<rect x="4" y="22" width="56" height="26" rx="7" style="fill:var(--card);stroke:var(--brand-line)"/><text x="32" y="39" text-anchor="middle" style="fill:var(--brand-ink)">✦ {t("agent")}</text>
<path d="M70 35 l14 -14 l14 14 l-14 14z" fill="#DCFCE7" stroke="#22C55E"/><text x="79" y="39" fill="#15803D">✓</text>
<rect x="108" y="22" width="56" height="26" rx="7" style="fill:var(--card);stroke:var(--brand-line)"/><text x="136" y="39" text-anchor="middle" style="fill:var(--brand-ink)">✦ {t("agent")}</text>
<path d="M174 35 l14 -14 l14 14 l-14 14z" fill="#DCFCE7" stroke="#22C55E"/><text x="183" y="39" fill="#15803D">✓</text>
<line x1="60" y1="35" x2="70" y2="35" style="stroke:var(--axis)" stroke-width="2"/><line x1="98" y1="35" x2="108" y2="35" style="stroke:var(--axis)" stroke-width="2"/>
<line x1="164" y1="35" x2="174" y2="35" style="stroke:var(--axis)" stroke-width="2"/><line x1="202" y1="35" x2="236" y2="35" style="stroke:var(--axis)" stroke-width="2"/></g></svg>""",
}
FEATURES = [
    ("overview", t("Command center"), t("Every test visit through the model and the rule: KPIs, the decision flow, gains and a campaign calculator."),
     t("Open the command center →")),
    ("simulation", t("Visit simulation"), t("Replay one visit: its probability, what drove it, the rule's decision, the agent's message, and a what-if lab."),
     t("Open the visit simulation →")),
    ("sessions", t("Session explorer"), t("Filter, sort and export every scored visit. One click opens any of them in the simulation."),
     t("Open the session explorer →")),
    ("insights", t("Customer insights"), t("When and who buys: months, visitor types, holidays, traffic sources, and what buyers do differently."),
     t("Open customer insights →")),
    ("model", t("Model performance"), t("PR and ROC curves, lift by decile, calibration, feature importance and the model card."),
     t("Open model performance →")),
    ("agents", t("Agents & pipeline"), t("The CrewAI Flow as a diagram: seven agents, every gate, and exactly what each agent wrote."),
     t("Open agents & pipeline →")),
]
feats_html = "".join(f'<a class="feat" href="{href("/" + k)}" target="_self"><div class="ill">{illus[k]}</div><h4>{title}</h4>'
                     f'<p>{desc}</p><span class="go">{go}</span></a>' for k, title, desc, go in FEATURES)

repo = "https://github.com/JinwooCode/shopintent-ai"
v_pct = f"{v['proba']:.0%}"
lo, hi = f"{th['unlikely_below']:.0%}", f"{th['buyer_from']:.0%}"
lang_link = (f'<a class="lp-sw" href="{switch_href("/", he=not is_he())}" target="_self">'
             f'{"English" if is_he() else "עברית"}</a>')
theme_link = (f'<a class="lp-sw" href="{switch_href("/", dark=not is_dark())}" target="_self" '
              f'title="{t("Light mode") if is_dark() else t("Dark mode")}">{"☀" if is_dark() else "☾"}</a>')
html("""<style>
.lp-right {display: flex; align-items: center; gap: .55rem;}
.lp-sw {display: inline-grid; place-items: center; min-width: 38px; height: 36px; padding: 0 .7rem; border-radius: 10px;
  border: 1px solid var(--line); background: var(--card); color: var(--ink-2) !important; font-size: .86rem; font-weight: 650;}
.lp-sw:hover {border-color: var(--brand-line); color: var(--ink) !important;}
</style>""")


# --------------------------------------------------------------------------- page
def section_html(block: str) -> None:
    """One landing section per element, each wrapped in the page scope."""
    html(f'<div class="lp">{block}</div>')


section_html(f"""
<nav class="lp-nav"><div class="lp-w">
<a class="lp-brand" href="{href('/')}" target="_self"><i>🛒</i>ShopIntent AI</a>
<div class="lp-links"><a href="#how">{t("How it works")}</a><a href="#product">{t("Product")}</a><a href="#trust">{t("Why trust it")}</a><a href="#agents">{t("Agents")}</a></div>
<div class="lp-right">{lang_link}{theme_link}<a class="btn pri sm" href="{href('/overview')}" target="_self">{t("Open the dashboard →")}</a></div>
</div></nav>

""")
section_html(f"""
<section class="lp-hero"><div class="lp-w">
<span class="eyebrow"><b>{t("NEW")}</b>{t("Seven AI agents · one validated decision rule")}</span>
<h1 class="hd">{t("Know who's about to buy.")}<br><span>{t("Step in only when it matters.")}</span></h1>
<p class="sub">{t("ShopIntent AI scores every store visit, finds the hesitant shoppers worth a nudge, and lets an AI agent write the coupon or chat invite, after a fixed rule has decided.")}</p>
<div class="ctas"><a class="btn vio" href="{href('/overview')}" target="_self">{t("Open the dashboard →")}</a>
<a class="btn ghost" href="{href('/simulation')}" target="_self">▶&nbsp; {t("Replay a visit")}</a></div>
<div class="trust"><span>{t("{n} real shopping sessions", n=f"{sessions:,}")}</span><span>{t("No outcome leakage")}</span><span>{t("Every agent output gated")}</span></div>

<div class="shot">
<div class="frame"><div class="bar3"><i></i><i></i><i></i><span dir="ltr">{esc(app_host)}/overview</span></div>
<div class="app"><div class="sb"><b><i></i>ShopIntent AI</b><small>{t("Dashboard").upper()}</small><span class="on">▦ {t("Overview")}</span>
<span>▶ {t("Visit simulation")}</span><span>☰ {t("Session explorer")}</span><small>{t("Analysis").upper()}</small><span>↗ {t("Customer insights")}</span>
<span>◔ {t("Model performance")}</span><small>{t("Pipeline").upper()}</small><span>✦ {esc(t("Agents & pipeline"))}</span><span>☑ {esc(t("Data & contract"))}</span></div>
<div class="mn"><h5>{t("Command center")}</h5>
<div class="pv-kpi"><div style="--c:#5B4CF0"><small>{t("Test visits")}</small><b>{len(test):,}</b></div>
<div><small>{t("Purchase rate")}</small><b>{test['Revenue'].mean():.1%}</b></div>
<div style="--c:#D97706"><small>{t("Visits to act on")}</small><b>{n_act:,}</b></div>
<div style="--c:#059669"><small>{t("Buyers in view")}</small><b>{reach:.0%}</b></div></div>
<div class="mpanel"><h6>{t("Decision flow")}</h6>{mini_sankey}</div>
</div></div></div>
<div class="float f-score"><small>{t("Visit #{n}", n=vid)} · {ui.VISITOR[v['VisitorType']]}</small>
<b style="color:{seg['color']}">{v_pct}</b><div class="meter"><i style="left:calc({min(v['proba'], 1) * 100:.0f}% - 2px)"></i></div>
<span style="color:{seg['color']};background:{seg['soft']}">{seg['label']} {"←" if is_he() else "→"} {ACTION_LABEL[v['action']]}</span></div>
{msg_html}
</div>

<div class="numbers">
<div><b>{sessions:,}</b><span>{t("completed sessions from one online store, one year (UCI, CC BY 4.0)")}</span></div>
<div><b><em>{main_m.get('pr_auc', 0) / base:.1f}×</em></b><span>{t("better than random at finding buyers (PR-AUC {m} vs {b})", m=f"{main_m.get('pr_auc', 0):.2f}", b=f"{base:.2f}")}</span></div>
<div><b>{reach:.0%}</b><span>{t("of buyers are in the {p} of visits the model flags", p=f"{flagged.mean():.0%}")}</span></div>
<div><b>{gates}/{gate_total}</b><span>{t("validation gates passed in the last pipeline run")}</span></div>
</div>
</div></section>

""")
section_html(f"""
<section class="lp-sec" id="how"><div class="lp-w">
<div class="kicker">{t("How it works")}</div>
<h2>{t("From a click trail to the right nudge, in four steps")}</h2>
<p class="lead">{t("The model and the rule make the decision. The agent only writes the words, and a gate checks them before anyone sees them.")}</p>
<div class="steps">
<div class="step"><i>📊<u>1</u></i><h4>{t("Score the visit")}</h4><p>{t("Gradient boosting reads pages, time, exit rates, month and visitor type. <code>PageValues</code> is left out.")}</p></div>
<div class="step"><i>🎯<u>2</u></i><h4>{t("Place it in a segment")}</h4><p>{t("Fixed before training: buyer from {hi}, hesitant from {lo} to {hi}, unlikely below {lo}.", lo=lo, hi=hi)}</p></div>
<div class="step"><i>⚖️<u>3</u></i><h4>{t("Apply the rule")}</h4><p>{t("Hesitant and returning gets a coupon, hesitant and new gets a chat. Everyone else is left alone.")}</p></div>
<div class="step"><i>✍️<u>4</u></i><h4>{t("Let the agent write")}</h4><p>{t("The agent writes the message. The discount and code come from config, and a gate checks every word.")}</p></div>
</div>
</div></section>

""")
section_html(f"""
<section class="lp-sec" id="product"><div class="lp-w">
<div class="kicker">{t("The product")}</div>
<h2>{t("One app for the store, the analyst and the data scientist")}</h2>
<p class="lead">{t("Connected pages, all reading the same validated artifacts the pipeline produces.")}</p>
<div class="feats">{feats_html}</div>
</div></section>

""")
section_html(f"""
<section class="lp-sec" id="trust"><div class="lp-w">
<div class="kicker">{t("Why trust it")}</div>
<h2>{t("Built to be honest about what it knows")}</h2>
<p class="lead">{t("The easy shortcuts would have made the numbers look better. Each one was turned down on purpose.")}</p>
<div class="trustgrid">
<div class="tcard"><h3>{t("Guardrails, not promises")}</h3>
<div class="row"><i>⏱</i><div><b>{t("A simulation, not live traffic")}</b><span>{t("The data are completed sessions, so the app replays visits instead of claiming real time.")}</span></div></div>
<div class="row"><i>🔒</i><div><b>{t("Thresholds fixed in advance")}</b><span>{t("Set before training, checked on validation only, never tuned on the test set.")}</span></div></div>
<div class="row"><i>🤖</i><div><b>{t("Agents never decide")}</b><span>{t("The model gives the probability and the rule decides. Agents explain and write, and each one has a gate and a fallback.")}</span></div></div>
<div class="row"><i>🧾</i><div><b>{t("Every number traced")}</b><span>{t("Gates reject any agent text with a number that isn't in the computed facts.")}</span></div></div>
</div>
<div class="leak"><h3>{t("The model we chose not to ship")}</h3>
<p>{t("<code>PageValues</code> is computed from pages that led to a purchase, so it already contains the answer. With it, the scores look excellent, but it could never be known during a visit.")}</p>
<div class="lbar"><div class="t"><span>{t("With PageValues (leaks the answer)")}</span><b dir="ltr">PR-AUC {comp_m.get('pr_auc', 0):.2f}</b></div>
<div class="tr"><i style="width:{comp_m.get('pr_auc', 0) * 100:.0f}%;background:linear-gradient(90deg,#fdba74,#f47230)"></i></div></div>
<div class="lbar"><div class="t"><span>{t("Main model, shipped")}</span><b dir="ltr">PR-AUC {main_m.get('pr_auc', 0):.2f}</b></div>
<div class="tr"><i style="width:{main_m.get('pr_auc', 0) * 100:.0f}%;background:linear-gradient(90deg,#a5b4fc,#5B4CF0)"></i></div></div>
<div class="lbar"><div class="t"><span>{t("Random guessing")}</span><b>{base:.2f}</b></div>
<div class="tr"><i style="width:{base * 100:.0f}%;background:var(--axis)"></i></div></div>
<div class="note2">{t("The comparison model exists only to measure what the leak is worth. It never makes a decision.")}</div>
</div></div>
</div></section>

""")
section_html(f"""
<section class="lp-sec" id="agents"><div class="lp-w">
<div class="kicker">{t("Under the hood")}</div>
<h2>{t("A CrewAI Flow with two crews and a gate at every handoff")}</h2>
<p class="lead">{t("Python tools do the computing. If a gate fails, the run stops before anything half-built reaches the app.")}</p>
<div class="pipeline">
<div class="pnode"><small>{t("Input")}</small><h5>{t("Raw CSV")}</h5><div class="ag"><span class="g">{t("{n} rows", n=f"{sessions:,}")}</span></div></div>
<div class="parrow">{"←" if is_he() else "→"}</div>
<div class="pnode"><small>{t("Crew 1")}</small><h5>{t("Data Analyst")}</h5><div class="ag"><span>{t("Data Validator")}</span><span>{t("Contract Author")}</span><span>{t("Insights Analyst")}</span></div></div>
<div class="parrow">{"←" if is_he() else "→"}</div>
<div class="pnode"><small>{t("Crew 2")}</small><h5>{t("Data Scientist")}</h5><div class="ag"><span>{t("Feature Analyst")}</span><span>{t("Model Evaluator")}</span><span>{t("Model Card")}</span></div></div>
<div class="parrow">{"←" if is_he() else "→"}</div>
<div class="pnode"><small>{t("App")}</small><h5>Streamlit</h5><div class="ag"><span>{t("Intervention agent")}</span><span class="g">◆ {t("{a}/{b} gates", a=gates, b=gate_total)}</span></div></div>
</div>

<div class="final"><h2>{t("See it on {n} visits the model never saw", n=f"{len(test):,}")}</h2>
<p>{t("Open the dashboard, filter by audience, and follow a single visit from its click trail to the message the store would send.")}</p>
<div class="ctas"><a class="btn vio" href="{href('/overview')}" target="_self">{t("Open the dashboard →")}</a>
<a class="btn ghost" href="{href('/agents')}" target="_self">{t("Meet the agents")}</a></div></div>
</div></section>

""")
section_html(f"""
<footer class="foot2"><div class="lp-w">
<span>{t("ShopIntent AI · AI Developer course final project · built with CrewAI and Streamlit")}</span>
<span>{t("Data:")} <a href="https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset" target="_blank">UCI Online Shoppers Purchasing Intention</a> (CC BY 4.0) · <a href="{repo}" target="_blank">{t("Source on GitHub")}</a></span>
</div></footer>
""")
