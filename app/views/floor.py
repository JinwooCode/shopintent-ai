"""Store floor: the held-out test visits replayed one after another, as if they were walking into the store.

Every arrival is the same completed visit the other pages show: scored by the main model (no PageValues) and
passed through the fixed rule. This page only shows what the rule decides at scale. It is not live traffic and
it never calls the LLM, so it costs nothing to run.
"""
from __future__ import annotations

import numpy as np
import streamlit as st

from app import ui
from app.i18n import t
from app.ui import ACTION_COLOR, ACTION_LABEL, SEGMENTS, html

ui.require_artifacts()
cfg = ui.config()
th = cfg["thresholds"]
test = ui.scored_test()
N = len(test)

# Traffic level -> (seconds between ticks, visitors per tick)
SPEEDS = {"Calm": (1.2, 1), "Busy": (0.8, 4), "Black Friday": (0.5, 15)}
ICON = {"coupon": "🎟️", "chat": "💬", "none": "✋"}
# Floor map colors: what happened to each visitor ("empty" follows the theme)
MAP_COLOR = {"coupon": ACTION_COLOR["coupon"], "chat": ACTION_COLOR["chat"],
             "buyer": "#6EE7B7", "hesitant": "#FCD34D", "unlikely": "#94A3B8", "empty": "var(--line)"}
FEED_ROWS = 9
# "No action" says why: the rule leaves buyers and browsers alone for different reasons
NONE_LABEL = {"buyer": "Let them buy", "unlikely": "Just browsing", "hesitant": "No action"}


def arrival_order(seed: int) -> list[int]:
    """Month by month (the dataset has no dates or times), in a random order within each month."""
    rng = np.random.default_rng(seed)
    rank = test["Month"].map({m: i for i, m in enumerate(ui.MONTH_ORDER)}).to_numpy()
    return [int(i) for i in np.argsort(rank + rng.random(N), kind="stable")]


ss = st.session_state
if "sf_order" not in ss:
    ss.sf_seed, ss.sf_pos, ss.sf_play = int(cfg["seed"]), 0, False
    ss.sf_order = arrival_order(ss.sf_seed)


def _toggle():
    if ss.sf_pos >= N:  # store closed: reopen with the same arrival order
        ss.sf_pos = 0
    ss.sf_play = not ss.sf_play


def _step():
    ss.sf_play, ss.sf_pos = False, min(N, ss.sf_pos + 1)


def _skip():
    ss.sf_play, ss.sf_pos = False, N


def _reset():
    ss.sf_seed += 1
    ss.sf_order, ss.sf_pos, ss.sf_play = arrival_order(ss.sf_seed), 0, False


# --------------------------------------------------------------------------- header + controls
ui.page_header(t("Dashboard · simulation at scale"), t("Store floor"),
               t("Open the store and watch the {n} held-out test visits walk in, month by month. Each one is scored "
                 "by the model and the fixed rule decides on the spot: a coupon, a chat, or nothing. "
                 "These are completed visits replayed, not live traffic, and no AI agent is called here.",
                 n=f"{N:,}"))

with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns([1.25, 2.1, .9, 1.25, .9], vertical_alignment="bottom")
    playing = ss.sf_play and ss.sf_pos < N
    label = "Pause" if playing else ("Open the store" if ss.sf_pos == 0 else
                                     "Reopen the store" if ss.sf_pos >= N else "Resume")
    c1.button(t(label), on_click=_toggle, type="primary", width="stretch",
              icon=":material/pause:" if playing else ":material/storefront:")
    speed = c2.segmented_control(t("Traffic"), list(SPEEDS), default="Busy", required=True, key="sf_speed",
                                 format_func=t, width="stretch") or "Busy"
    c3.button(t("Next visitor"), on_click=_step, width="stretch", disabled=ss.sf_pos >= N,
              icon=":material/skip_next:")
    c4.button(t("Skip to closing time"), on_click=_skip, width="stretch", disabled=ss.sf_pos >= N,
              icon=":material/fast_forward:")
    c5.button(t("Reset"), on_click=_reset, width="stretch", icon=":material/restart_alt:")

html("""<style>
.sf-feed{display:flex;flex-direction:column;gap:6px}
.sf-row{display:grid;grid-template-columns:150px 1fr 46px 118px;align-items:center;gap:12px;padding:8px 10px;
  border:1px solid var(--line-2);border-radius:10px;background:var(--card)}
.sf-row.new{animation:sfIn .45s ease-out;border-color:var(--brand-line);box-shadow:0 2px 10px rgba(91,76,240,.10)}
@keyframes sfIn{from{opacity:0;transform:translateY(-8px)}to{opacity:1;transform:none}}
.sf-id b{display:block;font-size:13px;color:var(--ink)}.sf-id small{font-size:11px;color:var(--muted)}
.sf-bar{position:relative;height:8px;border-radius:99px;background:var(--soft)}
.sf-bar i{position:absolute;left:0;top:0;bottom:0;border-radius:99px}
.sf-bar u{position:absolute;top:-3px;bottom:-3px;width:2px;background:#94A3B8;text-decoration:none}
.sf-p{font-weight:700;font-size:13px;text-align:right;color:var(--ink)}
.sf-act{font-size:12px;font-weight:600;padding:4px 8px;border-radius:99px;text-align:center;
  color:var(--c);background:color-mix(in srgb,var(--c) 12%,var(--card))}
.sf-empty{padding:28px 10px;text-align:center;color:var(--muted);font-size:13px;border:1px dashed var(--line);border-radius:10px}
.sf-leg{display:flex;flex-wrap:wrap;gap:14px;font-size:11.5px;color:var(--muted);margin-top:8px}
.sf-leg span{display:inline-flex;align-items:center;gap:6px}.sf-leg i{width:10px;height:10px;border-radius:3px}
.sf-out{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.sf-out div{border:1px solid var(--line-2);border-radius:10px;padding:10px 12px;border-top:3px solid var(--c)}
.sf-out small{display:block;font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.sf-out b{font-size:20px;color:var(--ink)}.sf-out span{display:block;font-size:12px;color:var(--muted)}
</style>""")


def feed_html(seen) -> str:
    if seen.empty:
        return ('<div class="sf-empty">' + t("The store is empty. Press <b>Open the store</b> to let the visitors in.")
                + "</div>")
    rows = []
    for k, (visit, r) in enumerate(seen.iloc[::-1].head(FEED_ROWS).iterrows()):
        seg = SEGMENTS[r["segment"]]
        act = r["action"]
        color = ACTION_COLOR[act] if act != "none" else seg["color"]  # no action: colored by why (segment)
        weekend = " · " + t("weekend") if bool(r["Weekend"]) else ""
        rows.append(
            f'<div class="sf-row{" new" if k == 0 else ""}">'
            f'<div class="sf-id"><b>{t("Visit #{n}", n=visit)}</b><small>{ui.VISITOR[r["VisitorType"]]} · '
            f'{ui.MONTHS[r["Month"]]}{weekend}</small></div>'
            f'<div class="sf-bar" title="{seg["label"]}"><i style="width:{r["proba"]:.1%};background:{seg["color"]}"></i>'
            f'<u style="left:{th["unlikely_below"]:.0%}"></u><u style="left:{th["buyer_from"]:.0%}"></u></div>'
            f'<div class="sf-p">{ui.pct(r["proba"])}</div>'
            f'<span class="sf-act" style="--c:{color}" title="{seg["label"]}">{ICON[act]} '
            f'{ACTION_LABEL[act] if act != "none" else t(NONE_LABEL[r["segment"]])}</span></div>')
    return f'<div class="sf-feed">{"".join(rows)}</div>'


def map_svg(order: list[int], pos: int) -> str:
    """One square per test visit, in arrival order. A square lights up when its visitor walks in."""
    cols, cell, gap = 50, 11, 2
    rows = -(-N // cols)
    seg, act = test["segment"].to_numpy(), test["action"].to_numpy()
    rects = []
    for k, i in enumerate(order):
        if k < pos:
            color = MAP_COLOR[act[i]] if act[i] != "none" else MAP_COLOR[seg[i]]
        else:
            color = MAP_COLOR["empty"]
        x, y = (k % cols) * (cell + gap), (k // cols) * (cell + gap)
        rects.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="2" style="fill:{color}"/>')
    w, h = cols * (cell + gap) - gap, rows * (cell + gap) - gap
    label = t("Floor map: {pos} of {n} visitors", pos=pos, n=N)
    return f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{label}">{"".join(rects)}</svg>'


LEGEND = ('<div class="sf-leg">'
          f'<span><i style="background:{MAP_COLOR["coupon"]}"></i>{t("Coupon (hesitant, returning)")}</span>'
          f'<span><i style="background:{MAP_COLOR["chat"]}"></i>{t("Chat (hesitant, new)")}</span>'
          f'<span><i style="background:{MAP_COLOR["buyer"]}"></i>{t("Likely buyer · left alone")}</span>'
          f'<span><i style="background:{MAP_COLOR["hesitant"]}"></i>{t("Hesitant, visitor type “Other” · left alone")}</span>'
          f'<span><i style="background:{MAP_COLOR["unlikely"]}"></i>{t("Unlikely · left alone")}</span>'
          f'<span><i style="background:{MAP_COLOR["empty"]};border:1px solid var(--axis)"></i>{t("Not arrived yet")}</span></div>')


# --------------------------------------------------------------------------- the live part
interval, per_tick = SPEEDS[speed]


@st.fragment(run_every=interval if playing else None)
def floor() -> None:
    if ss.sf_play and ss.sf_pos < N:
        ss.sf_pos = min(N, ss.sf_pos + per_tick)
        if ss.sf_pos >= N:  # closing time: stop the timer and refresh the buttons
            ss.sf_play = False
            st.rerun()
    pos = ss.sf_pos
    seen = test.iloc[ss.sf_order[:pos]]
    n_coupon = int((seen["action"] == "coupon").sum())
    n_chat = int((seen["action"] == "chat").sum())
    month = ui.MONTHS[seen.iloc[-1]["Month"]] if pos else "—"

    ui.kpis([
        {"label": t("Visitors so far"), "value": f"{pos:,}", "sub": t("of {n} · now in {month}", n=f"{N:,}", month=month),
         "tone": "brand", "icon": "🚶"},
        {"label": t("Coupons offered"), "value": f"{n_coupon:,}", "sub": t("hesitant returning visitors"), "tone": "warn",
         "icon": "🎟️"},
        {"label": t("Chats opened"), "value": f"{n_chat:,}", "sub": t("hesitant new visitors"), "icon": "💬"},
        {"label": t("Left alone"), "value": f"{pos - n_coupon - n_chat:,}", "sub": t("the rule said no action"),
         "icon": "✋"},
        {"label": t("Acted on"), "value": f"{(n_coupon + n_chat) / pos:.0%}" if pos else "—",
         "sub": t("of the visitors so far"), "tone": "good"},
    ])

    left, right = st.columns([1.1, 1])
    with left:
        with ui.panel(t("Arrivals"), t("newest first · bar = purchase probability, ticks at the two fixed thresholds")):
            html(feed_html(seen))
    with right:
        with ui.panel(t("Floor map"), t("one square per visit, in arrival order")):
            html(map_svg(ss.sf_order, pos) + LEGEND)

    if pos and not ss.sf_play:
        last = int(seen.index[-1])
        a, b = st.columns([3, 1], vertical_alignment="center")
        a.caption(t("Paused on visit #{n}. Open it to see why the model scored it this way and what the agent "
                    "would write.", n=last))
        if b.button(t("Open in simulation →"), width="stretch", key="sf_open"):
            ss.sim_visit = last
            ss.pop("pick", None)
            ss.pop("last_filter", None)
            st.switch_page("views/simulation.py")

    if pos >= N:
        st.success(t("Closing time. All {n} visitors came through: {c} coupons, {h} chats, and {a} visits left alone.",
                     n=f"{N:,}", c=f"{n_coupon:,}", h=f"{n_chat:,}", a=f"{N - n_coupon - n_chat:,}"),
                   icon=":material/storefront:")

    if pos:
        with ui.panel(t("How these visits really ended"), t("the recorded outcome of the visitors so far")):
            groups = [
                ("Likely buyers", seen["segment"] == "buyer", SEGMENTS["buyer"]["color"]),
                ("Got a coupon", seen["action"] == "coupon", ACTION_COLOR["coupon"]),
                ("Got a chat", seen["action"] == "chat", ACTION_COLOR["chat"]),
                ("Unlikely", seen["segment"] == "unlikely", SEGMENTS["unlikely"]["color"]),
            ]
            cells = []
            for name, mask, color in groups:
                n = int(mask.sum())
                rate = f"{seen.loc[mask, 'Revenue'].mean():.0%}" if n else "—"
                cells.append(f'<div style="--c:{color}"><small>{t(name)}</small><b>{rate}</b>'
                             f'<span>{t("bought · {n} visits", n=f"{n:,}")}</span></div>')
            html(f'<div class="sf-out">{"".join(cells)}</div>')
            ui.note(t("The dataset was recorded without any coupons or chats, so these rates are what happened "
                      "<b>with no intervention</b>. They show which visitors the rule picks, not how well a coupon "
                      "or a chat works."))


floor()
