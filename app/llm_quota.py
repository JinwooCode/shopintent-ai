"""Protects the OpenAI credit when the app is public.

The app may call the LLM only while both caps hold:
  per session   app.llm_per_session calls for one browser session (st.session_state)
  per day       app.llm_per_day calls across all visitors (shared server memory, resets at UTC midnight)
After a cap is reached the intervention agent runs with use_llm=False and the visitor sees the fallback
template, as with any other agent failure. The caps are about cost only: they never change the model,
the thresholds or what the agent is allowed to write.
"""
from __future__ import annotations

import os
import threading
from datetime import datetime, timezone

import streamlit as st

from app.i18n import t


def load_secrets_into_env() -> None:
    """On Streamlit Cloud the key lives in st.secrets; the agents read it from the environment.
    A key already in the environment (e.g. from a local .env) wins."""
    if os.getenv("OPENAI_API_KEY"):
        return
    try:
        key = st.secrets.get("OPENAI_API_KEY")
    except Exception:  # no secrets file at all (normal when running locally)
        key = None
    if key:
        os.environ["OPENAI_API_KEY"] = str(key)


@st.cache_resource
def _daily_counter() -> dict:
    return {"day": None, "n": 0, "lock": threading.Lock()}


def _caps(cfg: dict) -> tuple[int, int]:
    c = cfg.get("app", {})
    return int(c.get("llm_per_session", 5)), int(c.get("llm_per_day", 100))


def take_llm_call(cfg: dict) -> str | None:
    """Reserve one LLM call. Returns None if allowed (and counts it), else the reason it was refused."""
    per_session, per_day = _caps(cfg)
    used = st.session_state.get("_llm_calls", 0)
    if used >= per_session:
        return t("this session already used its {n} AI-written messages", n=per_session)
    counter = _daily_counter()
    today = datetime.now(timezone.utc).date()
    with counter["lock"]:
        if counter["day"] != today:
            counter["day"], counter["n"] = today, 0
        if counter["n"] >= per_day:
            return t("the app's daily limit of {n} AI-written messages was reached", n=per_day)
        counter["n"] += 1
    st.session_state["_llm_calls"] = used + 1
    return None


def remaining(cfg: dict) -> int:
    per_session, _ = _caps(cfg)
    return max(0, per_session - st.session_state.get("_llm_calls", 0))
