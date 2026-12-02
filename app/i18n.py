"""Language and color theme for the app.

Language: English (default) or Hebrew. Hebrew switches the page to right to left. Every visible string goes
through t(), which looks it up in i18n_he.HE by its English text and falls back to English when a
translation is missing (tests/check_i18n.py fails the build in that case, so it should never happen).

Theme: light (default) or dark. The colors live in CSS variables (ui.THEME_VARS); dark mode swaps them.

Both choices live in st.session_state and in the URL (?lang=he&theme=dark), so they survive a reload and the
landing page's links keep them.
"""
from __future__ import annotations

import streamlit as st

from app.i18n_he import HE

LANGS = {"en": "English", "he": "עברית"}


def init() -> None:
    """Read the language and theme from the URL once per session."""
    ss = st.session_state
    if "lang" not in ss:
        q = st.query_params.get("lang", "en")
        ss.lang = q if q in LANGS else "en"
    if "dark" not in ss:
        ss.dark = st.query_params.get("theme") == "dark"


def sync_url() -> None:
    """Keep the URL in step with the choices (only non-default values are written)."""
    want = {"lang": "he"} if is_he() else {}
    if is_dark():
        want["theme"] = "dark"
    for k in ("lang", "theme"):
        if k in want and st.query_params.get(k) != want[k]:
            st.query_params[k] = want[k]
        elif k not in want and k in st.query_params:
            del st.query_params[k]


def lang() -> str:
    return st.session_state.get("lang", "en")


def is_he() -> bool:
    return lang() == "he"


def is_dark() -> bool:
    return bool(st.session_state.get("dark", False))


MISSING: set[str] = set()  # English strings asked for in Hebrew without a translation (read by the checks)


def t(text: str, **kw) -> str:
    """Translate an English UI string. Placeholders use str.format: t("{n} visits", n=5)."""
    if is_he():
        out = HE.get(text)
        if out is None:
            out = text
            if any(c.isalpha() for c in str(text)):
                MISSING.add(str(text))
    else:
        out = text
    return out.format(**kw) if kw else out


def query() -> str:
    """The query string that carries the language and theme to a plain HTML link ('' for the defaults)."""
    parts = (["lang=he"] if is_he() else []) + (["theme=dark"] if is_dark() else [])
    return ("?" + "&".join(parts)) if parts else ""


def href(path: str) -> str:
    """An internal link that keeps the language and theme, e.g. href('/overview')."""
    return path + query()


def switch_href(path: str, *, he: bool | None = None, dark: bool | None = None) -> str:
    """A link to path with the language and/or theme changed and the other choice kept."""
    he = is_he() if he is None else he
    dark = is_dark() if dark is None else dark
    parts = (["lang=he"] if he else []) + (["theme=dark"] if dark else [])
    return path + (("?" + "&".join(parts)) if parts else "")


class TDict(dict):
    """A dict of English labels that hands back the translation for the current language."""

    def __getitem__(self, key):
        return t(super().__getitem__(key))

    def get(self, key, default=None):
        return t(super().get(key)) if key in self else default

    def values(self):
        return [self[k] for k in self]

    def items(self):
        return [(k, self[k]) for k in self]
