"""Checks that the Hebrew translation is complete and well formed.

    python tests/check_i18n.py

1. Static: every t("literal") call in app/ has a Hebrew entry, every Hebrew entry keeps the same {placeholders}
   as its English key, and no entry is left in English.
2. Runtime: every page runs in Hebrew (light and dark) without an exception, and nothing visible asked for a
   translation that does not exist (dynamic labels included).
Exit code 1 on any problem.
"""
from __future__ import annotations

import ast
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.i18n_he import HE  # noqa: E402

problems: list[str] = []


def fields(s: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(s) if f}


# ---------------------------------------------------------------- 1. static
used: dict[str, str] = {}
for path in sorted((ROOT / "app").rglob("*.py")):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "t" and node.args
                and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            used[node.args[0].value] = f"{path.relative_to(ROOT)}:{node.lineno}"

he_tree = ast.parse((ROOT / "app" / "i18n_he.py").read_text(encoding="utf-8-sig"))
he_keys = [k.value for n in ast.walk(he_tree) if isinstance(n, ast.Dict) for k in n.keys if isinstance(k, ast.Constant)]
for k in sorted({k for k in he_keys if he_keys.count(k) > 1}):
    problems.append(f"duplicate Hebrew key: {k!r}")

for key, where in sorted(used.items(), key=lambda kv: kv[1]):
    if key not in HE:
        problems.append(f"missing translation ({where}): {key!r}")
for key, he in HE.items():
    if fields(key) != fields(he):
        problems.append(f"placeholders differ: {key!r} -> {he!r}")
    if not re.search(r"[֐-׿]", he) and any(c.isalpha() for c in he) and he != key:
        problems.append(f"translation has no Hebrew: {key!r} -> {he!r}")
print(f"static: {len(used)} t() literals, {len(HE)} Hebrew entries")

# ---------------------------------------------------------------- 2. runtime
from streamlit.testing.v1 import AppTest  # noqa: E402

import app.i18n as i18n  # noqa: E402

PAGES = ["landing", "overview", "simulation", "floor", "sessions", "insights", "compare", "model", "agents",
         "data", "settings"]
only = sys.argv[1:] or PAGES
for page in only:
    for dark in (False, True):
        at = AppTest.from_file(str(ROOT / "app" / "views" / f"{page}.py"), default_timeout=120)
        at.session_state["lang"] = "he"
        at.session_state["dark"] = dark
        at.run()
        if at.exception:
            for e in at.exception:
                problems.append(f"{page} (he, dark={dark}) raised: {e.message}")
        else:
            print(f"runtime: {page} (he{', dark' if dark else ''}) ok")
for m in sorted(i18n.MISSING):
    problems.append(f"missing translation at runtime: {m!r}")

if problems:
    print(f"\n{len(problems)} problem(s):")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print("\nAll translation checks passed.")
