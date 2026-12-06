"""Tests for the business rule decide(): probability -> segment -> intervention.

    python tests/test_decision.py      (no extra packages)
    python -m pytest tests/            (if pytest is installed)

Uses the real src/config.yaml, so a change to the thresholds or the rules fails here.
Covers the two boundaries (0.20 and 0.50, both inclusive on the upper segment) and the
"Other" visitor type, which never gets an intervention.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.tools.decision import decide  # noqa: E402

CFG = yaml.safe_load((ROOT / "src" / "config.yaml").read_text(encoding="utf-8"))
VISITORS = ["Returning_Visitor", "New_Visitor", "Other"]
EPS = 1e-9


def test_config_thresholds_are_the_approved_ones():
    assert CFG["thresholds"]["unlikely_below"] == 0.20
    assert CFG["thresholds"]["buyer_from"] == 0.50


def test_boundary_020():
    assert decide(0.20, "Returning_Visitor", CFG)["segment"] == "hesitant"  # 0.20 itself is hesitant
    assert decide(0.20 - EPS, "Returning_Visitor", CFG)["segment"] == "unlikely"


def test_boundary_050():
    assert decide(0.50, "Returning_Visitor", CFG)["segment"] == "buyer"  # 0.50 itself is buyer
    assert decide(0.50 - EPS, "Returning_Visitor", CFG)["segment"] == "hesitant"


def test_hesitant_interventions_by_visitor_type():
    assert decide(0.35, "Returning_Visitor", CFG)["intervention"] == "coupon"
    assert decide(0.35, "New_Visitor", CFG)["intervention"] == "chat"
    assert decide(0.35, "Other", CFG)["intervention"] == "none"


def test_other_never_gets_an_intervention():
    for p in [0.0, 0.20 - EPS, 0.20, 0.35, 0.50 - EPS, 0.50, 1.0]:
        assert decide(p, "Other", CFG)["intervention"] == "none", p


def test_buyer_and_unlikely_never_get_an_intervention():
    for vt in VISITORS:
        assert decide(0.50, vt, CFG)["intervention"] == "none", vt
        assert decide(0.95, vt, CFG)["intervention"] == "none", vt
        assert decide(0.20 - EPS, vt, CFG)["intervention"] == "none", vt
        assert decide(0.0, vt, CFG)["intervention"] == "none", vt


def test_unknown_visitor_type_falls_back_to_other():
    assert decide(0.35, "Something_New", CFG)["intervention"] == "none"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}  {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
