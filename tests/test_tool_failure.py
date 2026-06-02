"""Robustness tests (Hard requirement #8): failed != empty; never fake success."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import tools
from src.schema import ToolResult


def test_forced_failure_returns_failure_not_empty_success():
    fn = tools.with_robustness(
        lambda: ["something"], tool_name="t", force_fail=True
    )
    res = fn()
    assert isinstance(res, ToolResult)
    assert res.ok is False
    assert res.data is None              # NOT an empty success
    assert res.error_kind == "exception"
    assert res.attempts >= 1


def test_empty_result_is_a_success_fact_when_allowed():
    fn = tools.with_robustness(lambda: [], tool_name="t", empty_is_ok=True)
    res = fn()
    assert res.ok is True
    assert res.data == []                # 'no interactions' is a real, ok fact


def test_empty_result_is_failure_when_not_allowed():
    fn = tools.with_robustness(lambda: [], tool_name="t", empty_is_ok=False)
    res = fn()
    assert res.ok is False
    assert res.error_kind == "empty"


def test_drug_interaction_lookup_finds_known_pair():
    raw = tools._raw_drug_interaction_lookup(["TAB OFLOX TZ", "TAB EMESET"])
    assert len(raw) == 1
    assert raw[0]["severity"] == "moderate"


def test_drug_interaction_lookup_empty_when_safe():
    raw = tools._raw_drug_interaction_lookup(["TAB PARACETAMOL"])
    assert raw == []


def test_reconcile_detects_added_and_stopped():
    out = tools._raw_reconcile_meds(["TAB PAN 40", "TAB METFORMIN"], ["TAB RACIPER 40"])
    assert any("RACIPER" in m for m in out["added"])
    assert any("METFORMIN" in m for m in out["stopped"])


def test_all_tools_failing_yields_only_failures():
    reg = tools.make_tools("t", failure_rate=1.0)
    for name, fn in reg.items():
        # call with a plausible arg per tool
        if name == "extract_page":
            res = fn(1)
        elif name == "drug_interaction_lookup":
            res = fn(["x"])
        else:
            res = fn(["a"], ["b"])
        assert res.ok is False, f"{name} should fail under failure_rate=1.0"
        assert res.data is None
