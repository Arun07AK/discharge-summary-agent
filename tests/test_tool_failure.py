"""Robustness tests (Hard requirement #8): failed != empty; never fake success."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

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


@pytest.mark.parametrize("line, drug", [
    ("TAB. EMESET 8MG 1-0-1 2 DAYS", "ondansetron"),
    ("3) Tab.Oflox-TZ BD", "ofloxacin"),
    ("TAB PAN 40", "pantoprazole"),
    ("PANTOCID 40", "pantoprazole"),
    ("Pantoprazole sodium 40mg", "pantoprazole"),
    ("RACIPER 20", "esomeprazole"),
    # These only start with the same letters as the brand "Pan".
    ("PANADOL 500", "panadol"),
    ("Pancreatin 10000 units", "pancreatin"),
    ("Pantothenic acid", "pantothenicacid"),
])
def test_prescription_line_is_reduced_to_its_drug(line, drug):
    assert tools._normalize_drug(line) == drug


def test_interaction_in_the_shipped_discharge_list_is_found():
    draft = json.loads((REPO / "outputs/patient2/draft.json").read_text())
    meds = draft["sections"]["discharge_medications"]["value"].splitlines()
    found = tools._raw_drug_interaction_lookup(meds)
    assert [f["drugs"] for f in found] == [["ofloxacin", "ondansetron"]]


def test_two_proton_pump_inhibitors_are_still_reported():
    found = tools._raw_drug_interaction_lookup(["TAB PAN 40", "TAB RACIPER 40"])
    assert [f["severity"] for f in found] == ["minor"]


def test_reconcile_ignores_how_the_dose_is_written():
    out = tools._raw_reconcile_meds(
        ["TAB ZINCOVIT 1-1-1", "TAB METFORMIN BD"],
        ["TAB. ZINCOVIT 1-1-1 3 DAYS", "METFORMIN 500MG BD"],
    )
    assert out["added"] == out["stopped"] == []
    assert len(out["continued"]) == 2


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
