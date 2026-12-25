"""Control tests (Hard requirement #9): hard step cap + stall detection, plus
the emit gate refusing to finalize an unverifiable claim. Uses stub policies —
no LLM/key."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src import config, tools, verification
from src.agent import DischargeAgent
from src.schema import Action, AgentState, Legibility, PageEntry, ToolResult
from src.trace import Tracer


def _tracer():
    tmp = Path(tempfile.mkdtemp()) / "trace.jsonl"
    return Tracer(tmp, echo=False)


def _index():
    return [PageEntry(page_no=1, doc_type_guess="other", summary="x", legibility=Legibility.HIGH)]


def _stub_tools():
    return {
        "extract_page": lambda *_: ToolResult.success({"fields": [], "ocr_text": "", "legibility": "high"}),
        "reconcile_meds": lambda *_: ToolResult.success({"added": [], "stopped": [], "continued": []}),
        "drug_interaction_lookup": lambda *_: ToolResult.success([]),
    }


def test_never_exceeds_step_cap():
    # Policy that never emits -> must be stopped by the cap (or stall).
    def never_done(state: AgentState, schemas):
        # vary args slightly so stall doesn't trigger before the cap
        return Action(reasoning="busywork", action="ask_open_question",
                      args={"section": "procedures", "question": f"q{state.step}"},
                      expected_signal="none")

    agent = DischargeAgent("t", never_done, _stub_tools(), _tracer(), max_steps=10)
    state = agent.run(_index())
    assert state.step <= 10
    assert state.done is True  # finalized safely at the cap
    assert any(f.reason in ("step_cap_reached", "stalled") for f in state.flags)


def test_stall_detection_fires_before_cap():
    # Policy that produces the SAME no-op every step -> stall should fire.
    def noop(state, schemas):
        return Action(reasoning="repeat", action="flag_for_review",
                      args={"section": "_global", "reason": "x", "detail": "same"},
                      expected_signal="none")

    agent = DischargeAgent("t", noop, _stub_tools(), _tracer(), max_steps=100)
    state = agent.run(_index())
    assert state.done is True
    assert state.step < 100  # stopped well before the hard cap
    assert any(f.reason == "stalled" for f in state.flags)


def test_emit_blocked_until_meds_reconciled():
    # Emitting before reconcile_meds has run must be blocked; after reconciling,
    # a clean emit succeeds.
    calls = {"n": 0}

    def policy(state, schemas):
        calls["n"] += 1
        if calls["n"] == 1:
            return Action(reasoning="try to finish early", action="emit_draft", args={},
                          expected_signal="finish")
        if calls["n"] == 2:
            return Action(reasoning="reconcile first", action="reconcile_meds",
                          args={"admission_meds": ["TAB PAN"], "discharge_meds": ["TAB RACIPER"]},
                          expected_signal="diff meds")
        return Action(reasoning="now finish", action="emit_draft", args={}, expected_signal="finish")

    agent = DischargeAgent("t", policy, _stub_tools(), _tracer(), max_steps=10)
    state = agent.run(_index())
    assert state.done is True
    assert state.tool_call_counts.get("reconcile_meds", 0) >= 1
    # The first emit must have been blocked (not finalized on call #1).
    assert calls["n"] >= 3


@pytest.mark.parametrize("lookup_fails, reason, severity", [
    (False, "drug_interaction", "escalate"),
    (True, "interaction_check_failed", "review"),
])
def test_discharge_list_is_checked_for_interactions_if_the_agent_did_not(
    monkeypatch, lookup_fails, reason, severity
):
    meds = "1. TAB. OFLOX 200MG 1-0-1\n2. TAB. EMESET 8MG 1-0-1"
    monkeypatch.setattr(verification, "_ocr_lookup_for", lambda patient_id: lambda page_no: meds)

    def policy(state, schemas):
        if not state.sections["discharge_medications"].value:
            return Action(reasoning="record", action="update_section", expected_signal="x",
                          args={"section": "discharge_medications", "value": meds, "status": "sourced",
                                "citations": [{"page_no": 1, "quote": meds}]})
        if state.tool_call_counts.get("reconcile_meds", 0) == 0:
            return Action(reasoning="reconcile", action="reconcile_meds",
                          args={"admission_meds": [], "discharge_meds": []}, expected_signal="x")
        return Action(reasoning="finish", action="emit_draft", args={}, expected_signal="finish")

    registry = _stub_tools()
    registry["drug_interaction_lookup"] = tools.with_robustness(
        tools._raw_drug_interaction_lookup, tool_name="lookup", failure_rate=0.0, force_fail=lookup_fails
    )
    state = DischargeAgent("t", policy, registry, _tracer(), max_steps=10).run(_index())
    assert state.sections["discharge_medications"].status.value == "sourced"
    assert [(f.reason, f.severity) for f in state.flags] == [(reason, severity)]


def test_repeated_open_question_auto_flags():
    # Asking the same question 2+ times must auto-convert into a clinician flag.
    def policy(state, schemas):
        if state.tool_call_counts.get("reconcile_meds", 0) == 0:
            return Action(reasoning="reconcile", action="reconcile_meds",
                          args={"admission_meds": [], "discharge_meds": []}, expected_signal="x")
        return Action(reasoning="ask again", action="ask_open_question",
                      args={"section": "discharge_medications", "question": "why changed?"},
                      expected_signal="reason")

    agent = DischargeAgent("t", policy, _stub_tools(), _tracer(), max_steps=12)
    state = agent.run(_index())
    assert any(f.reason == "unresolved_after_search" for f in state.flags)


def test_emit_gate_blocks_unverifiable_then_allows_clean():
    # An unsupported 'sourced' value must be stripped at the verification gate;
    # an honest 'missing' then allows a clean emit. (Reconcile first to pass the
    # medication-reconciliation gate.)
    calls = {"n": 0}

    def policy(state, schemas):
        calls["n"] += 1
        if calls["n"] == 1:
            return Action(reasoning="reconcile", action="reconcile_meds",
                          args={"admission_meds": [], "discharge_meds": []}, expected_signal="x")
        if calls["n"] == 2:
            return Action(
                reasoning="claim something unsupported",
                action="update_section",
                args={"section": "principal_diagnosis", "value": "Sepsis",
                      "status": "sourced", "citations": [{"page_no": 1, "quote": "sepsis"}]},
                expected_signal="fill diagnosis",
            )
        if calls["n"] == 3:
            return Action(reasoning="try to finalize", action="emit_draft", args={},
                          expected_signal="finish")
        if calls["n"] == 4:
            return Action(reasoning="cannot verify; mark missing",
                          action="update_section",
                          args={"section": "principal_diagnosis", "value": None, "status": "missing"},
                          expected_signal="honesty")
        return Action(reasoning="finalize clean", action="emit_draft", args={}, expected_signal="finish")

    agent = DischargeAgent("t", policy, _stub_tools(), _tracer(), max_steps=10)
    state = agent.run(_index())
    assert state.done is True
    # The unsupported 'Sepsis' must never survive as a confident value.
    assert state.sections["principal_diagnosis"].value in (None,)
    assert state.sections["principal_diagnosis"].status.value in ("missing",)
