"""The from-scratch agent loop (Hard requirements #1, #5, #6, #7, #9).

plan -> act -> observe -> re-plan, with a hard step cap and stall detection.
There is NO fixed pipeline: each step the policy (the LLM, or a stub for tests)
is handed the full state and the tool registry and chooses ONE action. Tool use
is driven by the open-questions the agent generates, not by page types.

The only hardcoded control flow is the loop scaffold itself: budget, stall
check, and the verification gate on `emit_draft`. Everything clinical is a
decision the policy makes and the trace records.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

from . import config, provenance, verification
from .schema import (
    Action,
    AgentState,
    Citation,
    ConflictEntry,
    Field,
    FieldStatus,
    Flag,
    OpenQuestion,
    SECTION_ORDER,
    ToolResult,
)
from .trace import Tracer


# A Policy maps (state, tool_schemas) -> Action. The LLM is one policy; the
# stub used in tests is another. This is what lets us prove loop mechanics
# deterministically before spending tokens.
Policy = Callable[[AgentState, list[dict[str, Any]]], Action]


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "action": "extract_page",
        "args": {"page_no": "int — page from the index to deep-read"},
        "use_when": "you need the full text/fields of a page you have not extracted",
    },
    {
        "action": "update_section",
        "args": {
            "section": f"one of {SECTION_ORDER}",
            "value": "the value, exactly as supported by the document",
            "status": "sourced | pending | missing | conflict",
            "citations": "[{page_no, quote}] — quote MUST be verbatim from that page",
            "conflict_set": "[{value, page_no, quote}] when status=conflict",
            "reason": "optional (e.g. documented reason a med changed)",
        },
        "use_when": "you can fill or update a required section from evidence",
    },
    {
        "action": "reconcile_meds",
        "args": {"admission_meds": "[str]", "discharge_meds": "[str]"},
        "use_when": "you have both admission and discharge medication lists",
    },
    {
        "action": "drug_interaction_lookup",
        "args": {"meds": "[str] — discharge medication names"},
        "use_when": "you want to check the discharge regimen for interactions",
    },
    {
        "action": "ask_open_question",
        "args": {"section": "str", "question": "str"},
        "use_when": "something must be resolved before the draft is safe (e.g. a med changed with no reason)",
    },
    {
        "action": "flag_for_review",
        "args": {"section": "str", "reason": "machine code", "detail": "str", "severity": "review|escalate"},
        "use_when": "a conflict, safety concern, or unresolved item needs the clinician — surface it, never bury it",
    },
    {
        "action": "emit_draft",
        "args": {},
        "use_when": "every section is filled, pending, missing, or conflict, and open questions are resolved or flagged",
    },
]


def _parse_field(args: dict[str, Any]) -> Field:
    status = FieldStatus(args.get("status", "missing"))
    citations = [
        Citation(page_no=int(c["page_no"]), quote=str(c.get("quote", "")))
        for c in args.get("citations", []) or []
    ]
    conflict_set = [
        ConflictEntry(value=str(c["value"]), page_no=int(c["page_no"]), quote=str(c.get("quote", "")))
        for c in args.get("conflict_set", []) or []
    ]
    value = args.get("value")
    return Field(
        value=value,
        status=status,
        citations=citations,
        conflict_set=conflict_set,
        reason=args.get("reason"),
    )


class DischargeAgent:
    def __init__(
        self,
        patient_id: str,
        policy: Policy,
        tools: dict[str, Callable[..., ToolResult]],
        tracer: Tracer,
        max_steps: int = config.MAX_STEPS,
    ):
        self.patient_id = patient_id
        self.policy = policy
        self.tools = tools
        self.tracer = tracer
        self.max_steps = max_steps
        self.stall = verification.StallDetector()
        self._emit_blocks = 0  # times the agent tried to emit before reconciling

    def run(self, page_index: list) -> AgentState:
        state = AgentState(
            goal=(
                "Produce a structured, clinically-safe discharge-summary DRAFT for "
                "clinician review. Never invent facts; mark unknowns missing/pending; "
                "flag conflicts and med changes without a documented reason."
            ),
            patient_id=self.patient_id,
        )
        state.page_index = page_index
        state.ensure_sections()

        while not state.done and state.step < self.max_steps:
            state.step += 1
            action = self.policy(state, TOOL_SCHEMAS)
            next_decision = self._execute(state, action)

            # Stall detection: force a graceful finish if no progress.
            if self.stall.update(verification.state_signature(state)):
                self.tracer.note(state.step, "stalled", "No progress; forcing draft emission.")
                state.flags.append(
                    Flag(section="_global", reason="stalled",
                         detail="Agent made no progress; draft emitted early for review.",
                         severity="review")
                )
                self._finalize(state)
                break

            if action.action == "emit_draft" and state.done:
                break

        if not state.done:
            # Hit the hard cap without a clean emit. Finalize safely anyway.
            self.tracer.note(state.step, "step_cap",
                             f"Reached MAX_STEPS={self.max_steps}; finalizing with current evidence.")
            state.flags.append(
                Flag(section="_global", reason="step_cap_reached",
                     detail="Step cap reached before completion; review incomplete sections.",
                     severity="review")
            )
            self._finalize(state)
        return state

    # --- action dispatch ---------------------------------------------------

    def _execute(self, state: AgentState, action: Action) -> str:
        a = action.action
        result: Any = None
        next_decision = "continue"

        if a == "extract_page":
            result, next_decision = self._do_extract(state, action.args)
        elif a == "update_section":
            result, next_decision = self._do_update_section(state, action.args)
        elif a in ("reconcile_meds", "drug_interaction_lookup"):
            result, next_decision = self._do_tool(state, a, action.args)
        elif a == "ask_open_question":
            result, next_decision = self._do_open_question(state, action.args)
        elif a == "flag_for_review":
            result, next_decision = self._do_flag(state, action.args)
        elif a == "emit_draft":
            result, next_decision = self._do_emit(state)
        else:
            result = {"error": f"unknown action '{a}'"}
            next_decision = "ignore unknown action and re-plan"

        self.tracer.record(
            step=state.step,
            reasoning=action.reasoning,
            action=a,
            inputs=action.args,
            expected_signal=action.expected_signal,
            result=result if not isinstance(result, ToolResult) else result.to_dict(),
            next_decision=next_decision,
        )
        return next_decision

    def _budget_ok(self, state: AgentState, tool: str) -> bool:
        n = state.tool_call_counts.get(tool, 0)
        cap = config.MAX_EXTRACT_CALLS if tool == "extract_page" else config.MAX_CALLS_PER_TOOL
        return n < cap

    def _do_extract(self, state: AgentState, args: dict) -> tuple[Any, str]:
        page_no = int(args.get("page_no", 0))
        if not self._budget_ok(state, "extract_page"):
            return ({"error": "extract_page budget exhausted"},
                    "STOP extracting. Use update_section to RECORD the fields you already "
                    "have for every section, then emit_draft.")
        state.tool_call_counts["extract_page"] = state.tool_call_counts.get("extract_page", 0) + 1
        res: ToolResult = self.tools["extract_page"](page_no)
        if not res.ok:
            state.tool_failures.append({"tool": "extract_page", "page_no": page_no, "error": res.error_kind})
            state.add_observation("extract_page_failed", {"page_no": page_no, "error": res.error_kind})
            return res, f"page {page_no} read failed ({res.error_kind}); retry later or use another source"
        # mark extracted; expose ocr + fields as an observation the policy can use
        for p in state.page_index:
            if p.page_no == page_no:
                p.extracted = True
        data = res.data
        # Persist the extracted fields so they remain available to record even
        # after this observation scrolls out of the recent-observations window.
        state.extracted_fields[page_no] = data.get("fields", [])
        if res.attempts > 1:
            # surface transparent recovery so the trace shows retry-then-succeed
            self.tracer.note(state.step, "tool_recovered",
                             f"extract_page(p{page_no}) succeeded after {res.attempts} attempts (transient failures retried).")
        state.add_observation(
            "page_extracted",
            {"page_no": page_no, "legibility": data.get("legibility"),
             "fields": data.get("fields", []), "notes": data.get("notes", ""),
             "ocr_excerpt": (data.get("ocr_text") or "")[:400]},
            page_refs=[page_no],
        )
        recovered = f" (recovered after {res.attempts} attempts)" if res.attempts > 1 else ""
        return ({"page_no": page_no, "field_count": len(data.get("fields", [])), "attempts": res.attempts},
                f"now RECORD relevant fields via update_section{recovered}")

    def _do_update_section(self, state: AgentState, args: dict) -> tuple[Any, str]:
        section = args.get("section")
        if section not in state.sections:
            return {"error": f"unknown section '{section}'"}, "pick a valid section"
        fld = _parse_field(args)
        state.sections[section] = fld
        return {"section": section, "status": fld.status.value, "value": fld.value}, \
            "section recorded; provenance will be verified at emit time"

    def _do_tool(self, state: AgentState, tool: str, args: dict) -> tuple[Any, str]:
        if not self._budget_ok(state, tool):
            return {"error": f"{tool} budget exhausted"}, "stop calling this tool"
        state.tool_call_counts[tool] = state.tool_call_counts.get(tool, 0) + 1
        if tool == "reconcile_meds":
            res = self.tools[tool](args.get("admission_meds", []), args.get("discharge_meds", []))
        else:
            res = self.tools[tool](args.get("meds", []))

        if not res.ok:
            state.tool_failures.append({"tool": tool, "error": res.error_kind})
            state.add_observation(f"{tool}_failed", {"error": res.error_kind})
            return res, f"{tool} failed ({res.error_kind}); retry or proceed and flag as unchecked"

        state.add_observation(tool, res.data)
        # Surface a safety escalation automatically only by RECORDING it as an
        # observation; the *decision* to escalate remains an agent action.
        if tool == "drug_interaction_lookup" and res.data:
            return res, "interactions found — decide whether to flag_for_review/escalate"
        if tool == "reconcile_meds":
            return res, "review added/stopped meds; for changes with no reason, ask_open_question then flag"
        return res, "empty result is a fact (none found); proceed"

    def _do_open_question(self, state: AgentState, args: dict) -> tuple[Any, str]:
        question = args.get("question", "")
        section = args.get("section", "_global")
        # Dedupe: re-asking the same question is not progress. Track how many
        # times each question has been (re-)asked.
        for q in state.open_questions:
            if q.question.strip().lower() == question.strip().lower():
                q.ask_count += 1
                # Control safeguard: after repeated re-asks with no resolution,
                # the LOOP converts the unresolved question into a clinician flag
                # so it is surfaced (not buried) and we stop spinning. This is the
                # system enforcing progress, not a clinical judgement — the flag
                # explicitly says the answer was NOT found in the documents.
                if q.ask_count >= 2 and q.status == "open":
                    q.status = "flagged"
                    flag = Flag(
                        section=section,
                        reason="unresolved_after_search",
                        detail=(f"Could not find documentation answering: “{question}”. "
                                f"Surfaced for clinician review (not resolved by the agent)."),
                        severity="review",
                    )
                    state.flags.append(flag)
                    return ({"id": q.id, "auto_flagged": True},
                            "Unresolved question auto-flagged for clinician. Move on to "
                            "remaining empty sections, then emit_draft.")
                return ({"id": q.id, "duplicate": True},
                        f"You already asked {q.id}. Do NOT ask again — either extract a "
                        f"page that documents the answer, or flag_for_review and move on.")
        qid = f"q{len(state.open_questions) + 1}"
        state.open_questions.append(OpenQuestion(id=qid, section=section, question=question))
        return ({"id": qid},
                "Try to answer by re-reading a relevant page; if no answer is "
                "documented, flag_for_review and continue — do not re-ask.")

    def _do_flag(self, state: AgentState, args: dict) -> tuple[Any, str]:
        flag = Flag(
            section=args.get("section", "_global"),
            reason=args.get("reason", "review"),
            detail=args.get("detail", ""),
            severity=args.get("severity", "review"),
        )
        state.flags.append(flag)
        # mark any matching open question as flagged/answered-by-escalation
        for q in state.open_questions:
            if q.section == flag.section and q.status == "open":
                q.status = "answered"
        return flag.to_dict(), "item surfaced for clinician; continue"

    def _do_emit(self, state: AgentState) -> tuple[Any, str]:
        # Medication-reconciliation gate (Hard requirement #5): a discharge
        # summary must not be finalized before admission vs discharge meds have
        # been reconciled. The agent is asked to reconcile itself; if it insists
        # on emitting without doing so, the LOOP performs the mandatory
        # reconciliation as a backstop (a safety control, not a clinical call)
        # and flags any change it cannot find a documented reason for.
        if state.tool_call_counts.get("reconcile_meds", 0) == 0:
            self._emit_blocks = getattr(self, "_emit_blocks", 0) + 1
            if self._emit_blocks < 2:
                return ({"blocked": "reconciliation_required"},
                        "You must call reconcile_meds (admission vs discharge medications) "
                        "and address any changes before emitting. Reconcile now.")
            # backstop: force the reconciliation step the agent skipped
            self._forced_reconciliation(state)

        verified, new_flags, passed = verification.verify_emit(state)
        state.sections = verified
        if not passed:
            # Inject the failure back as an observation and DO NOT finalize.
            for f in new_flags:
                state.add_observation("verification_failed", f.to_dict(), )
            state.flags.extend(new_flags)
            self.tracer.note(state.step, "verification_failed",
                             f"{len(new_flags)} field(s) unverifiable; re-planning instead of finalizing.")
            return {"passed": False, "issues": [f.to_dict() for f in new_flags]}, \
                "fix or downgrade unverifiable fields, then emit again"
        # passed (or only soft flags, see provenance.SOFT_REASONS)
        for f in new_flags:
            if f not in state.flags:
                state.flags.append(f)
        # Same kind of backstop as the reconciliation gate: the discharge list
        # never goes out without an interaction check.
        if state.tool_call_counts.get("drug_interaction_lookup", 0) == 0:
            self._forced_interaction_check(state)
        state.done = True
        self.tracer.note(state.step, "verified", "Draft passed provenance verification.")
        return {"passed": True}, "draft finalized for clinician review"

    @staticmethod
    def _discharge_meds(state: AgentState) -> list[str]:
        fld = state.sections.get("discharge_medications")
        if not fld or not fld.value:
            return []
        return [ln.strip(" 0123456789.") for ln in fld.value.splitlines() if ln.strip()]

    def _forced_interaction_check(self, state: AgentState) -> None:
        """Backstop interaction check when the agent never ran one."""
        meds = self._discharge_meds(state)
        if not meds:
            return
        state.tool_call_counts["drug_interaction_lookup"] = 1
        res = self.tools["drug_interaction_lookup"](meds)
        state.add_observation("forced_interaction_check", res.data if res.ok else {"error": res.error_kind})
        if not res.ok:
            state.flags.append(
                Flag(section="discharge_medications", reason="interaction_check_failed",
                     detail="The drug interaction check failed, so the discharge list is unchecked.",
                     severity="review")
            )
        for hit in res.data or []:
            state.flags.append(
                Flag(section="discharge_medications", reason="drug_interaction",
                     detail=f"{' + '.join(hit['drugs'])} ({hit['severity']}): {hit['note']}",
                     severity="escalate")
            )
        self.tracer.note(state.step, "forced_interaction_check",
                         f"Backstop interaction check run; {len(res.data or [])} interaction(s) flagged.")

    def _forced_reconciliation(self, state: AgentState) -> None:
        """Backstop med reconciliation when the agent tried to emit without it.

        Gathers discharge meds from the recorded section and admission meds from
        any extracted medication_record pages, runs the reconcile tool, and
        surfaces a flag for changes (since no documented reason was attached).
        The system enforces the SAFETY STEP; it does not invent clinical content.
        """
        discharge_meds = self._discharge_meds(state)

        admission_meds: list[str] = []
        med_pages = [p.page_no for p in state.page_index if p.doc_type_guess == "medication_record" and p.extracted]
        for pg in med_pages:
            for f in state.extracted_fields.get(pg, []):
                val = str(f.get("value", ""))
                if val:
                    admission_meds.append(val)

        state.tool_call_counts["reconcile_meds"] = state.tool_call_counts.get("reconcile_meds", 0) + 1
        res = self.tools["reconcile_meds"](admission_meds, discharge_meds)
        data = res.data if res.ok else {"added": [], "stopped": [], "continued": []}
        state.add_observation("forced_reconciliation", data)
        changed = (data.get("added") or []) + (data.get("stopped") or [])
        if changed:
            state.flags.append(
                Flag(
                    section="discharge_medications",
                    reason="med_change_no_documented_reason",
                    detail=(
                        "Medication changes between admission and discharge were detected "
                        f"(added/stopped: {', '.join(changed[:8])}) with no documented reason "
                        "found in the notes. Reconcile before finalizing."
                    ),
                    severity="review",
                )
            )
        self.tracer.note(state.step, "forced_reconciliation",
                         f"Backstop reconciliation run; {len(changed)} change(s) flagged.")

    def _finalize(self, state: AgentState) -> None:
        """Force a safe finalize (stall/cap path): strip anything unverifiable."""
        verified, new_flags, _ = verification.verify_emit(state)
        state.sections = verified
        for f in new_flags:
            if f not in state.flags:
                state.flags.append(f)
        state.done = True
