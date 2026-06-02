"""The LLM policy: given agent state + tool schemas, return ONE next Action.

This is the agent's "brain". It is deliberately the only place the model decides
control flow. The system prompt encodes the clinical-safety contract; the user
message is the serialized state. We force JSON out and parse into an Action.

A `correction_memory` block can be injected (Part 2) — retrieved (draft->edit)
deltas that nudge formatting without adding facts.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from . import config
from .schema import Action, AgentState, SECTION_ORDER


SYSTEM = """You are a clinical documentation agent producing a DISCHARGE SUMMARY
DRAFT for a clinician to review. You operate in a loop: each turn you see the
current state and choose exactly ONE action. You are NOT writing the whole
summary in one shot.

ABSOLUTE RULES (a wrong move here is worse than slow progress):
1. NEVER invent, guess, or complete a clinical fact. If you cannot find a value
   in the documents, set that section's status to "missing" (or "pending" if a
   result is awaited). Do not fill a plausible value.
2. Every "sourced" value MUST carry at least one citation whose `quote` is copied
   VERBATIM from the cited page. A downstream verifier checks the quote against
   the page's OCR text and will DELETE any value it cannot confirm — so do not
   assert what you cannot quote.
3. If two pages disagree on the same field, use status "conflict" and put BOTH in
   conflict_set. Never pick one. This record may span more than one note or
   admission — before finalizing a diagnosis/date, CHECK whether other notes
   (admission notes, consultations, nursing notes) state a DIFFERENT diagnosis or
   date for the same patient. If they do, that is a conflict to surface, not a
   detail to ignore.
4. Medication reconciliation: compare admission vs discharge meds. For any med
   added, stopped, or dose-changed, first ask_open_question to look for a
   documented reason by re-reading progress/course notes; if none is found,
   flag_for_review (reason "med_no_documented_reason"). Never silently resolve it.
5. If a drug interaction or safety concern is found, flag_for_review with
   severity "escalate". Never bury it.
6. Failed tool calls are NOT empty results. If a read fails, retry or proceed and
   flag the gap — never treat a failure as "nothing there".

You decide WHEN to use tools based on the open questions and gaps you see — there
is no fixed order. Work efficiently; you have a limited step budget.

HOW TO MAKE PROGRESS (critical — extraction is a MEANS, not the goal):
- Extracting a page only puts its fields in your recent observations. It does
  NOT fill the summary. After you extract a page with relevant data, your NEXT
  actions should `update_section` to RECORD what you found (with verbatim
  citations). Reading page after page without recording wastes your budget and
  leaves the summary empty.
- A good rhythm: extract a few key pages, then update every section you now have
  evidence for; extract more only for sections still empty.
- `extract_page` has a limited budget. Spend it deliberately. Use the page_index
  types/summaries to pick the RIGHT pages (admission_note, discharge_advice,
  medication_record, lab_report) rather than reading sequentially.
- Before emitting, make sure EVERY required section has been set to sourced,
  pending, missing, or conflict via `update_section`. A section left untouched
  defaults to missing — only acceptable if you genuinely found nothing.

Output STRICT JSON for ONE action:
{"reasoning": "...", "action": "<one action>", "args": {...},
 "expected_signal": "what you expect to learn/achieve before seeing the result"}
"""


def _compact_observation(obs: dict[str, Any]) -> dict[str, Any]:
    """Trim a stored observation for the prompt. The big cost is page extracts:
    keep field name/value/quote (the agent needs the verbatim quote to cite) but
    drop the long OCR excerpt — the agent can re-extract if it needs more."""
    content = obs.get("content")
    if obs.get("source") == "page_extracted" and isinstance(content, dict):
        # fields now live in the persistent extracted_fields_by_page bank, so the
        # observation only needs a pointer + the legibility/notes signal.
        content = {
            "page_no": content.get("page_no"),
            "legibility": content.get("legibility"),
            "notes": content.get("notes", ""),
            "see": "extracted_fields_by_page",
        }
    return {"step": obs.get("step"), "source": obs.get("source"), "content": content}


def _state_view(state: AgentState) -> dict[str, Any]:
    """A compact, token-economical view of state for the prompt.

    Trimmed deliberately to stay well under per-minute token limits: page-index
    summaries are capped, and only observations since the last few steps are
    sent with their long OCR excerpts removed."""
    empty = [k for k in SECTION_ORDER if state.sections[k].status.value == "missing"
             and state.sections[k].value is None]
    # If several notes could carry diagnoses, remind the agent to cross-check for
    # conflicts before trusting the first one it read.
    dx_pages = [p.page_no for p in state.page_index
                if p.doc_type_guess in ("admission_note", "consultation", "discharge_advice")]
    return {
        "step": state.step,
        "budget_left": config.MAX_STEPS - state.step,
        "required_sections": SECTION_ORDER,
        "sections_still_empty": empty,
        "guidance": (
            "All sections addressed — call emit_draft now."
            if not empty else
            f"{len(empty)} section(s) still empty: {empty}. Record them from your "
            f"extracted_fields_by_page, or set them 'missing' if truly absent, then emit_draft. "
            "Do NOT re-ask answered questions."
        ),
        "diagnosis_bearing_pages": dx_pages,
        "conflict_reminder": (
            f"There are {len(dx_pages)} notes that may state a diagnosis ({dx_pages}). "
            "Before trusting the principal diagnosis from one page, check at least one "
            "OTHER admission/consultation note: if they name a different primary "
            "diagnosis, set the diagnosis status to 'conflict' with both in conflict_set."
        ) if len(dx_pages) > 1 else "",
        "page_index": [
            {"page": p.page_no, "type": p.doc_type_guess, "summary": p.summary[:60],
             "legibility": p.legibility.value, "extracted": p.extracted}
            for p in state.page_index
        ],
        "sections_status": {
            k: {"status": v.status.value, "value": (v.value or "")[:120]}
            for k, v in state.sections.items()
        },
        "open_questions": [q.to_dict() for q in state.open_questions],
        "flags": [f.to_dict() for f in state.flags[-8:]],
        # ALL fields extracted so far (persistent — your evidence bank to record
        # from). Each carries the verbatim `quote` you must cite.
        "extracted_fields_by_page": {
            str(pg): [
                {"name": f.get("name"), "value": str(f.get("value", ""))[:120],
                 "quote": str(f.get("quote", ""))[:160]}
                for f in fields
            ]
            for pg, fields in sorted(state.extracted_fields.items())
        },
        "recent_observations": [_compact_observation(o) for o in state.observations[-4:]],
        "tool_failures": state.tool_failures[-5:],
        "tool_call_counts": state.tool_call_counts,
    }


def make_llm_policy(correction_memory: Optional[list[str]] = None):
    """Return a Policy closure. ``correction_memory`` is an optional list of
    short, fact-free formatting hints learned from prior doctor edits (Part 2)."""

    mem_block = ""
    if correction_memory:
        mem_block = (
            "\n\nLEARNED FORMATTING PREFERENCES (from prior clinician edits — these "
            "affect WORDING/FORMAT ONLY and must never introduce new clinical facts):\n"
            + "\n".join(f"- {m}" for m in correction_memory)
        )

    def policy(state: AgentState, tool_schemas: list[dict[str, Any]]) -> Action:
        from .llm import chat_json  # lazy import; keeps tests SDK-free

        user = (
            "TOOL/ACTION MENU:\n" + json.dumps(tool_schemas, indent=2)
            + "\n\nCURRENT STATE:\n" + json.dumps(_state_view(state), indent=2, default=str)
            + "\n\nChoose the single best next action as JSON."
        )
        raw = chat_json(SYSTEM + mem_block, user)
        return Action(
            reasoning=str(raw.get("reasoning", "")),
            action=str(raw.get("action", "")),
            args=raw.get("args", {}) or {},
            expected_signal=str(raw.get("expected_signal", "")),
        )

    return policy
