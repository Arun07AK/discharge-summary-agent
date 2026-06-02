"""The emit-draft gate and loop-control helpers (Hard requirements #3, #9).

`verify_emit` runs the provenance pass over the agent's sections before a draft
is allowed out. `state_signature` + `StallDetector` catch a loop that stops
making progress even before the hard step cap is reached.
"""

from __future__ import annotations

import hashlib
import json

from . import config, ingestion, provenance
from .schema import AgentState, Field, Flag, Legibility


def _ocr_lookup_for(patient_id: str):
    def lookup(page_no: int):
        return ingestion.get_cached_ocr(page_no, patient_id)

    return lookup


def _legibility_lookup_for(state: AgentState):
    by_page = {p.page_no: p.legibility for p in state.page_index}

    def lookup(page_no: int) -> Legibility:
        return by_page.get(page_no, Legibility.HIGH)

    return lookup


def verify_emit(state: AgentState) -> tuple[dict[str, Field], list[Flag], bool]:
    """Verify the draft. Returns (verified sections, new flags, passed).

    `passed` is False if any sourced field failed verification — the agent loop
    re-plans rather than finalizing. Even when it ultimately emits at the step
    cap, unverifiable values are stripped, so a failed verification can never
    produce a confident clinical claim.
    """
    verified, flags = provenance.verify_draft(
        state.sections,
        ocr_lookup=_ocr_lookup_for(state.patient_id),
        legibility_lookup=_legibility_lookup_for(state),
    )
    passed = len(flags) == 0 or all(
        f.reason == "low_confidence_source" for f in flags
    )
    return verified, flags, passed


def state_signature(state: AgentState) -> str:
    """Hash of the parts of state that represent *progress*. If this is
    unchanged across steps, the agent is stalling."""
    payload = {
        "sections": {k: (v.value, v.status.value) for k, v in state.sections.items()},
        # open questions and flags as SETS — re-asking or re-flagging the same
        # thing is not progress, so duplicates must not change the signature.
        "open": sorted({(q.section, q.question, q.status) for q in state.open_questions}),
        "flags": sorted({(f.section, f.reason) for f in state.flags}),
        "extracted": sorted(p.page_no for p in state.page_index if p.extracted),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


class StallDetector:
    def __init__(self, patience: int = config.STALL_PATIENCE):
        self.patience = patience
        self._last = None
        self._strikes = 0

    def update(self, sig: str) -> bool:
        """Return True if the agent has stalled (no progress for `patience` steps)."""
        if sig == self._last:
            self._strikes += 1
        else:
            self._strikes = 0
            self._last = sig
        return self._strikes >= self.patience
