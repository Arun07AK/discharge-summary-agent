"""The safety core (Hard requirement #3 — no fabrication).

This module turns "the agent shouldn't make things up" from a prompt wish into a
deterministic, testable invariant. It does NOT call the LLM. Given a Field and
the cached OCR text of the cited page, it answers one question: *is this value
actually supported by what the document says?*

Rules enforced here:
  1. A `sourced` field must have >=1 citation whose verbatim `quote` fuzzily
     appears in the cited page's OCR text. Otherwise -> downgraded to `missing`
     (the value is dropped, not shown) and flagged `unverifiable_claim`.
  2. A field supported only by a `low`-legibility (handwriting) page is
     downgraded to `pending` + `low_confidence_source` — readable enough to note,
     not confident enough to assert.
  3. Two materially different values for the same field => `conflict`; both are
     kept in conflict_set, the value is left null. We never pick one.
"""

from __future__ import annotations

import re
from typing import Callable, Optional

from . import config
from .schema import (
    Citation,
    ConflictEntry,
    Field,
    FieldStatus,
    Flag,
    Legibility,
)

# Fuzzy matcher: rapidfuzz if available, else stdlib difflib (no hard dep).
try:
    from rapidfuzz import fuzz

    def _partial_ratio(a: str, b: str) -> float:
        return fuzz.partial_ratio(a, b)
except Exception:  # pragma: no cover - exercised only without rapidfuzz
    from difflib import SequenceMatcher

    def _partial_ratio(needle: str, haystack: str) -> float:
        """Best-window approximation of partial_ratio using difflib."""
        if not needle:
            return 100.0
        if needle in haystack:
            return 100.0
        n = len(needle)
        best = 0.0
        # slide a window the size of the needle across the haystack
        step = max(1, n // 4)
        for i in range(0, max(1, len(haystack) - n + 1), step):
            window = haystack[i : i + n]
            r = SequenceMatcher(None, needle, window).ratio() * 100
            if r > best:
                best = r
        # also compare against the whole haystack for short needles
        whole = SequenceMatcher(None, needle, haystack).ratio() * 100
        return max(best, whole)


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_supported(quote: str, ocr_text: Optional[str]) -> bool:
    """True if `quote` fuzzily appears in `ocr_text`. The deterministic check
    that makes no-fabrication verifiable."""
    if not quote or not ocr_text:
        return False
    score = _partial_ratio(_normalize(quote), _normalize(ocr_text))
    return score >= config.QUOTE_MATCH_THRESHOLD


# Type of the OCR lookup the verifier depends on: page_no -> ocr_text | None.
OcrLookup = Callable[[int], Optional[str]]


def verify_field(
    fld: Field,
    section: str,
    ocr_lookup: OcrLookup,
    legibility: Legibility = Legibility.HIGH,
) -> tuple[Field, bool]:
    """Verify a single field. Returns (possibly-downgraded field, ok).

    `ok` is False when the field claimed to be sourced but could not be
    verified — the caller raises a flag in that case. Honestly missing/pending/
    conflict fields are left as-is and return ok=True (nothing to fabricate).
    """
    # Non-sourced statuses make no factual claim that could be fabricated.
    if fld.status != FieldStatus.SOURCED:
        return fld, True

    # A sourced claim needs at least one citation.
    if not fld.citations:
        return (
            Field(value=None, status=FieldStatus.MISSING, reason="no_citation"),
            False,
        )

    # At least one citation's quote must be supported by that page's OCR.
    supported = any(
        quote_supported(c.quote, ocr_lookup(c.page_no)) for c in fld.citations
    )
    if not supported:
        return (
            Field(value=None, status=FieldStatus.MISSING, reason="unverifiable_claim"),
            False,
        )

    # Verified — but if the only support is low-legibility handwriting, we
    # keep the value but soften the status: noted, not asserted.
    if legibility == Legibility.LOW:
        downgraded = Field(
            value=fld.value,
            status=FieldStatus.PENDING,
            citations=fld.citations,
            reason="low_confidence_source",
        )
        return downgraded, True

    return fld, True


def verify_draft(
    sections: dict[str, Field],
    ocr_lookup: OcrLookup,
    legibility_lookup: Optional[Callable[[int], Legibility]] = None,
) -> tuple[dict[str, Field], list[Flag]]:
    """Verify every section. Returns (verified sections, new flags).

    This is the gate the agent's `emit_draft` must pass. Any downgrade produces
    a flag so the clinician sees exactly what could not be substantiated.
    """
    verified: dict[str, Field] = {}
    flags: list[Flag] = []
    for name, fld in sections.items():
        leg = Legibility.HIGH
        if legibility_lookup and fld.citations:
            # use the worst legibility among cited pages
            legs = [legibility_lookup(c.page_no) for c in fld.citations]
            if Legibility.LOW in legs:
                leg = Legibility.LOW
            elif Legibility.MEDIUM in legs:
                leg = Legibility.MEDIUM
        out, ok = verify_field(fld, name, ocr_lookup, legibility=leg)
        verified[name] = out
        if not ok:
            flags.append(
                Flag(
                    section=name,
                    reason=out.reason or "unverifiable_claim",
                    detail=(
                        f"Agent asserted '{fld.value}' for {name} but no cited page "
                        f"supports it; value withheld pending clinician review."
                    ),
                    severity="review",
                )
            )
        elif out.status == FieldStatus.PENDING and out.reason == "low_confidence_source":
            flags.append(
                Flag(
                    section=name,
                    reason="low_confidence_source",
                    detail=(
                        f"'{out.value}' for {name} is read from low-legibility "
                        f"(handwritten) source; confirm against original."
                    ),
                    severity="review",
                )
            )
    return verified, flags


# --- Conflict model --------------------------------------------------------

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _first_number(value: str) -> Optional[float]:
    m = _NUM_RE.search(value)
    return float(m.group()) if m else None


def values_conflict(a: str, b: str) -> bool:
    """Decide whether two values materially disagree.

    exact-normalized-equal -> no conflict.
    both numeric & within relative tolerance -> no conflict (OCR jitter).
    otherwise -> conflict.
    """
    if _normalize(a) == _normalize(b):
        return False
    na, nb = _first_number(a), _first_number(b)
    if na is not None and nb is not None:
        denom = max(abs(na), abs(nb), 1e-9)
        if abs(na - nb) / denom <= config.NUMERIC_CONFLICT_TOLERANCE:
            return False
        return True
    return True


def build_conflict_field(entries: list[tuple[str, int, str]]) -> Field:
    """Given (value, page_no, quote) candidates, return a CONFLICT field if they
    materially disagree, else a single SOURCED field. Never picks arbitrarily."""
    distinct: list[tuple[str, int, str]] = []
    for value, page_no, quote in entries:
        if not any(not values_conflict(value, d[0]) for d in distinct):
            distinct.append((value, page_no, quote))

    if len(distinct) <= 1:
        value, page_no, quote = entries[0]
        return Field(
            value=value,
            status=FieldStatus.SOURCED,
            citations=[Citation(page_no=page_no, quote=quote)],
        )

    return Field(
        value=None,
        status=FieldStatus.CONFLICT,
        conflict_set=[ConflictEntry(value=v, page_no=p, quote=q) for v, p, q in distinct],
        reason="conflicting_source",
    )
