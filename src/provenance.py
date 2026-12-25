"""The safety core (Hard requirement #3 — no fabrication).

This module turns "the agent shouldn't make things up" from a prompt wish into a
deterministic, testable invariant. It does NOT call the LLM. Given a Field and
the cached OCR text of the cited page, it answers one question: *is this value
actually supported by what the document says?*

Rules enforced here, for every value the draft prints. A `pending` field that
prints a value is checked like a `sourced` one but stays `pending`. Both sides of
a `conflict` are checked against rule 2 and always kept.
  1. A `sourced` field must have >=1 citation whose verbatim `quote` fuzzily
     appears in the cited page's OCR text. Otherwise -> downgraded to `missing`
     (the value is dropped, not shown) and flagged `unverifiable_claim`.
  2. Every number and word of the value must be in that quote and on the page.
     If some are not, the value is kept but downgraded to `pending` +
     `value_not_supported`, and the flag names them. This compares text, not
     meaning: it does not see a missing "no", or doses swapped within one line.
  3. A field supported only by a `low`-legibility (handwriting) page is
     downgraded to `pending` + `low_confidence_source` — readable enough to note,
     not confident enough to assert.
  4. When the agent records a `conflict`, both values are kept in conflict_set and
     we never pick one. Nothing here looks for conflicts between pages by itself.
"""

from __future__ import annotations

import re
from dataclasses import replace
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

# Flags that ask for a second look but do not stop the draft.
SOFT_REASONS = frozenset({"low_confidence_source", "value_not_supported"})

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


# Words that carry no fact of their own.
_FILLER_WORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "is", "was", "were", "be", "as", "per", "since",
})
# A number, or a group such as 1-0-1, 130/80 or 09.03.2026 that means one thing.
_NUMBER_GROUP_RE = re.compile(r"\d+(?:\.\d+)*(?:\s*[-/:]\s*\d+(?:\.\d+)*)*")
_LIST_NUMBER_RE = re.compile(r"^\s*\d{1,2}[.)]\s+")


def _number_key(group: str) -> tuple[float, ...]:
    """Compare numbers by value: 4.0 equals 4, and 09-03-26 equals 9/3/26."""
    key: list[float] = []
    for part in re.split(r"\s*[-/:]\s*", group):
        key += map(float, part.split(".") if part.count(".") > 1 else [part])
    return tuple(key)


def _facts(text: str) -> dict[object, str]:
    """The numbers and words a text states, each mapped to how it is written."""
    text = re.sub(r"[\u2010-\u2015]", "-", text.lower())
    facts: dict[object, str] = {_number_key(g): g for g in _NUMBER_GROUP_RE.findall(text)}
    words = re.findall(r"[^\W\d_]+", _NUMBER_GROUP_RE.sub(" ", text))
    facts.update((w, w) for w in words if w not in _FILLER_WORDS)
    return facts


def unsupported_parts(value: str, citations: list[Citation], ocr_lookup: OcrLookup) -> list[str]:
    """Return the numbers and words of `value` that its quotes do not state.

    A quote only counts for what is also on its page. In a value of several
    lines (a medication list), one quote has to cover each line, so the dose of
    one drug cannot vouch for another.
    """
    quotes = []
    for c in citations:
        page = ocr_lookup(c.page_no) or ""
        if quote_supported(c.quote, page):
            quotes.append(_facts(c.quote).keys() & _facts(page).keys())
    lines = [_facts(_LIST_NUMBER_RE.sub("", ln)) for ln in value.splitlines() if ln.strip()]
    if len(lines) == 1:
        quotes = [set().union(*quotes)]
    missing: dict[object, str] = {}
    for line in lines:
        gaps = min(([k for k in line if k not in q] for q in quotes), key=len, default=[*line])
        missing.update((k, line[k]) for k in gaps)
    return list(missing.values())


def verify_field(
    fld: Field,
    section: str,
    ocr_lookup: OcrLookup,
    legibility: Legibility = Legibility.HIGH,
) -> tuple[Field, bool]:
    """Verify a single field. Returns (possibly-downgraded field, ok).

    `ok` is False when the field claimed to be sourced but could not be
    verified — the caller raises a flag in that case. Fields that print no
    value (missing, pending without one, conflict) return ok=True.
    """
    pending = fld.status == FieldStatus.PENDING
    if fld.status != FieldStatus.SOURCED and not (pending and fld.value):
        return fld, True
    withheld = FieldStatus.PENDING if pending else FieldStatus.MISSING

    # A printed value needs at least one citation.
    if not fld.citations:
        return Field(value=None, status=withheld, reason="no_citation"), False

    # At least one citation's quote must be supported by that page's OCR.
    supported = any(
        quote_supported(c.quote, ocr_lookup(c.page_no)) for c in fld.citations
    )
    if not supported:
        return Field(value=None, status=withheld, reason="unverifiable_claim"), False

    # The quote is real but does not say everything the value says. That can be
    # an invented detail, or a correct value whose quote was cut short, so keep
    # it visible, do not assert it, and let the clinician decide.
    if unsupported_parts(str(fld.value or ""), fld.citations, ocr_lookup):
        return replace(fld, status=FieldStatus.PENDING, reason="value_not_supported"), True

    # Verified — but if the only support is low-legibility handwriting, we
    # keep the value but soften the status: noted, not asserted.
    if legibility == Legibility.LOW and not pending:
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
        for e in out.conflict_set if out.status == FieldStatus.CONFLICT else []:
            parts = unsupported_parts(e.value, [Citation(e.page_no, e.quote)], ocr_lookup)
            if parts:
                flags.append(
                    Flag(
                        section=name,
                        reason="value_not_supported",
                        detail=(
                            f"Conflicting value '{e.value}' for {name}: page {e.page_no} does not "
                            f"support {', '.join(parts)}. Confirm against the original."
                        ),
                        severity="review",
                    )
                )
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
        elif out.status == FieldStatus.PENDING and out.reason == "value_not_supported":
            parts = unsupported_parts(str(out.value), out.citations, ocr_lookup)
            flags.append(
                Flag(
                    section=name,
                    reason="value_not_supported",
                    detail=(
                        f"The source quote of '{out.value}' for {name} does not support: "
                        f"{', '.join(parts)}. Confirm against the original."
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
    materially disagree, else a single SOURCED field. Never picks arbitrarily.

    The agent does not use this. values_conflict looks only at the first number of
    each value, so 09.03.2026 and 09.04.2026 count as equal; fix that first."""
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
