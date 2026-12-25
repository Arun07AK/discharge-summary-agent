"""Correction memory (Part 2 learning mechanism).

Mechanism choice: in-context learning from structured corrections. We store
short, fact-free formatting rules distilled from observed (draft -> edited)
deltas and inject the most relevant ones into the agent's prompt for future
drafts. Justification (see README):
  * With O(10) examples there is no statistical power for DPO / a learned reward
    model / a contextual bandit — they would fit noise. Retrieval-augmented
    correction memory demonstrably learns from a handful of examples.
  * It is auditable: every stored item is human-readable, so we can guarantee it
    only nudges WORDING, never clinical facts (preserving the Part 1 guarantee).

Here we DISTILL a correction into a hint by diffing a (draft, edited) pair and
recognizing the transformation class. This keeps memory honest: we only store a
hint when we can name the formatting change; we never store raw clinical text.
The three classes are known in advance. What fills them (which abbreviation
stands for what, the wording of the closing line) comes only from the edits.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional


# Recognizers map an observed (draft, edited) delta to stable, fact-free hints.
# Each returns the hints it found, or an empty list. These detect *formatting*
# changes only.
_ABBREVIATION_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:/[A-Z0-9]+)*\b")
_EXPANSION_HINT_RE = re.compile(r'^Write "(.+?)" as "(.+)"\.$')
_CLOSING_HINT_RE = re.compile(r'^End follow-up instructions with: "(.+)"$')


def _spells_out(short: str, full: str) -> bool:
    """True if the letters of `short` occur in `full` in the same order.

    HTN fits "Hypertension" but DM does not. A doctor who corrects a diagnosis
    must not teach us that one disease is another word for the other.
    """
    rest = iter(full.lower())
    return not re.search(r"\d", full) and all(c in rest for c in short.lower() if c.isalpha())


def _observed_expansions(draft: str, edited: str) -> dict[str, str]:
    """The abbreviations of `draft` that `edited` writes out, and how."""
    before = [part.strip(" -•\t.") for part in re.split(r"[;\n]", draft)]
    after = [part.strip(" -•\t.") for part in re.split(r"[;\n]|\.\s", edited)]
    found: dict[str, str] = {}
    for old, new in zip(before, after):
        gone = [a for a in _ABBREVIATION_RE.findall(old) if len(a) > 1 and a not in new]
        if not gone:
            continue
        # "AGE with dehydration" -> "(.+?) with dehydration"
        pieces = re.split("(" + "|".join(map(re.escape, gone)) + ")", old)
        pattern = "".join("(.+?)" if p in gone else re.escape(p) for p in pieces)
        match = re.fullmatch(pattern, new, re.IGNORECASE)
        for short, full in zip(gone, match.groups() if match else ()):
            if _spells_out(short, full):
                found.setdefault(short, full)
    return found


def _detect_abbrev(draft: str, edited: str) -> list[str]:
    found = _observed_expansions(draft, edited)
    if not found:
        return []
    return ["Expand clinical abbreviations to full terms (e.g. HTN -> Hypertension).",
            *(f'Write "{short}" as "{full}".' for short, full in found.items())]


def _detect_bullets_to_prose(draft: str, edited: str) -> list[str]:
    draft_bullets = sum(1 for l in draft.splitlines() if l.strip().startswith(("-", "•")))
    if draft_bullets >= 2 and edited.count("\n") < draft.count("\n"):
        return ["Write the hospital course as prose sentences, not bullet fragments."]
    return []


def _detect_safety_net(draft: str, edited: str) -> list[str]:
    # Only a sentence added after the end of the draft, with no name or number in it,
    # so nothing about this patient is kept.
    line = re.search(r"[A-Z][^A-Z\d.\n]*\breturn if symptoms worsen\b\.?", edited)
    if not line or "return if symptoms worsen" in draft.lower():
        return []
    if edited[: line.start()].split()[-1:] == draft.split()[-1:]:
        return ["End follow-up instructions with a safety-netting line.",
                f'End follow-up instructions with: "{line.group()}"']
    return []


_RECOGNIZERS = [_detect_abbrev, _detect_bullets_to_prose, _detect_safety_net]


def learned_expansions(hints: list[str]) -> dict[str, str]:
    """The abbreviation table contained in `hints`, most frequent wording first."""
    table: dict[str, str] = {}
    for match in filter(None, map(_EXPANSION_HINT_RE.match, hints)):
        table.setdefault(*match.groups())
    return table


def learned_closing_line(hints: list[str]) -> Optional[str]:
    """The closing line for follow-up instructions contained in `hints`, if any."""
    return next((m.group(1) for m in map(_CLOSING_HINT_RE.match, hints) if m), None)


class CorrectionMemory:
    def __init__(self, path: Optional[Path] = None):
        self.path = path
        self._counts: Counter[str] = Counter()
        if path and path.exists():
            self._counts = Counter(json.loads(path.read_text()))

    def observe(self, draft_sections: dict[str, str], edited_sections: dict[str, str]) -> list[str]:
        """Distill fact-free hints from a (draft, edited) pair and store them.
        Returns the hints learned from this example."""
        learned: list[str] = []
        for name in draft_sections:
            d, e = draft_sections.get(name, ""), edited_sections.get(name, "")
            if d == e:
                continue
            for rec in _RECOGNIZERS:
                for hint in rec(d, e):
                    self._counts[hint] += 1
                    learned.append(hint)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(dict(self._counts), indent=2))
        return learned

    def retrieve(self, k: int = 30) -> list[str]:
        """Most frequently observed hints — the corrections worth injecting."""
        return [hint for hint, _ in self._counts.most_common(k)]

    def __len__(self) -> int:
        return len(self._counts)
