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
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional


# Recognizers map an observed (draft, edited) delta to a stable, fact-free hint.
# Each returns a hint string if it fired, else None. These detect *formatting*
# changes only.
def _detect_abbrev(draft: str, edited: str) -> Optional[str]:
    pairs = [("HTN", "Hypertension"), ("DM", "Diabetes Mellitus"),
             ("UTI", "Urinary Tract Infection"), ("AGE", "Acute Gastroenteritis"),
             ("NKDA", "No Known Drug Allergies"), ("IV", "intravenous"),
             ("C/O", "complains of"), ("K/C/O", "known case of")]
    for short, full in pairs:
        if re.search(rf"\b{re.escape(short)}\b", draft) and full.lower() in edited.lower():
            return "Expand clinical abbreviations to full terms (e.g. HTN -> Hypertension)."
    return None


def _detect_bullets_to_prose(draft: str, edited: str) -> Optional[str]:
    draft_bullets = sum(1 for l in draft.splitlines() if l.strip().startswith(("-", "•")))
    if draft_bullets >= 2 and edited.count("\n") < draft.count("\n"):
        return "Write the hospital course as prose sentences, not bullet fragments."
    return None


def _detect_safety_net(draft: str, edited: str) -> Optional[str]:
    if "return if symptoms worsen" in edited.lower() and "return if symptoms worsen" not in draft.lower():
        return "End follow-up instructions with a safety-netting line."
    return None


_RECOGNIZERS = [_detect_abbrev, _detect_bullets_to_prose, _detect_safety_net]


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
                hint = rec(d, e)
                if hint:
                    self._counts[hint] += 1
                    learned.append(hint)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(dict(self._counts), indent=2))
        return learned

    def retrieve(self, k: int = 5) -> list[str]:
        """Most frequently observed hints — the corrections worth injecting."""
        return [hint for hint, _ in self._counts.most_common(k)]

    def __len__(self) -> int:
        return len(self._counts)
