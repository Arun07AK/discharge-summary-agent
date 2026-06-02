"""Part 2 reward / accuracy signals derived from doctor edits.

Three metrics, reported together so the learning loop cannot be gamed:

  1. section_match_rate  — fraction of sections the reviewer left unedited
                           (edit distance below epsilon). Higher = better.
  2. mean_edit_distance  — mean normalized Levenshtein distance per section
                           between draft and edited version. Lower = better.
  3. fact_retention      — count of sourced/verified facts carried in the draft.
                           This is the ANTI-GAMING counter-metric: a draft that
                           gets vaguer/shorter to lower edit distance will drop
                           facts, so this number falls. Edit distance improving
                           while fact_retention holds/rises => real gain.

Plus a safety check: fabrication_failures must stay at zero across learning.
"""

from __future__ import annotations

from dataclasses import dataclass

# Normalized edit distance via rapidfuzz if present, else difflib.
try:
    from rapidfuzz.distance import Levenshtein

    def _norm_edit_distance(a: str, b: str) -> float:
        if not a and not b:
            return 0.0
        return Levenshtein.distance(a, b) / max(len(a), len(b), 1)
except Exception:  # pragma: no cover
    from difflib import SequenceMatcher

    def _norm_edit_distance(a: str, b: str) -> float:
        if not a and not b:
            return 0.0
        return 1.0 - SequenceMatcher(None, a, b).ratio()


EPSILON = 0.02  # below this normalized distance, a section counts as "unedited"


@dataclass
class Scorecard:
    section_match_rate: float
    mean_edit_distance: float
    fact_retention: int
    fabrication_failures: int
    n_sections: int

    def as_dict(self) -> dict:
        return {
            "section_match_rate": round(self.section_match_rate, 4),
            "mean_edit_distance": round(self.mean_edit_distance, 4),
            "fact_retention": self.fact_retention,
            "fabrication_failures": self.fabrication_failures,
            "n_sections": self.n_sections,
        }


def score(
    draft_sections: dict[str, str],
    edited_sections: dict[str, str],
    fact_retention: int,
    fabrication_failures: int = 0,
) -> Scorecard:
    keys = sorted(set(draft_sections) | set(edited_sections))
    dists = []
    unedited = 0
    for k in keys:
        d = _norm_edit_distance(draft_sections.get(k, ""), edited_sections.get(k, ""))
        dists.append(d)
        if d <= EPSILON:
            unedited += 1
    n = len(keys) or 1
    return Scorecard(
        section_match_rate=unedited / n,
        mean_edit_distance=sum(dists) / n,
        fact_retention=fact_retention,
        fabrication_failures=fabrication_failures,
        n_sections=n,
    )
