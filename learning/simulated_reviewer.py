"""A simulated clinician reviewer (Part 2).

We have no real doctor-edited data, so we manufacture the signal with a stand-in
"doctor": a deterministic, rule-based editing policy that is HIDDEN from the
agent. It produces (draft, edited) pairs the learning loop can measure against.

SAFETY-CRITICAL CONSTRAINT: the reviewer only reformats / rephrases / reorders /
standardizes. It NEVER adds, removes, or alters a clinical fact. This is the
bridge that keeps Part 2 from teaching the agent to fabricate — learning to
match this reviewer can only change wording, never medicine. Each rule below is
a pure string transform with no new factual content.

The policy is expressed as a list of (hint, transform) pairs. The `hint` is the
human-readable formatting preference the learning loop is *trying to discover*
from edits; it is NOT shown to the agent directly (the agent must infer it from
the (draft, edited) deltas via correction-memory).
"""

from __future__ import annotations

import re
from typing import Callable

# Abbreviation expansions the "doctor" always applies. Pure formatting — the
# clinical meaning is identical (HTN and Hypertension are the same fact).
_ABBREVIATIONS = {
    r"\bHTN\b": "Hypertension",
    r"\bDM\b": "Diabetes Mellitus",
    r"\bT2DM\b": "Type 2 Diabetes Mellitus",
    r"\bUTI\b": "Urinary Tract Infection",
    r"\bAGE\b": "Acute Gastroenteritis",
    r"\bK/C/O\b": "known case of",  # before C/O, which it contains
    r"\bC/O\b": "complains of",
    r"\bNKDA\b": "No Known Drug Allergies",
    r"\bIV\b": "intravenous",
    r"\bBD\b": "twice daily",
    r"\bOD\b": "once daily",
}


def _expand_abbreviations(text: str) -> str:
    for pat, repl in _ABBREVIATIONS.items():
        text = re.sub(pat, repl, text)
    return text


def _bullets_to_prose(text: str) -> str:
    """Doctor rewrites bullet fragments in the hospital course as flowing prose.
    Pure reformatting: same tokens, joined into sentences."""
    lines = [l.strip(" -•\t") for l in text.splitlines() if l.strip(" -•\t")]
    if len(lines) <= 1:
        return text
    sentences = []
    for l in lines:
        l = l[0].upper() + l[1:] if l else l
        if not l.endswith("."):
            l += "."
        sentences.append(l)
    return " ".join(sentences)


def _standardize_followup(text: str) -> str:
    """Doctor always appends a standard safety-netting line to follow-up."""
    boilerplate = "Patient advised to return if symptoms worsen."
    if boilerplate.lower() not in text.lower():
        text = (text.rstrip() + " " + boilerplate).strip()
    return text


def _trim_whitespace(text: str) -> str:
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


# (hint the loop tries to learn, predicate on section name, transform)
_RULES: list[tuple[str, Callable[[str], bool], Callable[[str], str]]] = [
    ("Expand clinical abbreviations to full terms (e.g. HTN -> Hypertension).",
     lambda s: True, _expand_abbreviations),
    ("Write the hospital course as prose sentences, not bullet fragments.",
     lambda s: s == "hospital_course", _bullets_to_prose),
    ("End follow-up instructions with a safety-netting line.",
     lambda s: s == "follow_up_instructions", _standardize_followup),
    ("Normalize whitespace; no triple blank lines.",
     lambda s: True, _trim_whitespace),
]


def hidden_policy_hints() -> list[str]:
    """The full hidden policy (for our own evaluation only — the agent never
    sees this list; it must infer these from edit deltas)."""
    return [hint for hint, _, _ in _RULES]


def review_section(section_name: str, draft_text: str) -> str:
    """Apply the hidden editing policy to one section's text."""
    edited = draft_text or ""
    for _, applies, transform in _RULES:
        if applies(section_name):
            edited = transform(edited)
    return edited


def review(draft_sections: dict[str, str]) -> dict[str, str]:
    """Produce the doctor-edited version of a whole draft (section -> text)."""
    return {name: review_section(name, text) for name, text in draft_sections.items()}
