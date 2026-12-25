"""Typed data model for the agent.

The whole no-fabrication guarantee rests on these types. Every clinical fact in
the output is a ``Field`` carrying a ``status`` and ``citations``. The
verification pass (provenance.py) is a deterministic function over these objects,
which is what makes the guarantee *provable* rather than merely prompted.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


class FieldStatus(str, enum.Enum):
    SOURCED = "sourced"      # value backed by a verified verbatim quote
    PENDING = "pending"      # awaited, low-confidence handwriting, or not fully supported
    MISSING = "missing"      # not found in any document
    CONFLICT = "conflict"    # two+ sources disagree; we do NOT pick one


class Legibility(str, enum.Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# The eleven required output sections, in clinician-facing order.
SECTION_ORDER: list[str] = [
    "demographics",
    "admission_date",
    "discharge_date",
    "principal_diagnosis",
    "secondary_diagnoses",
    "hospital_course",
    "procedures",
    "discharge_medications",
    "allergies",
    "follow_up_instructions",
    "pending_results",
    "discharge_condition",
]

SECTION_TITLES: dict[str, str] = {
    "demographics": "Patient Demographics",
    "admission_date": "Admission Date",
    "discharge_date": "Discharge Date",
    "principal_diagnosis": "Principal Diagnosis",
    "secondary_diagnoses": "Secondary Diagnoses",
    "hospital_course": "Hospital Course",
    "procedures": "Procedures",
    "discharge_medications": "Discharge Medications (changes from admission noted)",
    "allergies": "Allergies",
    "follow_up_instructions": "Follow-up Instructions",
    "pending_results": "Pending Results",
    "discharge_condition": "Discharge Condition",
}


@dataclass
class Citation:
    """A page-anchored verbatim span supporting a value. ``quote`` is checked
    (fuzzily) against the cited page's cached OCR text by the verifier."""
    page_no: int
    quote: str
    cache_key: Optional[str] = None


@dataclass
class ConflictEntry:
    value: str
    page_no: int
    quote: str


@dataclass
class Field:
    value: Optional[str] = None
    status: FieldStatus = FieldStatus.MISSING
    citations: list[Citation] = field(default_factory=list)
    conflict_set: list[ConflictEntry] = field(default_factory=list)
    reason: Optional[str] = None  # e.g. documented reason a med was changed

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "status": self.status.value,
            "citations": [asdict(c) for c in self.citations],
            "conflict_set": [asdict(c) for c in self.conflict_set],
            "reason": self.reason,
        }


@dataclass
class Flag:
    """A surfaced item that needs a clinician's eyes. Never buried."""
    section: str
    reason: str           # machine code, e.g. "conflicting_source", "med_no_reason"
    detail: str           # human-readable explanation
    severity: str = "review"  # "review" | "escalate"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OpenQuestion:
    id: str
    section: str
    question: str
    status: str = "open"  # "open" | "answered" | "flagged" | "unanswerable"
    ask_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageEntry:
    """Cheap index entry built up front. The agent decides which pages to deeply
    extract — ingestion does not read everything eagerly (keeps it a real loop)."""
    page_no: int
    doc_type_guess: str
    summary: str
    legibility: Legibility = Legibility.HIGH
    extracted: bool = False
    cache_key: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["legibility"] = self.legibility.value
        return d


@dataclass
class ToolResult:
    """Envelope that keeps *failed* distinct from *empty*.

    An ``ok`` result with empty ``data`` is a FACT ("no known interactions").
    A non-``ok`` result is an OPEN QUESTION and must never be rendered as a clean
    field. This distinction is Hard requirement #8's teeth.
    """
    ok: bool
    data: Any = None
    error_kind: Optional[str] = None   # "timeout" | "empty" | "exception" | ...
    partial: bool = False
    attempts: int = 1

    @classmethod
    def success(cls, data: Any, partial: bool = False, attempts: int = 1) -> "ToolResult":
        return cls(ok=True, data=data, partial=partial, attempts=attempts)

    @classmethod
    def failure(cls, error_kind: str, attempts: int = 1) -> "ToolResult":
        return cls(ok=False, data=None, error_kind=error_kind, attempts=attempts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentState:
    """The agent's working memory. Serialized into the prompt each step and
    persisted to the trace, so the run is fully inspectable."""
    goal: str
    patient_id: str
    step: int = 0
    page_index: list[PageEntry] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)  # append-only
    sections: dict[str, Field] = field(default_factory=dict)
    open_questions: list[OpenQuestion] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)
    tool_failures: list[dict[str, Any]] = field(default_factory=list)
    tool_call_counts: dict[str, int] = field(default_factory=dict)
    # Persistent store of fields the agent has extracted, keyed by page number.
    # Always surfaced to the policy so evidence read early is never lost when it
    # scrolls out of the recent-observations window.
    extracted_fields: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    done: bool = False

    def ensure_sections(self) -> None:
        for name in SECTION_ORDER:
            self.sections.setdefault(name, Field())

    def add_observation(self, source: str, content: Any, page_refs: list[int] | None = None) -> None:
        self.observations.append(
            {"step": self.step, "source": source, "content": content, "page_refs": page_refs or []}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "patient_id": self.patient_id,
            "step": self.step,
            "page_index": [p.to_dict() for p in self.page_index],
            "observations": self.observations,
            "sections": {k: v.to_dict() for k, v in self.sections.items()},
            "open_questions": [q.to_dict() for q in self.open_questions],
            "flags": [f.to_dict() for f in self.flags],
            "tool_failures": self.tool_failures,
            "tool_call_counts": self.tool_call_counts,
            "extracted_fields": self.extracted_fields,
            "done": self.done,
        }


# --- Action: discriminated union the LLM emits each step -------------------

ACTION_TYPES = [
    "extract_page",            # deep-read a page from the index into structured fields
    "update_section",          # write/replace a Field on a section (with citations)
    "reconcile_meds",          # diff admission vs discharge medications
    "drug_interaction_lookup", # mock external safety check
    "ask_open_question",       # record something to resolve before finishing
    "flag_for_review",         # surface an item for the clinician (review|escalate)
    "emit_draft",              # terminal — triggers the verification gate
]


@dataclass
class Action:
    reasoning: str
    action: str
    args: dict[str, Any] = field(default_factory=dict)
    expected_signal: str = ""  # what the agent expects to learn BEFORE seeing the result

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
