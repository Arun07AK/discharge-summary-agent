"""Render the verified AgentState into a clinician-facing Markdown draft.

The renderer is intentionally honest: it shows status badges, citations, and a
prominent "FOR CLINICIAN REVIEW" banner with the flag list up top. It never
hides a missing/pending/conflict field behind blank space — the absence is the
signal.
"""

from __future__ import annotations

from .schema import AgentState, Field, FieldStatus, SECTION_ORDER, SECTION_TITLES


_BADGE = {
    FieldStatus.SOURCED: "✅ sourced",
    FieldStatus.PENDING: "⏳ pending",
    FieldStatus.MISSING: "❌ missing",
    FieldStatus.CONFLICT: "⚠️ conflict",
}


def _render_field(name: str, fld: Field) -> str:
    title = SECTION_TITLES.get(name, name)
    badge = _BADGE[fld.status]
    lines = [f"### {title}  \n*Status: {badge}*"]

    if fld.status == FieldStatus.SOURCED or (
        fld.status == FieldStatus.PENDING and fld.value
    ):
        lines.append(f"\n{fld.value}")
        if fld.reason:
            lines.append(f"\n> Note: {fld.reason}")
        if fld.citations:
            cites = "; ".join(f"p.{c.page_no} “{c.quote}”" for c in fld.citations)
            lines.append(f"\n<sub>Source: {cites}</sub>")
    elif fld.status == FieldStatus.CONFLICT:
        lines.append("\n**Conflicting sources — clinician must resolve (not auto-selected):**")
        for c in fld.conflict_set:
            lines.append(f"- `{c.value}` — p.{c.page_no} “{c.quote}”")
    elif fld.status == FieldStatus.MISSING:
        reason = f" ({fld.reason})" if fld.reason else ""
        lines.append(f"\n_Not documented in the available source notes{reason}. "
                     f"Flagged for clinician review._")
    elif fld.status == FieldStatus.PENDING:
        lines.append("\n_Result pending / awaited. Do not finalize until available._")

    return "\n".join(lines)


def render_markdown(state: AgentState) -> str:
    out: list[str] = []
    out.append(f"# Discharge Summary — DRAFT (Patient: {state.patient_id})")
    out.append(
        "> ⚠️ **DRAFT FOR CLINICIAN REVIEW — NOT A FINALIZED CLINICAL DOCUMENT.** "
        "All fields are machine-extracted from source notes and verified against "
        "the originals. Missing, pending, and conflicting items are flagged below "
        "and must be resolved by the reviewing clinician."
    )

    # Flags banner first — safety items are surfaced, never buried.
    # Dedupe by (section, reason, detail) so a repeated flag shows once.
    seen_flags = set()
    uniq_flags = []
    for f in state.flags:
        key = (f.section, f.reason, f.detail)
        if key not in seen_flags:
            seen_flags.add(key)
            uniq_flags.append(f)
    if uniq_flags:
        out.append("\n## 🔎 Items requiring clinician attention")
        escalations = [f for f in uniq_flags if f.severity == "escalate"]
        reviews = [f for f in uniq_flags if f.severity != "escalate"]
        for f in escalations:
            out.append(f"- 🚨 **ESCALATE — {f.section}** ({f.reason}): {f.detail}")
        for f in reviews:
            out.append(f"- ⚑ **{f.section}** ({f.reason}): {f.detail}")

    out.append("\n---\n")
    state.ensure_sections()
    for name in SECTION_ORDER:
        out.append(_render_field(name, state.sections[name]))
        out.append("")

    # Open questions that remained unresolved (deduped)
    unresolved, seen_q = [], set()
    for q in state.open_questions:
        if q.status == "open" and q.question.strip().lower() not in seen_q:
            seen_q.add(q.question.strip().lower())
            unresolved.append(q)
    if unresolved:
        out.append("## ❓ Unresolved questions")
        for q in unresolved:
            out.append(f"- [{q.section}] {q.question}")

    return "\n".join(out).strip() + "\n"


def coverage_stats(state: AgentState) -> dict[str, int]:
    """Quick counts for the trace footer / Part 2 fact-retention metric."""
    stats = {s.value: 0 for s in FieldStatus}
    for name in SECTION_ORDER:
        stats[state.sections[name].status.value] += 1
    stats["flags"] = len(state.flags)
    return stats
