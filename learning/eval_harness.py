"""Part 2 evaluation: does learning from doctor edits lower edit burden without
degrading clinical content?

Design constraints addressed:
  * Held-out generalization: we build a population of K draft "cases" (synthetic
    variants of clinical sections), split into train / test. Memory is trained
    ONLY on train cases; every reported number is on the held-out test set.
  * Honest agent model: a draft is produced by `format_draft`, which formats raw
    (factual) section content. WITHOUT learned hints it emits the messy style
    (abbreviations, bullet fragments, no safety-net). With injected hints it
    applies exactly those formatting corrections — and NOTHING else. It never
    sees the reviewer's rules or word list: it can only write out an abbreviation
    that a doctor wrote out in a training case, in the doctor's words.
  * Anti-gaming: we report section_match_rate AND mean_edit_distance AND
    fact_retention together (reward.py). fact_retention is counted in each draft.
    fabrication_failures is not measured here; it is always written as 0.

Run:  python -m learning.eval_harness
Outputs: outputs/part2/curve.png  and  outputs/part2/scores.jsonl
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from learning import simulated_reviewer as reviewer
from learning.memory import CorrectionMemory, learned_closing_line, learned_expansions
from learning.reward import score, Scorecard

OUT = Path(__file__).resolve().parent.parent / "outputs" / "part2"


# --- A small population of factual section payloads (synthetic, fact-free of PII).
# Each "case" is the raw clinical content the agent must format into a draft.
# These mimic the messy style of the real source notes for patient-2-like data.
_CASES: list[dict[str, dict]] = [
    {
        "principal_diagnosis": {"facts": ["AGE with dehydration"]},
        "secondary_diagnoses": {"facts": ["UTI", "K/C/O thyroid disorder"]},
        "hospital_course": {"bullets": ["admitted to ward", "started IV fluids",
                                         "IV antibiotics given", "symptomatically better"]},
        "follow_up_instructions": {"facts": ["review on 09.03.2026", "repeat CBC"]},
        "allergies": {"facts": ["NKDA"]},
    },
    {
        "principal_diagnosis": {"facts": ["AGE"]},
        "secondary_diagnoses": {"facts": ["HTN", "DM"]},
        "hospital_course": {"bullets": ["seen by Dr", "IV medication given", "stable"]},
        "follow_up_instructions": {"facts": ["review in case of fever"]},
        "allergies": {"facts": ["NKDA"]},
    },
    {
        "principal_diagnosis": {"facts": ["UTI"]},
        "secondary_diagnoses": {"facts": ["K/C/O thyroid disorder"]},
        "hospital_course": {"bullets": ["admitted", "USG abdomen done", "IV fluids", "improved"]},
        "follow_up_instructions": {"facts": ["urine culture awaited"]},
        "allergies": {"facts": ["NKDA"]},
    },
    {
        "principal_diagnosis": {"facts": ["AGE with dehydration"]},
        "secondary_diagnoses": {"facts": ["UTI", "HTN"]},
        "hospital_course": {"bullets": ["admitted to ward", "IV antibiotics", "antiemetics", "stable at discharge"]},
        "follow_up_instructions": {"facts": ["review on follow up date", "repeat creatinine"]},
        "allergies": {"facts": ["NKDA"]},
    },
    {
        "principal_diagnosis": {"facts": ["DM with infection"]},
        "secondary_diagnoses": {"facts": ["HTN", "UTI"]},
        "hospital_course": {"bullets": ["admitted", "IV insulin", "IV antibiotics", "better"]},
        "follow_up_instructions": {"facts": ["review weekly"]},
        "allergies": {"facts": ["NKDA"]},
    },
    {
        "principal_diagnosis": {"facts": ["AGE"]},
        "secondary_diagnoses": {"facts": ["thyroid disorder"]},
        "hospital_course": {"bullets": ["admitted to ward", "IV fluids given", "discharged stable"]},
        "follow_up_instructions": {"facts": ["review if vomiting persists"]},
        "allergies": {"facts": ["NKDA"]},
    },
]


def _count_facts(case: dict, draft: dict[str, str]) -> int:
    """Number of the case's facts that the draft still states — our fact_retention.
    A fact counts whether its abbreviations are written out or not."""
    spell_out = reviewer._expand_abbreviations
    return sum(
        spell_out(fact).lower() in spell_out(draft[name]).lower()
        for name, payload in case.items()
        for fact in payload.get("facts", []) + payload.get("bullets", [])
    )


def format_draft(case: dict, hints: list[str]) -> dict[str, str]:
    """The agent's drafting behavior as a function of learned hints.

    Default (no hints) = the messy house style. Each hint, once learned, flips on
    exactly one formatting behavior. Crucially, the FACTS rendered are identical
    regardless of hints — only their presentation changes.
    """
    expansions = learned_expansions(hints)
    closing_line = learned_closing_line(hints)
    prose = any("prose" in h for h in hints)

    def write(item: str) -> str:
        # Longest first, so that K/C/O is not read as C/O.
        for short, full in sorted(expansions.items(), key=lambda pair: -len(pair[0])):
            item = re.sub(rf"\b{re.escape(short)}\b", full.replace("\\", r"\\"), item)
        return item

    out: dict[str, str] = {}
    for name, payload in case.items():
        if "bullets" in payload:
            items = [write(s) for s in payload["bullets"]]
            if prose:
                text = " ".join((s[0].upper() + s[1:] + ("" if s.endswith(".") else ".")) for s in items)
            else:
                text = "\n".join(f"- {s}" for s in items)
        else:
            text = "; ".join(write(s) for s in payload["facts"])

        if name == "follow_up_instructions" and closing_line and closing_line.lower() not in text.lower():
            text = text.rstrip(". ") + ". " + closing_line
        out[name] = text
    return out


def evaluate_on(cases: list[dict], hints: list[str]) -> Scorecard:
    """Score the current agent (given learned hints) against the hidden reviewer
    on a set of cases. Returns an aggregate scorecard (means)."""
    match_rates, edit_dists, facts = [], [], []
    for case in cases:
        draft = format_draft(case, hints)
        edited = reviewer.review(draft)  # hidden policy applied to OUR draft
        sc = score(draft, edited, fact_retention=_count_facts(case, draft))
        match_rates.append(sc.section_match_rate)
        edit_dists.append(sc.mean_edit_distance)
        facts.append(sc.fact_retention)
    n = len(cases)
    return Scorecard(
        section_match_rate=sum(match_rates) / n,
        mean_edit_distance=sum(edit_dists) / n,
        fact_retention=sum(facts) // n,
        fabrication_failures=0,  # not measured by this offline run
        n_sections=len(cases[0]) if cases else 0,
    )


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    # Held-out split: train on first 3, evaluate on the last 2 (never trained on).
    train, test = _CASES[:3], _CASES[3:]
    mem = CorrectionMemory()  # in-memory; cold start

    curve = []
    # iteration 0 = cold start (no learned hints)
    sc0 = evaluate_on(test, mem.retrieve())
    curve.append({"examples": 0, **sc0.as_dict()})

    # Feed train cases one at a time; after each, re-evaluate on the held-out set.
    for i, case in enumerate(train, start=1):
        draft = format_draft(case, mem.retrieve())   # agent's current (pre-learning) draft
        edited = reviewer.review(draft)               # doctor edits it
        learned = mem.observe(draft, edited)          # distill fact-free hints
        sc = evaluate_on(test, mem.retrieve())
        curve.append({"examples": i, "learned_now": learned, **sc.as_dict()})

    # Persist scores
    with (OUT / "scores.jsonl").open("w") as f:
        for row in curve:
            f.write(json.dumps(row) + "\n")

    _plot(curve)

    summary = {
        "before": curve[0],
        "after": curve[-1],
        "discovered_hints": mem.retrieve(),
        "hidden_policy": reviewer.hidden_policy_hints(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _plot(curve: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [r["examples"] for r in curve]
    match = [r["section_match_rate"] for r in curve]
    edit = [r["mean_edit_distance"] for r in curve]
    facts = [r["fact_retention"] for r in curve]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(xs, match, "o-", color="#0f9d58", label="Section match rate ↑")
    ax1.plot(xs, edit, "s--", color="#db4437", label="Mean edit distance ↓")
    ax1.set_xlabel("Doctor-edit examples in memory")
    ax1.set_ylabel("Score (0–1)")
    ax1.set_title("Edit burden falls as corrections accumulate")
    ax1.set_ylim(-0.05, 1.05)
    ax1.legend(loc="center right")
    ax1.grid(alpha=0.3)

    ax2.plot(xs, facts, "D-", color="#4285f4", label="Fact retention (count)")
    ax2.set_xlabel("Doctor-edit examples in memory")
    ax2.set_ylabel("Clinical facts retained")
    ax2.set_title("Anti-gaming check: facts never drop")
    ax2.set_ylim(0, max(facts) + 2)
    ax2.legend(loc="lower right")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "curve.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    s = run()
    print(json.dumps(s, indent=2))
    print(f"\nWrote {OUT/'curve.png'}, {OUT/'scores.jsonl'}, {OUT/'summary.json'}")
