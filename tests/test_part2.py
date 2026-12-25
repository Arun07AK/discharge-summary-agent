"""Part 2 tests: the learning loop improves match while NEVER adding facts, and
the simulated reviewer only reformats."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from learning import simulated_reviewer as reviewer
from learning.memory import CorrectionMemory
from learning import eval_harness as eh


def test_reviewer_only_reformats_no_new_facts():
    draft = {"secondary_diagnoses": "HTN; DM", "hospital_course": "- admitted\n- IV fluids"}
    edited = reviewer.review(draft)
    # Abbreviations expanded (same fact), bullets joined — but no NEW clinical token.
    assert "Hypertension" in edited["secondary_diagnoses"]
    assert "Diabetes" in edited["secondary_diagnoses"]
    # The reviewer must not invent a diagnosis that wasn't present.
    assert "cancer" not in edited["secondary_diagnoses"].lower()


def test_reviewer_reads_kco_as_one_abbreviation():
    assert reviewer.review_section("x", "K/C/O thyroid disorder") == "known case of thyroid disorder"


def test_memory_distills_factfree_hints():
    mem = CorrectionMemory()
    draft = {"secondary_diagnoses": "HTN"}
    edited = {"secondary_diagnoses": "Hypertension"}
    learned = mem.observe(draft, edited)
    assert any("abbreviations" in h for h in learned)
    assert len(mem) >= 1


def test_learning_improves_match_and_preserves_facts(tmp_path, monkeypatch):
    monkeypatch.setattr(eh, "OUT", tmp_path)  # leave the published outputs/part2 files alone
    summary = eh.run()
    before, after = summary["before"], summary["after"]
    assert after["section_match_rate"] >= before["section_match_rate"]
    assert after["mean_edit_distance"] <= before["mean_edit_distance"]
    # Anti-gaming: facts must not drop while edit distance improves.
    assert after["fact_retention"] >= before["fact_retention"]
    # Safety invariant unchanged.
    assert after["fabrication_failures"] == 0


def test_format_draft_is_factually_invariant_to_hints():
    case = eh._CASES[0]
    no_hints = eh.format_draft(case, [])
    mem = CorrectionMemory()
    mem.observe(no_hints, reviewer.review(no_hints))
    all_hints = eh.format_draft(case, mem.retrieve())
    # Every fact is still there with and without hints (abbreviations may be expanded).
    for name, payload in case.items():
        for fact in payload.get("facts", []) + payload.get("bullets", []):
            assert fact in no_hints[name]
            assert reviewer._expand_abbreviations(fact).lower() in all_hints[name].lower()


def test_score_drops_when_held_out_cases_need_unseen_rules(tmp_path, monkeypatch):
    """The writer must not get rules from anywhere but the edits it was shown."""
    monkeypatch.setattr(eh, "OUT", tmp_path)
    unseen = {r"\bCAD\b": "Coronary Artery Disease", r"\bCKD\b": "Chronic Kidney Disease",
              r"\bCOPD\b": "Chronic Obstructive Pulmonary Disease"}
    monkeypatch.setattr(reviewer, "_ABBREVIATIONS", {**reviewer._ABBREVIATIONS, **unseen})
    held_out = [{**case, "secondary_diagnoses": {"facts": [name]}}
                for case, name in zip(eh._CASES[3:], ["CAD", "CKD", "COPD"])]
    monkeypatch.setattr(eh, "_CASES", eh._CASES[:3] + held_out)

    after = eh.run()["after"]

    # One of the five sections of each held-out case still needs the doctor.
    assert after["section_match_rate"] == 0.8
    assert after["mean_edit_distance"] > 0


def test_writer_uses_the_words_the_doctor_used():
    mem = CorrectionMemory()
    draft = {"principal_diagnosis": "AGE with dehydration", "secondary_diagnoses": "HTN; DM"}
    mem.observe(draft, {"principal_diagnosis": "Acute gastro-enteritis with dehydration",
                        "secondary_diagnoses": "high blood tension; DM"})

    out = eh.format_draft({"principal_diagnosis": {"facts": ["AGE", "HTN", "DM"]}}, mem.retrieve())

    assert out == {"principal_diagnosis": "Acute gastro-enteritis; high blood tension; DM"}


def test_corrected_facts_are_not_learned_as_wording():
    mem = CorrectionMemory()
    learned = mem.observe(
        {"secondary_diagnoses": "DM; HTN", "follow_up_instructions": "review on Monday"},
        {"secondary_diagnoses": "Hypertension; HTN since 2019",
         "follow_up_instructions": "review with Dr Rao on 12 May, or return if symptoms worsen."},
    )
    assert learned == []


def test_fact_retention_counts_what_the_draft_states():
    case = eh._CASES[0]
    draft = eh.format_draft(case, [])
    facts = eh._count_facts(case, draft)
    draft["secondary_diagnoses"] = "UTI"  # the second diagnosis is gone

    assert facts == 10
    assert eh._count_facts(case, draft) == 9
