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
    all_hints = eh.format_draft(case, reviewer.hidden_policy_hints())
    # Every fact is still there with and without hints (abbreviations may be expanded).
    for name, payload in case.items():
        for fact in payload.get("facts", []) + payload.get("bullets", []):
            assert fact in no_hints[name]
            assert reviewer._expand_abbreviations(fact).lower() in all_hints[name].lower()
