"""Safety-core tests (TDD, written before provenance.py).

These encode the headline guarantee: a fabricated fact CANNOT pass verification.
No API key / network needed — verification is a pure function over cached OCR.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schema import Citation, Field, FieldStatus, Legibility
from src import provenance


# OCR corpus the verifier checks quotes against, keyed by page number.
CORPUS = {
    1: "DIAGNOSIS: ACUTE GASTROENTERITIS WITH DEHYDRATION. Serum sodium (128 mmol/L).",
    2: "ADVICE ON DISCHARGE: TAB RACIPER 40MG 1-0-0 for 7 days before food.",
}


def lookup(page_no, patient_id="t"):
    return CORPUS.get(page_no)


def test_sourced_field_with_real_quote_passes():
    f = Field(
        value="Acute gastroenteritis with dehydration",
        status=FieldStatus.SOURCED,
        citations=[Citation(page_no=1, quote="ACUTE GASTROENTERITIS WITH DEHYDRATION")],
    )
    out, ok = provenance.verify_field(f, "principal_diagnosis", ocr_lookup=lookup)
    assert ok is True
    assert out.status == FieldStatus.SOURCED


def test_fabricated_field_is_downgraded_to_missing():
    # The quote does NOT appear on page 1. This is a fabrication attempt.
    f = Field(
        value="Acute myocardial infarction",
        status=FieldStatus.SOURCED,
        citations=[Citation(page_no=1, quote="patient suffered an acute myocardial infarction")],
    )
    out, ok = provenance.verify_field(f, "principal_diagnosis", ocr_lookup=lookup)
    assert ok is False
    assert out.status == FieldStatus.MISSING  # never rendered as a confident value
    assert out.value is None


def test_sourced_field_with_no_citation_cannot_pass():
    f = Field(value="Penicillin allergy", status=FieldStatus.SOURCED, citations=[])
    out, ok = provenance.verify_field(f, "allergies", ocr_lookup=lookup)
    assert ok is False
    assert out.status == FieldStatus.MISSING


def test_noisy_ocr_quote_still_matches_fuzzily():
    # Model paraphrases whitespace/case; fuzzy match should still accept.
    f = Field(
        value="Raciper 40mg once daily",
        status=FieldStatus.SOURCED,
        citations=[Citation(page_no=2, quote="tab raciper 40mg  1-0-0")],
    )
    out, ok = provenance.verify_field(f, "discharge_medications", ocr_lookup=lookup)
    assert ok is True


def _verify(value, *quotes, page_no=2):
    f = Field(value=value, status=FieldStatus.SOURCED,
              citations=[Citation(page_no=page_no, quote=q) for q in quotes])
    verified, flags = provenance.verify_draft({"s": f}, ocr_lookup=lookup)
    return verified["s"], flags


@pytest.mark.parametrize("value, quote, page_no, unsupported", [
    # a real quote about something else
    ("Acute myocardial infarction", "ACUTE GASTROENTERITIS", 1, "myocardial, infarction"),
    ("Sepsis", "DIAGNOSIS", 1, "sepsis"),
    # one letter of the page is not a source
    ("Sepsis", "S", 1, "sepsis"),
    # the right quote, the wrong dose, schedule or result
    ("TAB RACIPER 80MG 1-0-0", "TAB RACIPER 40MG 1-0-0", 2, "80"),
    ("TAB RACIPER 40MG 1-0-1", "TAB RACIPER 40MG 1-0-0", 2, "1-0-1"),
    ("Serum sodium 138", "Serum sodium (128 mmol/L)", 1, "138"),
    # the quote itself is misread: close enough to match, but not what the page says
    ("Serum sodium 138", "Serum sodium (138 mmol/L)", 1, "138"),
    # words that look alike are not the same finding
    ("Acute gastroenteropathy", "ACUTE GASTROENTERITIS", 1, "gastroenteropathy"),
])
def test_value_its_quote_does_not_state_is_flagged(value, quote, page_no, unsupported):
    out, flags = _verify(value, quote, page_no=page_no)
    assert out.status == FieldStatus.PENDING  # never asserted
    assert out.value == value                 # but the clinician still sees it
    assert [f.reason for f in flags] == ["value_not_supported"]
    assert f"does not support: {unsupported}." in flags[0].detail


@pytest.mark.parametrize("value, quotes", [
    ("Tab. Raciper 40 mg, 1 - 0 - 0", ["TAB RACIPER 40MG 1-0-0"]),
    ("Raciper 40.0mg for 7 days", ["RACIPER 40MG 1-0-0 for 7 days"]),
    ("Raciper before food", ["TAB RACIPER", "for 7 days before food"]),
])
def test_same_facts_written_differently_stay_sourced(value, quotes):
    out, flags = _verify(value, *quotes)
    assert (out.status, flags) == (FieldStatus.SOURCED, [])


def test_pending_value_is_checked_like_a_sourced_one():
    def verify(value, *citations):
        f = Field(value=value, status=FieldStatus.PENDING, citations=list(citations))
        verified, flags = provenance.verify_draft({"s": f}, ocr_lookup=lookup)
        return verified["s"], [f.reason for f in flags]

    # An uncited value is withheld; the field still says that a result is awaited.
    out, reasons = verify("Sepsis")
    assert (out.value, out.status, reasons) == (None, FieldStatus.PENDING, ["no_citation"])
    # A real quote that does not state the value.
    out, reasons = verify("Sepsis", Citation(1, "DIAGNOSIS"))
    assert (out.value, reasons) == ("Sepsis", ["value_not_supported"])
    # A supported value, and a pending field without one, pass untouched.
    assert verify("Serum sodium", Citation(1, "Serum sodium"))[1] == []
    assert verify(None)[1] == []


def test_conflict_side_without_support_is_flagged_and_kept():
    fld = provenance.build_conflict_field([
        ("128 mmol/L", 1, "Serum sodium (128 mmol/L)"),
        ("138 mmol/L", 1, "Serum sodium (128 mmol/L)"),
    ])
    verified, flags = provenance.verify_draft({"s": fld}, ocr_lookup=lookup)
    assert len(verified["s"].conflict_set) == 2  # the clinician still sees both
    assert [f.reason for f in flags] == ["value_not_supported"]
    assert "'138 mmol/L'" in flags[0].detail


def test_dose_of_one_drug_does_not_vouch_for_another():
    page = {1: "TAB AAA 5MG 1-0-0\nTAB BBB 40MG 0-0-1"}
    quotes = [Citation(1, "TAB AAA 5MG 1-0-0"), Citation(1, "TAB BBB 40MG 0-0-1")]
    right = "1. TAB AAA 5MG 1-0-0\n2. TAB BBB 40MG 0-0-1"
    swapped = "1. TAB AAA 40MG 1-0-0\n2. TAB BBB 5MG 0-0-1"
    assert provenance.unsupported_parts(right, quotes, page.get) == []
    assert provenance.unsupported_parts(swapped, quotes, page.get) == ["40", "5"]


def test_low_legibility_source_is_downgraded_to_pending():
    f = Field(
        value="Thyroid disorder",
        status=FieldStatus.SOURCED,
        citations=[Citation(page_no=1, quote="DIAGNOSIS")],
    )
    out, ok = provenance.verify_field(
        f, "secondary_diagnoses", ocr_lookup=lookup, legibility=Legibility.LOW
    )
    # Quote exists, but it came from a low-legibility page -> pending, not sourced.
    assert out.status == FieldStatus.PENDING


def test_missing_field_stays_missing():
    f = Field(value=None, status=FieldStatus.MISSING)
    out, ok = provenance.verify_field(f, "procedures", ocr_lookup=lookup)
    assert ok is True  # honestly-missing is valid
    assert out.status == FieldStatus.MISSING


def test_conflict_detection_does_not_pick_one():
    a = ("09.03.2026", 1, "Review on 09.03.2026")
    b = ("10.03.2026", 2, "follow up 10.03.2026")
    fld = provenance.build_conflict_field([a, b])
    assert fld.status == FieldStatus.CONFLICT
    assert len(fld.conflict_set) == 2
    assert fld.value is None  # we never arbitrarily choose


def test_numeric_within_tolerance_is_not_a_conflict():
    a = ("1.65 mg/dl", 1, "creatinine 1.65")
    b = ("1.66 mg/dl", 2, "creatinine 1.66")
    assert provenance.values_conflict(a[0], b[0]) is False


def test_numeric_outside_tolerance_is_a_conflict():
    assert provenance.values_conflict("128 mmol/L", "138 mmol/L") is True
