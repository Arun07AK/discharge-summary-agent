"""Safety-core tests (TDD, written before provenance.py).

These encode the headline guarantee: a fabricated fact CANNOT pass verification.
No API key / network needed — verification is a pure function over cached OCR.
"""

import sys
from pathlib import Path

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
