"""PDF ingestion (Hard requirement #2).

The source is a single scanned/image PDF with NO text layer (typed pages,
handwritten nursing notes, imaging photos). We render each page to PNG with
``pdftoppm`` and read it with GPT-4o vision.

Two granularities:
  * ``build_page_index`` — a CHEAP per-page pass: doc-type guess + one-line
    summary + self-reported legibility. Built up front so the agent has a map.
    Ingestion deliberately does NOT deep-read every page — the agent decides
    which pages to extract (this is what keeps the system an agent, not a
    fixed pipeline).
  * ``extract_page`` — a DEEP pass on one page: full OCR text + structured
    fields. Invoked by the agent's ``extract_page`` tool.

Both are cached to disk keyed by (image hash + extractor version), so re-runs
and the demo are free and deterministic. The legibility self-report feeds the
provenance downgrade rule (handwriting that can't be read confidently never
becomes a `sourced` fact).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

from . import config
from .schema import Legibility, PageEntry


# --- Rendering -------------------------------------------------------------

def _have(binary: str) -> bool:
    return shutil.which(binary) is not None


def page_count(pdf_path: Path) -> int:
    out = subprocess.run(
        ["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=True
    ).stdout
    for line in out.splitlines():
        if line.lower().startswith("pages:"):
            return int(line.split(":", 1)[1].strip())
    raise RuntimeError(f"Could not determine page count for {pdf_path}")


def render_pages(pdf_path: Path, patient_id: str, dpi: int = 120) -> list[Path]:
    """Render every page to PNG (idempotent — skips if already rendered)."""
    if not _have("pdftoppm"):
        raise RuntimeError(
            "pdftoppm not found. Install poppler-utils (macOS: brew install poppler)."
        )
    out_dir = config.pages_dir(patient_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("page-*.png"))
    n = page_count(pdf_path)
    if len(existing) == n:
        return existing
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), str(pdf_path), str(out_dir / "page")],
        check=True,
    )
    return sorted(out_dir.glob("page-*.png"))


def _page_png(page_no: int, patient_id: str) -> Optional[Path]:
    """Find the rendered image of one page. pdftoppm pads page numbers to the
    width of the last page (page-5, page-05 or page-005), so compare numbers."""
    for png in config.pages_dir(patient_id).glob("page-*.png"):
        number = png.stem.rpartition("-")[2]
        if number.isdecimal() and int(number) == page_no:
            return png
    return None


# --- Caching ---------------------------------------------------------------

def _image_hash(png_path: Path) -> str:
    return hashlib.sha256(png_path.read_bytes()).hexdigest()[:16]


def _cache_key(png_path: Path, kind: str) -> str:
    return f"{kind}_{config.EXTRACTOR_VERSION}_{_image_hash(png_path)}"


def _cache_load(patient_id: str, key: str) -> Optional[dict[str, Any]]:
    p = config.cache_dir(patient_id) / f"{key}.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def _cache_store(patient_id: str, key: str, value: dict[str, Any]) -> None:
    d = config.cache_dir(patient_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{key}.json").write_text(json.dumps(value, indent=2))


# --- Vision passes ---------------------------------------------------------

_INDEX_SYSTEM = (
    "You are a clinical document triage assistant. You are shown ONE page from a "
    "scanned patient record. Classify it and summarize it in one line. Do NOT "
    "transcribe the whole page. Be honest about legibility — many pages are "
    "messy handwriting.\n"
    "Return JSON: {\"doc_type\": one of "
    "[\"admission_note\",\"progress_note\",\"nursing_note\",\"lab_report\","
    "\"medication_record\",\"imaging\",\"consultation\",\"discharge_advice\","
    "\"other\"], \"summary\": one short sentence, "
    "\"legibility\": one of [\"high\",\"medium\",\"low\"]}"
)

_EXTRACT_SYSTEM = (
    "You are a careful clinical OCR + extraction assistant reading ONE scanned "
    "page. Transcribe what is legibly present and pull out structured facts. "
    "NEVER guess or complete values you cannot read — if a token is illegible, "
    "use \"[illegible]\". This page may be typed, handwritten, a lab table, or an "
    "imaging report.\n"
    "Return JSON: {\n"
    "  \"ocr_text\": full transcribed text (verbatim, '[illegible]' for unreadable spans),\n"
    "  \"legibility\": one of [\"high\",\"medium\",\"low\"],\n"
    "  \"fields\": [ {\"name\": short field name, \"value\": the value as written, "
    "\"quote\": the exact verbatim span from the page that supports it} ],\n"
    "  \"notes\": optional observations (e.g. 'result marked awaited')\n"
    "}\n"
    "Every field MUST include a verbatim `quote` copied exactly from the page."
)


def _legibility(value: str) -> Legibility:
    try:
        return Legibility(value)
    except ValueError:
        return Legibility.MEDIUM


def index_page(png_path: Path, page_no: int, patient_id: str) -> PageEntry:
    """Cheap triage of one page (cached)."""
    key = _cache_key(png_path, "index")
    cached = _cache_load(patient_id, key)
    if cached is None:
        from .llm import chat_json  # lazy import keeps tests SDK-free

        cached = chat_json(_INDEX_SYSTEM, "Classify and summarize this page.", image_path=png_path)
        _cache_store(patient_id, key, cached)
    return PageEntry(
        page_no=page_no,
        doc_type_guess=cached.get("doc_type", "other"),
        summary=cached.get("summary", ""),
        legibility=_legibility(cached.get("legibility", "medium")),
        extracted=False,
        cache_key=key,
    )


def build_page_index(pdf_path: Path, patient_id: str) -> list[PageEntry]:
    """Render + triage every page into a cheap index."""
    pngs = render_pages(pdf_path, patient_id)
    return [index_page(png, i + 1, patient_id) for i, png in enumerate(pngs)]


def extract_page(page_no: int, patient_id: str) -> dict[str, Any]:
    """Deep extraction of one page (cached). Returns the raw extraction dict
    including ``ocr_text`` (used by the verifier as the ground-truth corpus),
    ``legibility`` and structured ``fields`` each carrying a verbatim ``quote``.

    Raises on transport/parse failure so the calling tool converts it to a
    ToolResult.failure — a failed read is never treated as an empty page.
    """
    png_path = _page_png(page_no, patient_id)
    if png_path is None:
        raise FileNotFoundError(f"Rendered page {page_no} not found for {patient_id}")

    key = _cache_key(png_path, "extract")
    cached = _cache_load(patient_id, key)
    if cached is not None:
        return cached

    from .llm import chat_json

    result = chat_json(_EXTRACT_SYSTEM, f"Extract page {page_no}.", image_path=png_path)
    result["page_no"] = page_no
    result["cache_key"] = key
    _cache_store(patient_id, key, result)
    return result


def get_cached_ocr(page_no: int, patient_id: str) -> Optional[str]:
    """Return the cached OCR text for a page if it has been extracted, else None.
    The provenance verifier uses this as the corpus a quote must appear in."""
    png_path = _page_png(page_no, patient_id)
    if png_path is None:
        return None
    key = _cache_key(png_path, "extract")
    cached = _cache_load(patient_id, key)
    return cached.get("ocr_text") if cached else None
