"""Page lookup tests: a page number must always resolve to its own image."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, ingestion


@pytest.mark.parametrize("total", [9, 71, 120])
def test_each_page_number_reads_its_own_page(tmp_path, monkeypatch, total):
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path)
    pages = config.pages_dir("p")
    pages.mkdir(parents=True)
    for n in range(1, total + 1):
        # Named the way pdftoppm does: padded to the width of the last page.
        png = pages / f"page-{n:0{len(str(total))}d}.png"
        png.write_bytes(f"image {n}".encode())
        key = ingestion._cache_key(png, "extract")
        ingestion._cache_store("p", key, {"ocr_text": f"text of page {n}"})

    for n in range(1, total + 1):
        assert ingestion.get_cached_ocr(n, "p") == f"text of page {n}"
        assert ingestion.extract_page(n, "p") == {"ocr_text": f"text of page {n}"}

    assert ingestion.get_cached_ocr(total + 1, "p") is None
    with pytest.raises(FileNotFoundError):
        ingestion.extract_page(total + 1, "p")
