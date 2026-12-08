from pathlib import Path

import pytest

from app.rag.documents import chunk_pages, extract_pages

PDF = Path("data/docs/Energy and Mineral Resources Division.pdf")


def test_chunks_do_not_cross_pages():
    pages = ["a" * 50, "b" * 50]
    chunks = chunk_pages(pages, "f.pdf", size=30, overlap=5)
    assert all(set(c.text) == {"a"} for c in chunks if c.page == 1)
    assert all(set(c.text) == {"b"} for c in chunks if c.page == 2)


def test_chunk_overlap_and_ids():
    text = " ".join(f"w{i:03d}" for i in range(60))  # 299 chars
    chunks = chunk_pages([text], "f.pdf", size=100, overlap=20)
    assert [c.chunk_id for c in chunks][:2] == ["p001_c01", "p001_c02"]
    assert chunks[0].text[-20:] == chunks[1].text[:20]
    assert all(len(c.text) <= 100 for c in chunks)
    assert chunks[-1].text.endswith("w059")


def test_empty_pages_skipped_and_whitespace_normalized():
    chunks = chunk_pages(["  ", "x   y\n\nz"], "f.pdf", size=100, overlap=10)
    assert [(c.page, c.text) for c in chunks] == [(2, "x y z")]


@pytest.mark.skipif(not PDF.exists(), reason="document not present")
def test_extract_pages_reads_real_pdf():
    pages = extract_pages(PDF)
    assert len(pages) == 11
    assert "Energy and Mineral Resources Division" in pages[0]
