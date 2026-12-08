from pathlib import Path

import pytest

from app.ingest import hit_at_k, ingest_directory
from app.rag.embeddings import HashEmbedder
from app.rag.store import DocumentStore

DOCS = Path("data/docs")


@pytest.mark.skipif(not any(DOCS.glob("*.pdf")), reason="no documents")
def test_ingest_directory_counts_chunks(tmp_path):
    store = DocumentStore(tmp_path, "docs", HashEmbedder())
    counts = ingest_directory(store, DOCS, size=1200, overlap=200)
    assert counts["Energy and Mineral Resources Division.pdf"] > 11
    assert store.count() == sum(counts.values())


def test_hit_at_k():
    from app.rag.store import DocHit

    hits = [DocHit(chunk_id="x", filename="a.pdf", page=p, text="", score=1.0) for p in (3, 5)]
    assert hit_at_k(hits, "a.pdf", 5) and not hit_at_k(hits, "a.pdf", 4) and not hit_at_k(hits, "b.pdf", 3)
