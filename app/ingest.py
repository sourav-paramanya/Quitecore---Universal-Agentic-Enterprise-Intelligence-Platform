"""Document ingestion CLI.

python -m app.ingest ingest [--dir D]          ingest every PDF into the configured store
python -m app.ingest compare --models M1 M2    compare embedding models on the eval's document questions (hit@k)
"""

import argparse
import sys
import tempfile
from pathlib import Path

from app.core.config import get_settings
from app.rag.documents import chunk_pages, extract_pages
from app.rag.embeddings import FastEmbedEmbedder
from app.rag.store import DocHit, DocumentStore


def ingest_directory(store: DocumentStore, docs_dir: Path, *, size: int, overlap: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    for pdf in sorted(docs_dir.glob("*.pdf")):
        counts[pdf.name] = store.replace_document(pdf.name, chunk_pages(extract_pages(pdf), pdf.name, size=size, overlap=overlap))
    return counts


def hit_at_k(hits: list[DocHit], filename: str, page: int) -> bool:
    return any(h.filename == filename and h.page == page for h in hits)


def _document_cases():
    from evals.dataset import load_dataset
    from app.knowledge.structured_kb import REPO_ROOT

    ds = load_dataset(REPO_ROOT / "evals" / "datasets" / "v1")
    for case in ds.cases:
        for cit in case.expected.citations:
            if getattr(cit, "source", "document") == "document" and cit.page is not None:
                yield case.question, cit.filename, cit.page
                break


def _compare(models: list[str], k: int) -> int:
    s = get_settings()
    cases = list(_document_cases())
    print(f"{len(cases)} document questions, hit@{k}")
    results = {}
    for model in models:
        try:
            embedder = FastEmbedEmbedder(model)
        except ValueError as err:
            print(f"{model}: {err}")
            continue
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = DocumentStore(Path(tmp), "compare", embedder)
            ingest_directory(store, s.docs_source_dir, size=s.chunk_size_chars, overlap=s.chunk_overlap_chars)
            hits = sum(hit_at_k(store.search(q, k), f, p) for q, f, p in cases)
            del store
        results[model] = hits
        print(f"{model}: {hits}/{len(cases)} = {hits / len(cases):.1%}")
    if results:
        print(f"best: {max(results, key=results.get)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="python -m app.ingest")
    sub = p.add_subparsers(dest="command", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("--dir", type=Path, default=None)
    c = sub.add_parser("compare")
    c.add_argument("--models", nargs="+", required=True)
    c.add_argument("--k", type=int, default=5)
    args = p.parse_args(argv)
    s = get_settings()
    if args.command == "compare":
        return _compare(args.models, args.k)
    store = DocumentStore(s.chroma_persist_dir, s.vector_collection_name, FastEmbedEmbedder(s.embedding_model))
    for name, n in ingest_directory(store, args.dir or s.docs_source_dir, size=s.chunk_size_chars, overlap=s.chunk_overlap_chars).items():
        print(f"{name}: {n} chunks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
