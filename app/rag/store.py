"""Chroma-backed document store; one collection per embedding model so vectors never mix."""

import re
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel

from app.rag.documents import Chunk
from app.rag.embeddings import Embedder


class DocHit(BaseModel):
    chunk_id: str
    filename: str
    page: int
    text: str
    score: float


def _collection_name(base: str, embedder_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", f"{base}-{embedder_name}").strip("-._")
    return slug[:63]


class DocumentStore:
    def __init__(self, persist_dir: Path, collection: str, embedder: Embedder) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False))
        self._embedder = embedder
        self._col = self._client.get_or_create_collection(
            _collection_name(collection, embedder.name), metadata={"hnsw:space": "cosine"}
        )

    def replace_document(self, filename: str, chunks: list[Chunk]) -> int:
        self._col.delete(where={"filename": filename})
        if not chunks:
            return 0
        self._col.add(
            ids=[f"{filename}::{c.chunk_id}" for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=self._embedder.embed_documents([c.text for c in chunks]),
            metadatas=[{"filename": c.filename, "page": c.page, "chunk_id": c.chunk_id, "source_type": "document"} for c in chunks],
        )
        return len(chunks)

    def count(self) -> int:
        return self._col.count()

    def search(self, query: str, k: int = 5) -> list[DocHit]:
        if self._col.count() == 0:
            return []
        res = self._col.query(query_embeddings=[self._embedder.embed_query(query)], n_results=min(k, self._col.count()))
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append(DocHit(chunk_id=meta["chunk_id"], filename=meta["filename"], page=int(meta["page"]), text=doc, score=1 - dist))
        return hits
