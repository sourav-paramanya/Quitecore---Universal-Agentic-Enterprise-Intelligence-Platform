"""Canonical units (knowledge_db/units.json): two figures are compared only when both map to one canonical unit."""

import unicodedata

from app.knowledge.structured_kb import KnowledgeBase


def _norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).casefold().split())


def canonical_unit(text: str, kb: KnowledgeBase) -> str | None:
    wanted = _norm(text or "")
    for canonical, aliases in kb.units.get("units", {}).items():
        if wanted == _norm(canonical) or wanted in {_norm(a) for a in aliases}:
            return canonical
    return None
