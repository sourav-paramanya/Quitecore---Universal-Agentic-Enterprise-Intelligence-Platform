"""Look up glossary terms; the assistant quotes their text word for word."""

import unicodedata

from pydantic import BaseModel

from app.knowledge.structured_kb import KnowledgeBase


class GlossaryEntry(BaseModel):
    id: str
    name_en: str
    name_bn: str
    en: str
    bn: str
    figure: bool = False


def _norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).casefold().replace("_", " ").split())


def _keys(t: dict) -> set[str]:
    return {_norm(k) for k in [t["id"], t.get("name_en", ""), t.get("name_bn", ""), *t.get("aliases", [])] if k}


def _entry(t: dict) -> GlossaryEntry:
    return GlossaryEntry(
        id=t["id"], name_en=t.get("name_en", ""), name_bn=t.get("name_bn", ""),
        en=t.get("en", ""), bn=t.get("bn", ""), figure=bool(t.get("figure", False)),
    )


def lookup_glossary(kb: KnowledgeBase, term: str) -> GlossaryEntry | None:
    """An exact name or alias first; otherwise the term with the longest key found as whole words in the phrase."""
    wanted = _norm(term)
    terms = kb.glossary.get("terms", [])
    for t in terms:
        if wanted in _keys(t):
            return _entry(t)
    padded = f" {wanted} "
    best, best_len = None, 0
    for t in terms:
        for k in _keys(t):
            if len(k) > best_len and f" {k} " in padded:
                best, best_len = t, len(k)
    return _entry(best) if best else None
