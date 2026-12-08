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


def lookup_glossary(kb: KnowledgeBase, term: str) -> GlossaryEntry | None:
    wanted = _norm(term)
    for t in kb.glossary.get("terms", []):
        keys = [t["id"], t.get("name_en", ""), t.get("name_bn", ""), *t.get("aliases", [])]
        if wanted in {_norm(k) for k in keys if k}:
            return GlossaryEntry(
                id=t["id"], name_en=t.get("name_en", ""), name_bn=t.get("name_bn", ""),
                en=t.get("en", ""), bn=t.get("bn", ""), figure=bool(t.get("figure", False)),
            )
    return None
