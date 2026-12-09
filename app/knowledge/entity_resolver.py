"""Match words in a question to knowledge-DB entities (deterministic; no LLM).

Fuzzy and Banglish matching only produce candidates with scores; the LLM decides among them,
and canonical IDs always come from the knowledge DB.
"""

import re
import unicodedata
from functools import lru_cache

from pydantic import BaseModel
from rapidfuzz import fuzz

from app.knowledge.structured_kb import KnowledgeBase

HINT_SCORE = 90.0
PARTIAL_NAME_WEIGHT = 0.92  # one distinctive word of a multi-word name, e.g. "meghna" → "Meghna Petroleum"
_SPLIT = re.compile(r"[\s,.;:!?()\[\]{}'\"’‘“”/\|।-]+")


class EntityCandidate(BaseModel):
    type: str
    id: int | str
    name: str
    score: float
    matched: str
    draft: bool = False  # matched only through a draft alias (knowledge_db/aliases.json)


class ProductGroupHint(BaseModel):
    name: str
    ids: list[int]
    matched: str


class AmbiguityGroup(BaseModel):
    span: str
    candidates: list[EntityCandidate]


def _tokens(text: str) -> list[str]:
    return [t for t in _SPLIT.split(unicodedata.normalize("NFC", text).casefold()) if t]


@lru_cache(maxsize=4)
def _name_index(kb_id: int, kb: KnowledgeBase) -> list[tuple[str, int | str, str, tuple[str, ...], bool]]:
    suffixes = {s.casefold() for s in kb.banglish.get("name_suffixes", [])}
    draft = {(t, i, unicodedata.normalize("NFC", a).casefold()) for t, i, a in kb.draft_aliases}
    index = []
    for etype in sorted(kb.entity_types()):
        for item in kb.entities[etype]:
            variants = [item.get("name"), item.get("name_bn"), *item.get("aliases", [])]
            for v in variants:
                if not v:
                    continue
                toks = tuple(t for t in _tokens(str(v)) if t not in suffixes)
                if toks:
                    is_draft = (etype, item["id"], unicodedata.normalize("NFC", str(v)).casefold()) in draft
                    index.append((etype, item["id"], item.get("name") or str(v), toks, is_draft))
    return index


def _strip_bn_suffix(word: str, suffixes: list[str]) -> str:
    for s in sorted(suffixes, key=len, reverse=True):
        if word.endswith(s) and len(word) - len(s) >= 3 and not word.isascii():
            return word[: -len(s)]
    return word


def question_words(text: str, kb: KnowledgeBase) -> list[str]:
    """NFC + casefold tokens with the Banglish map applied and Bangla case endings removed."""
    terms = {k.casefold(): v.casefold() for k, v in kb.banglish.get("terms", {}).items()}
    words = [terms.get(t, t) for t in _tokens(text)]
    words = [w for t in words for w in t.split()]  # a mapped term may be several words
    return [_strip_bn_suffix(w, kb.banglish.get("bn_suffixes", [])) for w in words]


def _score(ngram: tuple[str, ...], name: tuple[str, ...], generic: set[str]) -> float:
    score = fuzz.ratio(" ".join(ngram), " ".join(name))
    if len(name) > 1 and len(ngram) == 1:
        word = ngram[0]
        if word not in generic and len(word) >= 4:
            best = max(fuzz.ratio(word, t) for t in name if t not in generic) if any(t not in generic for t in name) else 0
            score = max(score, PARTIAL_NAME_WEIGHT * best)
    return score


def resolve_entities(text: str, kb: KnowledgeBase, *, limit: int = 10, min_score: float = 70) -> list[EntityCandidate]:
    generic = {g.casefold() for g in kb.banglish.get("generic_terms", [])}
    words = question_words(text, kb)
    best: dict[tuple[str, int | str], EntityCandidate] = {}
    for etype, eid, ename, name, is_draft in _name_index(id(kb), kb):
        n = len(name)
        for size in {1, max(1, n - 1), n, n + 1}:
            for i in range(len(words) - size + 1):
                ngram = tuple(words[i : i + size])
                s = _score(ngram, name, generic)
                # common words alone never name an entity, unless they are exactly a full multi-word name
                if all(w in generic or len(w) < 3 for w in ngram) and not (len(ngram) > 1 and ngram == name):
                    continue
                key = (etype, eid)
                s = round(s, 1)
                if s < min_score:
                    continue
                cur = best.get(key)
                if cur is None or s > cur.score or (s == cur.score and cur.draft and not is_draft):
                    best[key] = EntityCandidate(type=etype, id=eid, name=ename, score=s, matched=" ".join(ngram), draft=is_draft)
    # equal scores: confirmed names before draft aliases
    return sorted(best.values(), key=lambda c: (-c.score, c.draft, c.type, str(c.id)))[:limit]


def entity_hints(text: str, kb: KnowledgeBase) -> list[EntityCandidate]:
    """Confident candidates to show the LLM up front; ambiguous ones are all kept for the LLM to judge."""
    return [c for c in resolve_entities(text, kb, limit=20) if c.score >= HINT_SCORE]


def resolve_product_groups(candidates: list[EntityCandidate], kb: KnowledgeBase) -> list[ProductGroupHint]:
    """Products that are reported under several ids (Diesel = HSD + Diesel, ...)."""
    groups = kb.entities.get("product_groups", {})
    out: list[ProductGroupHint] = []
    for c in candidates:
        if c.type != "oil_product":
            continue
        for name, ids in groups.items():
            if c.id in ids and len(ids) > 1 and name not in {g.name for g in out}:
                out.append(ProductGroupHint(name=name, ids=list(ids), matched=c.matched))
    return out


def ambiguity_groups(candidates: list[EntityCandidate]) -> list[AmbiguityGroup]:
    """Confident candidates for different entities found on the same words of the question."""
    by_span: dict[str, list[EntityCandidate]] = {}
    for c in candidates:
        if c.score >= HINT_SCORE:
            by_span.setdefault(c.matched, []).append(c)
    return [AmbiguityGroup(span=span, candidates=cs) for span, cs in by_span.items()
            if len({(c.type, c.id) for c in cs}) > 1]
