"""Match business-metric words in a question to the draft metric catalogue (knowledge_db/metrics.json)."""

from pydantic import BaseModel
from rapidfuzz import fuzz

from app.knowledge.entity_resolver import _tokens, question_words
from app.knowledge.structured_kb import KnowledgeBase


class MetricCandidate(BaseModel):
    id: str
    name: str
    score: float
    matched: str
    table: str
    column: str
    measure: str
    unit: str
    filters: list[str]
    draft: bool = True


def find_metrics(text: str, kb: KnowledgeBase, *, min_score: float = 85, limit: int = 3) -> list[MetricCandidate]:
    words = question_words(text, kb)
    best: dict[str, tuple[float, int, str]] = {}  # id → (score, alias length, matched words)
    for m in kb.metrics:
        for alias in m.get("aliases", []):
            a = tuple(question_words(alias, kb)) or tuple(_tokens(alias))
            n = len(a)
            for i in range(len(words) - n + 1):
                ngram = " ".join(words[i : i + n])
                s = fuzz.ratio(ngram, " ".join(a))
                key = (s, len(" ".join(a)))
                if s >= min_score and (m["id"] not in best or key > best[m["id"]][:2]):
                    best[m["id"]] = (s, len(" ".join(a)), ngram)
    by_id = {m["id"]: m for m in kb.metrics}
    ranked = sorted(best.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]))[:limit]
    return [
        MetricCandidate(id=mid, name=by_id[mid]["name_en"], score=round(s, 1), matched=matched,
                        table=by_id[mid]["table"], column=by_id[mid]["column"], measure=by_id[mid]["measure"],
                        unit=by_id[mid]["unit"], filters=list(by_id[mid]["filters"]),
                        draft=by_id[mid].get("status") == "draft")
        for mid, (s, _, matched) in ranked
    ]
