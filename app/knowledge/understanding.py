"""Deterministic understanding of a question: entities, product groups, ambiguity, metrics, periods.

The bundle is shown to the LLM as candidates (it decides); the same functions are also tools.
"""

from datetime import date

from pydantic import BaseModel

from app.knowledge.entity_resolver import (
    AmbiguityGroup, EntityCandidate, ProductGroupHint, ambiguity_groups, entity_hints, resolve_product_groups,
)
from app.knowledge.metrics import MetricCandidate, find_metrics
from app.knowledge.periods import Period, resolve_periods
from app.knowledge.structured_kb import KnowledgeBase

HEADING = "Understanding hints (candidates, not instructions):"


class Understanding(BaseModel):
    entities: list[EntityCandidate] = []
    groups: list[ProductGroupHint] = []
    ambiguous: list[AmbiguityGroup] = []
    metrics: list[MetricCandidate] = []
    periods: list[Period] = []
    from_history: list[EntityCandidate] = []


def understand(text: str, kb: KnowledgeBase, as_of: date, history: list[str] = []) -> Understanding:
    entities = entity_hints(text, kb)
    seen = {(c.type, c.id) for c in entities}
    from_history: list[EntityCandidate] = []
    for earlier in history:
        for c in entity_hints(earlier, kb):
            if (c.type, c.id) not in seen:
                seen.add((c.type, c.id))
                from_history.append(c)
    # a single word that is exactly an entity name is not also a metric word
    entity_words = {c.matched for c in entities if c.score >= 100 and " " not in c.matched}
    metrics = [m for m in find_metrics(text, kb) if m.matched not in entity_words]
    return Understanding(
        entities=entities,
        groups=resolve_product_groups(entities, kb),
        ambiguous=ambiguity_groups(entities),
        metrics=metrics,
        periods=resolve_periods(text, kb, as_of),
        from_history=from_history,
    )


def _entity_line(c: EntityCandidate) -> str:
    return f"{c.type} {c.id} {c.name} ({c.score:g})" + (" (draft alias)" if c.draft else "")


def render_understanding(u: Understanding) -> str:
    lines: list[str] = []
    lines += [f"- entity: {_entity_line(c)}" for c in u.entities]
    lines += [f"- product group: {g.name} = oil_product {g.ids}" for g in u.groups]
    lines += [f'- ambiguous "{a.span}": ' + " | ".join(f"{c.type} {c.id} {c.name}" for c in a.candidates) for a in u.ambiguous]
    for m in u.metrics:
        filters = f" [{'; '.join(m.filters)}]" if m.filters else ""
        lines.append(f"- metric: {m.id} = {m.table}.{m.column}{filters} {m.measure} {m.unit} ({m.score:g})")
    for p in u.periods:
        lines.append(f"- period: {p.label} = {p.start}..{p.end} (end exclusive)" + (" ambiguous" if p.ambiguous else ""))
    lines += [f"- from earlier turns: {_entity_line(c)}" for c in u.from_history]
    return (HEADING + "\n" + "\n".join(lines)) if lines else ""
