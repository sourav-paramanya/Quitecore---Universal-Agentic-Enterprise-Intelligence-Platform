"""Deterministic understanding of a question: entities, product groups, ambiguity, metrics, periods.

The bundle is shown to the LLM as candidates (it decides); the same functions are also tools.
"""

from collections.abc import Collection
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
    metrics = _promote_related(find_metrics(text, kb), entities, kb)
    return Understanding(
        entities=entities,
        groups=resolve_product_groups(entities, kb),
        ambiguous=ambiguity_groups(entities),
        metrics=metrics,
        periods=resolve_periods(text, kb, as_of),
        from_history=from_history,
    )


def _promote_related(metrics: list[MetricCandidate], entities: list[EntityCandidate], kb: KnowledgeBase) -> list[MetricCandidate]:
    """When the question has a metric word and names an entity a metric is tied to (a distribution company and
    'supply'), that metric is the likelier reading: put it first. Ties come from data (metrics.json related_entities)."""
    if not metrics:
        return metrics
    present = {(c.type, c.id) for c in entities}
    related = []
    for m in kb.metrics:
        if any((r["type"], i) in present for r in m.get("related_entities", []) for i in r["ids"]):
            related.append(m)
    if not related:
        return metrics
    best_score = max(c.score for c in metrics)
    promoted = []
    for m in related:
        existing = next((c for c in metrics if c.id == m["id"]), None)
        promoted.append(existing or MetricCandidate(
            id=m["id"], name=m["name_en"], score=best_score, matched="(related entity)", table=m["table"],
            column=m["column"], measure=m["measure"], unit=m["unit"], filters=list(m["filters"]),
            draft=m.get("status") == "draft"))
    ids = {c.id for c in promoted}
    return [*promoted, *(c for c in metrics if c.id not in ids)][:4]


def _entity_line(c: EntityCandidate) -> str:
    return f"{c.type} {c.id} {c.name} ({c.score:g})" + (" (draft alias)" if c.draft else "")


FIGURE_NOTE = " (a figure: the user wants the number, not the definition)"


def figure_metrics(kb: KnowledgeBase) -> set[str]:
    """Metric ids whose glossary term is a figure: the metric's `glossary` link, or a term with the metric's own id."""
    figures = {t["id"] for t in kb.glossary.get("terms", []) if t.get("figure")}
    return {m["id"] for m in kb.metrics if m.get("glossary", m["id"]) in figures}


def render_understanding(u: Understanding, figures: Collection[str] = ()) -> str:
    """The hints as text. A metric that the glossary marks as a figure (`figure: true`) says so, so that a bare
    "gas supply koto" is answered with the number."""
    lines: list[str] = []
    lines += [f"- entity: {_entity_line(c)}" for c in u.entities]
    lines += [f"- product group: {g.name} = oil_product {g.ids}" for g in u.groups]
    lines += [f'- ambiguous "{a.span}": ' + " | ".join(f"{c.type} {c.id} {c.name}" for c in a.candidates) for a in u.ambiguous]
    for m in u.metrics:
        filters = f" [{'; '.join(m.filters)}]" if m.filters else ""
        note = FIGURE_NOTE if m.id in figures else ""
        lines.append(f"- metric: {m.id} = {m.table}.{m.column}{filters} {m.measure} {m.unit} ({m.score:g}){note}")
    for p in u.periods:
        lines.append(f"- period: {p.label} = {p.start}..{p.end} (end exclusive)" + (" ambiguous" if p.ambiguous else ""))
    lines += [f"- from earlier turns: {_entity_line(c)}" for c in u.from_history]
    return (HEADING + "\n" + "\n".join(lines)) if lines else ""
