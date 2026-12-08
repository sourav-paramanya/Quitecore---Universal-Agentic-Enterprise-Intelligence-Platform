"""Check a submitted answer before any user sees it (spec §4.5).

1. number provenance: every visible number is backed by referenced evidence;
2. entity IDs exist in the knowledge DB;
3. UI blocks reference evidence that exists, is cited, and has the named columns/values;
4. status consistency: supported needs successful evidence; not_found/ambiguous carry no figures.
"""

import json
import re
from typing import Any

from app.agent.models import Chart, Evidence, FinalAnswer, MetricCard, Table, UIBlock
from app.agent.numbers import close, extract_numbers
from app.knowledge.structured_kb import KnowledgeBase
from app.sql.executor import QueryResult

__all__ = ["block_numbers", "extract_numbers", "strip_unverified", "unverified_numbers", "validate_answer"]

LIMITATION = "Some figures could not be verified and were removed."


def block_numbers(blocks: list[UIBlock]) -> list[float]:
    out: list[float] = []
    for b in blocks:
        if isinstance(b, MetricCard):
            out.append(float(b.value))
        elif isinstance(b, Table):
            for row in b.rows:
                for cell in row:
                    if isinstance(cell, (int, float)) and not isinstance(cell, bool):
                        out.append(float(cell))
                    elif isinstance(cell, str):
                        out.extend(extract_numbers(cell))
    return out


def _exempt(value: float, question_numbers: list[float]) -> bool:
    if any(close(value, q, rel=0, abs_tol=1e-9) for q in question_numbers):
        return True
    if value == int(value) and (0 <= value <= 31 or 1900 <= value <= 2100):
        return True
    return False


def _flatten_numbers(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _flatten_numbers(v)]
    if isinstance(obj, (list, tuple)):
        return [n for v in obj for n in _flatten_numbers(v)]
    if isinstance(obj, str):
        return extract_numbers(obj)
    return []


def _evidence_numbers(eid: str, evidence: dict[str, Evidence], results: dict[str, QueryResult]) -> list[float]:
    ev = evidence.get(eid)
    if ev is None or ev.execution_status != "success":
        return []
    if ev.source_type == "sql":
        res = results.get(eid)
        return _flatten_numbers([list(r) for r in res.rows]) if res else []
    if ev.source_type == "calculation":
        return _flatten_numbers(ev.content.get("result") if isinstance(ev.content, dict) else ev.content)
    if ev.source_type in ("document", "knowledge_db"):
        content = ev.content if isinstance(ev.content, str) else json.dumps(ev.content, ensure_ascii=False)
        return extract_numbers(content)
    return []


def _visible_numbers(answer: FinalAnswer) -> list[float]:
    return extract_numbers(answer.answer_text) + block_numbers(answer.blocks)


def unverified_numbers(answer: FinalAnswer, evidence: dict[str, Evidence], results: dict[str, QueryResult], question: str) -> set[float]:
    pool = [n for eid in answer.evidence_refs for n in _evidence_numbers(eid, evidence, results)]
    qnums = extract_numbers(question)
    return {v for v in _visible_numbers(answer) if not _exempt(v, qnums) and not any(close(v, p) for p in pool)}


def validate_answer(answer: FinalAnswer, evidence: dict[str, Evidence], results: dict[str, QueryResult],
                    kb: KnowledgeBase, question: str) -> list[str]:
    findings: list[str] = []
    for eid in answer.evidence_refs:
        if eid not in evidence:
            findings.append(f"evidence_refs names {eid}, which does not exist")

    for v in sorted(unverified_numbers(answer, evidence, results, question)):
        findings.append(f"the number {v:g} is not in any referenced evidence; take it from a tool result or remove it")

    for ent in answer.entities:
        if not kb.has_entity(ent.type, ent.id):
            findings.append(f"entity {ent.type}:{ent.id} is not in the knowledge DB; use resolve_entities")

    for i, b in enumerate(answer.blocks):
        ref = getattr(b, "evidence_ref", None)
        if ref is None:
            continue
        if ref not in evidence:
            findings.append(f"block {i} cites {ref}, which does not exist")
            continue
        if ref not in answer.evidence_refs:
            findings.append(f"block {i} cites {ref}, which is missing from evidence_refs")
        res = results.get(ref)
        if isinstance(b, (Table, Chart)) and res is not None:
            cols = b.columns if isinstance(b, Table) else [b.x, *b.y]
            missing = [c for c in cols if c not in res.columns]
            if missing:
                findings.append(f"block {i} uses columns {missing} that {ref} does not have (has {res.columns})")
        if isinstance(b, MetricCard) and not any(close(b.value, p) for p in _evidence_numbers(ref, evidence, results)):
            findings.append(f"block {i} value {b.value:g} is not in {ref}")

    if answer.status == "supported":
        if not any(evidence.get(e) and evidence[e].execution_status == "success" for e in answer.evidence_refs):
            findings.append("status is supported but no successful evidence is referenced (zero rows is not a zero answer)")
    if answer.status in ("not_found", "ambiguous"):
        figures = [v for v in _visible_numbers(answer) if not _exempt(v, extract_numbers(question))]
        if figures:
            findings.append(f"a {answer.status} answer must not state figures: {figures}")
    return findings


_SENTENCE = re.compile(r"(?<=[।!?])\s*|(?<=\.)\s+(?=\D)|\n+")


def strip_unverified(answer: FinalAnswer, unverified: set[float]) -> FinalAnswer:
    def bad(nums: list[float]) -> bool:
        return any(close(n, u, rel=0, abs_tol=1e-9) for n in nums for u in unverified)

    sentences = [s for s in _SENTENCE.split(answer.answer_text) if s and s.strip()]
    text = " ".join(s.strip() for s in sentences if not bad(extract_numbers(s)))
    blocks = [b for b in answer.blocks if not bad(block_numbers([b]))]
    return answer.model_copy(update={
        "answer_text": text, "blocks": blocks, "status": "partial",
        "limitations": [*answer.limitations, LIMITATION],
    })
