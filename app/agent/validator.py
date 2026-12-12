"""Check a submitted answer before any user sees it (spec §4.5).

1. number provenance: every number the user can see — in answer_text, limitations and every text field of every
   block — is backed by referenced evidence; only real dates/years and numbers from the question are exempt;
2. entity IDs exist in the knowledge DB;
3. UI blocks reference evidence that exists, is cited, and has the named columns/values;
4. status consistency: supported needs successful data or document evidence; not_found/ambiguous carry no figures.
"""

import json
import re
import unicodedata
from decimal import Decimal
from typing import Any

from app.agent.models import Chart, Citations, Evidence, FinalAnswer, MetricCard, Table, TextBlock, UIBlock
from app.agent.numbers import NumberToken, close, extract_numbers, find_numbers
from app.knowledge.structured_kb import KnowledgeBase
from app.sql.executor import QueryResult

__all__ = ["with_required_citations", "block_numbers", "extract_numbers", "strip_unverified", "unverified_numbers", "validate_answer",
           "unverified_in_text"]

LIMITATION = "Some figures could not be verified and were removed."
_SUPPORTING = {"sql", "calculation", "document", "knowledge_db"}

_MONTHS = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?"
           r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|জানুয়ারি|ফেব্রুয়ারি|মার্চ|এপ্রিল|মে|জুন|জুলাই|আগস্ট|সেপ্টেম্বর"
           r"|অক্টোবর|নভেম্বর|ডিসেম্বর")
_DATE = re.compile(
    rf"\d{{4}}-\d{{2}}(?:-\d{{2}})?|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}|\d{{1,2}}\s+(?:{_MONTHS})\b(?:,?\s+\d{{4}})?"
    rf"|(?:{_MONTHS})\s+\d{{1,2}}(?:,\s*\d{{4}})?\b|(?:{_MONTHS})[,\s]+\d{{4}}",
    re.IGNORECASE,
)
_UNIT_AFTER = re.compile(r"\s*(?:%|mt\b|mmcfd|mmscfd|mmcf|bbl|mw\b|tk\b|টাকা|টন|মেট্রিক|tons?\b|tonnes?\b|barrels?\b)",
                         re.IGNORECASE)
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def _exempt_tokens(text: str, question_numbers: list[float]) -> list[NumberToken]:
    """Tokens of `text` that are not exempt: exempt are numbers from the question, dates, and bare 4-digit years."""
    t = text.translate(_BN_DIGITS)
    date_spans = [m.span() for m in _DATE.finditer(t)]
    keep = []
    for tok in find_numbers(text):
        if any(close(tok.value, q, rel=0, abs_tol=1e-9) for q in question_numbers):
            continue
        if any(s <= tok.start and tok.end <= e for s, e in date_spans):
            continue
        is_year = (not tok.scaled and re.fullmatch(r"\d{4}", tok.raw) and 1900 <= tok.value <= 2100
                   and not _UNIT_AFTER.match(t, tok.end))
        if is_year:
            continue
        keep.append(tok)
    return keep


def _block_texts(b: UIBlock) -> list[str]:
    """Free text shown by a block (numeric cells and metric values are handled separately)."""
    if isinstance(b, TextBlock):
        return [b.markdown]
    if isinstance(b, Chart):
        return [b.title]
    if isinstance(b, MetricCard):
        return [b.label, b.unit, b.period or ""]
    if isinstance(b, Table):
        return [*b.columns, *(c for row in b.rows for c in row if isinstance(c, str))]
    return []  # citations name sources (file names, pages); they are not claims


def _cell_numbers(cell: Any) -> list[float]:
    if isinstance(cell, bool) or cell is None:
        return []
    if isinstance(cell, (int, float)):
        return [float(cell)]
    return extract_numbers(str(cell))


def block_numbers(blocks: list[UIBlock]) -> list[float]:
    """Every number shown by the blocks, in display order."""
    out: list[float] = []
    for b in blocks:
        if isinstance(b, MetricCard):
            out.append(float(b.value))
            out += [n for s in (b.label, b.unit, b.period or "") for n in extract_numbers(s)]
        elif isinstance(b, Table):
            out += [n for c in b.columns for n in extract_numbers(c)]
            out += [n for row in b.rows for c in row for n in _cell_numbers(c)]
        else:
            out += [n for s in _block_texts(b) for n in extract_numbers(s)]
    return out


def _flatten_numbers(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float, Decimal)):  # Decimal: PostgreSQL numeric, e.g. ROUND(x::numeric, 2)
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
        return [float(res.row_count), *_flatten_numbers([list(r) for r in res.rows])] if res else []
    if ev.source_type == "calculation":
        numbers = _flatten_numbers(ev.content.get("result") if isinstance(ev.content, dict) else ev.content)
        if isinstance(ev.content, dict) and ev.content.get("table") and eid in results:
            numbers += _flatten_numbers([list(r) for r in results[eid].rows])  # analysis tables
        return numbers
    if ev.source_type in ("document", "knowledge_db"):
        content = ev.content if isinstance(ev.content, str) else json.dumps(ev.content, ensure_ascii=False)
        return extract_numbers(content)
    return []


def _visible_texts(answer: FinalAnswer) -> list[str]:
    return [answer.answer_text, *answer.limitations, *(s for b in answer.blocks for s in _block_texts(b))]


CONTEXT_CHARS = 60  # how far around a number to look for a decrease word


def _visible_items(answer: FinalAnswer, question: str) -> list[tuple[float, str]]:
    """Every visible number with the text around it ('' for numeric cells and metric values)."""
    qn = extract_numbers(question)
    items = [(tok.value, text[max(0, tok.start - CONTEXT_CHARS): tok.end + CONTEXT_CHARS])
             for text in _visible_texts(answer) for tok in _exempt_tokens(text, qn)]
    for b in answer.blocks:
        if isinstance(b, MetricCard):
            items.append((float(b.value), ""))
        if isinstance(b, Table):
            items += [(float(c), "") for row in b.rows for c in row if isinstance(c, (int, float)) and not isinstance(c, bool)]
    return items


def _visible_values(answer: FinalAnswer, question: str) -> list[float]:
    return [v for v, _ in _visible_items(answer, question)]


def _says_decrease(context: str, words: list[str]) -> bool:
    low = unicodedata.normalize("NFC", context).casefold()
    for w in words:
        w = unicodedata.normalize("NFC", w).casefold()
        if (re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low) if w.isascii() else w in low):
            return True
    return False


def _matches(value: float, context: str, pool: list[float], words: list[str]) -> bool:
    if any(close(value, p) for p in pool):
        return True
    # "fell by 20" for a change of -20: the sign is in the words, so an unsigned magnitude may match a negative value
    return value > 0 and _says_decrease(context, words) and any(p < 0 and close(value, -p) for p in pool)


def unverified_numbers(answer: FinalAnswer, evidence: dict[str, Evidence], results: dict[str, QueryResult], question: str,
                       kb: KnowledgeBase | None = None) -> set[float]:
    pool = [n for eid in answer.evidence_refs for n in _evidence_numbers(eid, evidence, results)]
    words = kb.banglish.get("decrease_words", []) if kb is not None else []
    return {v for v, ctx in _visible_items(answer, question) if not _matches(v, ctx, pool, words)}


def unverified_in_text(text: str, question: str) -> set[float]:
    """Non-exempt numbers in a text that cites no evidence (clarifications, not_found answers)."""
    return {t.value for t in _exempt_tokens(text, extract_numbers(question))}


def _cited(answer: FinalAnswer) -> set[tuple[str, int | None]]:
    return {(i.filename.casefold(), i.page) for b in answer.blocks if isinstance(b, Citations) for i in b.items}


def _missing_citations(answer: FinalAnswer, evidence: dict[str, Evidence]) -> list[tuple[str, dict]]:
    """Referenced document/glossary evidence whose source is not in any citations block."""
    cited = _cited(answer)
    out = []
    for eid in answer.evidence_refs:
        ev = evidence.get(eid)
        if ev is None or ev.source_type not in ("document", "knowledge_db") or not ev.citation:
            continue
        fname, page = ev.citation.get("filename", "").casefold(), ev.citation.get("page")
        if (fname, page) not in cited and not (page is None and any(f == fname for f, _ in cited)):
            out.append((eid, ev.citation))
    return out


def with_required_citations(answer: FinalAnswer, evidence: dict[str, Evidence]) -> FinalAnswer:
    """Add a citations block for referenced document/glossary evidence the answer did not cite (strip path)."""
    missing = _missing_citations(answer, evidence)
    if not missing:
        return answer
    items = [{"source": c.get("source", "document"), "filename": c["filename"], "page": c.get("page"),
              "chunk_id": c.get("chunk_id")} for _, c in missing]
    seen, unique = set(), []
    for i in items:
        if (i["filename"], i["page"]) not in seen:
            seen.add((i["filename"], i["page"]))
            unique.append(i)
    return answer.model_copy(update={"blocks": [*answer.blocks, Citations(type="citations", items=unique)]})


def autofix(answer: FinalAnswer, evidence: dict[str, Evidence], kb: KnowledgeBase) -> FinalAnswer:
    """Fix, in code, the problems that have exactly one correct fix and change nothing the user sees, so they cost no
    repair call: a block's existing evidence id missing from evidence_refs is added; evidence_refs naming evidence that
    does not exist are dropped; entities not in the KB are dropped. Everything else is left for validate_answer."""
    refs = [e for e in answer.evidence_refs if e in evidence]
    for b in answer.blocks:
        ref = getattr(b, "evidence_ref", None)
        if ref in evidence and ref not in refs:
            refs.append(ref)
    entities = [e for e in answer.entities if kb.has_entity(e.type, e.id)]
    if refs == answer.evidence_refs and len(entities) == len(answer.entities):
        return answer
    return answer.model_copy(update={"evidence_refs": refs, "entities": entities})


def validate_answer(answer: FinalAnswer, evidence: dict[str, Evidence], results: dict[str, QueryResult],
                    kb: KnowledgeBase, question: str) -> list[str]:
    findings: list[str] = []
    for eid in answer.evidence_refs:
        if eid not in evidence:
            findings.append(f"evidence_refs names {eid}, which does not exist")

    for v in sorted(unverified_numbers(answer, evidence, results, question, kb)):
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
            cols = b.columns if isinstance(b, Table) else [c for c in (b.x, b.group, *b.y) if c]
            missing = [c for c in cols if c not in res.columns]
            if missing:
                findings.append(f"block {i} uses columns {missing} that {ref} does not have (has {res.columns})")
        if isinstance(b, MetricCard) and not any(close(b.value, p) for p in _evidence_numbers(ref, evidence, results)):
            findings.append(f"block {i} value {b.value:g} is not in {ref}")

    for eid, cit in _missing_citations(answer, evidence):
        page = f" p.{cit['page']}" if cit.get("page") else ""
        findings.append(f"evidence {eid} ({cit.get('filename')}{page}) is used but not cited; add it to a citations block")

    from app.agent.comparisons import comparison_findings

    for c in answer.source_comparisons:
        findings += comparison_findings(c, evidence, results, question)

    if answer.status == "supported":
        if not any(evidence.get(e) and evidence[e].execution_status == "success" and evidence[e].source_type in _SUPPORTING
                   for e in answer.evidence_refs):
            findings.append("status is supported but no successful data or document evidence is referenced "
                            "(zero rows is not a zero answer)")
    if answer.status in ("not_found", "ambiguous"):
        figures = sorted({v for t in _visible_texts(answer) for v in unverified_in_text(t, question)})
        if figures:
            findings.append(f"a {answer.status} answer must not state figures: {figures}")
    return findings


_SENTENCE = re.compile(r"(?<=[।!?])\s*|(?<=\.)\s+(?=\D)|\n+")


def _has(text: str, unverified: set[float]) -> bool:
    return any(close(n, u, rel=0, abs_tol=1e-9) for n in extract_numbers(text) for u in unverified)


def strip_sentences(text: str, unverified: set[float]) -> str:
    """Remove the sentences that hold an unverified number, keeping the lines, lists and tables of the rest."""
    out: list[str] = []
    for line in text.split("\n"):
        if not line.strip():
            if out and out[-1].strip():
                out.append("")  # one blank line between blocks, never a run of them
            continue
        if line.lstrip().startswith("|"):  # a table row stays whole or goes whole
            if not _has(line, unverified):
                out.append(line)
            continue
        indent = line[: len(line) - len(line.lstrip())]
        kept = [s.strip() for s in _SENTENCE.split(line) if s and s.strip() and not _has(s, unverified)]
        if kept:
            out.append(indent + " ".join(kept))
    return "\n".join(out).strip()


def strip_unverified(answer: FinalAnswer, unverified: set[float]) -> FinalAnswer:
    def block_ok(b: UIBlock) -> bool:
        if isinstance(b, Citations):
            return True
        return not any(close(n, u, rel=0, abs_tol=1e-9) for n in block_numbers([b]) for u in unverified)

    return answer.model_copy(update={
        "answer_text": strip_sentences(answer.answer_text, unverified),
        "blocks": [b for b in answer.blocks if block_ok(b)],
        "status": "partial",
        "limitations": [*(l for l in answer.limitations if not _has(l, unverified)), LIMITATION],
    })
