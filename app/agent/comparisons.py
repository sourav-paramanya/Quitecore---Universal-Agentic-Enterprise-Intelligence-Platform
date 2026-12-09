"""Document-versus-data comparisons: declared by the LLM, checked and judged by code (Phase 5 spec §3.1).

Owner decision H1: when sources disagree both are shown with their sources and the difference is stated plainly;
no verdict on which source is right.
"""

import json
import unicodedata

from app.agent.models import Evidence, SourceComparison
from app.agent.numbers import close, extract_numbers
from app.knowledge.structured_kb import KnowledgeBase
from app.knowledge.units import canonical_unit

_DOC_KINDS = {"document", "knowledge_db"}
_DATA_KINDS = {"sql", "calculation"}


def _norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).casefold().split())


def _text(ev: Evidence) -> str:
    return ev.content if isinstance(ev.content, str) else json.dumps(ev.content, ensure_ascii=False)


def is_printed(c: SourceComparison, evidence: dict[str, Evidence]) -> bool:
    """True when every document value is printed in the cited text (not just the model's reading of a phrase)."""
    ev = evidence.get(c.document_ref)
    nums = extract_numbers(_text(ev)) if ev else []
    return all(any(close(v, n, rel=0, abs_tol=1e-9) for n in nums) for v in c.document_values)


def comparison_findings(c: SourceComparison, evidence: dict[str, Evidence], results: dict) -> list[str]:
    from app.agent.validator import _evidence_numbers  # validator imports this module

    out: list[str] = []
    doc = evidence.get(c.document_ref)
    if doc is None or doc.source_type not in _DOC_KINDS or doc.execution_status != "success":
        out.append(f"comparison '{c.claim}': document_ref {c.document_ref} must be a document or glossary evidence")
    elif _norm(c.document_quote) not in _norm(_text(doc)):
        out.append(f"comparison '{c.claim}': the quote {c.document_quote!r} is not in {c.document_ref}; quote the document exactly")
    data = evidence.get(c.data_ref)
    if data is None or data.source_type not in _DATA_KINDS or data.execution_status != "success":
        out.append(f"comparison '{c.claim}': data_ref {c.data_ref} must be a SQL or calculation evidence")
    elif not any(close(c.data_value, n) for n in _evidence_numbers(c.data_ref, evidence, results)):
        out.append(f"comparison '{c.claim}': data_value {c.data_value:g} is not in {c.data_ref}")
    if not c.document_values:
        out.append(f"comparison '{c.claim}': document_values is empty")
    return out


def judge(c: SourceComparison, kb: KnowledgeBase) -> SourceComparison:
    """Set the verdict from the figures; any verdict the model wrote is replaced."""
    u_doc, u_data = canonical_unit(c.document_unit, kb), canonical_unit(c.data_unit, kb)
    if u_doc is None or u_doc != u_data:
        verdict = "not_comparable"
    else:
        lo, hi = min(c.document_values), max(c.document_values)
        inside = lo <= c.data_value <= hi or close(c.data_value, lo) or close(c.data_value, hi)
        verdict = "agree" if inside else "differ"
    return c.model_copy(update={"verdict": verdict})


def _fmt(v: float) -> str:
    return f"{v:,.2f}".rstrip("0").rstrip(".") if v != int(v) else f"{int(v):,}"


def comparison_limitation(c: SourceComparison, evidence: dict[str, Evidence], language: str) -> str | None:
    if c.verdict not in ("differ", "not_comparable"):
        return None
    doc = evidence.get(c.document_ref)
    cit = (doc.citation or {}) if doc else {}
    where = cit.get("filename", c.document_ref) + (f" p.{cit['page']}" if cit.get("page") else "")
    printed = is_printed(c, evidence)
    values = "–".join(_fmt(v) for v in sorted(set(c.document_values))) if printed else f'"{c.document_quote}"'
    doc_fig = f"{values} {c.document_unit}" if printed else values
    bn = language == "bn"
    if c.document_period:
        dated = f" ({c.document_period})"
    else:
        dated = " (ডকুমেন্টে সংখ্যাটির তারিখ উল্লেখ নেই)" if bn else " (the document does not state the date of its figure)"
    data_fig = f"{_fmt(c.data_value)} {c.data_unit}"
    if c.verdict == "not_comparable":
        if bn:
            return f"তুলনীয় নয়: {where}-এর সংখ্যা ({doc_fig}) আর data-র সংখ্যা ({data_fig}) ভিন্ন এককে।"
        return f"Not comparable: the figure in {where} ({doc_fig}) and the data ({data_fig}) are in different units."
    if bn:
        return f"উৎস দুটি ভিন্ন: {where}-এ {doc_fig}{dated}; data অনুযায়ী {c.data_period}-এ {data_fig}।"
    return f"Sources differ: {where} gives {doc_fig}{dated}; the data gives {data_fig} for {c.data_period}."
