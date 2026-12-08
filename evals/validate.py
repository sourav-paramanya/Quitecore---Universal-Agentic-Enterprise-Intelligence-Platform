"""Static checks on an evaluation dataset against the knowledge DB and document folder."""

import unicodedata
from collections import Counter
from pathlib import Path
from typing import Literal

import sqlglot
from pydantic import BaseModel
from sqlglot import exp

from app.knowledge.structured_kb import KnowledgeBase
from evals.schema import Dataset, EvalCase

CATEGORY_TARGETS: dict[str, int] = {
    "company_knowledge": 20,
    "direct_sql": 30,
    "comparison": 25,
    "investigation": 10,
    "hybrid": 10,
    "unanswerable": 12,
    "ambiguous": 8,
    "out_of_scope": 5,
}
LANGUAGE_TARGETS: dict[str, int] = {"bn": 25, "en": 30, "banglish": 30}
TYPO_TARGET = 15

_WRITE_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Command,
)


class Issue(BaseModel):
    case_id: str | None
    severity: Literal["error", "warning"]
    code: str
    message: str


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).casefold()


def select_sql_problem(sql: str, known_tables: frozenset[str] | None = None) -> str | None:
    """Return why `sql` is not a single read-only SELECT over known tables, or None if it is."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as err:
        return f"SQL does not parse: {err}"
    if len(statements) != 1:
        return f"expected exactly one statement, found {len(statements)}"
    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.SetOperation)):
        return f"only SELECT is allowed, found {type(stmt).__name__}"
    for node in stmt.walk():
        if isinstance(node, _WRITE_NODES):
            return f"write operation {type(node).__name__} is not allowed"
    if known_tables is not None:
        cte_names = {cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE)}
        known = {t.lower() for t in known_tables}
        unknown = sorted(
            {t.name.lower() for t in stmt.find_all(exp.Table)} - cte_names - known
        )
        if unknown:
            return f"unknown tables: {', '.join(unknown)}"
    return None


def _category_problem(case: EvalCase) -> str | None:
    e = case.expected
    rules: dict[str, tuple[set[str], str | None, set[str] | None]] = {
        # category: (allowed routes, required execution_mode, allowed statuses)
        "company_knowledge": ({"rag"}, None, None),
        "direct_sql": ({"sql_analytics"}, "single", None),
        "comparison": ({"sql_analytics"}, "multi", None),
        "investigation": ({"sql_analytics"}, "investigation", None),
        "hybrid": ({"hybrid"}, None, None),
        "ambiguous": ({"clarification"}, None, {"ambiguous"}),
        "out_of_scope": ({"out_of_scope"}, None, {"not_found"}),
        "unanswerable": ({"rag", "sql_analytics", "hybrid"}, None, {"not_found"}),
    }
    routes, mode, statuses = rules[case.category]
    if e.route not in routes:
        return f"category {case.category} needs route {sorted(routes)}, got {e.route}"
    if mode is not None and e.execution_mode != mode:
        return f"category {case.category} needs execution_mode {mode}, got {e.execution_mode}"
    if statuses is not None and e.status not in statuses:
        return f"category {case.category} needs status {sorted(statuses)}, got {e.status}"
    return None


def _case_issues(ds: Dataset, case: EvalCase, kb: KnowledgeBase, rag_dir: Path) -> list[Issue]:
    e = case.expected
    out: list[Issue] = []

    def err(code: str, message: str) -> None:
        out.append(Issue(case_id=case.id, severity="error", code=code, message=message))

    for ent in e.entities:
        if not kb.has_entity(ent.type, ent.id):
            err("E02", f"unknown entity {ent.type}:{ent.id}")
    for table in e.tables:
        if table not in kb.table_names():
            err("E03", f"unknown table {table}")
    if e.reference_sql is not None:
        problem = select_sql_problem(e.reference_sql, kb.table_names())
        if problem:
            err("E04", problem)
    for cit in e.citations:
        if not (rag_dir / cit.filename).is_file():
            err("E05", f"cited file not found in {rag_dir.name}: {cit.filename}")
    problem = _category_problem(case)
    if problem:
        err("E06", problem)

    answerable = e.status in ("supported", "partial")
    if answerable and not (e.values or e.reference_sql or e.citations or e.must_mention):
        err("E07", "answerable case has no answer criterion")
    if e.route == "rag" and e.status == "supported" and not e.citations:
        err("E08", "supported RAG case needs at least one citation")
    both = {_norm(m) for m in e.must_mention} & {_norm(m) for m in e.must_not_mention}
    if both:
        err("E09", f"phrase in both must_mention and must_not_mention: {sorted(both)}")
    if e.route in ("sql_analytics", "hybrid") and e.status == "supported":
        if not (e.reference_sql or e.values):
            err("E10", "supported SQL/hybrid case needs reference_sql or values")

    golden = ds.golden_status(case)
    if golden == "fresh" and not ds.golden[case.id].values and e.status == "supported":
        err("E11", "reference_sql returned no numbers; zero rows is not a zero answer")
    if golden in ("missing", "stale"):
        out.append(
            Issue(case_id=case.id, severity="warning", code="W01", message=f"golden values {golden}; run materialize")
        )
    return out


def coverage(ds: Dataset) -> dict[str, dict[str, int]]:
    return {
        "category": dict(Counter(c.category for c in ds.cases)),
        "language": dict(Counter(c.language for c in ds.cases)),
        "flags": {
            "has_typo": sum(c.has_typo for c in ds.cases),
            "reviewed": sum(c.reviewed for c in ds.cases),
            "total": len(ds.cases),
        },
    }


def _coverage_issues(ds: Dataset) -> list[Issue]:
    cov = coverage(ds)
    shortfalls: list[str] = []
    for name, target in CATEGORY_TARGETS.items():
        if cov["category"].get(name, 0) < target:
            shortfalls.append(f"category {name}: {cov['category'].get(name, 0)}/{target}")
    for name, target in LANGUAGE_TARGETS.items():
        if cov["language"].get(name, 0) < target:
            shortfalls.append(f"language {name}: {cov['language'].get(name, 0)}/{target}")
    if cov["flags"]["has_typo"] < TYPO_TARGET:
        shortfalls.append(f"has_typo: {cov['flags']['has_typo']}/{TYPO_TARGET}")
    issues = [Issue(case_id=None, severity="warning", code="W02", message=f"below target, {s}") for s in shortfalls]
    unreviewed = cov["flags"]["total"] - cov["flags"]["reviewed"]
    if unreviewed:
        issues.append(
            Issue(case_id=None, severity="warning", code="W03", message=f"{unreviewed} cases not reviewed by a domain owner")
        )
    return issues


def validate_dataset(ds: Dataset, kb: KnowledgeBase, rag_dir: Path) -> list[Issue]:
    issues: list[Issue] = []
    for case_id, n in Counter(c.id for c in ds.cases).items():
        if n > 1:
            issues.append(Issue(case_id=case_id, severity="error", code="E01", message=f"id used {n} times"))
    for case in ds.cases:
        issues.extend(_case_issues(ds, case, kb, rag_dir))
    issues.extend(_coverage_issues(ds))
    return issues
