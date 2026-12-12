"""The agent's tools: deterministic code the LLM chooses and parameterizes.

Every tool records Evidence the final answer must cite, and enforces the guardrails:
read-only SQL, SQL budget, calculations by code only, entity IDs from the knowledge DB.
"""

import json
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Callable, Literal

import sqlalchemy
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from app.agent.models import Budget, ChartKind, CitationItem, Evidence, FinalAnswer
from app.agent.numbers import extract_numbers, for_model, trim_float
from app.analytics import analysis
from app.analytics.calculations import CALCULATIONS
from app.core.config import Settings
from app.knowledge.entity_resolver import ambiguity_groups, resolve_entities, resolve_product_groups
from app.knowledge.metrics import find_metrics
from app.knowledge.periods import resolve_periods
from app.knowledge.glossary import lookup_glossary
from app.knowledge.schema_info import describe_tables
from app.knowledge.structured_kb import KnowledgeBase
from app.rag.store import DocumentStore
from app.sql.executor import QueryResult, SqlRejected, run_select

TERMINAL_TOOLS = {"submit_answer", "ask_clarification"}
# Phase 5: tools that only read the outside world run concurrently; tools that read evidence run after, in order
PARALLEL_TOOLS = {"run_sql", "search_documents", "resolve_entities", "get_schema", "lookup_glossary", "find_metric", "resolve_period"}
SEQUENTIAL_TOOLS = {"calculate", "analyze"}
PREVIEW_ROWS = 50


@dataclass
class ToolContext:
    kb: KnowledgeBase
    engine: sqlalchemy.Engine
    store: DocumentStore | None
    settings: Settings
    as_of: date
    budget: Budget
    on_event: Callable[[str, dict], None] | None = None
    trace: Any = None  # app.core.trace.Trace (or a no-op); used for the per-date trace log
    started: float = 0.0
    question: str = ""
    investigating: bool = False
    plan: list[str] = field(default_factory=list)
    # compute(args) -> outcome (no shared state, may run in a worker thread); commit(args, outcome) -> tool output
    phases: dict[str, tuple[Callable[[dict], Any], Callable[[dict, Any], str]]] = field(default_factory=dict)
    evidence: dict[str, Evidence] = field(default_factory=dict)
    results: dict[str, QueryResult] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)

    def next_id(self, prefix: str) -> str:
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        return f"{prefix}{self._counters[prefix]}"

    def emit(self, kind: str, data: dict) -> None:
        if self.on_event:
            self.on_event(kind, data)


def _jsonable(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    return str(v)


def _dump(obj: Any) -> str:
    """Tool output for the model: floats trimmed (numbers.for_model); evidence keeps full precision."""
    return json.dumps(for_model(obj), ensure_ascii=False, default=_jsonable)


def _norm_row(row: tuple) -> list:
    return [float(c) if isinstance(c, Decimal) else c for c in row]


# ---- argument schemas -------------------------------------------------------------------------


class Operand(BaseModel):
    """One named input. Exactly one shape: a cell (row + column), a whole column (column only), or a value
    (value) that appears in a document, glossary or calculation evidence. Flat on purpose: every provider's
    tool-schema converter keeps it intact."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="the input's name, e.g. old, new, part, total, values, rows, a, b, first, last")
    evidence_id: str = Field(description="evidence id: q1 (SQL), d1 (document), g1 (glossary), c1 (calculation)")
    row: int = Field(default=None, description="0-based row of a SQL result; give with column for one cell")
    column: str = Field(default=None, description="column of a SQL result; alone means the whole column")
    value: float = Field(default=None, description="a number that appears in a document/glossary/calculation evidence")


class ResolveArgs(BaseModel):
    text: str = Field(description="words that may name organizations, fields, products, sectors, depots")


class SchemaArgs(BaseModel):
    tables: list[str] | None = None
    domain: str | None = Field(None, description="gas, petroleum, coal, lpg, power, energy_mix ...")


class SqlArgs(BaseModel):
    sql: str = Field(description="one PostgreSQL SELECT statement")
    purpose: str = Field(description="what this query is for, in a few words")


class CalcArgs(BaseModel):
    operation: str = Field(description="sum | average | difference | percentage_change | share | growth_rate | rank")
    operands: list[Operand] = Field(
        description="named inputs — sum/average: values; difference: a, b; percentage_change: old, new; "
        "share: part, total; growth_rate: first, last; rank: rows (a column)"
    )
    params: dict[str, Any] = Field(default_factory=dict, description="growth_rate: {periods}; rank: {descending}")


class SearchArgs(BaseModel):
    query: str
    k: int = 5


class GlossaryArgs(BaseModel):
    term: str


class AnalyzeArgs(BaseModel):
    operation: str = Field(description="trend | change | contribution | outliers | compare | summary")
    evidence_id: str = Field(description="table to analyse: a SQL result (qN) or an earlier analysis table (cN)")
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="trend (direction, % change, slope over ordered periods): x, y, optional start and end (inclusive "
        "x bounds such as \"2026-04\", \"2026-09\"). The change runs from first_x to last_x, named in its summary: when "
        "the table holds periods outside the asked window, set start and end to the asked window, and label every "
        "change with the periods the summary names. "
        "change: before, after (a column or a list of columns paired in order); after - before and its % for every row "
        "and pair in one step (a negative change is a fall); use it rather than one calculate per cell. "
        "contribution (how much each group added to a change): group, period, value, before, after (period values). "
        "outliers: column, method (iqr|zscore), threshold. compare (two tables joined on a key): right_evidence_id, key, "
        "value, right_value. summary (count, sum, mean, median, min, max, std): column. "
        "All except compare accept where: {column: value} to pick one series from a long table.")


class InvestigateArgs(BaseModel):
    reason: str = Field(description="why this question needs an investigation, in a few words")
    plan: list[str] = Field(description="the analysis steps you intend to take; no figures that are not in the question")


class TextArgs(BaseModel):
    text: str


class ClarifyArgs(BaseModel):
    question: str = Field(description="the clarification question, in the user's answer language")
    options: list[str] = Field(
        default_factory=list,
        description="choices shown as buttons; the one clicked is sent back word for word as the user's next message, "
        "so each must be a complete answer (e.g. \"2026-10-01 to 2026-10-11\", \"September 2026\"), never a "
        "placeholder, a format hint or an example (\"Date range\", \"YYYY-MM-DD\", \"Another date\")")


CHART_KINDS_DOC = (
    "chart: the kind. x and y name columns of the evidence table. "
    "bar: compare values (x category, y one or more value columns). "
    "line: change over time (x time, y value columns). area: change over time, total emphasised (as line). "
    "stacked_bar: parts of a total per category (x category, y the part columns). "
    "stacked_area: parts of a total over time (as stacked_bar). "
    "pie / donut: share of one whole, about 8 parts at most; more parts fold into an Other that the page lists in full (x label, y [value]). "
    "scatter: relationship of two numbers (x numeric, y numeric columns). "
    "histogram: how values are distributed (y [value]; x empty). "
    "box: spread and outliers (y one or more value columns, x empty; or x = group and y [value]). "
    "heatmap: a value over two categories (x column category, y [row category, value]). "
    "funnel: stages falling away (x stage in order, y [value]). "
    "bullet: actual against target per row (x label, y [actual, target]). "
    "A user who names a chart kind gets that kind when the data fits it; say plainly when it does not.")


class BlockSpec(BaseModel):
    """One UI block. Set `type` and only that type's fields:
    metric_card: label, value, evidence_ref (unit, period optional);
    table: columns, rows, evidence_ref;
    chart: chart (kind, x, y per the kind below), evidence_ref (title optional);
    text: markdown;
    citations: items (each: source document|knowledge_db, filename, page, chunk_id)."""

    # One flat object instead of a union: some providers (Gemini) drop unions/anyOf/$defs from tool schemas and
    # the model would never see the block shapes. FinalAnswer still validates the submitted blocks strictly.
    model_config = ConfigDict(extra="forbid")

    type: Literal["metric_card", "table", "chart", "text", "citations"]
    label: str | None = Field(default=None, description="metric_card: what the number is")
    value: float | None = Field(default=None, description="metric_card: the number, exactly as in the evidence")
    unit: str | None = Field(default=None, description="metric_card: unit, e.g. MT, MMCFD")
    period: str | None = Field(default=None, description="metric_card: the period the value covers")
    columns: list[str] | None = Field(default=None, description=(
        "table: exactly the evidence table's column names (a subset, any order). For readable headers, alias the "
        "columns in SQL (AS \"Sales (MT)\"); a renamed column is rejected."))
    rows: list[list[str | float | None]] | None = Field(default=None, description="table: rows of cell values")
    chart: ChartKind | None = Field(default=None, description=CHART_KINDS_DOC)
    x: str | None = Field(default=None, description="chart: the evidence column named by the chart kind (see chart)")
    y: list[str] | None = Field(default=None, description="chart: the evidence columns named by the chart kind (see chart)")
    group: str | None = Field(default=None, description=(
        "chart (bar, line, area, stacked_bar, stacked_area; y is then ONE value column): the category column of a LONG "
        "table, one series per distinct value. For rows (company, depot, sale): x = company, group = depot, y = [sale] "
        "gives one bar per company split by depot. Rows sharing x and group are summed. Never chart one bar per row when "
        "the x labels repeat (a company named once per depot): GROUP BY in SQL to one row per label, or use group."))
    horizontal: bool | None = Field(default=None, description=(
        "chart (bar, stacked_bar): draw the bars sideways. Use it when category names are long or there are many."))
    title: str | None = Field(default=None, description="chart: title")
    markdown: str | None = Field(default=None, description="text: Markdown text")
    items: list[CitationItem] | None = Field(default=None, description="citations: the sources used")
    evidence_ref: str | None = Field(default=None, description="metric_card/table/chart: the evidence id (q1, c1, ...)")


class AnswerSpec(FinalAnswer):
    blocks: list[BlockSpec] = []


class SubmitArgs(BaseModel):
    answer: AnswerSpec


# ---- tools --------------------------------------------------------------------------------------


def build_tools(ctx: ToolContext) -> list[BaseTool]:
    # -- compute / commit pairs (Phase 5): compute touches no shared state; commit assigns ids in request order --

    def compute_resolve(a: dict) -> Any:
        return resolve_entities(a["text"], ctx.kb)

    def commit_resolve(a: dict, cands: Any) -> str:
        eid = ctx.next_id("e")
        ctx.evidence[eid] = Evidence(source_type="entity", source_id=eid, description=f"entity candidates for {a['text']!r}",
                                     content=[c.model_dump() for c in cands], execution_status="success" if cands else "empty")
        ctx.emit("tool", {"name": "resolve_entities", "summary": f"{len(cands)} candidates"})
        return _dump({"evidence_id": eid, "candidates": [c.model_dump() for c in cands],
                      "groups": [g.model_dump() for g in resolve_product_groups(cands, ctx.kb)],
                      "ambiguous": [x.model_dump() for x in ambiguity_groups(cands)]})

    def compute_schema(a: dict) -> Any:
        described = describe_tables(ctx.kb, tables=a.get("tables"), domain=a.get("domain"))
        described.pop("measures", None)  # the system prompt carries the measure kinds
        return _dump(described)

    def commit_schema(a: dict, out: Any) -> str:
        ctx.emit("tool", {"name": "get_schema", "summary": ", ".join(a.get("tables") or []) or (a.get("domain") or "")})
        return out

    def compute_sql(a: dict) -> Any:
        remaining = ctx.budget.deadline - time.monotonic()
        try:
            res = run_select(ctx.engine, a["sql"], known_tables=ctx.kb.table_names(),
                             timeout_s=max(1, min(ctx.settings.sql_query_timeout_sec, int(max(remaining, 1)))),
                             max_rows=ctx.settings.max_sql_rows)
        except (SqlRejected, sqlalchemy.exc.SQLAlchemyError) as err:
            return ("error", str(err).splitlines()[0])
        return ("ok", res)

    def commit_sql(a: dict, outcome: Any) -> str:
        ctx.budget.sql_calls += 1
        qid = ctx.next_id("q")
        ctx.emit("tool", {"name": "run_sql", "summary": a["purpose"]})
        kind, value = outcome
        if kind == "error":
            ctx.evidence[qid] = Evidence(source_type="sql", source_id=qid, description=a["purpose"],
                                         content={"sql": a["sql"], "error": value}, execution_status="error")
            return _dump({"evidence_id": qid, "error": value})
        res = value
        ctx.results[qid] = res
        ctx.evidence[qid] = Evidence(
            source_type="sql", source_id=qid, description=a["purpose"],
            content={"sql": a["sql"], "columns": res.columns, "row_count": res.row_count, "truncated": res.truncated},
            execution_status="success" if res.row_count else "empty",
        )
        return _dump({"evidence_id": qid, "columns": res.columns, "row_count": res.row_count, "truncated": res.truncated,
                      "rows": [_norm_row(r) for r in res.rows[:PREVIEW_ROWS]]})

    def compute_search(a: dict) -> Any:
        if ctx.store is None:
            return None
        return ctx.store.search(a["query"], k=a.get("k", 5))

    def commit_search(a: dict, hits: Any) -> str:
        if hits is None:
            return _dump({"error": "document search is not available"})
        out = []
        for h in hits:
            did = ctx.next_id("d")
            cit = {"source": "document", "filename": h.filename, "page": h.page, "chunk_id": h.chunk_id}
            ctx.evidence[did] = Evidence(source_type="document", source_id=did, description=f"{h.filename} p.{h.page}",
                                         content=h.text, execution_status="success", citation=cit)
            out.append({"evidence_id": did, **h.model_dump()})
        ctx.emit("tool", {"name": "search_documents", "summary": f"{len(out)} passages"})
        return _dump({"hits": out})

    def compute_glossary(a: dict) -> Any:
        return lookup_glossary(ctx.kb, a["term"])

    def commit_glossary(a: dict, entry: Any) -> str:
        ctx.emit("tool", {"name": "lookup_glossary", "summary": a["term"]})
        if entry is None:
            return _dump({"error": f"no glossary entry for {a['term']!r}"})
        gid = ctx.next_id("g")
        ctx.evidence[gid] = Evidence(source_type="knowledge_db", source_id=gid, description=f"glossary: {entry.id}",
                                     content=entry.model_dump(), execution_status="success",
                                     citation={"source": "knowledge_db", "filename": "glossary.json"})
        return _dump({"evidence_id": gid, **entry.model_dump(exclude_none=True)})

    def compute_metric(a: dict) -> Any:
        return _dump({"candidates": [m.model_dump() for m in find_metrics(a["text"], ctx.kb)]})

    def commit_metric(a: dict, out: Any) -> str:
        ctx.emit("tool", {"name": "find_metric", "summary": a["text"]})
        return out

    def compute_period(a: dict) -> Any:
        return _dump({"periods": [p.model_dump() for p in resolve_periods(a["text"], ctx.kb, ctx.as_of)]})

    def commit_period(a: dict, out: Any) -> str:
        ctx.emit("tool", {"name": "resolve_period", "summary": a["text"]})
        return out

    ctx.phases.update({
        "resolve_entities": (compute_resolve, commit_resolve), "get_schema": (compute_schema, commit_schema),
        "run_sql": (compute_sql, commit_sql), "search_documents": (compute_search, commit_search),
        "lookup_glossary": (compute_glossary, commit_glossary), "find_metric": (compute_metric, commit_metric),
        "resolve_period": (compute_period, commit_period),
    })

    # -- the same tools called one at a time (compute then commit) --

    def tool_resolve(text: str) -> str:
        a = {"text": text}
        return commit_resolve(a, compute_resolve(a))

    def tool_schema(tables: list[str] | None = None, domain: str | None = None) -> str:
        a = {"tables": tables, "domain": domain}
        return commit_schema(a, compute_schema(a))

    def tool_sql(sql: str, purpose: str) -> str:
        if ctx.budget.deadline - time.monotonic() <= 0:
            return _dump({"error": "time limit reached; answer from the evidence you have"})
        if ctx.budget.sql_exhausted():
            return _dump({"error": f"SQL budget exhausted ({ctx.budget.max_sql} queries); answer from the evidence you have"})
        a = {"sql": sql, "purpose": purpose}
        return commit_sql(a, compute_sql(a))

    def _resolve(op: Operand) -> Any:
        shapes = [op.row is not None and op.column is not None, op.row is None and op.column is not None and op.value is None,
                  op.value is not None and op.row is None and op.column is None]
        if sum(shapes) != 1:
            raise ValueError(f"operand {op.name}: give row+column, column alone, or value")
        if op.row is not None:
            res = ctx.results.get(op.evidence_id)
            if res is None:
                raise ValueError(f"no SQL result {op.evidence_id}")
            if op.column not in res.columns or not 0 <= op.row < res.row_count:
                raise ValueError(f"{op.evidence_id} has no row {op.row} / column {op.column}")
            return _norm_row(res.rows[op.row])[res.columns.index(op.column)]
        if op.column is not None:
            res = ctx.results.get(op.evidence_id)
            if res is None or op.column not in res.columns:
                raise ValueError(f"{op.evidence_id} has no column {op.column}")
            i = res.columns.index(op.column)
            return [_norm_row(r)[i] for r in res.rows]
        ev = ctx.evidence.get(op.evidence_id)
        if ev is None:
            raise ValueError(f"no evidence {op.evidence_id}")
        if ev.source_type == "calculation":  # a number, a summary dict, or (analyze) a whole table
            from app.agent.validator import _flatten_numbers

            found = _flatten_numbers(ev.content.get("result"))  # values only, never key names
            if ev.content.get("table") and op.evidence_id in ctx.results:
                found += [float(c) for r in ctx.results[op.evidence_id].rows for c in r
                          if isinstance(c, (int, float, Decimal)) and not isinstance(c, bool)]
        elif ev.source_type in ("document", "knowledge_db"):
            found = extract_numbers(json.dumps(ev.content, ensure_ascii=False))
        else:
            raise ValueError("value operands must cite document, glossary or calculation evidence")
        # the model saw trimmed numbers: accept the value as shown (or exact), compute with the evidence's own value
        wanted = trim_float(op.value)
        matches = [f for f in found if trim_float(f) == wanted or abs(f - op.value) <= 1e-9 * max(1.0, abs(f))]
        if not matches:
            raise ValueError(f"{op.value} does not appear in {op.evidence_id}")
        return min(matches, key=lambda f: abs(f - op.value))

    def tool_calc(operation: str, operands: list[Operand], params: dict[str, Any] | None = None) -> str:
        params = params or {}
        by_name = {o.name: o for o in operands}
        fn = CALCULATIONS.get(operation)
        if fn is None:
            return _dump({"error": f"unknown operation {operation}; use one of {sorted(CALCULATIONS)}"})
        args: dict[str, Any] = {}
        try:
            if operation == "rank":
                ref = by_name["rows"]
                res = ctx.results[ref.evidence_id]
                rows = [dict(zip(res.columns, _norm_row(r))) for r in res.rows]
                result = fn(rows, ref.column, bool(params.get("descending", True)))
            else:
                args = {o.name: _resolve(o) for o in operands}
                result = fn(**args, **({"periods": int(params["periods"])} if operation == "growth_rate" else {}))
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as err:
            return _dump({"error": f"{type(err).__name__}: {err}"})
        cid = ctx.next_id("c")
        # a value operand records the evidence value actually used, not the (trimmed) value the model quoted
        inputs = [o.model_dump(exclude_none=True) | ({"value": args[o.name]} if o.value is not None else {})
                  for o in operands]
        parts = [f"{i['name']}={dict((k, v) for k, v in i.items() if k != 'name')}" for i in inputs]
        formula = f"{operation}({', '.join(parts)})"
        ctx.evidence[cid] = Evidence(source_type="calculation", source_id=cid, description=operation,
                                     content={"operation": operation, "result": result, "formula": formula,
                                              "inputs": inputs},
                                     execution_status="success")
        ctx.emit("tool", {"name": "calculate", "summary": operation})
        return _dump({"evidence_id": cid, "result": result, "formula": formula})

    def tool_search(query: str, k: int = 5) -> str:
        a = {"query": query, "k": k}
        return commit_search(a, compute_search(a))

    def tool_glossary(term: str) -> str:
        a = {"term": term}
        return commit_glossary(a, compute_glossary(a))

    def tool_analyze(operation: str, evidence_id: str, params: dict[str, Any] | None = None) -> str:
        params = dict(params or {})
        ctx.emit("tool", {"name": "analyze", "summary": operation})
        try:
            table = ctx.results.get(evidence_id)
            if table is None:
                raise analysis.AnalysisError(f"no table {evidence_id}")
            if table.truncated:
                raise analysis.AnalysisError(f"table {evidence_id} was cut at {table.row_count} rows; aggregate in SQL "
                                             "first so the analysis sees all the data")
            inputs = [evidence_id]
            if operation == "compare":
                right_id = params.pop("right_evidence_id", None)
                right = ctx.results.get(right_id) if right_id else None
                if right is None:
                    raise analysis.AnalysisError(f"compare needs right_evidence_id naming a table, got {right_id!r}")
                if right.truncated:
                    raise analysis.AnalysisError(f"table {right_id} was cut at {right.row_count} rows; aggregate in SQL first")
                inputs.append(right_id)
                res = analysis.compare(table.columns, table.rows, right.columns, right.rows, **params)
            else:
                fn = {"trend": analysis.trend, "change": analysis.change, "contribution": analysis.contribution,
                      "outliers": analysis.outliers, "summary": analysis.summary_stats}.get(operation)
                if fn is None:
                    raise analysis.AnalysisError(f"unknown operation {operation}; use trend, change, contribution, "
                                                 "outliers, compare or summary")
                res = fn(table.columns, table.rows, **params)
        except (analysis.AnalysisError, TypeError) as err:
            return _dump({"error": f"{type(err).__name__}: {err}"})
        cid = ctx.next_id("c")
        ctx.results[cid] = QueryResult(columns=res.columns, rows=res.rows, row_count=len(res.rows), truncated=False)
        formula = f"{operation}({', '.join([*inputs, *(f'{k}={v!r}' for k, v in params.items())])})"
        ctx.evidence[cid] = Evidence(source_type="calculation", source_id=cid, description=f"analyze: {operation}",
                                     content={"operation": operation, "inputs": inputs, "params": params,
                                              "formula": formula, "result": res.summary, "table": True},
                                     execution_status="success")
        return _dump({"evidence_id": cid, "columns": res.columns, "rows": [list(r) for r in res.rows[:PREVIEW_ROWS]],
                      "row_count": len(res.rows), "summary": res.summary})

    def tool_investigate(reason: str, plan: list[str]) -> str:
        if ctx.investigating:
            return _dump({"error": "already investigating; continue with the plan"})
        from app.agent.validator import unverified_in_text

        invented = sorted({v for step in plan for v in unverified_in_text(step, ctx.question)})
        if invented:
            return _dump({"error": f"plan steps state figures that are not in the question: {invented}; remove them and call again"})
        s, b = ctx.settings, ctx.budget
        ctx.investigating, ctx.plan = True, list(plan)
        b.max_turns, b.max_sql = s.agent_inv_max_turns, s.agent_inv_max_sql
        b.max_input_tokens = s.agent_inv_max_input_tokens
        b.deadline = ctx.started + s.agent_inv_timeout_sec
        ctx.emit("progress", {"message": "Investigating", "reason": reason, "plan": list(plan)})
        return _dump({"ok": True, "budget": {"max_turns": b.max_turns, "max_sql": b.max_sql,
                                             "seconds_from_start": s.agent_inv_timeout_sec}})

    def tool_metric(text: str) -> str:
        a = {"text": text}
        return commit_metric(a, compute_metric(a))

    def tool_period(text: str) -> str:
        a = {"text": text}
        return commit_period(a, compute_period(a))

    def tool_clarify(question: str, options: list[str] | None = None) -> str:
        return "ok"

    def tool_submit(answer: AnswerSpec) -> str:
        return "submitted"

    def mk(fn, name, schema, desc):
        return StructuredTool.from_function(func=fn, name=name, args_schema=schema, description=desc)

    return [
        mk(tool_resolve, "resolve_entities", ResolveArgs, "Find knowledge-DB entities (with canonical ids) named in text."),
        mk(tool_schema, "get_schema", SchemaArgs, "Columns, units, measure kinds and data-quality rules of tables."),
        mk(tool_sql, "run_sql", SqlArgs, "Run one read-only SELECT on the operational database. Apply the tables' dq_rules."),
        mk(tool_calc, "calculate", CalcArgs, "Do arithmetic on evidence values. Never compute numbers yourself."),
        mk(tool_search, "search_documents", SearchArgs, "Search company documents; returns passages with file and page."),
        mk(tool_glossary, "lookup_glossary", GlossaryArgs, "Exact definition of a term; quote it word for word. partial_match, when present, is the only part of your "
           "term found in the glossary: the entry may define something else."),
        mk(tool_analyze, "analyze", AnalyzeArgs, "Deterministic analysis of a whole result table: trend, change "
           "(after - before for many rows and column pairs at once), contribution of groups to a change between two periods, outliers, compare two tables, summary statistics."),
        mk(tool_investigate, "start_investigation", InvestigateArgs, "Switch to investigation mode: a larger "
           "budget and a stronger model, once per question, called before the other tools. Open-ended why / what-drove "
           "/ which-part-drove-a-change / trend-over-time / unusual-days questions usually need it; simple lookups and "
           "comparisons do not. You decide."),
        mk(tool_metric, "find_metric", TextArgs, "Which table/column/measure a business metric word refers to (draft catalogue)."),
        mk(tool_period, "resolve_period", TextArgs, "Turn time words (yesterday, ager mash, FY 2025-26 ...) into exact date ranges [start, end)."),
        mk(tool_clarify, "ask_clarification", ClarifyArgs, "Finish by asking the user to clarify an ambiguous question."),
        mk(tool_submit, "submit_answer", SubmitArgs, "Finish by submitting the final structured answer."),
    ]
