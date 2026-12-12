import json
from datetime import date

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from app.agent.models import Budget
from app.agent.tools import TERMINAL_TOOLS, ToolContext, build_tools
from app.core.config import Settings
from app.knowledge.structured_kb import load_knowledge_base
from app.rag.documents import Chunk
from app.rag.embeddings import HashEmbedder
from app.rag.store import DocumentStore

KB = load_knowledge_base()


@pytest.fixture
def engine():
    eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with eng.begin() as c:
        c.execute(text("CREATE TABLE oil_sale (org_id INTEGER, sale REAL)"))
        c.execute(text("INSERT INTO oil_sale VALUES (23, 100.0), (24, 50.0), (25, 75.0)"))
    return eng


@pytest.fixture
def ctx(engine, tmp_path):
    store = DocumentStore(tmp_path, "docs", HashEmbedder())
    store.replace_document("emrd.pdf", [
        Chunk(chunk_id="p009_c01", filename="emrd.pdf", page=9, text="Chevron supplies 55% to 60% of domestic gas."),
        Chunk(chunk_id="p010_c01", filename="emrd.pdf", page=10, text="SLNG adds 500 MMscfd of regasification capacity."),
    ])
    events = []
    c = ToolContext(
        kb=KB, engine=engine, store=store, settings=Settings(_env_file=None, agent_max_sql=2),
        as_of=date(2026, 10, 12), budget=Budget(max_turns=8, max_sql=2, deadline=1e12, max_input_tokens=10**6),
        on_event=lambda kind, data: events.append((kind, data)),
    )
    c.events = events
    return c


def tools(ctx):
    return {t.name: t for t in build_tools(ctx)}


def call(ctx, name, **args):
    return json.loads(tools(ctx)[name].invoke(args))


def test_tool_names_and_terminal_set(ctx):
    assert set(tools(ctx)) == {"resolve_entities", "get_schema", "run_sql", "calculate", "search_documents",
                               "lookup_glossary", "find_metric", "resolve_period", "analyze", "start_investigation",
                               "ask_clarification", "submit_answer"}
    assert TERMINAL_TOOLS == {"submit_answer", "ask_clarification"}


def test_run_sql_records_evidence_and_preview(ctx):
    r = call(ctx, "run_sql", sql="SELECT org_id, sale FROM oil_sale ORDER BY org_id", purpose="sales by org")
    assert r["evidence_id"] == "q1" and r["columns"] == ["org_id", "sale"] and r["row_count"] == 3
    assert r["rows"][0] == [23, 100.0]
    assert ctx.evidence["q1"].execution_status == "success" and ctx.evidence["q1"].source_type == "sql"
    assert ctx.results["q1"].rows[2] == (25, 75.0)
    assert ctx.budget.sql_calls == 1
    assert ctx.events[-1][0] == "tool" and ctx.events[-1][1]["name"] == "run_sql"


def test_run_sql_zero_rows_is_empty_evidence(ctx):
    r = call(ctx, "run_sql", sql="SELECT sale FROM oil_sale WHERE org_id = 999", purpose="x")
    assert r["row_count"] == 0 and ctx.evidence[r["evidence_id"]].execution_status == "empty"


def test_run_sql_rejected_write_returns_error(ctx):
    r = call(ctx, "run_sql", sql="DELETE FROM oil_sale", purpose="x")
    assert "error" in r and ctx.evidence[r["evidence_id"]].execution_status == "error"


def test_run_sql_budget_exhausted(ctx):
    call(ctx, "run_sql", sql="SELECT 1 AS x FROM oil_sale", purpose="a")
    call(ctx, "run_sql", sql="SELECT 2 AS x FROM oil_sale", purpose="b")
    r = call(ctx, "run_sql", sql="SELECT 3 AS x FROM oil_sale", purpose="c")
    assert r == {"error": "SQL budget exhausted (2 queries); answer from the evidence you have"}
    assert ctx.budget.sql_calls == 2


def test_calculate_from_sql_cells(ctx):
    call(ctx, "run_sql", sql="SELECT org_id, sale FROM oil_sale ORDER BY org_id", purpose="x")
    r = call(ctx, "calculate", operation="percentage_change",
             operands=[{"name": "old", "evidence_id": "q1", "row": 1, "column": "sale"},
                       {"name": "new", "evidence_id": "q1", "row": 0, "column": "sale"}])
    assert r["evidence_id"] == "c1" and r["result"] == pytest.approx(100.0)
    assert "percentage_change" in r["formula"]
    assert ctx.evidence["c1"].source_type == "calculation"


def test_calculate_whole_column_sum(ctx):
    call(ctx, "run_sql", sql="SELECT sale FROM oil_sale", purpose="x")
    r = call(ctx, "calculate", operation="sum", operands=[{"name": "values", "evidence_id": "q1", "column": "sale"}])
    assert r["result"] == 225.0


def test_calculate_with_document_value(ctx):
    hits = call(ctx, "search_documents", query="SLNG regasification capacity", k=1)
    did = hits["hits"][0]["evidence_id"]
    call(ctx, "run_sql", sql="SELECT sale FROM oil_sale WHERE org_id = 23", purpose="x")
    r = call(ctx, "calculate", operation="share",
             operands=[{"name": "part", "evidence_id": "q1", "row": 0, "column": "sale"}, {"name": "total", "evidence_id": did, "value": 500}])
    assert r["result"] == pytest.approx(20.0)


def test_calculate_rejects_value_not_in_document(ctx):
    did = call(ctx, "search_documents", query="SLNG", k=1)["hits"][0]["evidence_id"]
    r = call(ctx, "calculate", operation="sum", operands=[{"name": "values", "evidence_id": did, "value": 777}])
    assert "error" in r


def test_calculate_rank_column(ctx):
    call(ctx, "run_sql", sql="SELECT org_id, sale FROM oil_sale", purpose="x")
    r = call(ctx, "calculate", operation="rank", operands=[{"name": "rows", "evidence_id": "q1", "column": "sale"}])
    assert [(row["org_id"], row["rank"]) for row in r["result"]] == [(23, 1), (25, 2), (24, 3)]


def test_calculate_unknown_operation(ctx):
    assert "error" in call(ctx, "calculate", operation="magic", operands=[])


def test_search_documents_returns_citations(ctx):
    r = call(ctx, "search_documents", query="Chevron domestic gas share", k=1)
    h = r["hits"][0]
    assert (h["filename"], h["page"]) == ("emrd.pdf", 9)
    assert ctx.evidence[h["evidence_id"]].citation == {"source": "document", "filename": "emrd.pdf", "page": 9, "chunk_id": "p009_c01"}


def test_lookup_glossary_evidence(ctx):
    r = call(ctx, "lookup_glossary", term="MMCFD")
    assert r["id"] == "mmcfd" and r["evidence_id"].startswith("g")
    assert ctx.evidence[r["evidence_id"]].citation == {"source": "knowledge_db", "filename": "glossary.json"}
    assert "partial_match" not in r


def test_lookup_glossary_says_when_it_matched_only_part_of_the_term(ctx):
    r = call(ctx, "lookup_glossary", term="domestic LPG")
    assert r["id"] == "domestic_gas"
    assert r["partial_match"] == "domestic"  # only this part of 'domestic LPG' is a glossary term


def test_resolve_entities_tool(ctx):
    r = call(ctx, "resolve_entities", text="podma oil")
    assert r["candidates"][0]["id"] == 23 and ctx.evidence[r["evidence_id"]].source_type == "entity"


def test_get_schema_tool(ctx):
    assert "oil_sale" in call(ctx, "get_schema", tables=["oil_sale"])["tables"]


def test_calculate_operand_needs_exactly_one_shape(ctx):
    call(ctx, "run_sql", sql="SELECT sale FROM oil_sale", purpose="x")
    r = call(ctx, "calculate", operation="sum", operands=[{"name": "values", "evidence_id": "q1"}])
    assert "error" in r


def test_calculate_schema_is_flat_for_all_providers():
    from app.agent.tools import CalcArgs
    schema = CalcArgs.model_json_schema()
    assert "anyOf" not in str(schema["properties"]["operands"]) and "oneOf" not in str(schema)


def test_run_sql_refused_after_deadline(ctx):
    ctx.budget.deadline = 0.0
    r = call(ctx, "run_sql", sql="SELECT sale FROM oil_sale", purpose="x")
    assert r == {"error": "time limit reached; answer from the evidence you have"} and ctx.budget.sql_calls == 0


def test_find_metric_and_resolve_period_tools(ctx):
    m = call(ctx, "find_metric", text="gas supply koto")
    assert m["candidates"][0]["id"] == "gas_supply"
    p = call(ctx, "resolve_period", text="ager mash")
    assert p["periods"][0]["start"] == "2026-09-01" and p["periods"][0]["end"] == "2026-10-01"


def test_resolve_entities_tool_reports_groups(ctx):
    r = call(ctx, "resolve_entities", text="diesel and Meghna")
    assert r["groups"][0]["ids"] == [12, 19]
    assert r["ambiguous"][0]["span"] == "meghna"


# ---- Phase 4: analyze ----

@pytest.fixture
def series_ctx(ctx, engine):
    with engine.begin() as c:
        c.execute(text("CREATE TABLE gas_production (org_id INTEGER, month TEXT, production REAL)"))
        c.execute(text("INSERT INTO gas_production VALUES (9,'2026-07',100),(9,'2026-08',80),(10,'2026-07',50),"
                       "(10,'2026-08',55),(11,'2026-08',10),(9,'2026-09',90)"))
    return ctx


def test_analyze_trend_on_sql_result(series_ctx):
    call(series_ctx, "run_sql", sql="SELECT month, production FROM gas_production WHERE org_id = 9", purpose="x")
    r = call(series_ctx, "analyze", operation="trend", evidence_id="q1", params={"x": "month", "y": "production"})
    assert r["evidence_id"] == "c1" and r["summary"]["first"] == 100 and r["summary"]["last"] == 90
    assert series_ctx.results["c1"].columns == ["month", "production", "step_change"]
    assert series_ctx.evidence["c1"].source_type == "calculation" and series_ctx.evidence["c1"].content["table"] is True


def test_analyze_change_on_wide_sql_result(series_ctx):
    call(series_ctx, "run_sql", purpose="x", sql="SELECT org_id, "
         "SUM(CASE WHEN month='2026-07' THEN production END) AS jul, "
         "SUM(CASE WHEN month='2026-08' THEN production END) AS aug FROM gas_production GROUP BY org_id ORDER BY org_id")
    r = call(series_ctx, "analyze", operation="change", evidence_id="q1", params={"before": "jul", "after": "aug"})
    assert r["evidence_id"] == "c1" and r["summary"]["direction"] == "after - before"
    assert [row[3] for row in r["rows"]] == [-20, 5, None]


def test_analyze_contribution_where_filter(series_ctx):
    call(series_ctx, "run_sql", sql="SELECT org_id, month, production FROM gas_production", purpose="x")
    r = call(series_ctx, "analyze", operation="contribution", evidence_id="q1",
             params={"group": "org_id", "period": "month", "value": "production", "before": "2026-07", "after": "2026-08"})
    assert [row[0] for row in r["rows"]] == ["9", "11", "10", "TOTAL"]
    r2 = call(series_ctx, "analyze", operation="summary", evidence_id="q1", params={"column": "production", "where": {"org_id": 9}})
    assert r2["summary"]["count"] == 3


def test_analyze_chains_on_calc_table(series_ctx):
    call(series_ctx, "run_sql", sql="SELECT month, production FROM gas_production WHERE org_id = 9", purpose="x")
    call(series_ctx, "analyze", operation="trend", evidence_id="q1", params={"x": "month", "y": "production"})
    r = call(series_ctx, "analyze", operation="summary", evidence_id="c1", params={"column": "production"})
    assert r["summary"]["sum"] == 270


def test_analyze_compare_two_queries(series_ctx):
    call(series_ctx, "run_sql", sql="SELECT org_id, production FROM gas_production WHERE month = '2026-07'", purpose="jul")
    call(series_ctx, "run_sql", sql="SELECT org_id, production FROM gas_production WHERE month = '2026-08'", purpose="aug")
    r = call(series_ctx, "analyze", operation="compare", evidence_id="q1",
             params={"right_evidence_id": "q2", "key": "org_id", "value": "production"})
    assert {row[0]: row[3] for row in r["rows"]}["9"] == -20


def test_analyze_error_is_tool_error(series_ctx):
    call(series_ctx, "run_sql", sql="SELECT month, production FROM gas_production WHERE org_id = 10", purpose="x")
    assert "at least 3 points" in call(series_ctx, "analyze", operation="trend", evidence_id="q1", params={"x": "month", "y": "production"})["error"]
    assert "error" in call(series_ctx, "analyze", operation="magic", evidence_id="q1", params={})
    assert "error" in call(series_ctx, "analyze", operation="summary", evidence_id="q9", params={"column": "x"})
    assert "error" in call(series_ctx, "analyze", operation="trend", evidence_id="q1", params={"bogus": 1})


def test_validator_accepts_numbers_from_analysis_table(series_ctx):
    from app.agent.models import FinalAnswer
    from app.agent.validator import validate_answer

    call(series_ctx, "run_sql", sql="SELECT org_id, month, production FROM gas_production", purpose="x")
    call(series_ctx, "analyze", operation="contribution", evidence_id="q1",
         params={"group": "org_id", "period": "month", "value": "production", "before": "2026-07", "after": "2026-08"})
    a = FinalAnswer(route="sql_analytics", execution_mode="multi", status="supported", language="en",
                    answer_text="Field 9 fell by 20 (400% of the total change of -5).", evidence_refs=["c1"])
    assert validate_answer(a, series_ctx.evidence, series_ctx.results, series_ctx.kb, "why?") == []


def test_calculate_value_operand_uses_real_summary_values_only(series_ctx):
    call(series_ctx, "run_sql", sql="SELECT month, production FROM gas_production", purpose="x")  # 6 values
    c = call(series_ctx, "analyze", operation="outliers", evidence_id="q1", params={"column": "production"})
    assert c["summary"]["q1"] == 51.25  # summary keys "q1"/"q3" contain digits
    def share(part):
        return call(series_ctx, "calculate", operation="share", operands=[
            {"name": "part", "evidence_id": "c1", "value": part}, {"name": "total", "evidence_id": "c1", "value": 87.5}])
    assert "error" in share(3)  # "3" only appears in the key name "q3"
    assert share(51.25)["result"] == pytest.approx(58.571, abs=1e-3)


def test_analyze_refuses_truncated_tables(series_ctx):
    from app.sql.executor import QueryResult

    series_ctx.results["q7"] = QueryResult(columns=["v"], rows=[(1.0,), (2.0,)], row_count=2, truncated=True)
    r = call(series_ctx, "analyze", operation="summary", evidence_id="q7", params={"column": "v"})
    assert "error" in r and "cut" in r["error"]


def test_sql_output_to_model_is_trimmed_but_evidence_is_not(ctx):
    r = call(ctx, "run_sql", sql="SELECT 2600.111716666667 AS v FROM oil_sale WHERE org_id = 23", purpose="x")
    assert r["rows"][0][0] == 2600.11  # what the model sees
    assert ctx.results["q1"].rows[0][0] == pytest.approx(2600.111716666667, rel=1e-12)  # evidence keeps it


def test_calculate_accepts_a_trimmed_value_and_uses_the_full_one(ctx):
    call(ctx, "run_sql", sql="SELECT 2600.111716666667 AS a, 100.0 AS b FROM oil_sale WHERE org_id = 23", purpose="x")
    call(ctx, "calculate", operation="difference",
         operands=[{"name": "a", "evidence_id": "q1", "row": 0, "column": "b"},
                   {"name": "b", "evidence_id": "q1", "row": 0, "column": "a"}])  # c1 = 2500.111716666667
    r = call(ctx, "calculate", operation="difference",
             operands=[{"name": "a", "evidence_id": "c1", "value": 2500.11},
                       {"name": "b", "evidence_id": "q1", "row": 0, "column": "b"}])
    assert "error" not in r
    assert ctx.evidence["c2"].content["result"] == pytest.approx(100.0 - 2500.111716666667, rel=1e-12)


def test_calculate_refuses_a_value_that_is_only_near_an_evidence_value(ctx):
    from app.agent.models import Evidence

    ctx.evidence["d9"] = Evidence(source_type="document", source_id="d9", description="x",
                                  content={"text": "shares 0.02 and 0.06; total 1004"}, execution_status="success")
    def diff(a, b):
        return call(ctx, "calculate", operation="difference", operands=[
            {"name": "a", "evidence_id": "d9", "value": a}, {"name": "b", "evidence_id": "d9", "value": b}])
    assert "error" in diff(0.04, 0.02)  # 0.04 is in neither; it must not become 0.02
    assert "error" in diff(1000, 0.02)  # 1000 is not the document's 1004
    assert "error" not in diff(1004, 0.06)


def test_calculate_records_the_value_it_used(ctx):
    call(ctx, "run_sql", sql="SELECT 2600.111716666667 AS a, 100.0 AS b FROM oil_sale WHERE org_id = 23", purpose="x")
    call(ctx, "calculate", operation="difference",
         operands=[{"name": "a", "evidence_id": "q1", "row": 0, "column": "b"},
                   {"name": "b", "evidence_id": "q1", "row": 0, "column": "a"}])  # c1 = 2500.111716666667
    call(ctx, "calculate", operation="difference",
         operands=[{"name": "a", "evidence_id": "c1", "value": 2500.11},
                   {"name": "b", "evidence_id": "q1", "row": 0, "column": "b"}])
    used = ctx.evidence["c2"].content["inputs"][0]
    assert used["value"] == pytest.approx(2500.111716666667, rel=1e-12)


def test_get_schema_output_has_no_measures(ctx):
    assert "measures" not in call(ctx, "get_schema", tables=["oil_sale"])
