import time

import pytest
from conftest import AS_OF, ai, submit, tc

import app.agent.tools as tools_mod
from app.rag.documents import Chunk

FAST = "SELECT SUM(sale) AS total FROM oil_sale WHERE org_id = 23"
SLOW = "SELECT SUM(sale) AS total FROM oil_sale WHERE org_id = 24 /* SLOW */"


@pytest.fixture
def slow_sql(monkeypatch):
    real = tools_mod.run_select

    def run(engine, sql, **kw):
        time.sleep(0.6 if "SLOW" in sql else 0.2)
        return real(engine, sql, **kw)

    monkeypatch.setattr(tools_mod, "run_select", run)


def done(i, refs=("q1",), text="Padma sold 100 MT."):
    return ai(submit(i, text, refs=refs))


def test_parallel_speedup_and_identical_ids(make_assistant, slow_sql):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SLOW, "purpose": "slow first"}, 1), tc("run_sql", {"sql": SLOW, "purpose": "slow second"}, 2)),
                           done(3)])
    started = time.monotonic()
    r = a.ask("c1", "x", as_of=AS_OF)
    assert time.monotonic() - started < 1.0  # sequential would be >= 1.2 s
    assert (r.evidence["q1"].description, r.evidence["q2"].description) == ("slow first", "slow second")


def test_ids_follow_request_order_not_finish_order(make_assistant, slow_sql):
    a, model = make_assistant([ai(tc("run_sql", {"sql": SLOW, "purpose": "slow"}, 1), tc("run_sql", {"sql": FAST, "purpose": "fast"}, 2)),
                               done(3, refs=("q2",))])
    r = a.ask("c1", "x", as_of=AS_OF)
    assert (r.evidence["q1"].description, r.evidence["q2"].description) == ("slow", "fast")
    tool_msgs = [m for m in model.calls[1] if m.type == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["call_1", "call_2"]


def test_same_turn_dependency_runs_in_order(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": "SELECT org_id, sale FROM oil_sale", "purpose": "rows"}, 1),
                              tc("analyze", {"operation": "summary", "evidence_id": "q1", "params": {"column": "sale"}}, 2)),
                           done(3, refs=("c1",), text="Total sales were 150 MT.")])
    r = a.ask("c1", "x", as_of=AS_OF)
    assert r.evidence["c1"].content["result"]["sum"] == 150 and r.answer.status == "supported"


def test_abandoned_call_takes_no_id_or_budget(make_assistant, monkeypatch):
    real = tools_mod.run_select

    def run(engine, sql, **kw):
        time.sleep(3.0 if "SLOW" in sql else 0.05)
        return real(engine, sql, **kw)

    monkeypatch.setattr(tools_mod, "run_select", run)
    a, model = make_assistant([ai(tc("run_sql", {"sql": SLOW, "purpose": "slow"}, 1), tc("run_sql", {"sql": FAST, "purpose": "fast"}, 2)),
                               done(3)], agent_timeout_sec=1)
    started = time.monotonic()
    r = a.ask("c1", "x", as_of=AS_OF)
    assert time.monotonic() - started < 2.0
    sql_ids = sorted(k for k, e in r.evidence.items() if e.source_type == "sql")
    assert sql_ids == ["q1"] and r.evidence["q1"].description == "fast"
    first_batch = [m for m in model.calls[1] if m.type == "tool"] if len(model.calls) > 1 else []
    assert r.answer.status == "partial" or "time limit" in first_batch[0].content


def test_budget_reserved_in_request_order(make_assistant):
    a, model = make_assistant([ai(tc("run_sql", {"sql": FAST, "purpose": "first"}, 1), tc("run_sql", {"sql": FAST, "purpose": "second"}, 2)),
                               done(3)], agent_max_sql=1)
    r = a.ask("c1", "x", as_of=AS_OF)
    tool_msgs = [m for m in model.calls[1] if m.type == "tool"]
    assert "evidence_id" in tool_msgs[0].content and "SQL budget exhausted" in tool_msgs[1].content
    assert r.evidence["q1"].description == "first"


def test_search_documents_ids_deterministic(make_assistant):
    a, _ = make_assistant([ai(tc("search_documents", {"query": "LNG terminal", "k": 1}, 1),
                              tc("search_documents", {"query": "coal mine", "k": 1}, 2)),
                           ai(submit(3, "Nothing to report.", status="not_found", refs=(), entities=[]))])
    a.store.replace_document("emrd.pdf", [Chunk(chunk_id="p010_c01", filename="emrd.pdf", page=10, text="The LNG terminal regasifies cargoes."),
                                          Chunk(chunk_id="p007_c01", filename="emrd.pdf", page=7, text="The coal mine is at Barapukuria.")])
    r = a.ask("c1", "x", as_of=AS_OF)
    assert (r.evidence["d1"].citation["page"], r.evidence["d2"].citation["page"]) == (10, 7)


def test_duplicate_tool_call_ids_fall_back_to_sequential(make_assistant):
    q23 = "SELECT SUM(sale) AS total FROM oil_sale WHERE org_id = 23"
    q24 = "SELECT SUM(sale) AS total FROM oil_sale WHERE org_id = 24"
    dup = ai(tc("run_sql", {"sql": q23, "purpose": "padma"}, 7), tc("run_sql", {"sql": q24, "purpose": "jamuna"}, 7))
    a, model = make_assistant([dup, done(2)])
    r = a.ask("c1", "x", as_of=AS_OF)
    assert r.evidence["q1"].content["sql"] == q23 and r.evidence["q2"].content["sql"] == q24
    import json
    tool_msgs = [json.loads(m.content) for m in model.calls[1] if m.type == "tool"]
    assert [(m["evidence_id"], m["rows"]) for m in tool_msgs] == [("q1", [[100.0]]), ("q2", [[50.0]])]
