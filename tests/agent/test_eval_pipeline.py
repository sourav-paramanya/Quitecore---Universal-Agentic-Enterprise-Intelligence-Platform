from conftest import AS_OF, SQL_23, ai, submit, tc

from app.agent.eval_pipeline import AssistantPipeline
from evals.runner import PIPELINES


def test_assistant_registered_lazily():
    assert "assistant" in PIPELINES


def test_assistant_pipeline_maps_visible_numbers_only(make_assistant):
    blocks = [{"type": "table", "columns": ["total"], "rows": [[100.0]], "evidence_ref": "q1"},
              {"type": "citations", "items": [{"source": "document", "filename": "emrd.pdf", "page": 9}]}]
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
                           ai(submit(2, "Padma sold 100 MT in total.", blocks=blocks))])
    r = AssistantPipeline(a).answer("How much did Padma sell?", as_of=AS_OF)
    assert r.numbers == [100.0, 100.0]
    assert r.status == "supported" and r.route == "sql_analytics" and r.execution_mode == "single"
    assert [(c.filename, c.page) for c in r.citations] == [("emrd.pdf", 9)]
    assert r.sql == [SQL_23] and r.llm_calls == 2 and r.input_tokens == 200


def test_assistant_pipeline_replays_history(make_assistant):
    a, model = make_assistant([
        ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "Padma sold 100 MT.")),
        ai(tc("ask_clarification", {"question": "Which period?"}, 3)),
    ])
    r = AssistantPipeline(a).answer("ar Jamuna er?", as_of=AS_OF, history=["Padma er bikri koto?"])
    assert r.status == "ambiguous" and r.llm_calls == 1
    assert "Padma er bikri koto?" in model.calls[2][1].content


def test_pipeline_reports_last_turn_latency(make_assistant):
    a, _ = make_assistant([ai(tc("ask_clarification", {"question": "Which?"}, 1))])
    r = AssistantPipeline(a).answer("x?", as_of=AS_OF)
    assert r.latency_s is not None and r.latency_s >= 0
