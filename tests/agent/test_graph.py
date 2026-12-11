import logging

from conftest import AS_OF, SQL_23, ai, submit, tc
from app.agent.graph import _call_model, _opencode_session_id


def test_opencode_headers_are_forwarded_with_request_timeout():
    class Bound:
        kwargs = None

        def invoke(self, messages, **kwargs):
            self.kwargs = kwargs
            return ai(content="ok")

    bound = Bound()
    headers = {"x-opencode-session": _opencode_session_id("conversation-1")}
    reply = _call_model(bound, [], 12, True, {"extra_headers": headers})
    assert reply.content == "ok"
    assert bound.kwargs == {"extra_headers": headers, "timeout": 12}


def test_opencode_session_id_is_stable_and_does_not_expose_conversation_id():
    first = _opencode_session_id("user-123/session-456")
    assert first == _opencode_session_id("user-123/session-456")
    assert first.startswith("ses_") and "user-123" not in first
    assert first != _opencode_session_id("user-123/session-789")


def test_simple_sql_question_two_llm_calls(make_assistant):
    a, model = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "Padma total"}, 1)),
                               ai(submit(2, "Padma sold 100 MT."))])
    r = a.ask("c1", "How much did Padma sell?")
    assert r.answer.status == "supported" and r.answer.answer_text == "Padma sold 100 MT."
    assert r.llm_calls == 2 and "q1" in r.evidence
    assert model.bound_tools[-1] == "submit_answer"


def test_cached_input_tokens_are_counted(make_assistant):
    from langchain_core.messages import AIMessage
    first = AIMessage(content="", tool_calls=[tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)],
                      usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                                      "input_token_details": {"cache_read": 60}})
    a, _ = make_assistant([first, ai(submit(2, "Padma sold 100 MT."))])
    r = a.ask("c1", "How much did Padma sell?")
    assert r.usage["cache_read_tokens"] == 60 and r.usage["input_tokens"] == 200


def test_cached_tokens_default_to_zero(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "Padma sold 100 MT."))])
    assert a.ask("c1", "How much did Padma sell?").usage["cache_read_tokens"] == 0


def test_clarification_is_terminal(make_assistant):
    a, _ = make_assistant([ai(tc("ask_clarification", {"question": "Which company?", "options": ["Padma", "Jamuna"]}, 1))])
    r = a.ask("c1", "What were the sales?")
    assert (r.answer.route, r.answer.status) == ("clarification", "ambiguous")
    assert "Which company?" in r.answer.answer_text and "Padma" in r.answer.answer_text


def test_invalid_answer_gets_one_repair_then_passes(make_assistant):
    a, model = make_assistant([
        ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
        ai(submit(2, "Padma sold 12,345 MT.")),
        ai(submit(3, "Padma sold 100 MT.")),
    ])
    r = a.ask("c1", "How much did Padma sell?")
    assert r.answer.status == "supported" and "100" in r.answer.answer_text
    repair_msg = model.calls[2][-1].content
    assert "12345" in repair_msg


def test_repeated_invalid_answer_is_stripped_to_partial(make_assistant):
    a, _ = make_assistant([
        ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
        ai(submit(2, "Padma sold 100 MT. Jamuna sold 12,345 MT.")),
        ai(submit(3, "Padma sold 100 MT. Jamuna sold 12,345 MT.")),
    ])
    r = a.ask("c1", "Sales?")
    assert r.answer.status == "partial"
    assert "12,345" not in r.answer.answer_text and "100" in r.answer.answer_text


def test_plain_text_reply_is_nudged_then_forced(make_assistant):
    a, model = make_assistant([ai(content="Padma sold a lot."), ai(content="Still talking."),
                               ai(content="No tools.")])
    r = a.ask("c1", "Sales?")
    assert r.answer.status == "partial" and r.llm_calls == 3
    assert model.bound_tools == ["submit_answer"]  # the last call only allowed submit_answer
    assert "submit_answer" in model.calls[1][-1].content


def test_budget_exhaustion_forces_partial_answer(make_assistant):
    loop = [ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, i)) for i in range(5)]
    a, model = make_assistant(loop, agent_max_turns=2)
    r = a.ask("c1", "Sales?")
    assert r.answer.status == "partial"
    assert r.llm_calls == 3  # two normal turns, one forced turn
    assert any(b.type == "table" for b in r.answer.blocks)  # evidence gathered is still shown
    assert "turn limit" in " ".join(r.answer.limitations)


def test_followup_uses_persisted_history(make_assistant, tmp_path):
    db = tmp_path / "shared.sqlite"
    a1, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "Padma sold 100 MT."))], db_path=db)
    a1.ask("conv-9", "Padma oil er gotokal er total bikri koto?")
    a2, model2 = make_assistant([ai(tc("ask_clarification", {"question": "Which date?"}, 1))], db_path=db)
    a2.ask("conv-9", "ar Jamuna er?")
    first_user = model2.calls[0][1].content
    assert "Previous turns" in first_user and "Padma oil er gotokal" in first_user and "organization:23" in first_user


def test_events_emitted_in_order(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "Padma total"}, 1)), ai(submit(2, "Padma sold 100 MT."))])
    events = []
    a.ask("c1", "Sales?", on_event=lambda k, d: events.append(k))
    assert events[0] == "progress" and "tool" in events and events[-1] == "final_answer"


def test_reply_reports_tokens_and_latency(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "Padma sold 100 MT."))])
    r = a.ask("c1", "Sales?")
    assert r.usage == {"input_tokens": 200, "output_tokens": 20, "cache_read_tokens": 0}
    assert r.latency_ms >= 0


def test_ask_logs_summary_without_secrets(make_assistant, caplog):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "Padma sold 100 MT."))],
                          llm_api_key="SECRET456", sql_database_uri="postgresql://u:SECRET123@h/db")
    with caplog.at_level(logging.INFO, logger="quitecore.assistant"):
        a.ask("c1", "Sales?")
    log = _rendered(caplog)
    assert "run_sql" in log and SQL_23 in log and "supported" in log
    assert "SECRET123" not in log and "SECRET456" not in log


def test_bangla_question_fallback_is_in_bangla(make_assistant):
    a, _ = make_assistant([ai(content="x"), ai(content="y"), ai(content="z")])
    r = a.ask("c1", "গতকাল বিক্রি কত?")
    assert r.answer.language == "bn"


# ---- final-review fixes -----------------------------------------------------------------------

def test_forced_call_ends_with_a_user_message(make_assistant):
    from langchain_core.messages import HumanMessage

    a, model = make_assistant([ai(content="a"), ai(content="b"), ai(content="c")])
    a.ask("c1", "Sales?")
    assert isinstance(model.calls[2][-1], HumanMessage)


def test_clarification_with_invented_figure_is_cleaned(make_assistant):
    q = "Titas sold 12,345 MT yesterday. Did you mean Titas Gas or the Titas field?"
    a, _ = make_assistant([ai(tc("ask_clarification", {"question": q, "options": ["Titas Gas", "Titas field"]}, 1))])
    r = a.ask("c1", "Titas er bikri?")
    assert "12,345" not in r.answer.answer_text and "Titas Gas" in r.answer.answer_text


def test_cancelled_ask_does_not_save_a_turn(make_assistant, tmp_path):
    import threading

    import pytest

    from app.agent.graph import AskCancelled

    db = tmp_path / "c.sqlite"
    cancel = threading.Event()
    cancel.set()
    a1, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "Padma sold 100 MT."))], db_path=db)
    with pytest.raises(AskCancelled):
        a1.ask("conv", "first question", cancel=cancel)
    a2, model2 = make_assistant([ai(tc("ask_clarification", {"question": "Which?"}, 1))], db_path=db)
    a2.ask("conv", "second")
    assert "Previous turns" not in model2.calls[0][1].content


def test_sql_not_run_after_deadline(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1), tc("run_sql", {"sql": SQL_23, "purpose": "y"}, 2)),
                           ai(submit(3, "Padma sold 100 MT."))], agent_timeout_sec=0)
    r = a.ask("c1", "Sales?")
    assert not any(e.execution_status == "success" for e in r.evidence.values() if e.source_type == "sql")


def test_interpreted_query_logged(make_assistant, caplog):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
                           ai(submit(2, "Padma sold 100 MT.", interpreted_query="Total oil sales of Padma Oil (org 23)"))])
    with caplog.at_level(logging.INFO, logger="quitecore.assistant"):
        r = a.ask("c1", "Sales?")
    assert r.answer.interpreted_query == "Total oil sales of Padma Oil (org 23)"
    assert "Total oil sales of Padma Oil" in _rendered(caplog)


def _rendered(caplog) -> str:
    from app.core.logging import JsonFormatter
    return chr(10).join(JsonFormatter().format(r) for r in caplog.records)


# ---- Phase 4: investigation mode and time limits -----------------------------------------------

import time  # noqa: E402

PLAN = ["monthly totals", "find which month dropped", "check company contributions"]


def start(i, plan=PLAN):
    return tc("start_investigation", {"reason": "why question", "plan": plan}, i)


def test_simple_question_never_uses_reasoning_model(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "Padma sold 100 MT."))], reasoning=[])
    r = a.ask("c1", "Sales?")
    assert r.answer.status == "supported" and a.reasoning_model.calls == [] and r.investigation_started is False


def test_start_investigation_switches_model_and_budget(make_assistant):
    loops = [ai(tc("run_sql", {"sql": SQL_23, "purpose": f"step {i}"}, 10 + i)) for i in range(9)]
    a, fast = make_assistant([ai(start(1))], reasoning=[*loops, ai(submit(99, "Padma sold 100 MT.", execution_mode="multi"))])
    r = a.ask("c1", "Why did sales change?")
    assert len(fast.calls) == 1 and len(a.reasoning_model.calls) == 10  # 11 turns > normal limit 8
    assert r.answer.status == "supported" and r.answer.execution_mode == "investigation" and r.investigation_started


def test_investigation_guide_added_after_switch(make_assistant):
    from app.agent.prompt import INVESTIGATION_GUIDE

    a, _ = make_assistant([ai(start(1))], reasoning=[ai(submit(2, "Nothing found.", status="not_found", refs=(), entities=[]))])
    a.ask("c1", "Why?")
    assert a.reasoning_model.calls[0][-1].content == INVESTIGATION_GUIDE


def test_investigation_plan_progress_event(make_assistant):
    events = []
    a, _ = make_assistant([ai(start(1))], reasoning=[ai(submit(2, "Nothing found.", status="not_found", refs=(), entities=[]))])
    a.ask("c1", "Why?", on_event=lambda k, d: events.append((k, d)))
    assert any(k == "progress" and d.get("plan") == PLAN for k, d in events)


def test_start_investigation_once_and_plan_numbers(make_assistant):
    a, fast = make_assistant(
        [ai(start(1, plan=["check the drop of 777 MT"])), ai(start(2))],
        reasoning=[ai(start(3)), ai(submit(4, "Nothing found.", status="not_found", refs=(), entities=[]))])
    r = a.ask("c1", "Why did sales fall?")
    assert "777" in fast.calls[1][-1].content and "error" in fast.calls[1][-1].content  # refused, mode unchanged
    assert "already investigating" in a.reasoning_model.calls[1][-1].content
    assert r.investigation_started


def test_claimed_investigation_without_tool_becomes_multi(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
                           ai(submit(2, "Padma sold 100 MT.", execution_mode="investigation"))])
    r = a.ask("c1", "Sales?")
    assert r.answer.execution_mode == "multi" and r.investigation_started is False


def test_model_error_becomes_partial_answer(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), TimeoutError("provider timeout")])
    r = a.ask("c1", "Sales?")
    assert r.answer.status == "partial" and "model call failed: TimeoutError" in " ".join(r.answer.limitations)
    assert any(b.type == "table" for b in r.answer.blocks)


def test_running_call_cut_off_at_deadline(make_assistant):
    a, model = make_assistant([ai(submit(1, "late"))], agent_timeout_sec=1)
    model.delays = {0: 2.0}
    started = time.monotonic()
    r = a.ask("c1", "Sales?")
    assert time.monotonic() - started < 1.5
    assert r.answer.status == "partial" and "time limit" in " ".join(r.answer.limitations)


def test_no_call_starts_with_zero_budget(make_assistant):
    a, model = make_assistant([ai(submit(1, "x"))], agent_timeout_sec=0)
    r = a.ask("c1", "Sales?")
    assert model.calls == [] and r.answer.status == "partial"


def _fake_clock(monkeypatch):
    clock = [1000.0]
    import app.agent.graph as g
    import app.agent.tools as t
    monkeypatch.setattr(g.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(t.time, "monotonic", lambda: clock[0])
    return clock


def test_no_model_call_after_deadline(make_assistant, monkeypatch):
    clock = _fake_clock(monkeypatch)
    a, model = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "never"))], agent_timeout_sec=60)
    model.on_call = lambda i: clock.__setitem__(0, clock[0] + 61)  # the first call ends past the deadline
    r = a.ask("c1", "Sales?")
    assert len(model.calls) == 1 and r.answer.status == "partial"
    assert not any(e.execution_status == "success" for e in r.evidence.values() if e.source_type == "sql")


def test_forced_call_skipped_when_too_little_time(make_assistant, monkeypatch):
    clock = _fake_clock(monkeypatch)
    a, model = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "x"))],
                              agent_max_turns=1, agent_timeout_sec=60)
    model.on_call = lambda i: clock.__setitem__(0, clock[0] + 55)  # 5 s left < agent_forced_min_sec 10
    r = a.ask("c1", "Sales?")
    assert len(model.calls) == 1 and r.answer.status == "partial"


def test_investigation_budget_exhaustion_ends(make_assistant):
    loops = [ai(tc("run_sql", {"sql": SQL_23, "purpose": f"s{i}"}, 10 + i)) for i in range(20)]
    a, _ = make_assistant([ai(start(1))], reasoning=loops, agent_inv_max_turns=3)
    r = a.ask("c1", "Why?")
    assert r.answer.status == "partial" and r.answer.execution_mode == "investigation"
    assert len(a.reasoning_model.calls) <= 3


def test_per_request_timeout_passed_for_supporting_providers(make_assistant):
    a, model = make_assistant([ai(submit(1, "Nothing.", status="not_found", refs=(), entities=[]))], llm_model="gpt-5-mini")
    a.ask("c1", "x")
    assert 0 < model.kwargs_log[0]["timeout"] <= 60  # provider inferred from the model name: openai
    b, model_b = make_assistant([ai(submit(1, "Nothing.", status="not_found", refs=(), entities=[]))], llm_provider="google_genai")
    b.ask("c2", "x")
    assert "timeout" not in model_b.kwargs_log[0]


# ---- Phase 4: calculation log ----

CALC_SCRIPT = [
    ai(tc("run_sql", {"sql": "SELECT org_id, sale FROM oil_sale ORDER BY org_id", "purpose": "sales"}, 1)),
    ai(tc("analyze", {"operation": "summary", "evidence_id": "q1", "params": {"column": "sale"}}, 2)),
    ai(tc("calculate", {"operation": "share", "operands": [
        {"name": "part", "evidence_id": "q1", "row": 0, "column": "sale"},
        {"name": "total", "evidence_id": "c1", "value": 150}]}, 3)),
]


def test_calculation_log_includes_transitive_inputs(make_assistant):
    a, _ = make_assistant([*CALC_SCRIPT, ai(submit(4, "Padma had 66.67% of sales.", refs=("c2",), execution_mode="multi"))])
    r = a.ask("c1", "Padma share?")
    assert r.answer.status == "supported"
    assert [e.evidence_ref for e in r.calculations] == ["c1", "c2"]
    c1, c2 = r.calculations
    assert c1.operation == "summary" and c1.result.startswith("table: ") and c1.inputs == ["q1"]
    assert c2.operation == "share" and abs(c2.result - 66.6667) < 1e-3 and c2.inputs == ["q1", "c1"]


def test_calculation_log_empty_for_single_mode(make_assistant):
    a, _ = make_assistant([*CALC_SCRIPT, ai(submit(4, "Padma had 66.67% of sales.", refs=("c2",)))])
    assert a.ask("c1", "Padma share?").calculations == []


def test_eval_numbers_exclude_calculation_log(make_assistant):
    from app.agent.eval_pipeline import AssistantPipeline

    a, _ = make_assistant([*CALC_SCRIPT, ai(submit(4, "Padma had 66.67% of sales.", refs=("c2",), execution_mode="multi"))])
    r = AssistantPipeline(a).answer("Padma share?", as_of=AS_OF)
    assert r.numbers == [66.67]


# ---- Phase 5: source comparisons in the graph ----

from app.rag.documents import Chunk  # noqa: E402

DOC_PADMA = "Padma Oil sold about 120 MT on 11 October."


def _with_doc(a):
    a.store.replace_document("emrd.pdf", [Chunk(chunk_id="p008_c01", filename="emrd.pdf", page=8, text=DOC_PADMA)])
    return a


def _hybrid_submit(i, verdict=None, comparisons=True):
    comps = [{"claim": "Padma sales on 2026-10-11", "document_ref": "d1", "document_quote": "about 120 MT", "document_values": [120],
              "document_unit": "MT", "data_ref": "q1", "data_value": 100.0, "data_unit": "MT", "data_period": "2026-10-11",
              **({"verdict": verdict} if verdict else {})}] if comparisons else []
    return submit(i, "The document says about 120 MT; the data shows 100 MT.", refs=("q1", "d1"), route="hybrid",
                  execution_mode="multi", source_comparisons=comps,
                  blocks=[{"type": "citations", "items": [{"source": "document", "filename": "emrd.pdf", "page": 8}]}])


def test_llm_verdict_ignored_and_difference_surfaced(make_assistant):
    a, _ = make_assistant([ai(tc("search_documents", {"query": "Padma sold", "k": 1}, 1), tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 2)),
                           ai(_hybrid_submit(3, verdict="agree"))])
    r = _with_doc(a).ask("c1", "Report vs data for Padma on 2026-10-11?")
    assert r.answer.status == "supported"
    assert r.answer.source_comparisons[0].verdict == "differ"
    assert any(l.startswith("Sources differ: emrd.pdf p.8 gives 120 MT") for l in r.answer.limitations)


def test_capacity_question_declares_no_comparison(make_assistant):
    a, _ = make_assistant([ai(tc("search_documents", {"query": "Padma sold", "k": 1}, 1), tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 2)),
                           ai(_hybrid_submit(3, comparisons=False))])
    r = _with_doc(a).ask("c1", "Capacity and supply?")
    assert r.answer.source_comparisons == [] and not any("Sources differ" in l for l in r.answer.limitations)


def test_strip_path_adds_missing_citations(make_assistant):
    bad = submit(2, "The document says about 120 MT. Also 9,999 MT.", refs=("d1",), route="rag", execution_mode=None, entities=[])
    a, _ = make_assistant([ai(tc("search_documents", {"query": "Padma sold", "k": 1}, 1)), ai(bad), ai({**bad, "id": "call_3"})])
    r = _with_doc(a).ask("c1", "What does the report say?")
    assert r.answer.status == "partial" and "9,999" not in r.answer.answer_text
    items = [(i.filename, i.page) for b in r.answer.blocks if b.type == "citations" for i in b.items]
    assert items == [("emrd.pdf", 8)]


def test_failed_comparison_is_not_silently_dropped(make_assistant):
    bad = _hybrid_submit(3)
    bad["args"]["answer"]["source_comparisons"][0]["document_quote"] = "roughly 120 MT"  # not in the document
    a, _ = make_assistant([ai(tc("search_documents", {"query": "Padma sold", "k": 1}, 1), tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 2)),
                           ai(bad), ai({**bad, "id": "call_4"})])
    r = _with_doc(a).ask("c1", "Report vs data on 2026-10-11?")
    assert r.answer.source_comparisons == []
    assert any("could not be checked" in l for l in r.answer.limitations)


def test_missing_citation_alone_is_not_partial(make_assistant):
    uncited = submit(2, "The document says about 120 MT.", refs=("d1",), route="rag", execution_mode=None, entities=[])
    a, _ = make_assistant([ai(tc("search_documents", {"query": "Padma sold", "k": 1}, 1)), ai(uncited), ai({**uncited, "id": "call_3"})])
    r = _with_doc(a).ask("c1", "What does the report say?")
    assert r.answer.status == "supported"
    assert not any("could not be verified" in l for l in r.answer.limitations)
    assert [(i.filename, i.page) for b in r.answer.blocks if b.type == "citations" for i in b.items] == [("emrd.pdf", 8)]


def test_chart_blocks_get_their_data(make_assistant):
    sql = "SELECT org_id, sale FROM oil_sale ORDER BY org_id"
    chart = {"type": "chart", "chart": "bar", "x": "org_id", "y": ["sale"], "evidence_ref": "q1", "title": "Sales by company"}
    a, _ = make_assistant([ai(tc("run_sql", {"sql": sql, "purpose": "x"}, 1)),
                           ai(submit(2, "Padma sold 100 MT and Jamuna 50 MT.", execution_mode="multi", blocks=[chart]))])
    r = a.ask("c1", "Sales by company?")
    assert r.block_data == {"q1": {"columns": ["org_id", "sale"], "rows": [[23, 100.0], [24, 50.0]]}}


# ---- time: the assistant always uses its clock (today), never a caller-supplied date -----------

def test_ask_takes_no_date_from_the_caller():
    import inspect

    from app.agent.graph import Assistant
    assert "as_of" not in inspect.signature(Assistant.ask).parameters


def test_assistant_clock_defaults_to_the_real_today(make_assistant):
    from app.agent.graph import Assistant, dhaka_today
    a, _ = make_assistant([])
    a.__dict__.pop("today", None)
    assert Assistant(model=a.model, kb=a.kb, engine=a.engine, store=None, settings=a.settings,
                     checkpointer=a.checkpointer).today is dhaka_today


def test_yesterday_is_resolved_from_the_assistant_clock(make_assistant):
    a, model = make_assistant([ai(submit(1, "No data."))])
    a.ask("c1", "gotokal bikri koto?")
    hints = model.calls[0][-1].content
    assert "2026-10-11" in hints and "2026-10-12" in hints  # AS_OF = 2026-10-12 → yesterday = 2026-10-11


def inspect_default(fn, name):
    import inspect
    return inspect.signature(fn).parameters[name].default


# ---- Phase 7: per-tier usage, exchange id, structured log line ----------------------------------

def test_tokens_are_counted_per_tier(make_assistant):
    a, _ = make_assistant([ai(start(1), usage=(10, 1))],
                          reasoning=[ai(submit(2, "Nothing found.", status="not_found", refs=(), entities=[]), usage=(100, 5))])
    r = a.ask("c1", "Why?")
    assert r.usage_by_tier == {"fast": {"input_tokens": 10, "output_tokens": 1},
                               "reasoning": {"input_tokens": 100, "output_tokens": 5}}
    assert r.usage == {"input_tokens": 110, "output_tokens": 6, "cache_read_tokens": 0}


def test_same_model_means_all_tokens_are_fast(make_assistant):
    a, _ = make_assistant([ai(start(1), usage=(10, 1)),
                           ai(submit(2, "Nothing found.", status="not_found", refs=(), entities=[]), usage=(100, 5))])
    r = a.ask("c1", "Why?")
    assert r.investigation_started
    assert r.usage_by_tier == {"fast": {"input_tokens": 110, "output_tokens": 6},
                               "reasoning": {"input_tokens": 0, "output_tokens": 0}}


def test_final_event_carries_exchange_id(make_assistant):
    events = []
    a, _ = make_assistant([ai(submit(1, "Nothing found.", status="not_found", refs=(), entities=[]))])
    a.ask("c1", "Sales?", exchange_id="ex-1", on_event=lambda k, d: events.append((k, d)))
    final = [d for k, d in events if k == "final_answer"][0]
    assert final["exchange_id"] == "ex-1" and final["usage_by_tier"]["fast"]["input_tokens"] == 100


def test_cancel_carries_tokens_spent(make_assistant):
    import threading

    import pytest

    from app.agent.graph import AskCancelled

    cancel = threading.Event()
    a, model = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1), usage=(7, 2)), ai(submit(2, "Padma sold 100 MT."))])
    model.on_call = lambda i: cancel.set() if i == 0 else None
    with pytest.raises(AskCancelled) as e:
        a.ask("c1", "Sales?", cancel=cancel)
    assert e.value.usage_by_tier["fast"] == {"input_tokens": 7, "output_tokens": 2}


def test_ask_log_line_has_fields_and_no_row_values(make_assistant, caplog):
    import json

    caplog.set_level(logging.INFO)
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "Padma total"}, 1)), ai(submit(2, "Padma sold 100 MT."))])
    a.ask("c1", "How much did Padma sell?", exchange_id="ex-9")
    rec = next(r for r in caplog.records if r.getMessage() == "ask")
    f = rec.fields
    assert f["exchange_id"] == "ex-9" and f["conversation_id"] == "c1" and f["rows"] == {"q1": 1} and f["sql"] == [SQL_23]
    assert {"execution_mode", "documents", "analysis", "repair_used", "stop_reason", "halt", "usage_by_tier",
            "language", "llm_calls", "latency_ms", "status", "route", "tools"} <= f.keys()
    assert "100" not in json.dumps(f["rows"])  # counts only, never row values


def test_missing_block_ref_needs_no_repair(make_assistant):
    table = {"type": "table", "columns": ["total"], "rows": [[100.0]], "evidence_ref": "q1"}
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
                           ai(submit(2, "Padma sold 100 MT.", refs=(), blocks=[table]))])
    r = a.ask("c1", "How much did Padma sell?")
    assert r.llm_calls == 2 and r.answer.evidence_refs == ["q1"]
