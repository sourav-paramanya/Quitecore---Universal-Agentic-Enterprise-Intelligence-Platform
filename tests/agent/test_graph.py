import logging

from conftest import AS_OF, SQL_23, ai, submit, tc


def test_simple_sql_question_two_llm_calls(make_assistant):
    a, model = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "Padma total"}, 1)),
                               ai(submit(2, "Padma sold 100 MT."))])
    r = a.ask("c1", "How much did Padma sell?", as_of=AS_OF)
    assert r.answer.status == "supported" and r.answer.answer_text == "Padma sold 100 MT."
    assert r.llm_calls == 2 and "q1" in r.evidence
    assert model.bound_tools[-1] == "submit_answer"


def test_clarification_is_terminal(make_assistant):
    a, _ = make_assistant([ai(tc("ask_clarification", {"question": "Which company?", "options": ["Padma", "Jamuna"]}, 1))])
    r = a.ask("c1", "What were the sales?", as_of=AS_OF)
    assert (r.answer.route, r.answer.status) == ("clarification", "ambiguous")
    assert "Which company?" in r.answer.answer_text and "Padma" in r.answer.answer_text


def test_invalid_answer_gets_one_repair_then_passes(make_assistant):
    a, model = make_assistant([
        ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
        ai(submit(2, "Padma sold 12,345 MT.")),
        ai(submit(3, "Padma sold 100 MT.")),
    ])
    r = a.ask("c1", "How much did Padma sell?", as_of=AS_OF)
    assert r.answer.status == "supported" and "100" in r.answer.answer_text
    repair_msg = model.calls[2][-1].content
    assert "12345" in repair_msg


def test_repeated_invalid_answer_is_stripped_to_partial(make_assistant):
    a, _ = make_assistant([
        ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
        ai(submit(2, "Padma sold 100 MT. Jamuna sold 12,345 MT.")),
        ai(submit(3, "Padma sold 100 MT. Jamuna sold 12,345 MT.")),
    ])
    r = a.ask("c1", "Sales?", as_of=AS_OF)
    assert r.answer.status == "partial"
    assert "12,345" not in r.answer.answer_text and "100" in r.answer.answer_text


def test_plain_text_reply_is_nudged_then_forced(make_assistant):
    a, model = make_assistant([ai(content="Padma sold a lot."), ai(content="Still talking."),
                               ai(content="No tools.")])
    r = a.ask("c1", "Sales?", as_of=AS_OF)
    assert r.answer.status == "partial" and r.llm_calls == 3
    assert model.bound_tools == ["submit_answer"]  # the last call only allowed submit_answer
    assert "submit_answer" in model.calls[1][-1].content


def test_budget_exhaustion_forces_partial_answer(make_assistant):
    loop = [ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, i)) for i in range(5)]
    a, model = make_assistant(loop, agent_max_turns=2)
    r = a.ask("c1", "Sales?", as_of=AS_OF)
    assert r.answer.status == "partial"
    assert r.llm_calls == 3  # two normal turns, one forced turn
    assert any(b.type == "table" for b in r.answer.blocks)  # evidence gathered is still shown
    assert "turn limit" in " ".join(r.answer.limitations)


def test_followup_uses_persisted_history(make_assistant, tmp_path):
    db = tmp_path / "shared.sqlite"
    a1, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "Padma sold 100 MT."))], db_path=db)
    a1.ask("conv-9", "Padma oil er gotokal er total bikri koto?", as_of=AS_OF)
    a2, model2 = make_assistant([ai(tc("ask_clarification", {"question": "Which date?"}, 1))], db_path=db)
    a2.ask("conv-9", "ar Jamuna er?", as_of=AS_OF)
    first_user = model2.calls[0][1].content
    assert "Previous turns" in first_user and "Padma oil er gotokal" in first_user and "organization:23" in first_user


def test_events_emitted_in_order(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "Padma total"}, 1)), ai(submit(2, "Padma sold 100 MT."))])
    events = []
    a.ask("c1", "Sales?", as_of=AS_OF, on_event=lambda k, d: events.append(k))
    assert events[0] == "progress" and "tool" in events and events[-1] == "final_answer"


def test_reply_reports_tokens_and_latency(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "Padma sold 100 MT."))])
    r = a.ask("c1", "Sales?", as_of=AS_OF)
    assert r.usage == {"input_tokens": 200, "output_tokens": 20}
    assert r.latency_ms >= 0


def test_ask_logs_summary_without_secrets(make_assistant, caplog):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)), ai(submit(2, "Padma sold 100 MT."))],
                          app_api_key="SECRET123", llm_api_key="SECRET456")
    with caplog.at_level(logging.INFO, logger="quitecore.assistant"):
        a.ask("c1", "Sales?", as_of=AS_OF)
    log = caplog.text
    assert "run_sql" in log and SQL_23 in log and "supported" in log
    assert "SECRET123" not in log and "SECRET456" not in log


def test_bangla_question_fallback_is_in_bangla(make_assistant):
    a, _ = make_assistant([ai(content="x"), ai(content="y"), ai(content="z")])
    r = a.ask("c1", "গতকাল বিক্রি কত?", as_of=AS_OF)
    assert r.answer.language == "bn"


# ---- final-review fixes -----------------------------------------------------------------------

def test_forced_call_ends_with_a_user_message(make_assistant):
    from langchain_core.messages import HumanMessage

    a, model = make_assistant([ai(content="a"), ai(content="b"), ai(content="c")])
    a.ask("c1", "Sales?", as_of=AS_OF)
    assert isinstance(model.calls[2][-1], HumanMessage)


def test_clarification_with_invented_figure_is_cleaned(make_assistant):
    q = "Titas sold 12,345 MT yesterday. Did you mean Titas Gas or the Titas field?"
    a, _ = make_assistant([ai(tc("ask_clarification", {"question": q, "options": ["Titas Gas", "Titas field"]}, 1))])
    r = a.ask("c1", "Titas er bikri?", as_of=AS_OF)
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
        a1.ask("conv", "first question", as_of=AS_OF, cancel=cancel)
    a2, model2 = make_assistant([ai(tc("ask_clarification", {"question": "Which?"}, 1))], db_path=db)
    a2.ask("conv", "second", as_of=AS_OF)
    assert "Previous turns" not in model2.calls[0][1].content


def test_sql_not_run_after_deadline(make_assistant):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1), tc("run_sql", {"sql": SQL_23, "purpose": "y"}, 2)),
                           ai(submit(3, "Padma sold 100 MT."))], agent_timeout_sec=0)
    r = a.ask("c1", "Sales?", as_of=AS_OF)
    assert not any(e.execution_status == "success" for e in r.evidence.values() if e.source_type == "sql")


def test_interpreted_query_logged(make_assistant, caplog):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
                           ai(submit(2, "Padma sold 100 MT.", interpreted_query="Total oil sales of Padma Oil (org 23)"))])
    with caplog.at_level(logging.INFO, logger="quitecore.assistant"):
        r = a.ask("c1", "Sales?", as_of=AS_OF)
    assert r.answer.interpreted_query == "Total oil sales of Padma Oil (org 23)"
    assert "Total oil sales of Padma Oil" in caplog.text
