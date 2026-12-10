"""The per-date trace log captures every step of a question with tokens."""

from app.core.trace import Trace
from conftest import SQL_23, ai, submit, tc


def test_ask_writes_trace_steps(make_assistant, tmp_path):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "Padma total"}, 1)),
                           ai(submit(2, "Padma sold 100 MT."))])
    trace = Trace(user_id="u1", session_id="s1", exchange_id="e1", log_dir=tmp_path / "logs", enabled=True)
    a.ask("c1", "How much did Padma sell?", trace=trace)

    files = list((tmp_path / "logs").glob("*.log"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "REQUEST START" in text and "u1" in text and "s1" in text and "e1" in text
    assert "STEP prepare" in text
    assert "tool.run_sql" in text and SQL_23 in text
    assert "agent.turn 1" in text and "agent.turn 2" in text
    assert "STEP validate" in text and "STEP finalize" in text
    assert "q1" in text


def test_ask_without_trace_writes_nothing(make_assistant, tmp_path):
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
                           ai(submit(2, "Padma sold 100 MT."))])
    a.ask("c1", "How much did Padma sell?")
    assert not (tmp_path / "logs").exists()
