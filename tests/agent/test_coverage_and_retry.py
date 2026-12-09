"""Data coverage hint (answer 'not found' fast when the period is past the data) and rate-limit retries."""

from datetime import date

import pytest
from conftest import KB, ai, submit
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from app.knowledge.coverage import latest_dates


def _engine(ddl: str, rows: str | None = None):
    eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with eng.begin() as c:
        c.execute(text(ddl))
        if rows:
            c.execute(text(rows))
    return eng


def test_latest_date_comes_from_the_tables_date_column():
    eng = _engine("CREATE TABLE oil_sale (org_id INTEGER, sale REAL, report_date DATE)",
                  "INSERT INTO oil_sale VALUES (23, 1, '2026-10-10'), (23, 2, '2026-10-11')")
    assert latest_dates(eng, KB, ["oil_sale"]) == {"oil_sale": date(2026, 10, 11)}


def test_missing_table_column_or_rows_are_skipped():
    no_col = _engine("CREATE TABLE oil_sale (org_id INTEGER, sale REAL)")
    empty = _engine("CREATE TABLE oil_sale (org_id INTEGER, sale REAL, report_date DATE)")
    assert latest_dates(no_col, KB, ["oil_sale"]) == {}
    assert latest_dates(empty, KB, ["oil_sale"]) == {}
    assert latest_dates(empty, KB, ["no_such_table"]) == {}


def test_question_gets_the_data_coverage_hint(make_assistant):
    a, model = make_assistant([ai(submit(1, "No data.", status="not_found", refs=(), entities=[]))])
    a.today = lambda: date(2026, 10, 12)  # yesterday has data, so the model answers and sees the hint
    a.ask("c1", "Padma gotokal koto bikri koreche?")
    user = model.calls[0][-1].content
    assert "Data coverage" in user and "oil_sale: up to 2026-10-11" in user


def test_no_coverage_hint_without_a_metric(make_assistant):
    a, model = make_assistant([ai(submit(1, "No data.", status="not_found", refs=(), entities=[]))])
    a.ask("c1", "hello")
    assert "Data coverage" not in model.calls[0][-1].content


def test_prompt_says_to_answer_not_found_past_the_coverage(make_assistant):
    a, model = make_assistant([ai(submit(1, "No data.", status="not_found", refs=(), entities=[]))])
    a.ask("c1", "Padma gotokal koto bikri koreche?")
    system = model.calls[0][0].content
    assert "data-coverage hint" in system and "not_found" in system


# ---- rate limits ---------------------------------------------------------------------------------

class RateLimitError(Exception):
    status_code = 429


@pytest.fixture
def no_wait(monkeypatch):
    import app.agent.graph as g
    monkeypatch.setattr(g, "RATE_LIMIT_BACKOFF", (0.0, 0.0, 0.0))


def test_rate_limited_call_is_retried(make_assistant, no_wait):
    a, model = make_assistant([RateLimitError("429 Too Many Requests"),
                               ai(submit(1, "Nothing found.", status="not_found", refs=(), entities=[]))])
    r = a.ask("c1", "Sales?")
    assert r.answer.status == "not_found" and len(model.calls) == 2 and r.llm_calls == 1


def test_rate_limit_retries_are_bounded(make_assistant, no_wait):
    a, model = make_assistant([RateLimitError("429")] * 5)
    r = a.ask("c1", "Sales?")
    assert r.answer.status == "partial" and len(model.calls) == 4  # first try + 3 retries
    assert "RateLimitError" in r.answer.limitations[0]


def test_other_errors_are_not_retried(make_assistant, no_wait):
    a, model = make_assistant([ValueError("bad request"), ai(submit(1, "x", status="not_found", refs=(), entities=[]))])
    r = a.ask("c1", "Sales?")
    assert r.answer.status == "partial" and len(model.calls) == 1


def test_no_retry_when_the_wait_would_pass_the_deadline(make_assistant, monkeypatch):
    import app.agent.graph as g
    monkeypatch.setattr(g, "RATE_LIMIT_BACKOFF", (999.0,))
    a, model = make_assistant([RateLimitError("429"), ai(submit(1, "x", status="not_found", refs=(), entities=[]))])
    r = a.ask("c1", "Sales?")
    assert r.answer.status == "partial" and len(model.calls) == 1


# ---- a period entirely after the data: "not found" at once, no model call ----------------------------

def test_period_after_the_data_is_not_found_without_the_model(make_assistant):
    a, model = make_assistant([])  # any model call would exhaust the script and show up as partial
    a.today = lambda: date(2026, 12, 9)
    r = a.ask("c1", "Padma gotokal koto bikri koreche?")
    assert r.answer.status == "not_found" and r.answer.language == "bn" and model.calls == [] and r.llm_calls == 0
    assert "2026-12-08" in r.answer.answer_text and "2026-10-11" in r.answer.answer_text


def test_english_question_gets_an_english_not_found(make_assistant):
    a, model = make_assistant([])
    a.today = lambda: date(2026, 12, 9)
    r = a.ask("c1", "How much did Padma sell yesterday?")
    assert r.answer.status == "not_found" and r.answer.language == "en" and "No data" in r.answer.answer_text


def test_period_within_the_data_goes_to_the_model(make_assistant):
    a, model = make_assistant([ai(submit(1, "Nothing found.", status="not_found", refs=(), entities=[]))])
    a.today = lambda: date(2026, 10, 12)  # yesterday = 2026-10-11, the latest day with data
    a.ask("c1", "Padma gotokal koto bikri koreche?")
    assert len(model.calls) == 1


def test_question_without_a_period_goes_to_the_model(make_assistant):
    a, model = make_assistant([ai(submit(1, "Nothing found.", status="not_found", refs=(), entities=[]))])
    a.today = lambda: date(2026, 12, 9)
    a.ask("c1", "Padma koto bikri koreche?")
    assert len(model.calls) == 1
