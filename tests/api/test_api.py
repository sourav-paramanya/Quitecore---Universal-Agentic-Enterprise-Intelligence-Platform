import sqlite3

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from app.agent.graph import Assistant
from app.api.main import create_app
from app.core.config import Settings
from app.knowledge.structured_kb import load_knowledge_base
from app.llm.fake import ScriptedChatModel
from app.store.exchanges import ExchangeStore

SQL = "SELECT SUM(sale) AS total FROM oil_sale WHERE org_id = 23"


USAGE = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}


def scripted():
    return [
        AIMessage(content="", tool_calls=[{"name": "run_sql", "args": {"sql": SQL, "purpose": "Padma"}, "id": "c1"}],
                  usage_metadata=USAGE),
        AIMessage(content="", tool_calls=[{"name": "submit_answer", "id": "c2", "args": {"answer": {
            "route": "sql_analytics", "execution_mode": "single", "status": "supported", "language": "en",
            "answer_text": "Padma sold 100 MT.", "evidence_refs": ["q1"]}}}], usage_metadata=USAGE),
    ]


@pytest.fixture
def make_client(tmp_path):
    def _make(responses=None, fail=False, settings_kw=None, store=None):
        eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        with eng.begin() as c:
            c.execute(text("CREATE TABLE oil_sale (org_id INTEGER, sale REAL)"))
            c.execute(text("INSERT INTO oil_sale VALUES (23, 100.0)"))
        kw = {"trace_enabled": False}
        kw.update(settings_kw or {})
        settings = Settings(_env_file=None, **kw)

        def factory():
            if fail:
                raise RuntimeError("boom secret detail")
            return Assistant(model=ScriptedChatModel(responses=responses if responses is not None else scripted()),
                             kb=load_knowledge_base(), engine=eng, store=None, settings=settings,
                             checkpointer=SqliteSaver(sqlite3.connect(str(tmp_path / "s.sqlite"), check_same_thread=False)))
        return TestClient(create_app(factory, settings=settings, store=store or ExchangeStore(tmp_path / "state.sqlite")))
    return _make


BODY = {"user_id": "u1", "session_id": "c1", "message": "How much did Padma sell?"}


def test_health_open(make_client):
    assert make_client().get("/health").json() == {"status": "ok"}


def test_chat_needs_no_key(make_client):
    r = make_client().post("/chat/sync", json=BODY)
    assert r.status_code == 200 and r.json()["answer"]["answer_text"] == "Padma sold 100 MT."


def test_trace_log_written_per_date(make_client, tmp_path):
    c = make_client(settings_kw={"trace_enabled": True, "trace_log_dir": tmp_path / "logs"})
    r = c.post("/chat/sync", json=BODY)
    assert r.status_code == 200
    files = list((tmp_path / "logs").glob("*.log"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "u1" in text and "c1" in text
    assert "STEP prepare" in text and "tool.run_sql" in text and "STEP validate" in text
    assert "REQUEST END" in text and "answered" in text


@pytest.mark.parametrize("bad", [{"user_id": "a/b", "session_id": "s"}, {"user_id": "u", "session_id": ""},
                                 {"user_id": "u" * 129, "session_id": "s"}, {"session_id": "s"}])
def test_user_and_session_ids_are_validated(make_client, bad):
    assert make_client().post("/chat/sync", json={**bad, "message": "x"}).status_code == 422


def test_same_session_id_of_two_users_never_mixes(make_client):
    c = make_client(responses=scripted() + scripted())
    c.post("/chat/sync", json=BODY)
    c.post("/chat/sync", json={**BODY, "user_id": "u2"})
    assert len(c.get("/sessions/u1/c1").json()["exchanges"]) == 1
    assert len(c.get("/sessions/u2/c1").json()["exchanges"]) == 1


def test_app_main_is_the_uvicorn_entry_point():
    from fastapi import FastAPI

    import app.main
    assert isinstance(app.main.app, FastAPI) and any(r.path == "/chat" for r in app.main.app.routes)


def test_sync_returns_final_answer(make_client):
    r = make_client().post("/chat/sync", json=BODY)
    assert r.status_code == 200
    body = r.json()
    assert body["answer"]["answer_text"] == "Padma sold 100 MT." and "latency_ms" in body and "usage" in body


def _events(raw: str) -> list[str]:
    return [line.split(":", 1)[1].strip() for line in raw.splitlines() if line.startswith("event:")]


def test_sse_stream_event_order(make_client):
    with make_client().stream("POST", "/chat", json=BODY) as r:
        raw = "".join(r.iter_text())
    ev = _events(raw)
    assert ev[0] == "progress" and "tool" in ev and ev[-1] == "final_answer"


def test_assistant_error_becomes_error_event_without_traceback(make_client):
    with make_client(fail=True).stream("POST", "/chat", json=BODY) as r:
        raw = "".join(r.iter_text())
    assert _events(raw) == ["error"]
    assert "Traceback" not in raw and "boom secret detail" not in raw


def test_request_validation_422(make_client):
    r = make_client().post("/chat/sync", json={"user_id": "", "session_id": "s", "message": "x"})
    assert r.status_code == 422


def test_api_returns_calculations(make_client):
    body = make_client().post("/chat/sync", json=BODY).json()
    assert body["calculations"] == []


def test_demo_page_served_without_key(make_client):
    r = make_client().get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "<title>" in r.text and "/chat" in r.text and "user_id" in r.text


def test_sync_payload_has_block_data(make_client):
    assert make_client().post("/chat/sync", json=BODY).json()["block_data"] == {}


# ---- Phase 7: exchanges, history, usage, CORS --------------------------------------------------



def test_sync_records_exchange_and_history_returns_it(make_client):
    c = make_client()
    body = c.post("/chat/sync", json=BODY).json()
    assert body["exchange_id"] and body["usage_by_tier"]["fast"] == {"input_tokens": 200, "output_tokens": 20}
    h = c.get("/sessions/u1/c1").json()
    assert (h["user_id"], h["session_id"]) == ("u1", "c1") and len(h["exchanges"]) == 1
    e = h["exchanges"][0]
    assert e["exchange_id"] == body["exchange_id"] and e["outcome"] == "answered" and e["question"] == BODY["message"]
    assert e["reply"] == body


def test_history_unknown_404_and_bad_ids_422(make_client):
    c = make_client()
    assert c.get("/sessions/u1/nope").status_code == 404
    assert c.get("/sessions/u%201/s").status_code == 422  # a space is not allowed in an id


def test_failed_chat_is_recorded_as_error_without_reply(make_client):
    c = make_client(fail=True)
    assert c.post("/chat/sync", json=BODY).status_code == 500
    e = c.get("/sessions/u1/c1").json()["exchanges"][0]
    assert e["outcome"] == "error" and e["reply"] is None


def test_store_failure_does_not_break_chat(make_client, monkeypatch):
    def broken(self, ex):
        raise RuntimeError("disk full")
    monkeypatch.setattr(ExchangeStore, "record", broken)
    r = make_client().post("/chat/sync", json=BODY)
    assert r.status_code == 200 and r.json()["answer"]["answer_text"] == "Padma sold 100 MT."


def _final(raw: str) -> dict:
    import json
    lines = raw.splitlines()
    i = max(n for n, line in enumerate(lines) if line.startswith("event:") and "final_answer" in line)
    return json.loads(next(line for line in lines[i:] if line.startswith("data:")).split(":", 1)[1])


def test_stream_records_exchange_with_the_streamed_id(make_client):
    c = make_client()
    with c.stream("POST", "/chat", json=BODY) as r:
        raw = "".join(r.iter_text())
    final = _final(raw)
    e = c.get("/sessions/u1/c1").json()["exchanges"][0]
    assert final["exchange_id"] == e["exchange_id"] and e["outcome"] == "answered"
    assert e["reply"]["answer"]["answer_text"] == "Padma sold 100 MT."


def test_disconnect_after_answer_is_recorded_answered(make_client):
    c = make_client()
    with c.stream("POST", "/chat", json=BODY) as r:
        for chunk in r.iter_text():
            if "final_answer" in chunk:
                break  # the client leaves right after the answer arrived
    assert c.get("/sessions/u1/c1").json()["exchanges"][0]["outcome"] == "answered"


def test_usage_endpoint_totals_and_cost(make_client):
    c = make_client(settings_kw={"fast_price_in_per_1m": 1.0, "fast_price_out_per_1m": 2.0})
    c.post("/chat/sync", json=BODY)
    u = c.get("/usage").json()
    assert u["currency"] == "USD" and u["prices"]["fast_price_in_per_1m"] == 1.0
    assert len(u["days"]) == 1 and u["days"][0]["questions"] == 1 and u["days"][0]["answered"] == 1
    assert u["total"]["questions"] == 1 and u["total"]["tokens"]["fast"] == {"input_tokens": 200, "output_tokens": 20}
    assert u["total"]["cost"] == pytest.approx((200 * 1.0 + 20 * 2.0) / 1_000_000) and u["total"]["cost_note"] is None


def test_usage_without_prices_has_null_cost_and_note(make_client):
    c = make_client()
    c.post("/chat/sync", json=BODY)
    t = c.get("/usage").json()["total"]
    assert t["cost"] is None and "FAST_PRICE_IN_PER_1M" in t["cost_note"]


def test_usage_range_and_validation(make_client):
    c = make_client()
    c.post("/chat/sync", json=BODY)
    assert c.get("/usage?from=2026-12-05&to=2026-12-01").status_code == 422
    assert c.get("/usage?from=2000-01-01&to=2000-01-02").json()["days"] == []


def test_cors_only_when_configured(make_client):
    pre = {"Origin": "http://ui.test", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    r = make_client(settings_kw={"cors_origins": "http://ui.test"}).options("/chat/sync", headers=pre)
    assert r.headers["access-control-allow-origin"] == "http://ui.test"
    assert "access-control-allow-origin" not in make_client().options("/chat/sync", headers=pre).headers


# ---- Phase 7: warm start and readiness ---------------------------------------------------------

def wait_until(pred, timeout=5.0):
    import time
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached")


def test_ready_ok_after_warm_start(make_client):
    with make_client(settings_kw={"fast_llm_model": "gpt-5-mini"}) as c:  # entering runs the lifespan (warm start)
        wait_until(lambda: c.get("/ready").json()["checks"]["assistant"] == "ok")
        r = c.get("/ready")
        assert r.status_code == 200 and r.json()["status"] == "ok"
        checks = r.json()["checks"]
        assert checks["database"] == "ok" and checks["app_state"] == "ok" and checks["llm_config"] == "ok"
        assert checks["documents"] == "skipped"  # this test assistant has no document store


def test_ready_503_and_no_secret_when_build_fails(make_client):
    with make_client(fail=True, settings_kw={"fast_llm_model": "gpt-5-mini"}) as c:
        wait_until(lambda: c.get("/ready").json()["checks"]["assistant"].startswith("failed"))
        r = c.get("/ready")
        assert r.status_code == 503 and r.json()["status"] == "degraded"
        assert r.json()["checks"]["assistant"] == "failed: RuntimeError" and "secret" not in r.text
        assert r.json()["checks"]["database"] == "skipped"


def test_ready_reports_missing_llm_config(make_client):
    with make_client() as c:  # fast_llm_model is empty by default
        wait_until(lambda: c.get("/ready").json()["checks"]["assistant"] == "ok")
        r = c.get("/ready")
        assert r.status_code == 503 and r.json()["checks"]["llm_config"] == "missing"


def test_ready_answers(make_client):
    assert make_client().get("/ready").status_code in (200, 503)


def test_chat_after_failed_warm_start_retries_build(tmp_path):
    calls = {"n": 0}
    eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE oil_sale (org_id INTEGER, sale REAL)"))
        conn.execute(text("INSERT INTO oil_sale VALUES (23, 100.0)"))
    settings = Settings(_env_file=None, trace_enabled=False)

    def factory():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("first build fails")
        return Assistant(model=ScriptedChatModel(responses=scripted()), kb=load_knowledge_base(), engine=eng, store=None,
                         settings=settings,
                         checkpointer=SqliteSaver(sqlite3.connect(str(tmp_path / "r.sqlite"), check_same_thread=False)))

    with TestClient(create_app(factory, settings=settings, store=ExchangeStore(tmp_path / "r-state.sqlite"))) as c:
        wait_until(lambda: c.get("/ready").json()["checks"]["assistant"].startswith("failed"))
        assert c.post("/chat/sync", json=BODY).status_code == 200
        assert c.get("/ready").json()["checks"]["assistant"] == "ok"


def test_readme_documents_every_route(make_client):
    from pathlib import Path
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    routes = {r.path for r in make_client().app.routes if getattr(r, "include_in_schema", False)}
    assert routes and sorted(p for p in routes if p not in readme) == []


# ---- Phase 7 final-review fixes ----------------------------------------------------------------

def _app_with(tmp_path, model, factory_gate=None):
    eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE oil_sale (org_id INTEGER, sale REAL)"))
        conn.execute(text("INSERT INTO oil_sale VALUES (23, 100.0)"))
    settings = Settings(_env_file=None, trace_enabled=False)

    def factory():
        if factory_gate is not None:
            factory_gate.wait(10)
        return Assistant(model=model, kb=load_knowledge_base(), engine=eng, store=None, settings=settings,
                         checkpointer=SqliteSaver(sqlite3.connect(str(tmp_path / "x.sqlite"), check_same_thread=False)))
    store = ExchangeStore(tmp_path / "x-state.sqlite")
    return create_app(factory, settings=settings, store=store), store


def test_disconnect_mid_question_is_recorded_cancelled(tmp_path):
    import asyncio
    import json

    # call 0 runs SQL; the client leaves during the slow call 1 (another SQL step); the agent stops before call 2.
    # Both finished calls' tokens are known; the answer (call 2) is never produced.
    steps = scripted()
    second = AIMessage(content="", tool_calls=[{"name": "run_sql", "args": {"sql": SQL, "purpose": "again"}, "id": "c1b"}],
                       usage_metadata=USAGE)
    model = ScriptedChatModel(responses=[steps[0], second, steps[1]], delays={1: 1.0})
    app, store = _app_with(tmp_path, model)

    async def drive():
        pending = [{"type": "http.request", "body": json.dumps(BODY).encode(), "more_body": False}]
        progressed = asyncio.Event()

        async def receive():
            if pending:
                return pending.pop(0)
            await progressed.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and b"event: tool" in message.get("body", b""):
                progressed.set()

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": "/chat", "raw_path": b"/chat", "root_path": "", "query_string": b"", "server": ("t", 80),
                 "client": ("c", 1), "headers": [(b"content-type", b"application/json")]}
        await app(scope, receive, send)

    asyncio.run(drive())
    wait_until(lambda: store.conversation("u1/c1") != [])
    e = store.conversation("u1/c1")[0]
    assert e.outcome == "cancelled" and e.reply is None
    # the disconnect lands before or during the slow call 1 (timing); either way the answer call never runs and
    # every finished call's tokens are recorded
    n = len(model.calls)
    assert n in (1, 2) and e.usage_by_tier["fast"] == {"input_tokens": 100 * n, "output_tokens": 10 * n}


def test_ready_and_usage_do_not_wait_for_a_slow_build(tmp_path):
    import threading
    import time

    gate = threading.Event()
    app, _ = _app_with(tmp_path, ScriptedChatModel(responses=scripted()), factory_gate=gate)
    try:
        with TestClient(app) as c:  # warm start begins and blocks on the gate
            time.sleep(0.1)
            t0 = time.monotonic()
            r = c.get("/ready")
            assert time.monotonic() - t0 < 1.0 and r.json()["checks"]["assistant"] == "starting"
            t0 = time.monotonic()
            assert c.get("/usage").status_code == 200 and time.monotonic() - t0 < 1.0
            gate.set()
    finally:
        gate.set()


def test_readme_docker_explains_data_ownership():
    from pathlib import Path
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    assert "chown -R 1000:1000 ./data" in readme


def test_openapi_shows_chat_as_a_server_sent_event_stream(make_client):
    op = make_client().get("/openapi.json").json()["paths"]["/chat"]["post"]
    assert list(op["responses"]["200"]["content"]) == ["text/event-stream"]
    assert "stream" in op["summary"].lower() and "final_answer" in op["description"]
