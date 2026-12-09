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

KEY = "test-key"
SQL = "SELECT SUM(sale) AS total FROM oil_sale WHERE org_id = 23"


def scripted():
    return [
        AIMessage(content="", tool_calls=[{"name": "run_sql", "args": {"sql": SQL, "purpose": "Padma"}, "id": "c1"}]),
        AIMessage(content="", tool_calls=[{"name": "submit_answer", "id": "c2", "args": {"answer": {
            "route": "sql_analytics", "execution_mode": "single", "status": "supported", "language": "en",
            "answer_text": "Padma sold 100 MT.", "evidence_refs": ["q1"]}}}]),
    ]


@pytest.fixture
def make_client(tmp_path):
    def _make(responses=None, key=KEY, fail=False):
        eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        with eng.begin() as c:
            c.execute(text("CREATE TABLE oil_sale (org_id INTEGER, sale REAL)"))
            c.execute(text("INSERT INTO oil_sale VALUES (23, 100.0)"))
        settings = Settings(_env_file=None, app_api_key=key)

        def factory():
            if fail:
                raise RuntimeError("boom secret detail")
            return Assistant(model=ScriptedChatModel(responses=responses if responses is not None else scripted()),
                             kb=load_knowledge_base(), engine=eng, store=None, settings=settings,
                             checkpointer=SqliteSaver(sqlite3.connect(str(tmp_path / "s.sqlite"), check_same_thread=False)))
        return TestClient(create_app(factory, settings=settings))
    return _make


BODY = {"conversation_id": "c1", "message": "How much did Padma sell?"}


def test_health_open(make_client):
    assert make_client().get("/health").json() == {"status": "ok"}


def test_missing_or_wrong_key_401(make_client):
    c = make_client()
    assert c.post("/chat/sync", json=BODY).status_code == 401
    assert c.post("/chat/sync", json=BODY, headers={"X-API-Key": "nope"}).status_code == 401


def test_unconfigured_key_503(make_client):
    r = make_client(key=None).post("/chat/sync", json=BODY, headers={"X-API-Key": "x"})
    assert r.status_code == 503 and r.json()["detail"] == "APP_API_KEY is not configured"


def test_sync_returns_final_answer(make_client):
    r = make_client().post("/chat/sync", json=BODY, headers={"X-API-Key": KEY})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"]["answer_text"] == "Padma sold 100 MT." and "latency_ms" in body and "usage" in body


def _events(raw: str) -> list[str]:
    return [line.split(":", 1)[1].strip() for line in raw.splitlines() if line.startswith("event:")]


def test_sse_stream_event_order(make_client):
    with make_client().stream("POST", "/chat", json=BODY, headers={"X-API-Key": KEY}) as r:
        raw = "".join(r.iter_text())
    ev = _events(raw)
    assert ev[0] == "progress" and "tool" in ev and ev[-1] == "final_answer"


def test_assistant_error_becomes_error_event_without_traceback(make_client):
    with make_client(fail=True).stream("POST", "/chat", json=BODY, headers={"X-API-Key": KEY}) as r:
        raw = "".join(r.iter_text())
    assert _events(raw) == ["error"]
    assert "Traceback" not in raw and "boom secret detail" not in raw


def test_request_validation_422(make_client):
    r = make_client().post("/chat/sync", json={"conversation_id": "", "message": "x"}, headers={"X-API-Key": KEY})
    assert r.status_code == 422


def test_api_returns_calculations(make_client):
    body = make_client().post("/chat/sync", json=BODY, headers={"X-API-Key": KEY}).json()
    assert body["calculations"] == []


def test_demo_page_served_without_key(make_client):
    r = make_client().get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "<title>" in r.text and "/chat" in r.text and "X-API-Key" in r.text


def test_sync_payload_has_block_data(make_client):
    assert make_client().post("/chat/sync", json=BODY, headers={"X-API-Key": KEY}).json()["block_data"] == {}
