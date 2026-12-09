import sqlite3
from datetime import date

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from app.agent.graph import Assistant
from app.core.config import Settings
from app.knowledge.structured_kb import load_knowledge_base
from app.llm.fake import ScriptedChatModel
from app.rag.embeddings import HashEmbedder
from app.rag.store import DocumentStore

KB = load_knowledge_base()
AS_OF = date(2026, 10, 12)


@pytest.fixture
def engine():
    eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with eng.begin() as c:
        c.execute(text("CREATE TABLE oil_sale (org_id INTEGER, sale REAL, report_date DATE)"))
        c.execute(text("INSERT INTO oil_sale VALUES (23, 100.0, '2026-10-11'), (24, 50.0, '2026-10-11')"))
    return eng


def tc(name, args, i):
    return {"name": name, "args": args, "id": f"call_{i}"}


def ai(*calls, content="", usage=(100, 10)):
    return AIMessage(content=content, tool_calls=list(calls),
                     usage_metadata={"input_tokens": usage[0], "output_tokens": usage[1], "total_tokens": sum(usage)})


def submit(i, text_, refs=("q1",), status="supported", blocks=(), **kw):
    ans = {"route": "sql_analytics", "execution_mode": "single", "status": status, "language": "en",
           "entities": [{"type": "organization", "id": 23}], "answer_text": text_, "blocks": list(blocks),
           "evidence_refs": list(refs)}
    ans.update(kw)
    return tc("submit_answer", {"answer": ans}, i)


SQL_23 = "SELECT SUM(sale) AS total FROM oil_sale WHERE org_id = 23"


@pytest.fixture
def make_assistant(engine, tmp_path):
    def _make(responses, db_path=None, reasoning=None, **settings_kw):
        settings = Settings(_env_file=None, **settings_kw)
        model = ScriptedChatModel(responses=list(responses))
        reasoning_model = ScriptedChatModel(responses=list(reasoning)) if reasoning is not None else None
        saver = SqliteSaver(sqlite3.connect(str(db_path or tmp_path / "state.sqlite"), check_same_thread=False))
        store = DocumentStore(tmp_path / "chroma", "docs", HashEmbedder())
        return Assistant(model=model, kb=KB, engine=engine, store=store, settings=settings, checkpointer=saver,
                         reasoning_model=reasoning_model, today=lambda: AS_OF), model
    return _make
