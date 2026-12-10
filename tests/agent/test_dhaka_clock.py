"""The assistant's "today" is Bangladesh's date, whatever timezone the server runs in."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

from app.agent.graph import dhaka_today


def _at(utc: str):
    return datetime.fromisoformat(utc).replace(tzinfo=ZoneInfo("UTC"))


def test_late_utc_evening_is_already_the_next_day_in_dhaka(monkeypatch):
    import app.agent.graph as g

    class FrozenDatetime:
        now_utc = _at("2026-12-09T20:30:00")  # 02:30 on 10 Dec in Dhaka

        @classmethod
        def now(cls, tz=None):
            return cls.now_utc.astimezone(tz) if tz else cls.now_utc.replace(tzinfo=None)

    monkeypatch.setattr(g, "datetime", FrozenDatetime)
    assert dhaka_today() == date(2026, 12, 10)


def test_early_utc_morning_is_the_same_day_in_dhaka(monkeypatch):
    import app.agent.graph as g

    class FrozenDatetime:
        now_utc = _at("2026-12-10T05:00:00")  # 11:00 on 10 Dec in Dhaka

        @classmethod
        def now(cls, tz=None):
            return cls.now_utc.astimezone(tz) if tz else cls.now_utc.replace(tzinfo=None)

    monkeypatch.setattr(g, "datetime", FrozenDatetime)
    assert dhaka_today() == date(2026, 12, 10)


def test_assistant_defaults_to_dhaka_clock():
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver
    from sqlalchemy import create_engine

    from app.agent.graph import Assistant
    from app.core.config import Settings
    from app.knowledge.structured_kb import load_knowledge_base
    from app.llm.fake import ScriptedChatModel
    eng = create_engine("sqlite://")
    a = Assistant(model=ScriptedChatModel(responses=[]), kb=load_knowledge_base(), engine=eng, store=None,
                  settings=Settings(_env_file=None), checkpointer=SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False)))
    assert a.today is dhaka_today
