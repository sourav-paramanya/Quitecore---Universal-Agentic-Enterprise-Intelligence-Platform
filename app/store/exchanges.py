"""One record per question ("exchange"), in the app-state SQLite: the conversation history a UI can restore and the
token usage the /usage endpoint sums. Never in the operational database."""

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

import sqlalchemy
from pydantic import BaseModel, field_validator
from sqlalchemy import event, text

from app.core.config import Settings

TIERS = ("fast", "reasoning")
_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS exchanges (
        id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, created_at TEXT NOT NULL, question TEXT NOT NULL,
        outcome TEXT NOT NULL, status TEXT, route TEXT, execution_mode TEXT, language TEXT, reply_json TEXT,
        fast_input_tokens INTEGER NOT NULL DEFAULT 0, fast_output_tokens INTEGER NOT NULL DEFAULT 0,
        reasoning_input_tokens INTEGER NOT NULL DEFAULT 0, reasoning_output_tokens INTEGER NOT NULL DEFAULT 0,
        llm_calls INTEGER NOT NULL DEFAULT 0, latency_ms INTEGER NOT NULL DEFAULT 0)""",
    "CREATE INDEX IF NOT EXISTS ix_exchanges_conv ON exchanges (conversation_id, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_exchanges_created ON exchanges (created_at)",
]
_TOKEN_COLS = [f"{t}_{d}_tokens" for t in TIERS for d in ("input", "output")]


class Exchange(BaseModel):
    id: str
    conversation_id: str
    created_at: datetime
    question: str
    outcome: Literal["answered", "error", "cancelled"]
    status: str | None = None
    route: str | None = None
    execution_mode: str | None = None
    language: str | None = None
    reply: dict | None = None
    usage_by_tier: dict[str, dict[str, int]]
    llm_calls: int = 0
    latency_ms: int = 0

    @field_validator("id", "conversation_id")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v


class DayUsage(BaseModel):
    day: date
    questions: int
    answered: int
    error: int
    cancelled: int
    tokens: dict[str, dict[str, int]]


def _utc_text(at: datetime) -> str:
    return at.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _tokens(row) -> dict[str, dict[str, int]]:
    return {t: {"input_tokens": int(row[f"{t}_input_tokens"]), "output_tokens": int(row[f"{t}_output_tokens"])} for t in TIERS}


class ExchangeStore:
    def __init__(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = sqlalchemy.create_engine(f"sqlite:///{path.as_posix()}", connect_args={"check_same_thread": False})

        @event.listens_for(self.engine, "connect")
        def _pragmas(conn, _record) -> None:  # concurrent writers wait instead of failing with "database is locked"
            cur = conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=10000")
            cur.close()

        with self.engine.begin() as c:
            for stmt in _SCHEMA:
                c.execute(text(stmt))

    def record(self, ex: Exchange) -> None:
        """Raises on failure; callers decide (the API logs and carries on)."""
        u = ex.usage_by_tier
        row = {"id": ex.id, "conversation_id": ex.conversation_id, "created_at": _utc_text(ex.created_at),
               "question": ex.question, "outcome": ex.outcome, "status": ex.status, "route": ex.route,
               "execution_mode": ex.execution_mode, "language": ex.language,
               "reply_json": None if ex.reply is None else json.dumps(ex.reply, ensure_ascii=False, default=str),
               "llm_calls": ex.llm_calls, "latency_ms": ex.latency_ms,
               **{f"{t}_{d}_tokens": int(u.get(t, {}).get(f"{d}_tokens", 0)) for t in TIERS for d in ("input", "output")}}
        cols = ", ".join(row)
        with self.engine.begin() as c:
            c.execute(text(f"INSERT INTO exchanges ({cols}) VALUES ({', '.join(':' + k for k in row)})"), row)

    def conversation(self, conversation_id: str) -> list[Exchange]:
        with self.engine.connect() as c:
            rows = c.execute(text("SELECT * FROM exchanges WHERE conversation_id = :c ORDER BY created_at, rowid"),
                             {"c": conversation_id}).mappings().all()
        return [Exchange(id=r["id"], conversation_id=r["conversation_id"], created_at=datetime.fromisoformat(r["created_at"]),
                         question=r["question"], outcome=r["outcome"], status=r["status"], route=r["route"],
                         execution_mode=r["execution_mode"], language=r["language"],
                         reply=None if r["reply_json"] is None else json.loads(r["reply_json"]),
                         usage_by_tier=_tokens(r), llm_calls=r["llm_calls"], latency_ms=r["latency_ms"]) for r in rows]

    def usage(self, start: date, end: date) -> list[DayUsage]:
        """Per UTC day, start and end inclusive; days without questions are omitted."""
        sums = ", ".join(f"SUM({col}) AS {col}" for col in _TOKEN_COLS)
        sql = (f"SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS questions, "
               f"SUM(outcome = 'answered') AS answered, SUM(outcome = 'error') AS error, "
               f"SUM(outcome = 'cancelled') AS cancelled, {sums} FROM exchanges "
               f"WHERE substr(created_at, 1, 10) BETWEEN :s AND :e GROUP BY day ORDER BY day")
        with self.engine.connect() as c:
            rows = c.execute(text(sql), {"s": start.isoformat(), "e": end.isoformat()}).mappings().all()
        return [DayUsage(day=date.fromisoformat(r["day"]), questions=r["questions"], answered=r["answered"],
                         error=r["error"], cancelled=r["cancelled"], tokens=_tokens(r)) for r in rows]

    def ping(self) -> None:
        with self.engine.connect() as c:
            c.execute(text("SELECT COUNT(*) FROM exchanges WHERE 0")).all()


def price(tokens: dict[str, dict[str, int]], settings: Settings) -> tuple[float | None, str | None]:
    """Cost of the tokens, or (None, note) when a tier that has tokens lacks a price. A missing price is never 0."""
    total, missing = 0.0, []
    for t in TIERS:
        used = tokens.get(t, {})
        if not (used.get("input_tokens") or used.get("output_tokens")):
            continue
        for d in ("in", "out"):
            p = getattr(settings, f"{t}_price_{d}_per_1m")
            if p is None:
                missing.append(f"{t}_price_{d}_per_1m".upper())
            else:
                total += used.get(f"{'input' if d == 'in' else 'output'}_tokens", 0) * p / 1_000_000
    if missing:
        return None, "price not set: " + ", ".join(missing)
    return round(total, 6), None
