"""Data coverage: the latest date each table has data for, so a question about a later period is answered "not
found" at once instead of after many queries. Read-only (the guarded executor); any failure just means no hint."""

import logging
from datetime import date, datetime

import sqlalchemy

from app.knowledge.structured_kb import KnowledgeBase
from app.sql.executor import run_select

log = logging.getLogger("quitecore.coverage")
_DATE_TYPES = ("DATE", "TIMESTAMP", "DATETIME")


def date_column(kb: KnowledgeBase, table: str) -> str | None:
    """The table's first date-typed column in the schema (e.g. report_date), or None."""
    columns = kb.schema["tables"].get(table, {}).get("columns", {})
    return next((name for name, c in columns.items() if str(c.get("type", "")).upper().startswith(_DATE_TYPES)), None)


def latest_dates(engine: sqlalchemy.Engine, kb: KnowledgeBase, tables: list[str], *, timeout_s: int = 5) -> dict[str, date]:
    out: dict[str, date] = {}
    for table in dict.fromkeys(tables):
        col = date_column(kb, table)
        if col is None:
            continue
        try:
            res = run_select(engine, f"SELECT MAX({col}) AS latest FROM {table}", known_tables=kb.table_names(),
                             timeout_s=timeout_s, max_rows=1)
        except Exception as err:  # no hint is better than a failed question
            log.info("coverage skipped", extra={"fields": {"table": table, "error": type(err).__name__}})
            continue
        value = res.rows[0][0] if res.rows else None
        if isinstance(value, datetime):
            value = value.date()
        elif isinstance(value, str):
            try:
                value = date.fromisoformat(value[:10])
            except ValueError:
                value = None
        if isinstance(value, date):
            out[table] = value
    return out


def render_coverage(latest: dict[str, date]) -> str:
    if not latest:
        return ""
    return "Data coverage (latest date with data):\n" + "\n".join(f"- {t}: up to {d.isoformat()}" for t, d in latest.items())
