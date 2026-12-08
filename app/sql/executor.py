"""Run read-only SELECTs against the operational database.

Read-only is enforced in three layers (no DB role is used):
1. the PostgreSQL connection starts with default_transaction_read_only=on;
2. each query runs in SET TRANSACTION READ ONLY with a statement timeout and is always rolled back;
3. select_sql_problem allows only one SELECT over known tables with no nested write.
"""

from typing import Any

import sqlalchemy
from pydantic import BaseModel, ConfigDict
from sqlalchemy import create_engine, text

from app.sql.guard import select_sql_problem


class SqlRejected(Exception):
    """The SQL failed the static read-only check and was not executed."""


class QueryResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    columns: list[str]
    rows: list[tuple[Any, ...]]
    row_count: int
    truncated: bool


def make_readonly_engine(uri: str) -> sqlalchemy.Engine:
    if uri.startswith("postgresql"):
        return create_engine(uri, connect_args={"options": "-c default_transaction_read_only=on"}, pool_pre_ping=True)
    return create_engine(uri)


def run_select(
    engine: sqlalchemy.Engine,
    sql: str,
    *,
    known_tables: frozenset[str] | None,
    timeout_s: int,
    max_rows: int,
) -> QueryResult:
    problem = select_sql_problem(sql, known_tables)
    if problem:
        raise SqlRejected(problem)
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            if engine.dialect.name == "postgresql":
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text(f"SET LOCAL statement_timeout = {int(timeout_s * 1000)}"))
            cursor = conn.execute(text(sql))
            columns = list(cursor.keys())
            fetched = cursor.fetchmany(max_rows + 1)
        finally:
            trans.rollback()
    truncated = len(fetched) > max_rows
    rows = [tuple(r) for r in fetched[:max_rows]]
    return QueryResult(columns=columns, rows=rows, row_count=len(rows), truncated=truncated)
