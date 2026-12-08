"""Compute golden expected numbers by running each case's reference SQL read-only."""

import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import sqlalchemy
from sqlalchemy import text

from evals.schema import Dataset, GoldenEntry, sql_fingerprint
from evals.validate import select_sql_problem


def _numbers(rows: list[tuple]) -> list[float]:
    return [
        float(cell)
        for row in rows
        for cell in row
        if isinstance(cell, (int, float, Decimal)) and not isinstance(cell, bool)
    ]


def _run_read_only(engine: sqlalchemy.Engine, sql: str, timeout_s: int) -> list[tuple]:
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            if engine.dialect.name == "postgresql":
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text(f"SET LOCAL statement_timeout = {int(timeout_s * 1000)}"))
            return [tuple(r) for r in conn.execute(text(sql)).fetchall()]
        finally:
            trans.rollback()


def materialize_golden(
    ds: Dataset,
    engine: sqlalchemy.Engine,
    *,
    timeout_s: int,
    only_stale: bool = True,
    max_values: int = 50,
) -> tuple[dict[str, GoldenEntry], list[str]]:
    golden = dict(ds.golden)
    errors: list[str] = []
    for case in ds.cases:
        sql = case.expected.reference_sql
        if sql is None or (only_stale and ds.golden_status(case) == "fresh"):
            continue
        problem = select_sql_problem(sql)
        if problem:
            errors.append(f"{case.id}: {problem}")
            continue
        try:
            rows = _run_read_only(engine, sql, timeout_s)
        except sqlalchemy.exc.SQLAlchemyError as err:
            errors.append(f"{case.id}: {type(err).__name__}: {str(err).splitlines()[0]}")
            continue
        if any(cell is None for row in rows for cell in row):
            errors.append(f"{case.id}: NULL in the result; no data is not a zero answer")
            continue
        values = _numbers(rows)
        if len(values) > max_values:
            errors.append(f"{case.id}: {len(values)} numbers returned (max {max_values}); aggregate the query")
            continue
        golden[case.id] = GoldenEntry(
            sql_sha256=sql_fingerprint(sql), values=values, row_count=len(rows), materialized_at=datetime.now()
        )
    return golden, errors


def write_golden(path: Path, golden: dict[str, GoldenEntry]) -> None:
    data = {k: golden[k].model_dump(mode="json") for k in sorted(golden)}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
