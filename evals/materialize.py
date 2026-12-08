"""Compute golden expected numbers by running each case's reference SQL read-only."""

import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import sqlalchemy

from app.sql.executor import SqlRejected, run_select
from evals.schema import Dataset, GoldenEntry, sql_fingerprint


def _numbers(rows: list[tuple]) -> list[float]:
    return [
        float(cell)
        for row in rows
        for cell in row
        if isinstance(cell, (int, float, Decimal)) and not isinstance(cell, bool)
    ]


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
        try:
            result = run_select(engine, sql, known_tables=None, timeout_s=timeout_s, max_rows=max_values)
        except SqlRejected as err:
            errors.append(f"{case.id}: {err}")
            continue
        except sqlalchemy.exc.SQLAlchemyError as err:
            errors.append(f"{case.id}: {type(err).__name__}: {str(err).splitlines()[0]}")
            continue
        if result.truncated:
            errors.append(f"{case.id}: more than {max_values} rows returned; aggregate the query")
            continue
        rows = result.rows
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
