import json
from datetime import datetime

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from evals.dataset import load_dataset
from evals.materialize import materialize_golden, write_golden
from evals.schema import Dataset, EvalCase, GoldenEntry, sql_fingerprint


@pytest.fixture
def engine():
    eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE oil_sale (org_id INTEGER, sale REAL, label TEXT)"))
        conn.execute(text("INSERT INTO oil_sale VALUES (25, 10.0, 'a'), (25, 20.0, 'b'), (1, 5.0, 'c')"))
    return eng


def case(case_id: str, sql: str | None) -> EvalCase:
    return EvalCase.model_validate({
        "id": case_id, "question": f"q {case_id}", "language": "en", "category": "direct_sql",
        "as_of": "2026-12-01",
        "expected": {"route": "sql_analytics", "execution_mode": "single", "status": "supported",
                     "reference_sql": sql},
    })


def ds_of(*cases, golden=None) -> Dataset:
    return Dataset(directory=".", cases=list(cases), golden=golden or {})


def test_materializes_numbers_and_fingerprint(engine):
    sql = "SELECT SUM(sale) FROM oil_sale WHERE org_id = 25"
    golden, errors = materialize_golden(ds_of(case("a", sql)), engine, timeout_s=5)
    assert errors == []
    assert golden["a"].values == [30.0]
    assert golden["a"].row_count == 1
    assert golden["a"].sql_sha256 == sql_fingerprint(sql)


def test_non_numeric_cells_are_skipped_row_major(engine):
    sql = "SELECT label, org_id, sale FROM oil_sale WHERE org_id = 25 ORDER BY sale"
    golden, _ = materialize_golden(ds_of(case("a", sql)), engine, timeout_s=5)
    assert golden["a"].values == [25.0, 10.0, 25.0, 20.0]
    assert golden["a"].row_count == 2


def test_null_result_is_error(engine):
    golden, errors = materialize_golden(
        ds_of(case("a", "SELECT SUM(sale) FROM oil_sale WHERE org_id = 999")), engine, timeout_s=5)
    assert "a" not in golden
    assert len(errors) == 1 and "NULL" in errors[0]


def test_zero_rows_give_empty_values(engine):
    golden, errors = materialize_golden(
        ds_of(case("a", "SELECT sale FROM oil_sale WHERE org_id = 999")), engine, timeout_s=5)
    assert errors == []
    assert golden["a"].values == [] and golden["a"].row_count == 0


def test_non_select_is_rejected_not_executed(engine):
    golden, errors = materialize_golden(ds_of(case("a", "DELETE FROM oil_sale")), engine, timeout_s=5)
    assert "a" not in golden
    assert len(errors) == 1 and errors[0].startswith("a: ")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM oil_sale")).scalar() == 3


def test_db_error_is_reported_and_others_continue(engine):
    ds = ds_of(case("bad", "SELECT x FROM no_such_table"), case("good", "SELECT SUM(sale) FROM oil_sale"))
    golden, errors = materialize_golden(ds, engine, timeout_s=5)
    assert [e.split(":")[0] for e in errors] == ["bad"]
    assert golden["good"].values == [35.0]


def test_too_many_values_is_error(engine):
    golden, errors = materialize_golden(ds_of(case("a", "SELECT sale FROM oil_sale")), engine,
                                        timeout_s=5, max_values=2)
    assert "a" not in golden and errors and errors[0].startswith("a: ")


def test_only_stale_skips_fresh(engine):
    sql = "SELECT SUM(sale) FROM oil_sale"
    old = GoldenEntry(sql_sha256=sql_fingerprint(sql), values=[1.0], row_count=1,
                      materialized_at=datetime(2026, 1, 1))
    golden, _ = materialize_golden(ds_of(case("a", sql), golden={"a": old}), engine, timeout_s=5)
    assert golden["a"].values == [1.0]
    golden, _ = materialize_golden(ds_of(case("a", sql), golden={"a": old}), engine, timeout_s=5,
                                   only_stale=False)
    assert golden["a"].values == [35.0]


def test_cases_without_sql_are_skipped_and_existing_golden_kept(engine):
    keep = GoldenEntry(sql_sha256="x", values=[2.0], row_count=1, materialized_at=datetime(2026, 1, 1))
    golden, errors = materialize_golden(ds_of(case("a", None), golden={"z": keep}), engine, timeout_s=5)
    assert errors == [] and golden == {"z": keep}


def test_write_golden_roundtrip_keeps_bangla(tmp_path):
    entry = GoldenEntry(sql_sha256="abc", values=[1.5], row_count=1, materialized_at=datetime(2026, 12, 9))
    path = tmp_path / "golden.json"
    write_golden(path, {"পদ্মা-1": entry, "a-1": entry})
    raw = path.read_text(encoding="utf-8")
    assert "পদ্মা-1" in raw
    assert list(json.loads(raw)) == ["a-1", "পদ্মা-1"]


def test_write_then_load_marks_fresh(tmp_path, engine):
    sql = "SELECT SUM(sale) FROM oil_sale"
    c = case("a", sql)
    golden, _ = materialize_golden(ds_of(c), engine, timeout_s=5)
    (tmp_path / "c.yaml").write_text(
        "- " + json.dumps(c.model_dump(mode="json"), ensure_ascii=False) + "\n", encoding="utf-8")
    write_golden(tmp_path / "golden.json", golden)
    ds = load_dataset(tmp_path)
    assert ds.golden_status(ds.cases[0]) == "fresh"


def test_null_cell_is_error_not_silently_dropped(engine):
    sql = ("SELECT SUM(CASE WHEN org_id = 25 THEN sale END), SUM(CASE WHEN org_id = 999 THEN sale END) "
           "FROM oil_sale")
    golden, errors = materialize_golden(ds_of(case("a", sql)), engine, timeout_s=5)
    assert "a" not in golden
    assert len(errors) == 1 and "NULL" in errors[0]
