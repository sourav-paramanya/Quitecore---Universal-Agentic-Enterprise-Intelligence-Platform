import pytest
import sqlalchemy
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.sql.executor import QueryResult, SqlRejected, make_readonly_engine, run_select

KNOWN = frozenset({"oil_sale"})


@pytest.fixture
def sqlite_engine():
    eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE oil_sale (org_id INTEGER, sale REAL)"))
        conn.execute(text("INSERT INTO oil_sale VALUES (25, 10.0), (25, 20.0), (1, 5.0)"))
    return eng


def run(engine, sql, **kw):
    return run_select(engine, sql, known_tables=kw.get("known", KNOWN), timeout_s=5, max_rows=kw.get("max_rows", 100))


def test_run_select_returns_columns_rows(sqlite_engine):
    r = run(sqlite_engine, "SELECT org_id, SUM(sale) AS total FROM oil_sale GROUP BY org_id ORDER BY org_id")
    assert isinstance(r, QueryResult)
    assert r.columns == ["org_id", "total"]
    assert r.rows == [(1, 5.0), (25, 30.0)]
    assert r.row_count == 2 and not r.truncated


def test_run_select_truncates_at_max_rows(sqlite_engine):
    r = run(sqlite_engine, "SELECT sale FROM oil_sale", max_rows=2)
    assert r.row_count == 2 and r.truncated


def test_run_select_rejects_non_select(sqlite_engine):
    with pytest.raises(SqlRejected):
        run(sqlite_engine, "DELETE FROM oil_sale")
    with sqlite_engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM oil_sale")).scalar() == 3


def test_run_select_rejects_unknown_table(sqlite_engine):
    with pytest.raises(SqlRejected, match="unknown tables"):
        run(sqlite_engine, "SELECT * FROM secret")


def test_evals_reexports_guard():
    from app.sql.guard import select_sql_problem as a
    from evals.validate import select_sql_problem as b

    assert a is b


@pytest.mark.db
@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE organization_info SET org_name = org_name WHERE false",
        "WITH d AS (DELETE FROM organization_info WHERE false RETURNING *) SELECT * FROM d",
    ],
)
def test_db_rejects_writes_through_readonly_engine(sql):
    uri = get_settings().sql_database_uri
    if not uri:
        pytest.skip("SQL_DATABASE_URI not set")
    engine = make_readonly_engine(uri)
    with engine.connect() as conn, pytest.raises(sqlalchemy.exc.DBAPIError, match="read-only"):
        conn.execute(text(sql))  # bypasses the parser on purpose: layer 1 alone must refuse


@pytest.mark.db
def test_run_select_on_postgres():
    uri = get_settings().sql_database_uri
    if not uri:
        pytest.skip("SQL_DATABASE_URI not set")
    r = run_select(make_readonly_engine(uri), "SELECT COUNT(*) FROM organization_info",
                   known_tables=frozenset({"organization_info"}), timeout_s=5, max_rows=10)
    assert r.rows[0][0] == 33


@pytest.mark.parametrize("sql", [
    "SELECT pg_read_file('postgresql.conf') FROM oil_sale",
    "SELECT pg_terminate_backend(1) FROM oil_sale",
    "SELECT set_config('x', 'y', false) FROM oil_sale",
    "SELECT pg_sleep(100) FROM oil_sale",
    "SELECT dblink_exec('x') FROM oil_sale",
    "SELECT lo_import('/etc/passwd') FROM oil_sale",
])
def test_privileged_functions_rejected(sqlite_engine, sql):
    with pytest.raises(SqlRejected, match="not allowed"):
        run(sqlite_engine, sql)
