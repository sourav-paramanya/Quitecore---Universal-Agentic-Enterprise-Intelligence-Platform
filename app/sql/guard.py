"""Static check that SQL is a single read-only SELECT over known tables."""

import sqlglot
from sqlglot import exp

_WRITE_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Command,
)

# Functions that read server files, signal or terminate other sessions, change settings, sleep, or reach other
# databases. A read-only transaction does not stop them, and the configured login may be a superuser.
_DENIED_FUNCTION_PREFIXES = (
    "pg_read_", "pg_ls_", "pg_stat_file", "pg_terminate_backend", "pg_cancel_backend", "pg_reload_conf",
    "pg_rotate_logfile", "pg_promote", "pg_file_", "pg_logdir_ls", "pg_sleep", "pg_advisory", "pg_try_advisory",
    "set_config", "lo_", "dblink", "query_to_xml", "pg_switch_wal", "pg_create_", "pg_drop_", "pg_replication_",
)


def _function_names(stmt: exp.Expression) -> list[str]:
    names = []
    for node in stmt.find_all(exp.Func):
        names.append((node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower())
    return names


def _parse_problem(sql: str, err: sqlglot.errors.ParseError) -> str:
    """One line naming the token and quoting its line (callers keep only the first line of an error)."""
    first = (err.errors or [{}])[0]
    line, token = first.get("line"), (first.get("highlight") or "").strip()
    lines = sql.splitlines()
    if not line or not 1 <= line <= len(lines):
        return "SQL does not parse: " + str(err).splitlines()[0]
    near = f" near '{token}'" if token else ""
    return (f"SQL does not parse: {first.get('description', 'syntax error')}{near} at line {line}: "
            f"{lines[line - 1].strip()}")


def select_sql_problem(sql: str, known_tables: frozenset[str] | None = None) -> str | None:
    """Return why `sql` is not a single read-only SELECT over known tables, or None if it is."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as err:
        return _parse_problem(sql, err)
    if len(statements) != 1:
        return f"expected exactly one statement, found {len(statements)}"
    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.SetOperation)):
        return f"only SELECT is allowed, found {type(stmt).__name__}"
    for node in stmt.walk():
        if isinstance(node, _WRITE_NODES):
            return f"write operation {type(node).__name__} is not allowed"
    for name in _function_names(stmt):
        if name.startswith(_DENIED_FUNCTION_PREFIXES):
            return f"function {name} is not allowed"
    if known_tables is not None:
        cte_names = {cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE)}
        known = {t.lower() for t in known_tables}
        unknown = sorted(
            {t.name.lower() for t in stmt.find_all(exp.Table)} - cte_names - known
        )
        if unknown:
            return f"unknown tables: {', '.join(unknown)}"
    return None
