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


def select_sql_problem(sql: str, known_tables: frozenset[str] | None = None) -> str | None:
    """Return why `sql` is not a single read-only SELECT over known tables, or None if it is."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as err:
        return f"SQL does not parse: {err}"
    if len(statements) != 1:
        return f"expected exactly one statement, found {len(statements)}"
    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.SetOperation)):
        return f"only SELECT is allowed, found {type(stmt).__name__}"
    for node in stmt.walk():
        if isinstance(node, _WRITE_NODES):
            return f"write operation {type(node).__name__} is not allowed"
    if known_tables is not None:
        cte_names = {cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE)}
        known = {t.lower() for t in known_tables}
        unknown = sorted(
            {t.name.lower() for t in stmt.find_all(exp.Table)} - cte_names - known
        )
        if unknown:
            return f"unknown tables: {', '.join(unknown)}"
    return None
