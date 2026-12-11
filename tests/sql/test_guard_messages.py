"""A SQL the parser rejects gets a one-line message that shows where it broke, so the model can fix it."""

from app.sql.guard import select_sql_problem

# demo-user4 sent this alias four times; the message only said "Line 6, Col: 57."
BROKEN = """SELECT
  gp.well_id,
  gw.well_name,
  gp.gas_field_id,
  gf.field_name,
  AVG(gp.daily_production) AS avg_daily_production_mm cfd,
  COUNT(*) AS reported_days
FROM gas_production gp
GROUP BY 1, 2, 3, 4"""


def test_parse_error_names_the_token_and_its_line_on_one_line():
    msg = select_sql_problem(BROKEN)
    first = msg.splitlines()[0]  # the tool keeps only the first line
    assert first.startswith("SQL does not parse")
    assert "line 6" in first and "'cfd'" in first
    assert "AVG(gp.daily_production) AS avg_daily_production_mm cfd," in first
    assert "\x1b" not in msg  # no terminal colour codes


def test_valid_select_still_passes():
    assert select_sql_problem("SELECT 1") is None
