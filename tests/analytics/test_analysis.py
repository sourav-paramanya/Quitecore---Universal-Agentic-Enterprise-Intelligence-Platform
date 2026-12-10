import pytest

from app.analytics.analysis import AnalysisError, change, compare, contribution, outliers, summary_stats, trend

M = ["m", "v"]


def test_trend_hand_computed():
    r = trend(M, [("2026-01", 10.0), ("2026-02", 12.0), ("2026-03", 11.0), ("2026-04", 15.0)], "m", "v")
    s = r.summary
    assert (s["first"], s["last"], s["change"]) == (10, 15, 5)
    assert s["pct_change"] == pytest.approx(50.0) and s["slope"] == pytest.approx(1.4) and s["r2"] == pytest.approx(0.7)
    assert (s["up_steps"], s["down_steps"], s["direction"]) == (2, 1, "rising")
    assert r.columns == ["m", "v", "step_change"] and r.rows[1] == ("2026-02", 12.0, 2.0)


def test_trend_summary_names_the_first_and_last_x():
    s = trend(M, [("2026-03", 8.0), ("2026-01", 10.0), ("2026-02", 12.0)], "m", "v").summary
    assert (s["first_x"], s["last_x"]) == ("2026-01", "2026-03")


def test_trend_start_and_end_limit_the_window_inclusively():
    from datetime import date

    rows = [(date(2026, m, 1), float(v)) for m, v in [(3, 112.2), (4, 142.1), (5, 140.4), (6, 152.7), (9, 110.0), (10, 85.0)]]
    s = trend(M, rows, "m", "v", start="2026-04", end="2026-09").summary
    assert (s["first"], s["last"], s["points"]) == (142.1, 110.0, 4)
    assert (s["first_x"], s["last_x"]) == ("2026-04-01", "2026-09-01")
    assert s["pct_change"] == pytest.approx((110.0 - 142.1) / 142.1 * 100)


def test_trend_window_on_text_and_numeric_x():
    assert trend(M, [("2026-03-15", 1.0), ("2026-04-02", 2.0), ("2026-05-30", 3.0), ("2026-06-01", 4.0), ("2026-07-01", 9.0)],
                 "m", "v", start="2026-04", end="2026-06").summary["last"] == 4.0
    assert trend(M, [(1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0), (5, 9.0)], "m", "v", start=2, end="4").summary["first"] == 2.0


def test_trend_window_with_too_few_points_says_so():
    with pytest.raises(AnalysisError, match="at least 3 points"):
        trend(M, [("2026-01", 1.0), ("2026-02", 2.0), ("2026-03", 3.0)], "m", "v", start="2026-02")


def test_change_computes_after_minus_before_for_every_row_and_pair():
    cols = ["org", "apr_power", "sep_power", "apr_fert", "sep_fert"]
    rows = [("TGTDCL", 232.2, 224.8, 66.1, 75.5), ("PGCL", 112.6, 79.4, None, None)]
    r = change(cols, rows, before=["apr_power", "apr_fert"], after=["sep_power", "sep_fert"])
    assert r.columns == ["org", "apr_power", "sep_power", "change (apr_power→sep_power)", "pct_change (apr_power→sep_power)",
                         "apr_fert", "sep_fert", "change (apr_fert→sep_fert)", "pct_change (apr_fert→sep_fert)"]
    t = r.rows[0]
    assert t[3] == pytest.approx(-7.4) and t[4] == pytest.approx(-7.4 / 232.2 * 100)
    assert t[7] == pytest.approx(9.4)  # sign is always after - before
    assert r.rows[1][7] is None and r.rows[1][8] is None
    assert r.summary["direction"] == "after - before" and r.summary["rows"] == 2


def test_change_single_columns_where_and_zero_before():
    cols = ["org", "a", "b"]
    r = change(cols, [("X", 0.0, 5.0), ("Y", 10.0, 5.0)], before="a", after="b", where={"org": "X"})
    assert len(r.rows) == 1 and r.rows[0][3] == 5.0 and r.rows[0][4] is None
    assert "before is 0" in r.summary["pct_change_reason"]


def test_change_rejects_unpaired_columns():
    with pytest.raises(AnalysisError, match="pair"):
        change(["a", "b", "c"], [(1.0, 2.0, 3.0)], before=["a", "b"], after=["c"])


def test_trend_sorts_by_x():
    r = trend(M, [("2026-03", 11.0), ("2026-01", 10.0), ("2026-02", 12.0)], "m", "v")
    assert [row[0] for row in r.rows] == ["2026-01", "2026-02", "2026-03"]


def test_trend_needs_three_points():
    with pytest.raises(AnalysisError, match="at least 3 points, got 2"):
        trend(M, [("a", 1.0), ("b", 2.0)], "m", "v")


def test_trend_three_points_after_where_filter():
    rows = [("A", "1", 1.0), ("A", "2", 2.0), ("A", "3", 4.0), ("B", "1", 9.0)]
    r = trend(["g", "m", "v"], rows, "m", "v", where={"g": "A"})
    assert r.summary["last"] == 4 and len(r.rows) == 3
    with pytest.raises(AnalysisError):
        trend(["g", "m", "v"], rows, "m", "v", where={"g": "B"})


def test_trend_all_equal_r2_null_with_reason():
    s = trend(M, [("a", 5.0), ("b", 5.0), ("c", 5.0)], "m", "v").summary
    assert s["r2"] is None and s["r2_reason"] == "undefined: all values are equal"
    assert s["slope"] == 0 and s["direction"] == "flat"


def test_trend_first_zero_pct_change_null_with_reason():
    s = trend(M, [("a", 0.0), ("b", 5.0), ("c", 7.0)], "m", "v").summary
    assert s["pct_change"] is None and s["pct_change_reason"] == "undefined: first value is 0"
    assert s["direction"] == "rising"


C = ["g", "p", "v"]
CROWS = [("A", "2026-07", 100.0), ("A", "2026-08", 80.0), ("B", "2026-07", 50.0), ("B", "2026-08", 55.0), ("C", "2026-08", 10.0)]


def test_contribution_long_data():
    r = contribution(C, CROWS, "g", "p", "v", "2026-07", "2026-08")
    assert r.columns == ["g", "before", "after", "change", "share_pct", "missing"]
    assert [row[0] for row in r.rows] == ["A", "C", "B", "TOTAL"]
    a, c, b, total = r.rows
    assert a[3] == -20 and a[4] == pytest.approx(400.0)
    assert c[1] == 0 and c[5] == "before" and c[4] == pytest.approx(-200.0)
    assert b[4] == pytest.approx(-100.0) and total[1:5] == (150.0, 145.0, -5.0, 100.0)


def test_contribution_zero_total_change_returns_changes_with_null_share():
    rows = [("A", "1", 10.0), ("A", "2", 20.0), ("B", "1", 20.0), ("B", "2", 10.0)]
    r = contribution(C, rows, "g", "p", "v", "1", "2")
    assert {row[0]: row[3] for row in r.rows} == {"A": 10.0, "B": -10.0, "TOTAL": 0.0}
    assert all(row[4] is None for row in r.rows)
    assert r.summary["share_reason"] == "undefined: total change is 0"


def test_outliers_iqr():
    r = outliers(M, [("a", 10.0), ("b", 11.0), ("c", 12.0), ("d", 13.0), ("e", 50.0)], "v")
    assert [row[0] for row in r.rows] == ["e"] and r.rows[0][-1] == pytest.approx(17.0)
    assert (r.summary["lower"], r.summary["upper"], r.summary["count"]) == (8.0, 16.0, 1)


def test_outliers_zscore():
    rows = [(str(i), 10.0) for i in range(20)] + [("x", 100.0)]
    r = outliers(M, rows, "v", method="zscore")
    assert [row[0] for row in r.rows] == ["x"] and r.rows[0][-1] == pytest.approx(4.472, abs=1e-3)


def test_outliers_need_four_values():
    with pytest.raises(AnalysisError, match="at least 4 values, got 3"):
        outliers(M, [("a", 1.0), ("b", 2.0), ("c", 3.0)], "v")


def test_outliers_zscore_zero_std():
    r = outliers(M, [(str(i), 5.0) for i in range(5)], "v", method="zscore")
    assert r.rows == [] and r.summary["reason"] == "all values are equal"


def test_compare_with_missing_keys_and_zero_left():
    r = compare(["k", "v"], [("A", 100.0), ("B", 0.0), ("C", 30.0)], ["k", "v"], [("A", 110.0), ("B", 5.0), ("D", 7.0)], "k", "v")
    rows = {row[0]: row for row in r.rows}
    assert rows["A"][1:6] == (100.0, 110.0, 10.0, pytest.approx(10.0), None)
    assert rows["B"][4] is None and rows["B"][5] == "undefined: left value is 0"
    assert rows["C"][2] is None and rows["C"][3] is None and rows["C"][5] == "missing on right"
    assert rows["D"][1] is None and rows["D"][5] == "missing on left"


def test_compare_right_value_column():
    r = compare(["k", "a"], [("A", 1.0)], ["k", "b"], [("A", 3.0)], "k", "a", right_value="b")
    assert r.rows[0][3] == 2.0


def test_summary_stats():
    s = summary_stats(M, [("a", 1.0), ("b", 2.0), ("c", 3.0), ("d", 4.0), ("e", None)], "v").summary
    assert (s["count"], s["sum"], s["mean"], s["median"], s["min"], s["max"], s["dropped_nulls"]) == (4, 10.0, 2.5, 2.5, 1.0, 4.0, 1)
    assert s["std"] == pytest.approx(1.2910, abs=1e-4)


def test_non_numeric_and_missing_values():
    with pytest.raises(AnalysisError, match="column v has non-numeric value 'abc'"):
        summary_stats(M, [("a", 1.0), ("b", "abc")], "v")
    with pytest.raises(AnalysisError, match="no column"):
        summary_stats(M, [("a", 1.0)], "nope")
    assert summary_stats(M, [("a", 1.0), ("b", None), ("c", "2.5")], "v").summary["sum"] == 3.5


@pytest.mark.parametrize("call,kind", [
    (lambda: trend(M, [("a", 1.0), ("b", 2.0)], "m", "v"), "error"),
    (lambda: trend(M, [("a", 5.0), ("b", 5.0), ("c", 5.0)], "m", "v").summary["r2"], "null"),
    (lambda: trend(M, [("a", 0.0), ("b", 5.0), ("c", 7.0)], "m", "v").summary["pct_change"], "null"),
    (lambda: outliers(M, [("a", 1.0), ("b", 2.0), ("c", 3.0)], "v"), "error"),
    (lambda: contribution(C, [("A", "1", 1.0), ("A", "2", 1.0)], "g", "p", "v", "1", "2").rows[0][4], "null"),
    (lambda: compare(["k", "v"], [("A", 0.0)], ["k", "v"], [("A", 1.0)], "k", "v").rows[0][4], "null"),
])
def test_error_vs_null_rule_is_consistent(call, kind):
    if kind == "error":
        with pytest.raises(AnalysisError):
            call()
    else:
        assert call() is None


# ---- final-review fixes ----

def test_trend_sorts_numeric_x_numerically():
    rows = [(m, float(m * 10)) for m in range(1, 13)]
    s = trend(M, list(reversed(rows)), "m", "v").summary
    assert (s["first"], s["last"], s["direction"]) == (10, 120, "rising")


def test_trend_sorts_unpadded_month_labels_naturally():
    rows = [("2026-10", 25.0), ("2026-8", 10.0), ("2026-11", 30.0), ("2026-9", 20.0)]
    s = trend(M, rows, "m", "v").summary
    assert (s["first"], s["last"], s["direction"]) == (10, 30, "rising")


def test_trend_sorts_dates_and_rejects_mixed_types():
    from datetime import date

    s = trend(M, [(date(2026, 10, 1), 3.0), (date(2026, 8, 1), 1.0), (date(2026, 9, 1), 2.0)], "m", "v").summary
    assert (s["first"], s["last"]) == (1, 3)
    with pytest.raises(AnalysisError, match="mixed types"):
        trend(M, [(1, 1.0), ("2", 2.0), (3, 3.0)], "m", "v")


def test_trend_rejects_repeated_x():
    rows = [("a", "2026-01", 1.0), ("b", "2026-01", 100.0), ("a", "2026-02", 2.0), ("b", "2026-02", 50.0),
            ("a", "2026-03", 3.0), ("b", "2026-03", 3.0)]
    with pytest.raises(AnalysisError, match="repeat"):
        trend(["g", "m", "v"], rows, "m", "v")
    assert trend(["g", "m", "v"], rows, "m", "v", where={"g": "a"}).summary["direction"] == "rising"


def test_compare_rejects_duplicate_keys_and_matches_numeric_keys():
    with pytest.raises(AnalysisError, match="duplicate key"):
        compare(["k", "v"], [("a", 1.0), ("a", 2.0)], ["k", "v"], [("a", 10.0)], "k", "v")
    from decimal import Decimal

    r = compare(["k", "v"], [(1, 5.0)], ["k", "v"], [(Decimal("1.0"), 6.0)], "k", "v")
    assert len(r.rows) == 1 and r.rows[0][3] == 1.0
