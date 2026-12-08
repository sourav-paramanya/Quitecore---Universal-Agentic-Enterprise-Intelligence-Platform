import pytest

from app.analytics.calculations import (
    CALCULATIONS, average, difference, growth_rate, percentage_change, rank, share, sum_values,
)


def test_basic_operations():
    assert sum_values([1, 2, 3.5]) == 6.5
    assert average([2, 4]) == 3
    assert difference(10, 4) == -6


def test_percentage_change_and_share():
    assert percentage_change(160238, 282273) == pytest.approx(76.1586, abs=1e-3)
    assert share(8698, 660983) == pytest.approx(1.316, abs=1e-3)


def test_percentage_change_from_zero_raises():
    with pytest.raises(ZeroDivisionError, match="old value is 0"):
        percentage_change(0, 5)


def test_growth_rate():
    assert growth_rate(100, 121, 2) == pytest.approx(10.0)


def test_rank_orders_and_numbers():
    rows = [{"n": "a", "v": 1}, {"n": "b", "v": 3}, {"n": "c", "v": 2}]
    assert [(r["n"], r["rank"]) for r in rank(rows, "v")] == [("b", 1), ("c", 2), ("a", 3)]


def test_registry():
    assert set(CALCULATIONS) == {"sum", "average", "difference", "percentage_change", "share", "growth_rate", "rank"}
