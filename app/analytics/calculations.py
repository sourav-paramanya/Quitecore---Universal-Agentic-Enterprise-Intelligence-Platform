"""Prebuilt calculations: the agent asks for them; the LLM never does arithmetic itself."""

from collections.abc import Callable
from typing import Any


def sum_values(values: list[float]) -> float:
    return float(sum(values))


def average(values: list[float]) -> float:
    if not values:
        raise ValueError("no values to average")
    return float(sum(values)) / len(values)


def difference(a: float, b: float) -> float:
    """b - a (change from a to b)."""
    return float(b) - float(a)


def percentage_change(old: float, new: float) -> float:
    if old == 0:
        raise ZeroDivisionError("old value is 0; percentage change is undefined")
    return (float(new) - float(old)) / float(old) * 100


def share(part: float, total: float) -> float:
    if total == 0:
        raise ZeroDivisionError("total is 0; share is undefined")
    return float(part) / float(total) * 100


def growth_rate(first: float, last: float, periods: int) -> float:
    """Compound growth per period, in percent."""
    if first <= 0 or periods <= 0:
        raise ValueError("growth rate needs a positive first value and at least one period")
    return ((float(last) / float(first)) ** (1 / periods) - 1) * 100


def rank(rows: list[dict[str, Any]], key: str, descending: bool = True) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda r: r[key], reverse=descending)
    return [{**r, "rank": i} for i, r in enumerate(ordered, start=1)]


CALCULATIONS: dict[str, Callable[..., Any]] = {
    "sum": sum_values,
    "average": average,
    "difference": difference,
    "percentage_change": percentage_change,
    "share": share,
    "growth_rate": growth_rate,
    "rank": rank,
}
