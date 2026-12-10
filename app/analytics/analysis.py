"""Deterministic analysis of result tables (long format: one row per group/period/value).

Rule for undefined results, applied the same way everywhere (Phase 4 spec §3.2):
- AnalysisError when the operation as a whole cannot give a meaningful result;
- None plus a `*_reason` / `reason` when the result is valid but one value inside it is undefined.
"""

import math
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pandas as pd
from pydantic import BaseModel


class AnalysisError(Exception):
    """The analysis cannot give a meaningful result for this input."""


class AnalysisResult(BaseModel):
    columns: list[str]
    rows: list[tuple]
    summary: dict[str, Any]


def _col(columns: list[str], name: str) -> int:
    if name not in columns:
        raise AnalysisError(f"no column {name!r}; columns are {columns}")
    return columns.index(name)


def _num(value: Any, column: str) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        raise AnalysisError(f"column {column} has non-numeric value {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        raise AnalysisError(f"column {column} has non-numeric value {value!r}") from None


def filter_rows(columns: list[str], rows: list[tuple], where: dict | None) -> list[tuple]:
    if not where:
        return list(rows)
    idx = {k: _col(columns, k) for k in where}
    return [r for r in rows if all(str(r[i]) == str(where[k]) for k, i in idx.items())]


def _values(columns: list[str], rows: list[tuple], column: str) -> tuple[list[tuple[tuple, float]], int]:
    i = _col(columns, column)
    kept, dropped = [], 0
    for r in rows:
        v = _num(r[i], column)
        if v is None:
            dropped += 1
        else:
            kept.append((r, v))
    return kept, dropped


def _order_key(values: list[Any]):
    """How to order x: numbers numerically, dates chronologically, text naturally ("2026-9" < "2026-10")."""
    def is_num(v):
        return isinstance(v, (int, float, Decimal)) and not isinstance(v, bool)
    if all(is_num(v) for v in values):
        return lambda v: float(v)
    if all(isinstance(v, (date, datetime)) for v in values):
        return lambda v: v
    if all(isinstance(v, str) for v in values):
        return lambda v: tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in re.findall(r"\d+|\D+", v))
    raise AnalysisError("x has mixed types (numbers, dates and text); cast it to one type in SQL")


def _x_text(v: Any) -> str:
    return v.isoformat() if isinstance(v, (date, datetime)) else str(v)


def _natural(s: str) -> tuple:
    return tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in re.findall(r"\d+|\D+", s))


def _in_window(v: Any, start: Any, end: Any) -> bool:
    """Inclusive window on x. Numbers compare as numbers; dates and text by prefix ("2026-09" holds 2026-09-30)."""
    def side(bound: Any, sign: int) -> bool:
        if bound is None:
            return True
        if isinstance(v, (int, float, Decimal)) and not isinstance(v, bool):
            a, b = float(v), _num(bound, "start/end")
        else:
            b_text = _x_text(bound)
            a, b = _natural(_x_text(v)[:len(b_text)]), _natural(b_text)
        return a >= b if sign > 0 else a <= b
    return side(start, 1) and side(end, -1)


def trend(columns: list[str], rows: list[tuple], x: str, y: str, where: dict | None = None,
          start: Any = None, end: Any = None) -> AnalysisResult:
    """Trend of y over ordered x; start / end (inclusive) keep only that window, so the change is over the window."""
    xi = _col(columns, x)
    pairs, dropped = _values(columns, filter_rows(columns, rows, where), y)
    if start is not None or end is not None:
        pairs = [p for p in pairs if _in_window(p[0][xi], start, end)]
    if len(pairs) < 3:
        window = f" between {start} and {end}" if start is not None or end is not None else ""
        raise AnalysisError(f"trend needs at least 3 points{window}, got {len(pairs)}")
    xs = [p[0][xi] for p in pairs]
    repeated = sorted({str(x) for x in xs if xs.count(x) > 1})
    if repeated:
        raise AnalysisError(f"x values repeat ({', '.join(repeated[:3])}); the table holds several series — use where to pick one")
    key = _order_key(xs)
    pairs.sort(key=lambda p: key(p[0][xi]))
    ys = [v for _, v in pairs]
    n = len(ys)
    steps = list(range(n))
    mean_x, mean_y = sum(steps) / n, sum(ys) / n
    sxx = sum((s - mean_x) ** 2 for s in steps)
    slope = sum((s - mean_x) * (v - mean_y) for s, v in zip(steps, ys)) / sxx
    ss_tot = sum((v - mean_y) ** 2 for v in ys)
    summary: dict[str, Any] = {"first_x": _x_text(pairs[0][0][xi]), "last_x": _x_text(pairs[-1][0][xi]),
                               "first": ys[0], "last": ys[-1], "change": ys[-1] - ys[0], "slope": slope,
                               "points": n, "dropped_nulls": dropped}
    if ss_tot == 0:
        summary["r2"], summary["r2_reason"] = None, "undefined: all values are equal"
    else:
        intercept = mean_y - slope * mean_x
        ss_res = sum((v - (intercept + slope * s)) ** 2 for s, v in zip(steps, ys))
        summary["r2"] = 1 - ss_res / ss_tot
    if ys[0] == 0:
        summary["pct_change"], summary["pct_change_reason"] = None, "undefined: first value is 0"
    else:
        summary["pct_change"] = (ys[-1] - ys[0]) / abs(ys[0]) * 100
    diffs = [b - a for a, b in zip(ys, ys[1:])]
    summary["up_steps"] = sum(d > 0 for d in diffs)
    summary["down_steps"] = sum(d < 0 for d in diffs)
    pct = summary["pct_change"]
    if ss_tot == 0 or (pct is not None and abs(pct) < 1):
        summary["direction"] = "flat"
    else:
        summary["direction"] = "rising" if summary["change"] > 0 else "falling"
    table = [(r[xi], v, None if k == 0 else v - ys[k - 1]) for k, (r, v) in enumerate(pairs)]
    return AnalysisResult(columns=[x, y, "step_change"], rows=table, summary=summary)


def change(columns: list[str], rows: list[tuple], before: str | list[str], after: str | list[str],
           where: dict | None = None) -> AnalysisResult:
    """Row-wise change for paired columns (before[i] → after[i]) in one step: change = after - before, always."""
    befores = [before] if isinstance(before, str) else list(before)
    afters = [after] if isinstance(after, str) else list(after)
    if not befores or len(befores) != len(afters):
        raise AnalysisError(f"before and after must pair up one to one, got {len(befores)} and {len(afters)}")
    pairs = [(_col(columns, b), _col(columns, a), b, a) for b, a in zip(befores, afters)]
    used = {i for bi, ai, _, _ in pairs for i in (bi, ai)}
    labels = [i for i in range(len(columns)) if i not in used]
    out_cols = [columns[i] for i in labels]
    for _, _, b, a in pairs:
        out_cols += [b, a, f"change ({b}→{a})", f"pct_change ({b}→{a})"]
    table, zero_before = [], 0
    for r in filter_rows(columns, rows, where):
        row: list[Any] = [r[i] for i in labels]
        for bi, ai, b, a in pairs:
            vb, va = _num(r[bi], b), _num(r[ai], a)
            delta = None if vb is None or va is None else va - vb
            if delta is not None and vb == 0:
                zero_before += 1
                pct = None
            else:
                pct = None if delta is None else delta / abs(vb) * 100
            row += [vb, va, delta, pct]
        table.append(tuple(row))
    if not table:
        raise AnalysisError("no rows to compare")
    summary: dict[str, Any] = {"direction": "after - before", "rows": len(table), "pairs": len(pairs)}
    if zero_before:
        summary["pct_change_reason"] = f"undefined where before is 0 ({zero_before} cells)"
    return AnalysisResult(columns=out_cols, rows=table, summary=summary)


def contribution(columns: list[str], rows: list[tuple], group: str, period: str, value: str,
                 before: str, after: str, where: dict | None = None) -> AnalysisResult:
    gi, pi = _col(columns, group), _col(columns, period)
    pairs, dropped = _values(columns, filter_rows(columns, rows, where), value)
    totals: dict[str, dict[str, float]] = {}
    for r, v in pairs:
        p = str(r[pi])
        if p in (str(before), str(after)):
            totals.setdefault(str(r[gi]), {})
            totals[str(r[gi])][p] = totals[str(r[gi])].get(p, 0.0) + v
    if not totals:
        raise AnalysisError(f"no rows for periods {before!r} or {after!r} in column {period}")
    out = []
    for g, t in totals.items():
        b, a = t.get(str(before)), t.get(str(after))
        missing = "before" if b is None else "after" if a is None else None
        b, a = b or 0.0, a or 0.0
        out.append([g, b, a, a - b, None, missing])
    total_before, total_after = sum(r[1] for r in out), sum(r[2] for r in out)
    total_change = total_after - total_before
    summary: dict[str, Any] = {"total_before": total_before, "total_after": total_after,
                               "total_change": total_change, "groups": len(out), "dropped_nulls": dropped}
    if total_change == 0:
        summary["share_reason"] = "undefined: total change is 0"
    else:
        for r in out:
            r[4] = r[3] / total_change * 100
    out.sort(key=lambda r: (-abs(r[3]), r[0]))
    rows_out = [tuple(r) for r in out]
    rows_out.append(("TOTAL", total_before, total_after, total_change, None if total_change == 0 else 100.0, None))
    return AnalysisResult(columns=[group, "before", "after", "change", "share_pct", "missing"], rows=rows_out, summary=summary)


def outliers(columns: list[str], rows: list[tuple], column: str, method: str = "iqr",
             threshold: float | None = None, where: dict | None = None) -> AnalysisResult:
    pairs, dropped = _values(columns, filter_rows(columns, rows, where), column)
    if len(pairs) < 4:
        raise AnalysisError(f"outliers need at least 4 values, got {len(pairs)}")
    s = pd.Series([v for _, v in pairs])
    summary: dict[str, Any] = {"values": len(pairs), "dropped_nulls": dropped, "method": method}
    flagged = []
    if method == "iqr":
        k = 1.5 if threshold is None else float(threshold)
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        summary.update({"q1": q1, "q3": q3, "lower": lower, "upper": upper})
        for r, v in pairs:
            if v < lower or v > upper:
                dist = (lower - v) if v < lower else (v - upper)
                flagged.append((*r, dist / iqr if iqr else dist))
    elif method == "zscore":
        k = 3.0 if threshold is None else float(threshold)
        mean, std = float(s.mean()), float(s.std(ddof=0))
        summary.update({"mean": mean, "std": std})
        if std == 0:
            summary["reason"] = "all values are equal"
        else:
            for r, v in pairs:
                z = (v - mean) / std
                if abs(z) > k:
                    flagged.append((*r, z))
    else:
        raise AnalysisError(f"unknown outlier method {method!r}; use iqr or zscore")
    summary["count"] = len(flagged)
    return AnalysisResult(columns=[*columns, "score"], rows=flagged, summary=summary)


def compare(l_columns: list[str], l_rows: list[tuple], r_columns: list[str], r_rows: list[tuple],
            key: str, value: str, right_value: str | None = None) -> AnalysisResult:
    lk, lv = _col(l_columns, key), _col(l_columns, value)
    rk, rv = _col(r_columns, key), _col(r_columns, right_value or value)
    def norm_key(k: Any) -> str:  # 1, 1.0 and Decimal("1.0") are the same key
        if isinstance(k, (int, float, Decimal)) and not isinstance(k, bool) and float(k) == int(float(k)):
            return str(int(float(k)))
        return str(k)

    def as_map(rows: list[tuple], ki: int, vi: int, col: str, side: str) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for r in rows:
            k = norm_key(r[ki])
            if k in out:
                raise AnalysisError(f"duplicate key {k!r} on the {side}; aggregate in SQL so each key appears once")
            out[k] = _num(r[vi], col)
        return out

    left = as_map(l_rows, lk, lv, value, "left")
    right = as_map(r_rows, rk, rv, right_value or value, "right")
    keys = list(dict.fromkeys([*left, *right]))
    out = []
    for k in keys:
        a, b = left.get(k), right.get(k)
        if k not in right:
            out.append((k, a, None, None, None, "missing on right"))
        elif k not in left:
            out.append((k, None, b, None, None, "missing on left"))
        elif a is None or b is None:
            out.append((k, a, b, None, None, "value is null"))
        elif a == 0:
            out.append((k, a, b, b - a, None, "undefined: left value is 0"))
        else:
            out.append((k, a, b, b - a, (b - a) / abs(a) * 100, None))
    return AnalysisResult(columns=[key, "left", "right", "difference", "pct_difference", "reason"], rows=out,
                          summary={"keys": len(out), "only_left": sum(k not in right for k in left),
                                   "only_right": sum(k not in left for k in right)})


def summary_stats(columns: list[str], rows: list[tuple], column: str, where: dict | None = None) -> AnalysisResult:
    pairs, dropped = _values(columns, filter_rows(columns, rows, where), column)
    if not pairs:
        raise AnalysisError(f"column {column} has no numeric values")
    s = pd.Series([v for _, v in pairs])
    summary = {"count": len(pairs), "sum": float(s.sum()), "mean": float(s.mean()), "median": float(s.median()),
               "min": float(s.min()), "max": float(s.max()),
               "std": float(s.std(ddof=1)) if len(pairs) > 1 else None, "dropped_nulls": dropped}
    if len(pairs) == 1:
        summary["std_reason"] = "undefined: one value"
    return AnalysisResult(columns=["statistic", "value"], rows=[(k, v) for k, v in summary.items() if not k.endswith("_reason")],
                          summary=summary)
