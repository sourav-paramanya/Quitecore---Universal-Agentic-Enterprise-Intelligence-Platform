"""Turn time words in a question into explicit periods [start, end), relative to as_of.

Phrases live in knowledge_db/time_expressions.json (data); this module only does the date arithmetic.
"""

import re
import unicodedata
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel

from app.knowledge.structured_kb import KnowledgeBase

Kind = Literal["day", "month", "months", "year", "fiscal_year", "date", "latest"]
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_BN = "ঀ-৿"


class Period(BaseModel):
    label: str
    start: date
    end: date  # exclusive
    matched: str
    kind: Kind
    ambiguous: bool = False


_BN_ENDINGS = ("ে", "-এ", "এ", "এর", "ের", "র", "য়ের", "য়")


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).casefold().translate(_BN_DIGITS)


def _add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    return date(d.year + y, m + 1, 1)


def _month(y: int, m: int, matched: str) -> Period:
    s = date(y, m, 1)
    return Period(label=f"{y}-{m:02d}", start=s, end=_add_months(s, 1), matched=matched, kind="month")


def _fy(start_year: int, matched: str, ambiguous: bool = False) -> Period:
    return Period(label=f"FY {start_year}-{(start_year + 1) % 100:02d}", start=date(start_year, 7, 1),
                  end=date(start_year + 1, 7, 1), matched=matched, kind="fiscal_year", ambiguous=ambiguous)


def _day(d: date, matched: str, kind: Kind = "date") -> Period:
    return Period(label=d.isoformat(), start=d, end=d + timedelta(days=1), matched=matched, kind=kind)


def _fy_start(d: date) -> int:
    return d.year if d.month >= 7 else d.year - 1


def _phrase_regex(phrase: str, number: str) -> str:
    p = re.escape(_norm(phrase)).replace(r"\{n\}", rf"(?P<n>{number})")
    left = rf"(?<![a-z0-9{_BN}])"
    right = r"(?![a-z0-9])" if phrase[-1:].isascii() else rf"(?![{_BN}])"
    return left + p.replace(r"\ ", r"\s+") + right


def _relative(kind: str, as_of: date, matched: str, n: int | None) -> list[Period]:
    first = date(as_of.year, as_of.month, 1)
    if kind == "today":
        return [_day(as_of, matched, "day")]
    if kind == "yesterday":
        return [_day(as_of - timedelta(days=1), matched, "day")]
    if kind == "this_month":
        return [_month(as_of.year, as_of.month, matched)]
    if kind == "last_month":
        p = _add_months(first, -1)
        return [_month(p.year, p.month, matched)]
    if kind == "last_n_months" and n:
        s = _add_months(first, -n)
        return [Period(label=f"{s:%Y-%m}..{_add_months(first, -1):%Y-%m}", start=s, end=first, matched=matched, kind="months")]
    if kind in ("this_year", "last_year"):
        y = as_of.year - (kind == "last_year")
        fy = _fy_start(as_of) - (kind == "last_year")
        cal = Period(label=f"{y} (calendar)", start=date(y, 1, 1), end=date(y + 1, 1, 1), matched=matched, kind="year", ambiguous=True)
        return [cal, _fy(fy, matched, ambiguous=True)]
    if kind == "this_fiscal_year":
        return [_fy(_fy_start(as_of), matched)]
    if kind == "last_fiscal_year":
        return [_fy(_fy_start(as_of) - 1, matched)]
    if kind == "now":
        return [Period(label=f"latest (<= {as_of.isoformat()})", start=as_of, end=as_of + timedelta(days=1), matched=matched, kind="latest")]
    return []


def resolve_periods(text: str, kb: KnowledgeBase, as_of: date) -> list[Period]:
    te = kb.time_expressions or {}
    t = _norm(text)
    months: dict[str, int] = {_norm(name): int(m) for m, names in te.get("months", {}).items() for name in names}
    month_alt = "|".join(sorted(map(re.escape, months), key=len, reverse=True)) or "(?!x)x"
    numbers = {_norm(k): v for k, v in te.get("number_words", {}).items()}
    number_alt = r"\d{1,2}" + ("|" + "|".join(sorted(map(re.escape, numbers), key=len, reverse=True)) if numbers else "")
    fiscal = [_norm(w) for w in te.get("fiscal_words", [])]
    endings = "|".join(map(re.escape, sorted({_norm(e) for e in _BN_ENDINGS}, key=len, reverse=True)))
    mname = rf"(?<![a-z{_BN}])(?P<mon>{month_alt})(?:{endings})?(?![a-z{_BN}])"

    found: list[tuple[int, int, list[Period]]] = []

    def add(m: re.Match, periods: list[Period | None]) -> None:
        valid = [p for p in periods if p is not None]
        if periods:  # an invalid date (31/02) still claims its words, so no shorter reading of them is guessed
            found.append((m.start(), m.end(), valid))

    def day(y: int, mo: int, d: int, matched: str) -> Period | None:
        v = _safe_date(y, mo, d)
        return _day(v, matched) if v else None

    def month(y: int, mo: int, matched: str) -> Period | None:
        return _month(y, mo, matched) if 1 <= mo <= 12 else None

    for m in re.finditer(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)", t):
        add(m, [day(int(m[1]), int(m[2]), int(m[3]), m[0])])
    for m in re.finditer(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)", t):
        add(m, [day(int(m[3]), int(m[2]), int(m[1]), m[0])])
    for m in re.finditer(rf"(?<!\d)(?P<d>\d{{1,2}})\s+{mname}[\s,]+(?P<y>\d{{4}})(?!\d)", t):
        add(m, [day(int(m["y"]), months[m["mon"]], int(m["d"]), m[0])])
    for m in re.finditer(r"(?:fy\s*)?(?<!\d)(\d{4})\s*[-–/]\s*(\d{4}|\d{2})(?![\d-])", t):
        a, b = int(m[1]), int(m[2])
        b_full = b if b > 99 else (a // 100) * 100 + b
        context_words = set(re.findall(rf"[a-z]+|[{_BN}]+", t[max(0, m.start() - 15): m.end() + 15]))
        if b_full == a + 1 or context_words & set(fiscal):
            add(m, [_fy(a, m[0])])
        elif len(m[2]) == 2:
            add(m, [month(a, b, m[0])])
    for m in re.finditer(rf"{mname}[\s,\-]+(?P<y>\d{{4}})(?!\d)", t):
        add(m, [_month(int(m["y"]), months[m["mon"]], m[0])])
    for m in re.finditer(mname, t):
        name = m["mon"]
        if len(name) < 4 and name.isascii():
            continue  # "may", "mar", "jun" alone are too often ordinary words
        mo = months[name]
        year = as_of.year if mo <= as_of.month else as_of.year - 1
        add(m, [_month(year, mo, m[0])])
    phrases = [(kind, _norm(p)) for kind, ps in te.get("relative", {}).items() for p in ps]
    for kind, phrase in sorted(phrases, key=lambda kp: len(kp[1]), reverse=True):
        for m in re.finditer(_phrase_regex(phrase, number_alt), t):
            n = None
            if "n" in (m.groupdict() or {}) and m["n"]:
                n = int(m["n"]) if m["n"].isdigit() else numbers.get(m["n"])
            add(m, _relative(kind, as_of, m[0], n))

    # keep the earliest, then longest, non-overlapping matches
    chosen: list[tuple[int, int, list[Period]]] = []
    for start, end, periods in sorted(found, key=lambda f: (f[0], -(f[1] - f[0]))):
        if all(end <= s or start >= e for s, e, _ in chosen):
            chosen.append((start, end, periods))
    return [p for _, _, periods in sorted(chosen, key=lambda c: c[0]) for p in periods]
