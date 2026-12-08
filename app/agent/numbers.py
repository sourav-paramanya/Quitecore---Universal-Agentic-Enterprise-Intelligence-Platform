"""Read the numbers a person sees in text: Bangla or ASCII digits, Western or Indian digit grouping."""

import re

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
# a grouped number (2,570.9 / 14,06,627) or a plain one (864.82); '-' is a sign only at the start or after
# whitespace, '(', ':' or '=' (so 55%-60% and 2025-26 are two numbers, not a negative one)
_SIGN = r"(?:(?<![^\s(:=])-)?"
_NUMBER = re.compile(
    rf"{_SIGN}(?<![\w.])\d{{1,3}}(?:,\d{{2,3}})+(?:\.\d+)?"
    rf"|{_SIGN}(?<![\w.,])\d+(?:\.\d+)?"
    r"|(?<=[^\W\d])\d+(?:\.\d+)?"
)


def extract_numbers(text: str) -> list[float]:
    t = text.translate(_BN_DIGITS)
    out: list[float] = []
    for m in _NUMBER.finditer(t):
        token = m.group(0).replace(",", "")
        try:
            out.append(float(token))
        except ValueError:
            continue
    return out


def close(a: float, b: float, rel: float = 0.005, abs_tol: float = 0.05) -> bool:
    return abs(a - b) <= max(abs(b) * rel, abs_tol)
