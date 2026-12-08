"""Read the numbers a person sees in text: Bangla or ASCII digits, Western or Indian grouping, scale words."""

import re

from pydantic import BaseModel

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
# '-' is a sign only at the start or after whitespace, '(', ':' or '=' (so 55%-60% and 2025-26 are two numbers)
_SIGN = r"(?:(?<![^\s(:=])-)?"
_NUMBER = re.compile(
    rf"{_SIGN}(?<![\w.])\d{{1,3}}(?:,\d{{2,3}})+(?:\.\d+)?"
    rf"|{_SIGN}(?<![\w.,])\d+(?:\.\d+)?"
    r"|(?<=[^\W\d])\d+(?:\.\d+)?"
)
_SCALES = {
    "thousand": 1e3, "হাজার": 1e3,
    "lakh": 1e5, "lac": 1e5, "লাখ": 1e5, "লক্ষ": 1e5,
    "million": 1e6, "মিলিয়ন": 1e6,
    "crore": 1e7, "কোটি": 1e7,
    "billion": 1e9, "বিলিয়ন": 1e9,
}
_SCALE = re.compile(r"\s*(" + "|".join(sorted(map(re.escape, _SCALES), key=len, reverse=True)) + r")(?![A-Za-z])", re.IGNORECASE)


class NumberToken(BaseModel):
    value: float
    raw: str
    start: int
    end: int  # end of the number including any scale word
    scaled: bool = False


def find_numbers(text: str) -> list[NumberToken]:
    """Numbers with their positions (positions refer to the Bangla-digit-translated text, same length)."""
    t = text.translate(_BN_DIGITS)
    out: list[NumberToken] = []
    for m in _NUMBER.finditer(t):
        raw = m.group(0)
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        end, scaled = m.end(), False
        s = _SCALE.match(t, m.end())
        if s:
            value *= _SCALES[s.group(1).casefold()]
            end, scaled = s.end(), True
        out.append(NumberToken(value=value, raw=raw, start=m.start(), end=end, scaled=scaled))
    return out


def extract_numbers(text: str) -> list[float]:
    return [n.value for n in find_numbers(text)]


def close(a: float, b: float, rel: float = 0.005, abs_tol: float = 0.05) -> bool:
    return abs(a - b) <= max(abs(b) * rel, abs_tol)
