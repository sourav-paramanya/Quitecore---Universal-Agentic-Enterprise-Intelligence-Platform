"""Read the numbers a person sees in text: Bangla or ASCII digits, Western or Indian grouping, scale words."""

import math
from decimal import Decimal
from typing import Any
import re
import unicodedata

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


# ---- numbers written as words (a language fact, not domain vocabulary) ------------------------

_EN_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_EN_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_BN_1_100 = (
    "এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোল সতেরো আঠারো উনিশ বিশ "
    "একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আঠাশ ঊনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ "
    "সাঁইত্রিশ আটত্রিশ ঊনচল্লিশ চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ "
    "ঊনপঞ্চাশ পঞ্চাশ একান্ন বাহান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন ঊনষাট ষাট একষট্টি বাষট্টি তেষট্টি "
    "চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি ঊনসত্তর সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর "
    "আটাত্তর ঊনআশি আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি অষ্টআশি ঊননব্বই নব্বই একানব্বই বিরানব্বই "
    "তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই একশো"
).split()
_WORD_VALUES: dict[str, float] = {**_EN_UNITS, **_EN_TENS}
_WORD_VALUES.update({unicodedata.normalize("NFC", w): i for i, w in enumerate(_BN_1_100, start=1)})
_WORD_VALUES.update({unicodedata.normalize("NFC", w): v for w, v in {"ছয়": 6, "একশ": 100, "উনিশ": 19}.items()})
_HUNDREDS = {"hundred", "শো", "শত", "শ"}
_WORD_SCALES = {unicodedata.normalize("NFC", k): v for k, v in _SCALES.items()}
_CONNECTORS = {"and"}
_AMBIGUOUS_NINE = unicodedata.normalize("NFC", "নয়")  # also means "not"
_UNIT_WORDS = {unicodedata.normalize("NFC", w) for w in (
    "মাস", "দিন", "বছর", "সপ্তাহ", "ঘণ্টা", "টন", "মেট্রিক", "ব্যারেল", "শতাংশ", "কোম্পানি", "ক্ষেত্র", "গ্যাসক্ষেত্র")}
_BN_CLASSIFIERS = tuple(unicodedata.normalize("NFC", s) for s in ("টি", "টা", "জন", "খানা"))
_WORD = re.compile(r"[A-Za-z]+|[\u0980-\u09FF]+")


def _word_value(word: str) -> tuple[str, float | None]:
    w = unicodedata.normalize("NFC", word).casefold()
    if w in _WORD_VALUES:
        return "num", _WORD_VALUES[w]
    if w in _HUNDREDS:
        return "hundred", 100
    if w in _WORD_SCALES:
        return "scale", _WORD_SCALES[w]
    if w in _CONNECTORS:
        return "and", None
    for suffix in _BN_CLASSIFIERS:  # পঁয়তাল্লিশটি → পঁয়তাল্লিশ
        if w.endswith(suffix) and w[: -len(suffix)] in _WORD_VALUES:
            return "num", _WORD_VALUES[w[: -len(suffix)]]
    return "other", None


def _word_numbers(text: str, taken: list[tuple[int, int]]) -> list["NumberToken"]:
    words = [(m.start(), m.end(), m.group(0), *_word_value(m.group(0))) for m in _WORD.finditer(text)]
    out: list[NumberToken] = []
    i = 0
    while i < len(words):
        start, end, raw, kind, value = words[i]
        if kind != "num" or any(s <= start < e for s, e in taken):
            i += 1
            continue
        total, current, j, last_end, parts = 0.0, 0.0, i, end, []
        while j < len(words):
            s, e, w, k, v = words[j]
            if k == "num":
                current += v
            elif k == "hundred":
                current = (current or 1) * 100
            elif k == "scale":
                total += (current or 1) * v
                current = 0
            elif k == "and" and j + 1 < len(words) and words[j + 1][3] in ("num", "hundred"):
                j += 1
                continue
            else:
                break
            parts.append(w)
            last_end = e
            j += 1
        value = total + current
        single = len(parts) == 1
        lone_one = single and value == 1  # "one", "এক", "একটি", "একজন": an article, not a figure
        next_word = unicodedata.normalize("NFC", words[j][2]) if j < len(words) else ""
        bare_nine = single and unicodedata.normalize("NFC", parts[0]) == _AMBIGUOUS_NINE and next_word not in _UNIT_WORDS
        if parts and not lone_one and not bare_nine:
            out.append(NumberToken(value=value, raw=" ".join(parts), start=start, end=last_end, scaled=True))
        i = max(j, i + 1)
    return out


_MARKER_END = re.compile(r"[.)](\s|$)")


def _is_list_marker(t: str, start: int, end: int, raw: str) -> bool:
    """A whole number alone at the start of a line, followed by "." or ")" and a space."""
    line_start = t.rfind("\n", 0, start) + 1
    return raw.isdigit() and not t[line_start:start].strip() and _MARKER_END.match(t, end) is not None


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
        if _is_list_marker(t, m.start(), m.end(), raw):
            continue  # "1. BAPEX" / "২) ..." numbers a list item; it is not a figure
        end, scaled = m.end(), False
        s = _SCALE.match(t, m.end())
        if s:
            value *= _SCALES[s.group(1).casefold()]
            end, scaled = s.end(), True
        out.append(NumberToken(value=value, raw=raw, start=m.start(), end=end, scaled=scaled))
    out += _word_numbers(t, [(n.start, n.end) for n in out])
    return sorted(out, key=lambda n: n.start)


def extract_numbers(text: str) -> list[float]:
    return [n.value for n in find_numbers(text)]


def close(a: float, b: float, rel: float = 0.005, abs_tol: float = 0.05) -> bool:
    return abs(a - b) <= max(abs(b) * rel, abs_tol)


def trim_float(x: float, digits: int = 6) -> float:
    """A float as the model should see it: the integer part whole, at most `digits` significant digits overall
    (2600.111716666667 -> 2600.11, 1234567.89 -> 1234568.0). Evidence keeps the full value."""
    if x == 0 or not math.isfinite(x):
        return x
    if abs(x) >= 1:
        whole = len(str(int(abs(x))))
        return float(round(x)) if whole >= digits else round(x, digits - whole)
    return round(x, digits - 1 - math.floor(math.log10(abs(x))))


def for_model(obj: Any) -> Any:
    """Tool output for the model with floats (and Decimals) trimmed; ints, bools, text and None unchanged."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return trim_float(obj)
    if isinstance(obj, Decimal):
        return trim_float(float(obj))
    if isinstance(obj, dict):
        return {k: for_model(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [for_model(v) for v in obj]
    return obj
