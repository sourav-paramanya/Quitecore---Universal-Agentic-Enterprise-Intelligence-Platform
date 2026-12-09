import json
import logging
from decimal import Decimal

from app.core.logging import JsonFormatter, configure_logging


def test_json_line_has_fields_and_keeps_bangla():
    rec = logging.LogRecord("quitecore.agent", logging.INFO, __file__, 1, "ask", None, None)
    rec.fields = {"query": "গতকাল বিক্রি কত?", "amount": Decimal("1.5")}
    line = JsonFormatter().format(rec)
    out = json.loads(line)
    assert out["msg"] == "ask" and out["level"] == "INFO" and out["logger"] == "quitecore.agent"
    assert out["query"] == "গতকাল বিক্রি কত?" and out["amount"] == "1.5"
    assert "গতকাল" in line  # not \u-escaped


def test_exception_is_included():
    try:
        raise ValueError("bad")
    except ValueError:
        import sys
        rec = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", None, sys.exc_info())
    assert "ValueError" in json.loads(JsonFormatter().format(rec))["exc"]


def test_configure_logging_is_idempotent_and_sets_level():
    root = logging.getLogger()
    before = list(root.handlers), root.level
    try:
        configure_logging("DEBUG")
        configure_logging("DEBUG")
        assert root.level == logging.DEBUG
        assert sum(isinstance(h.formatter, JsonFormatter) for h in root.handlers) == 1
    finally:
        root.handlers[:] = before[0]
        root.setLevel(before[1])


def test_bangla_survives_a_non_utf8_stream():
    import io

    from app.core.logging import Utf8StreamHandler

    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", newline=chr(10))
    handler = Utf8StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    rec = logging.LogRecord("quitecore.agent", logging.INFO, __file__, 1, "ask", None, None)
    rec.fields = {"query": "গতকাল বিক্রি কত?"}
    stream.write("before\n")
    handler.emit(rec)
    stream.flush()
    out = stream.buffer.getvalue().decode("utf-8")
    assert out.startswith("before\n") and "গতকাল বিক্রি কত?" in out
