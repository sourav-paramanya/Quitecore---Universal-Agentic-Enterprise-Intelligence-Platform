"""JSON-lines logging to stdout. Structured fields travel as `extra={"fields": {...}}`."""

import json
import logging
import sys
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
               "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        out.update(getattr(record, "fields", None) or {})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False, default=str)


class Utf8StreamHandler(logging.StreamHandler):
    """Always writes UTF-8: on Windows a redirected stdout is cp1252 and would drop every Bangla line."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record) + self.terminator
            stream = self.stream
            encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
            if encoding not in ("utf8", "") and hasattr(stream, "buffer"):
                stream.flush()  # keep order with text already written through the wrapper
                stream.buffer.write(msg.encode("utf-8"))
                stream.buffer.flush()
            else:
                stream.write(msg)
                self.flush()
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)


def configure_logging(level: str) -> None:
    """One stdout JSON handler on the root logger; calling it again only updates the level."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    if not any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        handler = Utf8StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
