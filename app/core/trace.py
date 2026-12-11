"""Per-date request trace: one human-readable log file per day under `logs/`.

Each request is written as a block: a header (user_id, session_id, exchange_id, question, budget) and one entry per
step (prepare, each LLM turn, each tool call, validation, finalize). Every entry records the step's input and output
(truncated and secret-redacted) and, for LLM calls, the token usage and the cumulative total.

- File: `logs/{date}.log`, date in `trace_date_timezone` (default Asia/Dhaka).
- Thread-safe append; a write failure is logged once to the standard logger and then the trace goes silent, so a
  broken trace can never break a chat.
- Never logs credentials: values are redacted (API keys, Authorization, DSN passwords) and Settings secrets are never
  passed in.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

log = logging.getLogger("quitecore.trace")

_SEP = "-" * 80
_BLOCK = "=" * 80
_DEFAULT_TZ = "Asia/Dhaka"

# API keys, bearer tokens, and DSN passwords are redacted even though Settings never hands them to the trace.
_REDACT = [
    (re.compile(r"(sk-[A-Za-z0-9_-]{6,})"), "sk-***"),
    (re.compile(r"(oc_sk_[A-Za-z0-9_-]{6,})"), "oc_sk_***"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE), r"\1***"),
    (re.compile(r"(api[_-]?key\s*[=:]\s*)[^\s\"',]+", re.IGNORECASE), r"\1***"),
    (re.compile(r"(authorization\s*[=:]\s*)[^\s\"',]+", re.IGNORECASE), r"\1***"),
    (re.compile(r"(postgres(?:ql)?\+?\w*://[^:\s/]+:)[^@\s]+(@)"), r"\1***\2"),
]


def _redact(text: str) -> str:
    for pattern, repl in _REDACT:
        text = pattern.sub(repl, text)
    return text


def _jsonable(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


class Trace:
    """One request's trace. Instantiate per request; `disabled()` gives a no-op."""

    _lock = threading.Lock()
    _disabled = False  # global: after a write failure, every trace stays silent

    def __init__(self, *, user_id: str, session_id: str, exchange_id: str, conversation_id: str = "",
                 log_dir: Path = Path("logs"), text_chars: int = 4000, tz: str = _DEFAULT_TZ,
                 enabled: bool = True) -> None:
        self.user_id = user_id
        self.session_id = session_id
        self.exchange_id = exchange_id
        self.conversation_id = conversation_id or f"{user_id}/{session_id}"
        self.log_dir = Path(log_dir)
        self.text_chars = text_chars
        self.enabled = enabled
        try:
            self.tz = ZoneInfo(tz)
        except Exception:
            self.tz = ZoneInfo(_DEFAULT_TZ)
        self._started = datetime.now(self.tz)

    # -- helpers --------------------------------------------------------------------------------

    @staticmethod
    def disabled() -> "Trace":
        return Trace(user_id="", session_id="", exchange_id="", enabled=False)

    def _ts(self, at: datetime | None = None) -> str:
        return (at or datetime.now(self.tz)).isoformat(timespec="milliseconds")

    def _fmt(self, value: object, indent: str = "  ") -> str:
        """A truncated, redacted, indented text of any value (dict/list/str/model/message)."""
        if value is None:
            return f"{indent}(none)"
        if isinstance(value, dict):
            text = json.dumps(value, ensure_ascii=False, default=str)
        elif isinstance(value, (list, tuple, set)):
            items = [self._fmt(v, indent + "  ").lstrip() for v in value]
            return "\n".join(f"{indent}- {i}" for i in items) if items else f"{indent}[]"
        else:
            text = str(value)
        text = self._truncate(_redact(text))
        return "\n".join(f"{indent}{line}" for line in text.splitlines() or [""])

    def _truncate(self, text: str) -> str:
        if self.text_chars and len(text) > self.text_chars:
            return text[: self.text_chars] + f" … [{len(text)} chars, truncated]"
        return text

    def _who(self) -> str:
        return f"user={self.user_id} session={self.session_id} exchange={self.exchange_id}"

    def _write(self, text: str) -> None:
        if not self.enabled or Trace._disabled:
            return
        try:
            date = datetime.now(self.tz).strftime("%Y-%m-%d")
            path = self.log_dir / f"{date}.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            with Trace._lock:
                with path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(text + "\n")
        except Exception as err:  # never break a chat because of tracing
            Trace._disabled = True
            log.warning("trace write failed; tracing disabled", extra={"fields": {"error": type(err).__name__}})

    # -- public API -----------------------------------------------------------------------------

    def start(self, question: str, language: str = "", budget: dict | None = None) -> None:
        if not self.enabled:
            return
        lines = [_BLOCK, f" Quitecore trace | {self._started.strftime('%Y-%m-%d')} | {self.tz.key}",
                 _BLOCK, f"[{self._ts()}] REQUEST START"]
        lines.append(f"  user_id      : {self.user_id}")
        lines.append(f"  session_id   : {self.session_id}")
        lines.append(f"  conversation : {self.conversation_id}")
        lines.append(f"  exchange_id  : {self.exchange_id}")
        lines.append(f"  question     : {self._truncate(_redact(question))}")
        if language:
            lines.append(f"  language     : {language}")
        if budget:
            lines.append(f"  budget       : " + " ".join(f"{k}={v}" for k, v in budget.items()))
        self._write("\n".join(lines))

    def step(self, name: str, *, status: str = "OK", input: object = None, output: object = None,
             meta: str | None = None, tokens: str | None = None, duration_ms: int | None = None,
             at: datetime | None = None) -> None:
        if not self.enabled:
            return
        head = f"[{self._ts(at)}] STEP {name} | {status}"
        if duration_ms is not None:
            head += f" | {duration_ms} ms"
        lines = [head, f"  {self._who()}"]
        if meta:
            lines.append(f"  {meta}")
        if input is not None:
            lines.append(f"  IN :")
            lines.append(self._fmt(input, "    "))
        if output is not None:
            lines.append(f"  OUT:")
            lines.append(self._fmt(output, "    "))
        lines.append(f"  TOKENS: {tokens if tokens is not None else '-'}")
        self._write("\n".join(lines) + f"\n{_SEP}")

    def llm(self, turn: int, *, tier: str, provider: str, model: str, messages: list, reply: object,
            usage: dict, cumulative: dict, timeout: float | None = None) -> None:
        if not self.enabled:
            return
        meta = f"tier={tier} provider={provider} model={model}" + (f" timeout={timeout:.1f}s" if timeout else "")
        inp = self._summarize_messages(messages)
        out = self._summarize_reply(reply)
        inp_t, out_t = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
        total = int(usage.get("total_tokens", 0) or (inp_t + out_t))
        cached = int((usage.get("input_token_details") or {}).get("cache_read", 0) or 0)
        cum = f"in={cumulative.get('input_tokens', 0)} out={cumulative.get('output_tokens', 0)}"
        self.step(f"agent.turn {turn}", input=inp, output=out, meta=meta,
                  tokens=f"input={inp_t} output={out_t} total={total} cached={cached} | cumulative {cum}")

    def tool(self, name: str, *, args: object, output: object, duration_ms: int | None = None,
             parallel: bool = False) -> None:
        if not self.enabled:
            return
        self.step(f"tool.{name}", status="OK", input={"name": name, "args": args}, output=output,
                  meta=("parallel" if parallel else "sequential"), duration_ms=duration_ms,
                  tokens="- (tool; next LLM input-e count hobe)")

    def end(self, outcome: str, *, latency_ms: int, llm_calls: int, usage_by_tier: dict, cost: str) -> None:
        if not self.enabled:
            return
        t = usage_by_tier or {}
        f = t.get("fast", {})
        r = t.get("reasoning", {})
        total = int(f.get("input_tokens", 0) or 0) + int(f.get("output_tokens", 0) or 0) \
            + int(r.get("input_tokens", 0) or 0) + int(r.get("output_tokens", 0) or 0)
        lines = [f"[{self._ts()}] REQUEST END | {outcome}",
                 f"  {self._who()}",
                 f"  latency={latency_ms} ms | llm_calls={llm_calls}",
                 f"  tokens: fast in={f.get('input_tokens', 0)} out={f.get('output_tokens', 0)}"
                 f" | reasoning in={r.get('input_tokens', 0)} out={r.get('output_tokens', 0)} | total={total}",
                 f"  cost: {cost}",
                 _BLOCK, ""]
        self._write("\n".join(lines))

    # -- summarizers ----------------------------------------------------------------------------

    def _summarize_messages(self, messages: list) -> dict:
        roles = []
        for m in messages:
            role = getattr(m, "type", None) or getattr(m, "role", "message")
            content = getattr(m, "content", "")
            tool_calls = getattr(m, "tool_calls", None)
            if isinstance(content, list):
                content = " ".join(str(c) for c in content)
            entry = {"role": role, "chars": len(str(content))}
            if tool_calls:
                entry["tool_calls"] = [c.get("name") for c in tool_calls]
            roles.append(entry)
        return {"messages": roles}

    def _summarize_reply(self, reply: object) -> dict:
        content = getattr(reply, "content", "")
        if isinstance(content, list):
            content = " ".join(str(c) for c in content)
        calls = getattr(reply, "tool_calls", None) or []
        out: dict = {"content_chars": len(str(content))}
        if str(content).strip():
            out["content"] = str(content)
        if calls:
            out["tool_calls"] = [{"name": c.get("name"), "args": c.get("args", {})} for c in calls]
        return out
