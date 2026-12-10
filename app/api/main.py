"""HTTP API: POST /chat (Server-Sent Events), POST /chat/sync (JSON), session history, usage, health, readiness.

No API key: a chat is identified by user_id + session_id only. Run it on an internal network.

Every question is recorded once as an exchange (app-state SQLite): its history for the UI and its token usage. A
failure to record is logged and never breaks the chat."""

import asyncio
import json
import logging
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi import Path as PathParam
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import AskCancelled, Assistant, AssistantReply
from app.core.config import Settings, get_settings
from app.core.trace import Trace
from app.store.exchanges import TIERS, Exchange, ExchangeStore, price

log = logging.getLogger("quitecore.api")
FAILURE = "The assistant failed to answer; please try again."
DEMO_PAGE = Path(__file__).resolve().parents[1] / "static" / "index.html"
ZERO = {t: {"input_tokens": 0, "output_tokens": 0} for t in TIERS}
PRICE_FIELDS = ("fast_price_in_per_1m", "fast_price_out_per_1m", "reasoning_price_in_per_1m", "reasoning_price_out_per_1m")


CHAT_STREAM_DOC = """Streams the work on one question as Server-Sent Events, then the answer:

- `progress`: `{"message"}` (and `{"plan"}` when an investigation starts)
- `tool`: `{"name", "summary"}` for each tool step (SQL, documents, analysis ...)
- `final_answer`: the validated answer, same payload as `POST /chat/sync`
- `error`: `{"message"}`

The answer is sent whole in `final_answer`, after every number in it has been checked against the evidence; the
steps before it stream as they happen. Read the stream with `fetch` + a stream reader (EventSource cannot POST), or
`curl -N`. Swagger's "Try it out" waits for the whole stream before showing it."""

SSE_EXAMPLE = ('event: progress\ndata: {"message": "Analysing the question"}\n\n'
               'event: tool\ndata: {"name": "run_sql", "summary": "Padma total"}\n\n'
               'event: final_answer\ndata: {"exchange_id": "...", "answer": {"status": "supported", "answer_text": "..."}}\n\n')


ID_PATTERN = r"^[\w.@-]{1,128}$"  # letters, digits, _ . @ - (no "/": the pair below must stay unambiguous)


def conversation_key(user_id: str, session_id: str) -> str:
    """One conversation per (user, session): two users' identical session ids never share memory or history."""
    return f"{user_id}/{session_id}"


class ChatRequest(BaseModel):
    user_id: str = Field(pattern=ID_PATTERN)
    session_id: str = Field(pattern=ID_PATTERN)
    message: str = Field(min_length=1, max_length=4000)

    @property
    def key(self) -> str:
        return conversation_key(self.user_id, self.session_id)


def reply_payload(reply: AssistantReply, exchange_id: str) -> dict:
    """What /chat/sync returns and what an exchange stores as its reply (JSON-safe)."""
    payload = {"exchange_id": exchange_id, "answer": reply.answer.model_dump(), "usage": reply.usage,
               "usage_by_tier": reply.usage_by_tier, "latency_ms": reply.latency_ms,
               "calculations": [c.model_dump() for c in reply.calculations],
               "investigation_started": reply.investigation_started, "block_data": reply.block_data}
    return json.loads(json.dumps(payload, ensure_ascii=False, default=str))


def _sum_tokens(parts: list[dict[str, dict[str, int]]]) -> dict[str, dict[str, int]]:
    out = {t: {"input_tokens": 0, "output_tokens": 0} for t in TIERS}
    for p in parts:
        for t in TIERS:
            for k in ("input_tokens", "output_tokens"):
                out[t][k] += p[t][k]
    return out


def llm_config(s: Settings) -> str:
    from app.llm.factory import resolve_provider, tier_model
    if not tier_model(s, "fast"):
        return "missing"
    try:
        resolve_provider(s)
    except ValueError:
        return "missing"
    return "ok"


def make_trace(req: "ChatRequest", exchange_id: str, s: Settings) -> Trace:
    """The per-request trace (no-op when disabled)."""
    return Trace(user_id=req.user_id, session_id=req.session_id, exchange_id=exchange_id,
                 conversation_id=req.key, log_dir=s.trace_log_dir, text_chars=s.trace_text_chars,
                 tz=s.trace_date_timezone, enabled=s.trace_enabled)


def cost_text(s: Settings, usage_by_tier: dict) -> str:
    cost, note = price(usage_by_tier or ZERO, s)
    return f"{cost} {s.price_currency}" if cost is not None else (note or "price not set")


def create_app(assistant_factory: Callable[[], Assistant], settings: Settings | None = None,
               store: ExchangeStore | None = None) -> FastAPI:
    lock = threading.Lock()  # assistant build only (slow: loads the embedding model)
    store_lock = threading.Lock()  # never wait for the build to read or write exchanges
    holder: dict[str, object] = {}
    build = {"state": "starting"}  # assistant build: starting | ok | failed: <ErrorClass>

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # warm start: build the assistant (loads the embedding model) before the first question needs it
        threading.Thread(target=warm, daemon=True, name="assistant-warm-start").start()
        yield

    def warm() -> None:
        try:
            get_assistant()
        except Exception:
            pass  # logged and recorded in get_assistant; the next chat retries the build

    app = FastAPI(title="Quitecore Enterprise Knowledge & Analytics Assistant", lifespan=lifespan)

    def cfg() -> Settings:
        return settings or get_settings()

    if origins := cfg().cors_origin_list:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"])

    def get_assistant() -> Assistant:
        with lock:
            if "a" not in holder:
                build["state"] = "starting"
                try:
                    holder["a"] = assistant_factory()
                except Exception as err:
                    build["state"] = f"failed: {type(err).__name__}"  # class only: messages may carry secrets
                    log.exception("assistant build failed")
                    raise
                build["state"] = "ok"
            return holder["a"]  # type: ignore[return-value]

    def get_store() -> ExchangeStore:
        with store_lock:
            if "s" not in holder:
                holder["s"] = store or ExchangeStore(cfg().app_state_path)
            return holder["s"]  # type: ignore[return-value]

    def record(**kw) -> None:
        try:
            get_store().record(Exchange(**kw))
        except Exception:
            log.exception("exchange not recorded", extra={"fields": {"exchange_id": kw.get("id")}})

    def answered(exchange_id: str, req: ChatRequest, at: datetime, reply: AssistantReply) -> dict:
        payload = reply_payload(reply, exchange_id)
        a = reply.answer
        record(id=exchange_id, conversation_id=req.key, created_at=at, question=req.message,
               outcome="answered", status=a.status, route=a.route, execution_mode=a.execution_mode, language=a.language,
               reply=payload, usage_by_tier=reply.usage_by_tier, llm_calls=reply.llm_calls, latency_ms=reply.latency_ms)
        return payload

    def failed(exchange_id: str, req: ChatRequest, at: datetime, outcome: str, usage=None) -> None:
        if outcome == "error":
            log.error("ask failed", extra={"fields": {"exchange_id": exchange_id, "conversation_id": req.key}})
        record(id=exchange_id, conversation_id=req.key, created_at=at, question=req.message,
               outcome=outcome, usage_by_tier=usage or ZERO,
               latency_ms=int((datetime.now(timezone.utc) - at).total_seconds() * 1000))

    @app.get("/", include_in_schema=False)
    def demo_page() -> FileResponse:
        """A single demo page for trying the API (the real UI lives in a separate repo)."""
        return FileResponse(DEMO_PAGE, media_type="text/html; charset=utf-8")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> JSONResponse:
        """Readiness: every dependency really works. Open, and never shows error messages (class names only)."""
        s, built = cfg(), holder.get("a")
        checks: dict[str, str] = {"assistant": build["state"] if built is None else "ok"}

        def check(name: str, fn: Callable[[], str]) -> None:
            try:
                checks[name] = fn()
            except Exception as err:
                checks[name] = f"failed: {type(err).__name__}"

        def database() -> str:
            with built.engine.connect() as c:  # type: ignore[union-attr]
                c.exec_driver_sql("SELECT 1").all()
            return "ok"

        def documents() -> str:
            if built.store is None:  # type: ignore[union-attr]
                return "skipped"
            n = built.store.count()  # type: ignore[union-attr]
            return f"ok ({n} chunks)" if n else "empty"

        def app_state() -> str:
            get_store().ping()
            return "ok"

        if built is None:
            checks["database"] = checks["documents"] = "skipped"
        else:
            check("database", database)
            check("documents", documents)
        checks["llm_config"] = llm_config(s)
        check("app_state", app_state)
        healthy = (checks["assistant"] == "ok" and checks["database"] == "ok" and checks["llm_config"] == "ok"
                   and checks["app_state"] == "ok"
                   and (checks["documents"] in ("skipped", "empty") or checks["documents"].startswith("ok")))
        return JSONResponse({"status": "ok" if healthy else "degraded", "checks": checks},
                            status_code=200 if healthy else 503)

    @app.post("/chat/sync")
    def chat_sync(req: ChatRequest) -> dict:
        exchange_id, at = str(uuid.uuid4()), datetime.now(timezone.utc)
        s = cfg()
        trace = make_trace(req, exchange_id, s)
        try:
            reply = get_assistant().ask(req.key, req.message, exchange_id=exchange_id, trace=trace)
        except Exception:
            log.exception("chat/sync failed")
            failed(exchange_id, req, at, "error")
            trace.end("error", latency_ms=0, llm_calls=0, usage_by_tier=ZERO, cost="-")
            raise HTTPException(status_code=500, detail=FAILURE)
        trace.end("answered", latency_ms=reply.latency_ms, llm_calls=reply.llm_calls,
                  usage_by_tier=reply.usage_by_tier, cost=cost_text(s, reply.usage_by_tier))
        return answered(exchange_id, req, at, reply)

    @app.post("/chat", response_class=EventSourceResponse,
              summary="Ask a question (streaming, Server-Sent Events)",
              description=CHAT_STREAM_DOC, responses={200: {"description": "A text/event-stream of events",
                                                            "content": {"text/event-stream": {"example": SSE_EXAMPLE}}}})
    async def chat(req: ChatRequest) -> EventSourceResponse:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        exchange_id, at = str(uuid.uuid4()), datetime.now(timezone.utc)
        s = cfg()
        trace = make_trace(req, exchange_id, s)

        def on_event(kind: str, data: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (kind, data))

        cancel = threading.Event()

        def work() -> None:
            # Both outcomes are recorded here, in the worker thread: the request task itself is cancelled when the
            # client disconnects, so code after `await` in it may never run. An answer that exists is "answered"
            # even if the client leaves afterwards.
            try:
                reply = get_assistant().ask(req.key, req.message, on_event=on_event, cancel=cancel,
                                            exchange_id=exchange_id, trace=trace)
            except AskCancelled as err:
                log.info("chat cancelled by client disconnect",
                         extra={"fields": {"exchange_id": exchange_id, "conversation_id": req.key}})
                failed(exchange_id, req, at, "cancelled", err.usage_by_tier or None)
                trace.end("cancelled", latency_ms=0, llm_calls=0, usage_by_tier=err.usage_by_tier or ZERO, cost="-")
                raise
            trace.end("answered", latency_ms=reply.latency_ms, llm_calls=reply.llm_calls,
                      usage_by_tier=reply.usage_by_tier, cost=cost_text(s, reply.usage_by_tier))
            answered(exchange_id, req, at, reply)

        async def run() -> None:
            try:
                await asyncio.to_thread(work)
            except AskCancelled:
                pass  # recorded in work()
            except Exception:
                log.exception("chat failed")
                failed(exchange_id, req, at, "error")
                trace.end("error", latency_ms=0, llm_calls=0, usage_by_tier=ZERO, cost="-")
                queue.put_nowait(("error", {"message": FAILURE}))
            finally:
                queue.put_nowait(None)

        async def events():
            task = asyncio.create_task(run())
            try:
                while (item := await queue.get()) is not None:
                    kind, data = item
                    yield {"event": kind, "data": json.dumps(data, ensure_ascii=False, default=str)}
            finally:
                if not task.done():
                    cancel.set()  # client went away: stop the agent at its next step; no turn is saved
                await task

        return EventSourceResponse(events())

    @app.get("/sessions/{user_id}/{session_id}")
    def session_history(user_id: str = PathParam(pattern=ID_PATTERN), session_id: str = PathParam(pattern=ID_PATTERN)) -> dict:
        exchanges = get_store().conversation(conversation_key(user_id, session_id))
        if not exchanges:
            raise HTTPException(status_code=404, detail="session not found")
        return {"user_id": user_id, "session_id": session_id, "exchanges": [
            {"exchange_id": e.id, "created_at": e.created_at.isoformat(), "question": e.question, "outcome": e.outcome,
             "reply": e.reply} for e in exchanges]}

    @app.get("/usage")
    def usage(start: date | None = Query(default=None, alias="from"),
              end: date | None = Query(default=None, alias="to")) -> dict:
        end = end or datetime.now(timezone.utc).date()
        start = start or end - timedelta(days=29)
        if start > end:
            raise HTTPException(status_code=422, detail="'from' must not be after 'to'")
        s = cfg()
        days = get_store().usage(start, end)

        def priced(row: dict) -> dict:
            cost, note = price(row["tokens"], s)
            return {**row, "cost": cost, "cost_note": note}

        counts = ("questions", "answered", "error", "cancelled")
        total = {k: sum(getattr(d, k) for d in days) for k in counts}
        total["tokens"] = _sum_tokens([d.tokens for d in days])
        return {"from": start.isoformat(), "to": end.isoformat(), "currency": s.price_currency,
                "prices": {f: getattr(s, f) for f in PRICE_FIELDS},
                "days": [priced({"day": d.day.isoformat(), **{k: getattr(d, k) for k in counts}, "tokens": d.tokens})
                         for d in days],
                "total": priced(total)}

    return app


app = create_app(lambda: Assistant.from_settings(get_settings()))
