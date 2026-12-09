"""HTTP API: POST /chat (Server-Sent Events), POST /chat/sync (JSON), GET /health."""

import asyncio
import json
import logging
import threading
from collections.abc import Callable

from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import AskCancelled, Assistant
from app.core.config import Settings, get_settings

log = logging.getLogger("quitecore.api")
FAILURE = "The assistant failed to answer; please try again."
DEMO_PAGE = Path(__file__).resolve().parents[1] / "static" / "index.html"


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4000)


def create_app(assistant_factory: Callable[[], Assistant], settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Quitecore Enterprise Knowledge & Analytics Assistant")
    lock = threading.Lock()
    holder: dict[str, Assistant] = {}

    def cfg() -> Settings:
        return settings or get_settings()

    def get_assistant() -> Assistant:
        with lock:
            if "a" not in holder:
                holder["a"] = assistant_factory()
            return holder["a"]

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = cfg().app_api_key
        if not expected:
            raise HTTPException(status_code=503, detail="APP_API_KEY is not configured")
        if x_api_key != expected:
            raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")

    @app.get("/", include_in_schema=False)
    def demo_page() -> FileResponse:
        """A single demo page for trying the API (the real UI lives in a separate repo)."""
        return FileResponse(DEMO_PAGE, media_type="text/html; charset=utf-8")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/chat/sync", dependencies=[Depends(require_key)])
    def chat_sync(req: ChatRequest) -> dict:
        try:
            reply = get_assistant().ask(req.conversation_id, req.message)
        except Exception:
            log.exception("chat/sync failed")
            raise HTTPException(status_code=500, detail=FAILURE)
        return {"answer": reply.answer.model_dump(), "usage": reply.usage, "latency_ms": reply.latency_ms,
                "calculations": [c.model_dump() for c in reply.calculations],
                "investigation_started": reply.investigation_started, "block_data": reply.block_data}

    @app.post("/chat", dependencies=[Depends(require_key)])
    async def chat(req: ChatRequest) -> EventSourceResponse:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def on_event(kind: str, data: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (kind, data))

        cancel = threading.Event()

        def work() -> None:
            get_assistant().ask(req.conversation_id, req.message, on_event=on_event, cancel=cancel)

        async def run() -> None:
            try:
                await asyncio.to_thread(work)
            except AskCancelled:
                log.info("chat cancelled by client disconnect")
            except Exception:
                log.exception("chat failed")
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

    return app


app = create_app(lambda: Assistant.from_settings(get_settings()))
