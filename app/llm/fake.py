"""A scripted chat model: returns pre-written messages in order. Used by tests and offline runs.

A response may be an AIMessage or an exception instance (raised instead). `delays` (seconds, by call index)
simulate slow calls; `on_call(index)` runs before each response; invoke kwargs are recorded in `kwargs_log`.
"""

import time
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedChatModel(BaseChatModel):
    responses: list[Any]
    calls: list[list[BaseMessage]] = []
    bound_tools: list[str] = []
    delays: dict[int, float] = {}
    on_call: Callable[[int], None] | None = None
    kwargs_log: list[dict] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        self.bound_tools = [getattr(t, "name", None) or t.get("name") for t in tools]
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        index = len(self.calls)
        self.calls.append(list(messages))
        self.kwargs_log.append(dict(kwargs))
        if self.on_call:
            self.on_call(index)
        if self.delays.get(index):
            time.sleep(self.delays[index])
        assert self.responses, "script exhausted"
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        assert isinstance(response, AIMessage)
        return ChatResult(generations=[ChatGeneration(message=response)])
