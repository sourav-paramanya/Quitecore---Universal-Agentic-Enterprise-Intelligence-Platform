"""Adapter: the assistant as a Phase 1 evaluation pipeline (in-process, no HTTP)."""

import copy
import uuid
from datetime import date

from app.agent.graph import Assistant
from app.agent.models import Citations
from app.agent.validator import block_numbers, extract_numbers
from evals.schema import Citation, EntityRef, PipelineResult


class AssistantPipeline:
    name = "assistant"

    def __init__(self, assistant: Assistant) -> None:
        self.assistant = assistant

    def answer(self, question: str, *, as_of: date, history: list[str] = []) -> PipelineResult:
        conversation_id = f"eval-{uuid.uuid4()}"
        assistant = copy.copy(self.assistant)  # a per-case clock, without touching the shared assistant
        assistant.today = lambda: as_of
        for earlier in history:
            assistant.ask(conversation_id, earlier)
        reply = assistant.ask(conversation_id, question)
        a = reply.answer
        citations = [Citation(source=i.source, filename=i.filename, page=i.page)
                     for b in a.blocks if isinstance(b, Citations) for i in b.items]
        return PipelineResult(
            route=a.route,
            execution_mode=a.execution_mode,
            status=a.status,
            entities=[EntityRef(type=e.type, id=e.id) for e in a.entities],
            answer_text=a.answer_text,
            numbers=extract_numbers(a.answer_text) + block_numbers(a.blocks),  # only what the user sees
            citations=citations,
            sql=[e.content["sql"] for e in reply.evidence.values() if e.source_type == "sql" and isinstance(e.content, dict)],
            llm_calls=reply.llm_calls,
            input_tokens=reply.usage["input_tokens"],
            output_tokens=reply.usage["output_tokens"],
            latency_s=reply.latency_ms / 1000,
            interpreted_query=a.interpreted_query,
            investigation_started=reply.investigation_started,
            source_agreements=[c.verdict for c in a.source_comparisons if c.verdict],
            limitations=list(a.limitations),  # the scored (last) turn only, not replayed history
        )
