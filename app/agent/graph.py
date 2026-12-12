"""The tool-calling agent: one LangGraph loop, LLM ⇄ tools, then code validation (spec §4).

Only `turns` (the conversation history) persists between questions, in a SQLite checkpointer
keyed by conversation_id; every other state field is reset by each question's input.
"""

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo
from decimal import Decimal
from typing import Any, Callable, TypedDict

import sqlalchemy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from app.agent.models import (Budget, CalculationEntry, Chart, Citations, Evidence, FinalAnswer, MetricCard, Table,
                              TextBlock)
from app.knowledge.coverage import render_coverage
from app.agent.prompt import INVESTIGATION_GUIDE, MAX_HISTORY, Turn, build_system_prompt, build_user_turn
from app.agent.tools import PARALLEL_TOOLS, TERMINAL_TOOLS, ToolContext, build_tools
from app.agent.validator import (
    autofix, strip_sentences, strip_unverified, unverified_in_text, unverified_numbers, validate_answer, with_required_citations,
)
from app.core.config import Settings
from app.knowledge.understanding import understand
from app.knowledge.structured_kb import KnowledgeBase
from app.rag.store import DocumentStore

log = logging.getLogger("quitecore.assistant")

NUDGE = "Finish now by calling submit_answer (or ask_clarification). Do not reply with plain text."
FORCED = "The limits are reached. Call submit_answer now with what the evidence supports."
_BN = re.compile(r"[ঀ-৿]")
FALLBACK_ROWS = 50


MAX_PARALLEL = 4


def run_batch(calls: list[dict], ctx: ToolContext, by_name: dict) -> list[str]:
    """Run one turn's tool calls and return their outputs in request order (Phase 5 spec §3.5).
    start_investigation first, alone; independent tools concurrently (compute in daemon threads, commit in request
    order so ids/budget match sequential execution); calculate/analyze after, in order. Calls still running at the
    deadline get a time-limit error, no id and no budget. If call ids repeat, everything runs sequentially."""
    out: dict[int, str] = {}
    trace = getattr(ctx, "trace", None)

    def _trace(call: dict, args: dict, output: str, duration_ms: int, parallel: bool) -> None:
        if trace is not None:
            trace.tool(call["name"], args=args, output=output, duration_ms=duration_ms, parallel=parallel)

    def invoke(call: dict) -> str:
        start = time.monotonic()
        tool = by_name.get(call["name"])
        if tool is None:
            result = json.dumps({"error": f"unknown tool {call['name']}"})
        else:
            try:
                result = str(tool.invoke(call["args"]))
            except Exception as err:  # bad arguments etc.: report to the model, keep going
                result = json.dumps({"error": f"{type(err).__name__}: {str(err)[:500]}"})
        _trace(call, call.get("args"), result, int((time.monotonic() - start) * 1000), False)
        return result

    if len({c.get("id") for c in calls}) < len(calls):  # some providers repeat or blank ids
        return [invoke(c) for c in calls]
    for i, call in enumerate(calls):
        if call["name"] == "start_investigation":
            out[i] = invoke(call)
    parallel = [(i, c) for i, c in enumerate(calls) if c["name"] in PARALLEL_TOOLS]
    if len(parallel) == 1:
        i, c = parallel[0]
        out[i] = invoke(c)
    elif parallel:
        jobs: list[tuple[int, dict, dict]] = []
        reserved = 0
        for i, c in parallel:
            try:
                args = by_name[c["name"]].args_schema.model_validate(c["args"]).model_dump()
            except Exception as err:
                out[i] = json.dumps({"error": f"{type(err).__name__}: {str(err)[:500]}"})
                continue
            if c["name"] == "run_sql":
                if ctx.budget.deadline - time.monotonic() <= 0:
                    out[i] = json.dumps({"error": "time limit reached; answer from the evidence you have"})
                    continue
                if ctx.budget.sql_calls + reserved >= ctx.budget.max_sql:
                    out[i] = json.dumps({"error": f"SQL budget exhausted ({ctx.budget.max_sql} queries); "
                                                  "answer from the evidence you have"})
                    continue
                reserved += 1
            jobs.append((i, c, args))
        gate = threading.Semaphore(MAX_PARALLEL)
        results: dict[int, Any] = {}

        def work(i: int, call: dict, args: dict) -> None:
            with gate:
                try:
                    results[i] = ("ok", ctx.phases[call["name"]][0](args))
                except Exception as err:
                    results[i] = ("raised", err)

        starts = {i: time.monotonic() for i, _, _ in jobs}
        threads = [threading.Thread(target=work, args=(i, c, a), daemon=True, name=f"tool-{c['name']}") for i, c, a in jobs]
        for th in threads:
            th.start()
        for th in threads:
            th.join(max(0.0, ctx.budget.deadline - time.monotonic()))
        for (i, c, args), th in zip(jobs, threads):  # commit in request order
            duration_ms = int((time.monotonic() - starts[i]) * 1000)
            if th.is_alive() or i not in results:
                out[i] = json.dumps({"error": "time limit reached before this call finished; it was not used"})
                _trace(c, args, out[i], duration_ms, True)
                continue
            kind, value = results[i]
            if kind == "raised":
                out[i] = json.dumps({"error": f"{type(value).__name__}: {str(value)[:500]}"})
                _trace(c, args, out[i], duration_ms, True)
                continue
            try:
                out[i] = ctx.phases[c["name"]][1](args, value)
            except Exception as err:  # a commit error is reported like a tool error, as in the sequential path
                out[i] = json.dumps({"error": f"{type(err).__name__}: {str(err)[:500]}"})
            _trace(c, args, out[i], duration_ms, True)
    for i, call in enumerate(calls):
        if i not in out:
            out[i] = invoke(call)  # calculate / analyze / anything else, in request order
    return [out[i] for i in range(len(calls))]


def _without_null_block_fields(answer: Any) -> Any:
    """The flat block schema (tools.BlockSpec) lets a model send every field; drop the unset (null) ones so the
    strict per-type block models validate what was actually meant. Fields the block's type does not have (an
    evidence_ref on a text block) are dropped too: they carry nothing that type can show."""
    if isinstance(answer, dict) and isinstance(answer.get("blocks"), list):
        def clean(b: Any) -> Any:
            if not isinstance(b, dict):
                return b
            own = _BLOCK_FIELDS.get(b.get("type"))
            return {k: v for k, v in b.items() if v is not None and (own is None or k in own)}
        return {**answer, "blocks": [clean(b) for b in answer["blocks"]]}
    return answer


_BLOCK_FIELDS = {m.model_fields["type"].annotation.__args__[0]: set(m.model_fields)
                 for m in (MetricCard, Table, Chart, TextBlock, Citations)}


DHAKA = ZoneInfo("Asia/Dhaka")


def dhaka_today() -> date:
    """Today's date in Bangladesh (UTC+6), whatever timezone the server runs in: "yesterday" must mean Dhaka's."""
    return datetime.now(DHAKA).date()


class AskCancelled(Exception):
    """The caller cancelled the question (e.g. the client disconnected); no turn is saved."""

    usage_by_tier: dict[str, dict[str, int]] = {}  # tokens spent before the cancellation (set by Assistant.ask)


class ModelTimeout(Exception):
    """A model call was still running when the remaining time budget ran out."""


_PER_REQUEST_TIMEOUT_PROVIDERS = {"openai", "openai_compatible", "opencode_go", "anthropic"}
RATE_LIMIT_BACKOFF = (2.0, 5.0, 10.0)  # seconds before each retry of a rate-limited model call
COVERAGE_TTL_SEC = 300  # how long a table's latest data date is reused


def _opencode_session_id(conversation_id: str) -> str:
    """Return a stable OpenCode session ID without exposing the application's conversation ID."""
    digest = hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()[:32]
    return f"ses_{digest}"


def _no_data_answer(bundle: Any, newest: date, language: str) -> FinalAnswer:
    """The period asked about is after the latest data: say so plainly, in the question's language."""
    asked = ", ".join(dict.fromkeys(p.label for p in bundle.periods))
    if language == "bn":
        text = f"{asked} সময়ের কোনো data পাওয়া যায়নি। সর্বশেষ data আছে {newest.isoformat()} পর্যন্ত।"
    else:
        text = f"No data is available for {asked}. The latest data is up to {newest.isoformat()}."
    return FinalAnswer(route="sql_analytics", execution_mode="single", status="not_found", language=language,
                       answer_text=text, interpreted_query=f"{bundle.metrics[0].name} for {asked}")


def _is_rate_limit(err: BaseException) -> bool:
    """The provider said "too many requests" (HTTP 429) — worth waiting and retrying; other errors are not."""
    return ("RateLimit" in type(err).__name__ or getattr(err, "status_code", None) == 429
            or getattr(err, "code", None) == 429)


def _call_model(bound: Any, messages: list, timeout: float, pass_timeout: bool,
                invoke_kwargs: dict[str, Any] | None = None) -> AIMessage:
    """Run one model call; wait at most `timeout` seconds. A call still running is abandoned (its result is ignored;
    the provider's own request timeout ends the HTTP request where the SDK supports a per-request timeout)."""
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            kwargs = dict(invoke_kwargs or {})
            if pass_timeout:
                kwargs["timeout"] = timeout
            box["reply"] = bound.invoke(messages, **kwargs)
        except BaseException as err:  # re-raised in the caller's thread
            box["error"] = err

    worker = threading.Thread(target=run, daemon=True, name="model-call")
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise ModelTimeout()
    if "error" in box:
        raise box["error"]
    return box["reply"]


def _calc_inputs(ev: Evidence) -> list[str]:
    inputs = ev.content.get("inputs", []) if isinstance(ev.content, dict) else []
    ids = [i if isinstance(i, str) else i.get("evidence_id") for i in inputs]
    return list(dict.fromkeys(i for i in ids if i))


BLOCK_DATA_ROWS = 500


def build_block_data(answer: FinalAnswer, results: dict[str, Any]) -> dict[str, dict]:
    """The result tables that chart blocks refer to (charts name columns only)."""
    out: dict[str, dict] = {}
    for b in answer.blocks:
        ref = getattr(b, "evidence_ref", None)
        if getattr(b, "type", None) == "chart" and ref in results and ref not in out:
            res = results[ref]
            rows = [[float(c) if isinstance(c, Decimal) else c if isinstance(c, (int, float, str)) or c is None else str(c)
                     for c in r] for r in res.rows[:BLOCK_DATA_ROWS]]
            out[ref] = {"columns": list(res.columns), "rows": rows}
    return out


def build_calculation_log(answer: FinalAnswer, evidence: dict[str, Evidence],
                          results: dict[str, Any]) -> list[CalculationEntry]:
    """Calculations behind a multi-step answer: those it cites plus, transitively, the calculations they used.
    Built by code from evidence, after validation; numbers come straight from evidence."""
    if answer.execution_mode not in ("multi", "investigation"):
        return []
    seen: set[str] = set()
    stack = [e for e in answer.evidence_refs if e in evidence and evidence[e].source_type == "calculation"]
    while stack:
        cid = stack.pop()
        if cid in seen:
            continue
        seen.add(cid)
        stack += [i for i in _calc_inputs(evidence[cid]) if i in evidence and evidence[i].source_type == "calculation"]
    entries = []
    for cid in sorted(seen, key=lambda i: int(re.sub(r"\D", "", i) or 0)):
        ev = evidence[cid]
        content = ev.content if isinstance(ev.content, dict) else {}
        if content.get("table") and cid in results:
            res = results[cid]
            result: Any = f"table: {res.row_count} rows, columns {res.columns}"
        else:
            result = content.get("result")
        entries.append(CalculationEntry(evidence_ref=cid, operation=content.get("operation") or ev.description,
                                        inputs=_calc_inputs(ev), formula=content.get("formula", ""), result=result))
    return entries


class AssistantReply(BaseModel):
    answer: FinalAnswer
    evidence: dict[str, Evidence]
    usage: dict[str, int]
    latency_ms: int
    llm_calls: int
    investigation_started: bool = False
    calculations: list[CalculationEntry] = []
    block_data: dict[str, dict] = {}  # chart evidence tables, so a UI can draw charts (rows capped)
    usage_by_tier: dict[str, dict[str, int]] = {}  # tokens by the tier of the model actually called


class _State(TypedDict, total=False):
    turns: list[dict]
    question: str
    messages: list[BaseMessage]
    answer: dict | None
    repair_used: bool
    nudged: bool
    forced: bool
    forced_notice: bool
    stop_reason: str | None
    halt: str | None
    guide_added: bool


def _answer_language(question: str, kb: KnowledgeBase) -> str:
    if _BN.search(question):
        return "bn"
    # A term spelled like its English meaning ("gas", "supply", "petrol") is English too: it says nothing about Banglish.
    terms = {k.casefold() for k, v in kb.banglish.get("terms", {}).items() if k.casefold() != str(v).casefold()}
    words = set(re.findall(r"[a-z]+", question.casefold()))
    return "bn" if words & terms else "en"


class Assistant:
    def __init__(self, *, model: BaseChatModel, kb: KnowledgeBase, engine: sqlalchemy.Engine,
                 store: DocumentStore | None, settings: Settings, checkpointer: BaseCheckpointSaver,
                 reasoning_model: BaseChatModel | None = None, today: Callable[[], date] = None) -> None:
        today = today or dhaka_today
        # `today` is the clock behind words like "yesterday"; production always uses the real date. Only tests and
        # the eval harness (whose cases are pinned to dates in the data) replace it.
        self.model, self.kb, self.engine, self.store = model, kb, engine, store
        self.reasoning_model = reasoning_model or model
        self.settings, self.checkpointer, self.today = settings, checkpointer, today

    @classmethod
    def from_settings(cls, settings: Settings) -> "Assistant":
        from langgraph.checkpoint.sqlite import SqliteSaver

        from app.knowledge.structured_kb import load_knowledge_base
        from app.llm.factory import make_chat_model, tier_model
        from app.rag.embeddings import FastEmbedEmbedder
        from app.sql.executor import make_readonly_engine

        if not settings.sql_database_uri:
            raise ValueError("SQL_DATABASE_URI is not set")
        settings.app_state_path.parent.mkdir(parents=True, exist_ok=True)
        saver = SqliteSaver(sqlite3.connect(str(settings.app_state_path), check_same_thread=False))
        store = DocumentStore(settings.chroma_persist_dir, settings.vector_collection_name,
                              FastEmbedEmbedder(settings.embedding_model))
        fast = make_chat_model(settings, "fast")
        same = tier_model(settings, "reasoning") == tier_model(settings, "fast")
        reasoning = fast if same else make_chat_model(settings, "reasoning")
        return cls(model=fast, kb=load_knowledge_base(), engine=make_readonly_engine(settings.sql_database_uri),
                   store=store, settings=settings, checkpointer=saver, reasoning_model=reasoning)

    # ---------------------------------------------------------------------------------------------

    def ask(self, conversation_id: str, message: str, *,
            on_event: Callable[[str, dict], None] | None = None,
            cancel: threading.Event | None = None, exchange_id: str | None = None,
            trace: "Trace | None" = None) -> AssistantReply:
        from app.core.trace import Trace

        trace = trace or Trace.disabled()
        started = time.monotonic()
        as_of = self.today()
        s = self.settings
        emit = on_event or (lambda kind, data: None)
        ctx = ToolContext(
            kb=self.kb, engine=self.engine, store=self.store, settings=s, as_of=as_of, on_event=emit,
            started=started, question=message, trace=trace,
            budget=Budget(max_turns=s.agent_max_turns, max_sql=s.agent_max_sql,
                          deadline=started + s.agent_timeout_sec, max_input_tokens=s.agent_max_input_tokens),
        )
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}
        by_tier = {t: {"input_tokens": 0, "output_tokens": 0} for t in ("fast", "reasoning")}
        language = _answer_language(message, self.kb)
        trace.start(message, language, budget={"turns": s.agent_max_turns, "sql": s.agent_max_sql,
                                               "time": f"{s.agent_timeout_sec}s",
                                               "input_tokens": s.agent_max_input_tokens})
        emit("progress", {"message": "প্রশ্নটি বিশ্লেষণ করা হচ্ছে" if language == "bn" else "Analysing the question"})

        graph = self._build_graph(ctx, usage, as_of, language, cancel, by_tier, conversation_id)
        try:
            out = graph.invoke(
                {"question": message, "messages": [], "answer": None, "repair_used": False, "nudged": False,
                 "forced": False, "forced_notice": False, "stop_reason": None, "halt": None, "guide_added": False},
                config={"configurable": {"thread_id": conversation_id}, "recursion_limit": 100},
            )
        except AskCancelled as err:
            err.usage_by_tier = by_tier
            raise
        answer = FinalAnswer.model_validate(out["answer"])
        reply = AssistantReply(answer=answer, evidence=ctx.evidence, usage=usage,
                               latency_ms=int((time.monotonic() - started) * 1000), llm_calls=ctx.budget.turns,
                               investigation_started=ctx.investigating,
                               calculations=build_calculation_log(answer, ctx.evidence, ctx.results),
                               block_data=build_block_data(answer, ctx.results), usage_by_tier=by_tier)
        emit("final_answer", {"answer": answer.model_dump(), "usage": usage, "latency_ms": reply.latency_ms,
                              "calculations": [c.model_dump() for c in reply.calculations],
                              "investigation_started": reply.investigation_started, "block_data": reply.block_data,
                              "exchange_id": exchange_id, "usage_by_tier": by_tier})
        calls = self._tool_log(out)
        log.info("ask", extra={"fields": {  # one line per question; row counts only, never row values or secrets
            "conversation_id": conversation_id, "exchange_id": exchange_id, "query": message,
            "interpreted_query": answer.interpreted_query, "route": answer.route,
            "execution_mode": answer.execution_mode, "status": answer.status, "language": answer.language,
            "tools": [c.get("name") for c in calls],
            "documents": [e.description for e in ctx.evidence.values() if e.source_type == "document"],
            "sql": [e.content.get("sql") for e in ctx.evidence.values() if e.source_type == "sql"],
            "rows": {k: r.row_count for k, r in ctx.results.items()},
            "analysis": [c["args"].get("operation") for c in calls if c.get("name") == "analyze"],
            "repair_used": bool(out.get("repair_used")), "stop_reason": out.get("stop_reason"), "halt": out.get("halt"),
            "usage_by_tier": by_tier, "llm_calls": ctx.budget.turns, "latency_ms": reply.latency_ms,
        }})
        return reply

    def _latest_dates(self, tables: list[str]) -> dict[str, date]:
        """Latest data date per table, cached for COVERAGE_TTL_SEC (one cheap MAX query per table)."""
        from app.knowledge.coverage import latest_dates

        now, cache = time.monotonic(), self.__dict__.setdefault("_coverage", {})
        stale = [t for t in dict.fromkeys(tables) if t not in cache or now - cache[t][1] > COVERAGE_TTL_SEC]
        if stale:
            found = latest_dates(self.engine, self.kb, stale)
            for t in stale:
                cache[t] = (found.get(t), now)
        return {t: cache[t][0] for t in dict.fromkeys(tables) if t in cache and cache[t][0] is not None}

    @staticmethod
    def _tool_log(out: dict) -> list[dict]:
        return [tc for m in out.get("messages", []) if isinstance(m, AIMessage) for tc in m.tool_calls]

    # ---------------------------------------------------------------------------------------------

    def _build_graph(self, ctx: ToolContext, usage: dict[str, int], as_of: date, language: str,
                     cancel: threading.Event | None = None, by_tier: dict[str, dict[str, int]] | None = None,
                     conversation_id: str = ""):
        by_tier = by_tier if by_tier is not None else {t: {"input_tokens": 0, "output_tokens": 0} for t in ("fast", "reasoning")}
        tools = build_tools(ctx)
        by_name = {t.name: t for t in tools}
        submit_only = [by_name["submit_answer"]]
        kb = self.kb

        def prepare(state: _State) -> dict:
            started_at = time.monotonic()
            turns = [Turn.model_validate(t) for t in state.get("turns", [])]
            bundle = understand(state["question"], kb, as_of, history=[t.user for t in turns])
            figures = {t["id"] for t in kb.glossary.get("terms", []) if t.get("figure")}
            user = build_user_turn(state["question"], bundle, turns, language=language, figures=figures)
            latest = self._latest_dates([m.table for m in bundle.metrics])
            coverage = render_coverage(latest)
            if coverage:
                user += "\n\n" + coverage
            messages = [SystemMessage(build_system_prompt(kb, as_of)), HumanMessage(user)]
            summary = {
                "entities": [f"{c.type} {c.id} {c.name}" for c in bundle.entities],
                "groups": [g.name for g in bundle.groups],
                "ambiguous": [f"{a.span}: {', '.join(c.name for c in a.candidates)}" for a in bundle.ambiguous],
                "metrics": [f"{m.id} -> {m.table}.{m.column}" for m in bundle.metrics],
                "periods": [f"{p.label} ({p.start}..{p.end})" for p in bundle.periods],
                "from_history": [f"{c.type} {c.id}" for c in bundle.from_history],
                "coverage": {t: d.isoformat() for t, d in latest.items()},
            }
            # guardrail (owner: "if yesterday's data is not there, just say so"): every period asked about starts
            # after the latest data of every table that could answer it, so no query can find anything
            tables = {m.table for m in bundle.metrics}
            if bundle.periods and tables and tables <= latest.keys():
                newest = max(latest[t] for t in tables)
                if all(p.start > newest for p in bundle.periods):
                    ctx.trace.step("prepare", input={"question": state["question"], "history_turns": len(turns)},
                                   output={**summary, "guardrail": f"period after latest data ({newest.isoformat()})"},
                                   duration_ms=int((time.monotonic() - started_at) * 1000))
                    return {"messages": messages, "answer": _no_data_answer(bundle, newest, language).model_dump()}
            ctx.trace.step("prepare", input={"question": state["question"], "history_turns": len(turns)},
                           output=summary, duration_ms=int((time.monotonic() - started_at) * 1000))
            return {"messages": messages}

        def check_cancel() -> None:
            if cancel is not None and cancel.is_set():
                raise AskCancelled()

        s = self.settings

        def agent(state: _State) -> dict:
            check_cancel()
            now = time.monotonic()
            remaining = ctx.budget.deadline - now
            if remaining <= 0:  # no call starts once the time budget is spent
                return {"halt": "time limit reached"}
            forced = state.get("forced", False)
            stop = state.get("stop_reason")
            if not forced:
                stop = ctx.budget.exhausted(now)
                forced = stop is not None
            if forced and remaining < s.agent_forced_min_sec:
                return {"halt": stop or "time limit reached", "forced": True}
            messages = list(state["messages"])
            notice = state.get("forced_notice", False)
            if forced and not notice:
                messages.append(HumanMessage(FORCED))  # never send a conversation that ends with the assistant
                notice = True
            model = self.reasoning_model if ctx.investigating else self.model
            tier_timeout = s.agent_inv_timeout_sec if ctx.investigating else s.agent_timeout_sec
            tier = "reasoning" if ctx.investigating else "fast"
            try:
                from app.llm.factory import resolve_provider, tier_model
                provider = resolve_provider(s, tier_model(s, tier))
            except ValueError:  # no model configured (tests with a scripted model)
                provider = None
            pass_timeout = provider in _PER_REQUEST_TIMEOUT_PROVIDERS
            invoke_kwargs = ({"extra_headers": {"x-opencode-session": _opencode_session_id(conversation_id)}}
                             if provider == "opencode_go" else {})
            timeout = max(0.001, min(tier_timeout, remaining))
            ctx.budget.turns += 1
            turn = ctx.budget.turns
            bound = model.bind_tools(submit_only if forced else tools)
            model_name = str(getattr(model, "model_name", None) or getattr(model, "model", "?"))
            waits = list(RATE_LIMIT_BACKOFF)
            while True:
                try:
                    reply = _call_model(bound, messages, timeout, pass_timeout, invoke_kwargs)
                    break
                except AskCancelled:
                    raise
                except ModelTimeout:
                    ctx.trace.step(f"agent.turn {turn}", status="error", output={"halt": "time limit reached during a model call"},
                                   meta=f"tier={tier} provider={provider} model={model_name}")
                    return {"halt": "time limit reached during a model call"}
                except Exception as err:  # provider error: answer with what was found
                    # a rate limit is retried after a wait, while the wait still fits in the time budget
                    if not (_is_rate_limit(err) and waits and time.monotonic() + waits[0] < ctx.budget.deadline):
                        ctx.trace.step(f"agent.turn {turn}", status="error",
                                       output={"halt": f"model call failed: {type(err).__name__}"},
                                       meta=f"tier={tier} provider={provider} model={model_name}")
                        return {"halt": f"model call failed: {type(err).__name__}"}
                    log.warning("rate limited, retrying", extra={"fields": {"wait_s": waits[0], "error": type(err).__name__}})
                    time.sleep(waits.pop(0))
                    check_cancel()
                    timeout = max(0.001, min(tier_timeout, ctx.budget.deadline - time.monotonic()))
            meta = getattr(reply, "usage_metadata", None) or {}
            ctx.budget.input_tokens += int(meta.get("input_tokens", 0))
            usage["input_tokens"] += int(meta.get("input_tokens", 0))
            usage["output_tokens"] += int(meta.get("output_tokens", 0))
            # input tokens the provider served from its prompt cache (0 when it reports none)
            usage["cache_read_tokens"] = usage.get("cache_read_tokens", 0) + int(
                (meta.get("input_token_details") or {}).get("cache_read", 0) or 0)
            # the tier of the model object actually called: one shared model means every token is "fast"
            tier = by_tier["reasoning" if model is self.reasoning_model and model is not self.model else "fast"]
            tier["input_tokens"] += int(meta.get("input_tokens", 0))
            tier["output_tokens"] += int(meta.get("output_tokens", 0))
            ctx.trace.llm(turn, tier=tier, provider=str(provider), model=model_name, messages=messages,
                          reply=reply, usage=meta, cumulative=dict(usage), timeout=timeout)
            return {"messages": [*messages, reply], "forced": forced, "forced_notice": notice, "stop_reason": stop}

        def after_agent(state: _State) -> str:
            if state.get("halt"):
                return "fallback"
            last = state["messages"][-1]
            calls = getattr(last, "tool_calls", []) or []
            names = {c["name"] for c in calls}
            if "submit_answer" in names:
                return "validate"
            if "ask_clarification" in names:
                return "clarify"
            if state.get("forced"):
                return "fallback"
            if calls:
                return "tools"
            return "nudge" if not state.get("nudged") else "force"

        def run_tools(state: _State) -> dict:
            check_cancel()
            last: AIMessage = state["messages"][-1]
            msgs = list(state["messages"])
            contents = run_batch(list(last.tool_calls), ctx, by_name)
            for call, content in zip(last.tool_calls, contents):
                msgs.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
            if ctx.investigating and not state.get("guide_added"):
                msgs.append(HumanMessage(INVESTIGATION_GUIDE))
                return {"messages": msgs, "guide_added": True}
            return {"messages": msgs}

        def nudge(state: _State) -> dict:
            ctx.trace.step("nudge", output={"message": NUDGE})
            return {"messages": [*state["messages"], HumanMessage(NUDGE)], "nudged": True}

        def force(state: _State) -> dict:
            ctx.trace.step("force", output={"stop_reason": "the model did not finish with a tool call"})
            return {"forced": True, "stop_reason": "the model did not finish with a tool call"}

        def _reply_to_calls(msgs: list, last: AIMessage, submit_text: str) -> list:
            for call in last.tool_calls:
                text = submit_text if call["name"] == "submit_answer" else "ignored: submit_answer ends the turn"
                msgs.append(ToolMessage(content=text, tool_call_id=call["id"], name=call["name"]))
            return msgs

        def validate(state: _State) -> dict:
            last: AIMessage = state["messages"][-1]
            call = next(c for c in last.tool_calls if c["name"] == "submit_answer")
            try:
                answer = FinalAnswer.model_validate(_without_null_block_fields(call["args"].get("answer", call["args"])))
            except ValidationError as err:
                answer, findings = None, [f"the answer does not match the schema: {str(err)[:800]}"]
            else:
                answer = autofix(answer, ctx.evidence, kb)  # one-fix problems: no repair call for them
                findings = validate_answer(answer, ctx.evidence, ctx.results, kb, state["question"])
            if not findings:
                ctx.trace.step("validate", output={"findings": [], "status": answer.status})
                return {"answer": answer.model_dump()}
            if not state.get("repair_used"):  # one repair even when the limits forced the answer (time-bounded)
                text = "Not accepted. Fix these problems and call submit_answer again:\n- " + "\n- ".join(findings)
                ctx.trace.step("validate", status="repair", output={"findings": findings})
                return {"messages": _reply_to_calls(list(state["messages"]), last, text), "repair_used": True}
            if answer is None:
                ctx.trace.step("validate", status="failed", output={"findings": findings})
                return {"answer": None, "stop_reason": "the answer could not be validated"}
            bad = unverified_numbers(answer, ctx.evidence, ctx.results, state["question"], kb)
            cleaned = strip_unverified(answer, bad) if bad else answer  # "partial" only when something was removed
            from app.agent.comparisons import UNCHECKED, comparison_findings

            kept = [c for c in cleaned.source_comparisons if not comparison_findings(c, ctx.evidence, ctx.results, state["question"])]
            if len(kept) < len(cleaned.source_comparisons):  # never drop a comparison silently
                note = UNCHECKED.get(cleaned.language, UNCHECKED["en"])
                cleaned = cleaned.model_copy(update={"limitations": [*cleaned.limitations, note]})
            cleaned = cleaned.model_copy(update={
                "source_comparisons": kept,
                "entities": [e for e in cleaned.entities if kb.has_entity(e.type, e.id)],
                "blocks": [b for b in cleaned.blocks if getattr(b, "evidence_ref", None) in (None, *ctx.evidence)],
                "evidence_refs": [e for e in cleaned.evidence_refs if e in ctx.evidence],
            })
            ctx.trace.step("validate", status="cleaned", output={"findings": findings, "removed_unverified": bool(bad),
                                                                 "status": cleaned.status})
            return {"answer": with_required_citations(cleaned, ctx.evidence).model_dump()}

        def after_validate(state: _State) -> str:
            if state.get("answer") is not None:
                return "finalize"
            last = state["messages"][-1]
            if isinstance(last, ToolMessage) and str(last.content).startswith("Not accepted"):
                return "agent"  # a repair was just asked for, even if the limits had already forced the answer
            return "fallback" if state.get("stop_reason") else "agent"

        def clarify(state: _State) -> dict:
            call = next(c for c in state["messages"][-1].tool_calls if c["name"] == "ask_clarification")
            question = state["question"]
            text = call["args"].get("question", "")
            options = [o for o in call["args"].get("options") or [] if not unverified_in_text(o, question)]
            bad = unverified_in_text(text, question)
            if bad:  # a clarification cites no evidence, so it may not state figures (spec §4.5 rule 4)
                text = strip_sentences(text, bad)
            if not text.strip():
                text = "আপনার প্রশ্নটি একটু স্পষ্ট করে বলবেন?" if language == "bn" else "Could you clarify your question?"
            if options:
                text += "\n" + "\n".join(f"- {o}" for o in options)
            ans = FinalAnswer(route="clarification", execution_mode=None, status="ambiguous", language=language,
                              answer_text=text)
            ctx.trace.step("clarify", output={"question": text, "options": options})
            return {"answer": ans.model_dump()}

        def fallback(state: _State) -> dict:
            reason = state.get("halt") or state.get("stop_reason") or "the limits were reached"
            text = (f"নির্ধারিত সীমার মধ্যে উত্তর সম্পূর্ণ করা যায়নি ({reason})। যা পাওয়া গেছে তা নিচে দেখানো হলো।"
                    if language == "bn" else f"I could not finish within the limits ({reason}). What was found is shown below.")
            blocks, refs = [], []
            for qid, res in ctx.results.items():
                if ctx.evidence[qid].execution_status == "success":
                    rows = [[c if isinstance(c, (int, float, str)) or c is None else str(c) for c in r] for r in res.rows[:FALLBACK_ROWS]]
                    blocks.append(Table(type="table", columns=res.columns, rows=rows, evidence_ref=qid))
                    refs.append(qid)
            ans = FinalAnswer(route="sql_analytics" if refs else "rag", execution_mode=None, status="partial",
                              language=language, answer_text=text, blocks=blocks, evidence_refs=refs,
                              limitations=[f"Stopped early: {reason}."])
            ctx.trace.step("fallback", status="partial", output={"reason": reason, "evidence_refs": refs})
            return {"answer": ans.model_dump()}

        def finalize(state: _State) -> dict:
            ans = FinalAnswer.model_validate(state["answer"])
            # comparisons are judged by code; disagreements are always surfaced, never decided (owner decision H1)
            if ans.source_comparisons:
                from app.agent.comparisons import comparison_limitation, judge

                judged = [judge(c, kb) for c in ans.source_comparisons]
                notes = [n for c in judged if (n := comparison_limitation(c, ctx.evidence, ans.language))]
                ans = ans.model_copy(update={"source_comparisons": judged,
                                             "limitations": [*ans.limitations, *(n for n in notes if n not in ans.limitations)]})
            # the mode is what actually happened, not the model's claim (multi is only a fallback label)
            if ctx.investigating:
                ans = ans.model_copy(update={"execution_mode": "investigation"})
            elif ans.execution_mode == "investigation":
                ans = ans.model_copy(update={"execution_mode": "multi"})
            period = next((b.period for b in ans.blocks if getattr(b, "period", None)), None)
            turn = Turn(user=state["question"], answer_text=ans.answer_text, entities=ans.entities, period=period)
            turns = [*state.get("turns", []), turn.model_dump()][-MAX_HISTORY:]
            ctx.trace.step("finalize", output={
                "route": ans.route, "execution_mode": ans.execution_mode, "status": ans.status,
                "language": ans.language, "answer_text": ans.answer_text, "blocks": [b.type for b in ans.blocks],
                "evidence_refs": ans.evidence_refs, "limitations": ans.limitations,
            })
            return {"turns": turns, "answer": ans.model_dump()}

        g = StateGraph(_State)
        for name, fn in [("prepare", prepare), ("agent", agent), ("tools", run_tools), ("nudge", nudge),
                         ("force", force), ("validate", validate), ("clarify", clarify), ("fallback", fallback),
                         ("finalize", finalize)]:
            g.add_node(name, fn)
        g.add_edge(START, "prepare")
        g.add_conditional_edges("prepare", lambda st: "finalize" if st.get("answer") else "agent", ["finalize", "agent"])
        g.add_conditional_edges("agent", after_agent, ["validate", "clarify", "fallback", "tools", "nudge", "force"])
        g.add_edge("tools", "agent")
        g.add_edge("nudge", "agent")
        g.add_edge("force", "agent")
        g.add_conditional_edges("validate", after_validate, ["finalize", "fallback", "agent"])
        g.add_edge("clarify", "finalize")
        g.add_edge("fallback", "finalize")
        g.add_edge("finalize", END)
        return g.compile(checkpointer=self.checkpointer)
