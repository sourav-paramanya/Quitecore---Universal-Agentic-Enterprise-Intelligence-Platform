# Quitecore – Universal Agentic Enterprise Intelligence Platform

An agentic enterprise intelligence platform that lets people ask questions in natural language and get evidence-backed answers drawn from company documents, operational SQL databases, and multi-step analytical investigation. It combines Generative AI, Retrieval-Augmented Generation (RAG), autonomous analytics, and generative UI.

> **Status:** Design and architecture phase. The detailed architecture and implementation plan lives in [docs/Enterprise Knowledge & Analytics Assistant.md](docs/Enterprise Knowledge & Analytics Assistant.md). Source code, setup instructions, and run commands will be added as the implementation lands.

## Overview

The platform unifies three kinds of knowledge behind one conversational interface:

| Knowledge source | Contents | Used for |
| --- | --- | --- |
| **Structured Knowledge DB** | Database schemas, business entities, aliases, metric definitions, business rules | Understanding what the operational data contains and how users refer to it |
| **Document Vector DB** | Company profiles, annual reports, policies, manuals, project documents | General company and organizational questions |
| **Operational SQL DB** | Gas distribution, oil sales, gas production, organization- and sector-wise reports | Source of truth for structured business data |

Rather than generating SQL for every question, a Supervisor decides which workflow should handle each request and the system answers only from evidence it can trace back to a source.

## Key capabilities

- **Company knowledge:** answers from PDFs, reports, manuals, and policies, with document citations.
- **Database intelligence:** retrieves operational data through validated, read-only SQL.
- **Data analytics:** calculations, comparisons, aggregations, and statistical analysis.
- **Autonomous investigation:** iterative, multi-step analysis across several queries and Python-based analytics.
- **Hybrid intelligence:** combines document knowledge with structured database results.
- **Banglish understanding:** handles Banglish input, spelling variations, synonyms, and entity aliases (for example, `padma meghna tel bikri koto`).
- **Evidence verification:** checks answers against retrieved documents and executed queries.
- **Honest responses:** states when information is unavailable, incomplete, or ambiguous instead of guessing.

## Architecture

```
User → FastAPI → Query Understanding → Supervisor → Workflow → Evidence Aggregation → Answer Validation → Response → User
```

The system is organized in five layers:

1. **User Interaction Layer:** FastAPI entry point with streaming (SSE) responses.
2. **Query Understanding Layer:** preserves the original query, normalizes entities, and detects ambiguity.
3. **Agent Orchestration Layer:** a Supervisor routes requests and maintains shared workflow state (LangGraph).
4. **Knowledge & Analytics Layer:** a shared Knowledge Service, SQL execution, and Pandas-based analytics.
5. **Evidence Validation & Response Layer:** common evidence format, answer-status validation, and final response generation.

### Workflows

| Workflow | Handles | Example |
| --- | --- | --- |
| **Company Knowledge (RAG)** | General organizational questions | "What does the travel policy say?" |
| **Direct SQL** | Simple, single-query database questions | "Sales of Meghna Oil on 6 August 2026" |
| **Comparative Analytics** | Multi-query comparisons and calculations | "Compare gas distribution between companies over six months" |
| **Autonomous Investigation** | Complex trend and root-cause questions | "Why did gas distribution drop in a particular month?" |
| **Hybrid** | Questions needing both documents and SQL | "Did actual gas distribution meet the target in the annual report?" |

Routing is based on the actual information requirements of the question, not on keywords.

### Investigation loop

```
Planner → SQL Generator → SQL Validator → SQL Executor → Python Analytics → Analyst → Evidence Evaluator
```

If evidence is insufficient, the loop returns to the Planner. Investigations run under explicit limits (starting values: 5 iterations, 10 SQL queries), and generated Python runs in a restricted environment with read-only inputs, CPU and memory limits, a timeout, and no unrestricted filesystem or network access.

### Answer status

Every answer is labelled as one of:

- **Supported:** sufficient evidence exists.
- **Partial:** some parts are supported and others are missing.
- **Not Found:** the information is unavailable in the searched sources.
- **Ambiguous:** the question cannot be interpreted reliably.

## Design principles

1. Preserve the original user query.
2. Never assume every question requires SQL, or every question requires RAG.
3. Use deterministic code for entity matching, validation, calculations, permissions, and execution controls.
4. Use LLMs for reasoning, planning, and interpretation.
5. Keep every important finding traceable to its source.
6. Never fabricate missing information.
7. Bound autonomous execution to control cost and prevent infinite loops.

## Planned project structure

```
app/
├── api/          # FastAPI routes and schemas
├── agents/       # query understanding, supervisor, SQL, RAG, analytical, hybrid, response
├── knowledge/    # structured KB, vector store, document ingestion, Knowledge Service
├── analytics_engine/  # Pandas executor, calculations, statistics, visualization
├── evidence/     # evidence collection, validation, citations, knowledge-gap detection
├── workflows/    # LangGraph graphs for each workflow
├── state/        # main and investigation state
├── tools/        # SQL executor, document retriever, analytics tools
└── core/         # config, logging, security, exceptions
```

This is the proposed logical structure; existing working modules should be reused and refactored rather than rewritten.

## Getting started

Requires Python 3.12 and network access to the operational PostgreSQL database.

```bash
# 1. Install (once)
python -m venv venv
venv/Scripts/activate            # Windows (Git Bash: source venv/Scripts/activate); Linux/macOS: source venv/bin/activate
pip install -e ".[dev]"

# 2. Configure: copy the example and fill in LLM_MODEL, an API key, and SQL_DATABASE_URI
cp .env.example .env

# 3. Index the documents in data/docs (once, and again whenever documents change)
python -m app.ingest ingest

# 4. Run the API, then open http://127.0.0.1:8000/ for the demo chat (http://127.0.0.1:8000/docs for the API docs).
#    Open that address, not the HTML file and not http://0.0.0.0:8000 (unreachable on Windows).
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
# or, with APP_HOST / APP_PORT from .env:  python -m app
```

Only `provider/model` and its key are needed for the LLM, e.g. `LLM_MODEL=gemini/gemini-3.5-flash-lite` and
`LLM_API_KEY=...` (prefixes: `gemini`/`google`, `openai`, `anthropic`/`claude`, `opencode-go`/`opencode_go`/`opencode`,
`openai_compatible`). The prefix may be left out when the name tells the provider (`gemini-*`, `claude-*`, `gpt-*`/`o*`).
A provider-specific key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENCODE_API_KEY`) wins over
`LLM_API_KEY`. OpenCode Go uses its own endpoint by default (`OPENCODE_BASE_URL` overrides it); for another
OpenAI-compatible service use `openai_compatible/<model>` and set `LLM_BASE_URL`; see `.env.example` for every setting.
OpenCode Go requests send the required stable per-conversation session header automatically.

With conda, use the project's environment instead of step 1: `conda activate ./venv` (it is a conda environment), or
create one with `conda create -n quitecore python=3.12 -y && conda activate quitecore && pip install -e ".[dev]"`.

**Checks and evaluation:**

```bash
python -m pytest -q                                  # tests (offline)
QUITECORE_LIVE_LLM=1 python -m pytest tests/live -q  # smoke test against the configured LLM
python -m evals validate                             # check the eval dataset against the knowledge DB
python -m evals run --pipeline oracle                # eval harness self-check (no LLM)
python -m evals run --pipeline assistant             # live baseline: the 154 eval questions through the assistant
python -m evals understand                           # offline understanding eval (no LLM)
curl -s http://127.0.0.1:8000/ready                  # is the running service ready?
```

## API for the UI

This repository is the backend. The real UI is built separately against the endpoints below; `GET /` serves a single
demo page for trying them. Everyone sees the same data.

**No API key.** A chat is identified only by `user_id` + `session_id` (each 1–128 characters: letters, digits, `_`
`.` `@` `-`). Anyone who can reach the server can ask questions and read a session's history if they know its ids, and
can read `/usage`: run it on an internal network only.

| Endpoint | What it does |
|---|---|
| `POST /chat` | Ask a question; the answer streams as Server-Sent Events. Body: `{"user_id": "...", "session_id": "...", "message": "..."}` (message ≤ 4000 chars). The same `session_id` of two users never mixes. |
| `POST /chat/sync` | Same question, one JSON response (the `final_answer` payload below). |
| `GET /sessions/{user_id}/{session_id}` | Every past exchange of a session, oldest first: `exchange_id`, `created_at`, `question`, `outcome` (`answered` / `error` / `cancelled`), `reply` (the `/chat/sync` payload; null unless answered). 404 if unknown. |
| `GET /usage?from=YYYY-MM-DD&to=YYYY-MM-DD` | Questions, outcomes and tokens per UTC day (inclusive; default the last 30 days) and in `total`, with `cost` when token prices are set (otherwise `cost: null` and a `cost_note`). |
| `GET /health` | Liveness: `{"status": "ok"}`. |
| `GET /ready` | Readiness: 200 when the assistant is built and the database, document store, LLM settings and app state work; 503 with `"status": "degraded"` and per-check results otherwise. |

**SSE events of `POST /chat`:**
- `progress`: `{"message"}`, and `{"plan"}` when an investigation starts.
- `tool`: `{"name", "summary"}` for each tool step.
- `final_answer`: `{exchange_id, answer, usage, usage_by_tier, latency_ms, calculations, investigation_started, block_data}`.
  - `answer` holds `status`, `route`, `execution_mode`, `language`, `answer_text` (Markdown), `blocks` (metric cards, tables, charts, citations; chart kinds: `bar`, `line`, `area`, `stacked_bar`, `stacked_area`, `pie`, `donut`, `scatter`, `histogram`, `box`, `heatmap`, `funnel`, `bullet`; a chart names columns of the table in `block_data[evidence_ref]` through `x` and `y`, which mean different things per kind, see `BlockSpec` in `app/agent/tools.py`), `source_comparisons` and `limitations`.
  - `block_data` holds the rows behind each chart block.
- `error`: `{"message"}`. Internal details are never sent.

**Settings** (environment or `.env`):
- `CORS_ORIGINS`: comma-separated browser origins allowed to call the API. Empty means CORS is off.
- `APP_HOST`, `APP_PORT`: where `python -m app` listens (with `uvicorn app.main:app` pass `--host`/`--port`).
- `LOG_LEVEL`: logs are JSON lines on stdout, one `ask` line per question.
- `FAST_PRICE_IN_PER_1M`, `FAST_PRICE_OUT_PER_1M`, `REASONING_PRICE_IN_PER_1M`, `REASONING_PRICE_OUT_PER_1M`, `PRICE_CURRENCY`: token prices per one million tokens, per model tier.
- `APP_STATE_PATH`: the SQLite file for conversation memory and the exchange history.
- `TRACE_ENABLED`, `TRACE_LOG_DIR`, `TRACE_TEXT_CHARS`, `TRACE_DATE_TIMEZONE`: the per-date request trace (see below).

**Per-date trace logs:**

Every question is traced to `logs/YYYY-MM-DD.log` (one file per day, in `TRACE_DATE_TIMEZONE`, default `Asia/Dhaka`). Each request is a block with its `user_id`, `session_id` and `exchange_id`, then one entry per step — `prepare`, every `agent.turn` (model, provider, messages, tool calls and per-call input/output tokens with the running total), every `tool.*` call (args + result), `validate`, `clarify`/`fallback`/`finalize` — and a `REQUEST END` footer with latency, per-tier token totals and cost. Text is truncated to `TRACE_TEXT_CHARS` (default 4000) and API keys/tokens/DSN passwords are redacted; credentials are never written. Set `TRACE_ENABLED=false` to turn it off.

**Run with Docker:**

```bash
docker build -t quitecore .
docker run --env-file .env -p 8000:8000 -v ./data:/app/data -v quitecore-models:/models quitecore
```

`data/` holds the app state, the document index and the source documents. The container runs as uid 1000, so on a Linux host make the folder writable first: `mkdir -p data && sudo chown -R 1000:1000 ./data` (Docker Desktop on Windows/macOS needs no change). `/models` caches the embedding model, which is downloaded on first start. `knowledge_db/` is baked into the image; mount a volume over `/app/knowledge_db` to change vocabulary without a rebuild.

## Technology

- **Backend:** FastAPI
- **Orchestration:** LangGraph
- **Analytics:** Pandas / Python
- **Databases:** operational SQL database, structured knowledge database, document vector database
- **Streaming:** Server-Sent Events (SSE)

## Security and reliability

- Read-only database credentials for analytical queries.
- SQL validation (permitted tables and columns, read-only, valid joins and date filters) before execution.
- Query timeouts and row limits.
- Restricted Python execution for generated analysis code.
- Document-level access controls and sensitive-data filtering.
- Retries only for appropriate transient failures; explicit handling of empty, malformed, or conflicting results.
- Logging of workflow decisions, generated SQL, row counts, validation status, token usage, and latency, without credentials or unnecessarily sensitive business data.

## Roadmap

1. **Knowledge infrastructure:** organize the structured knowledge DB and document vector DB, standardize metadata, implement the shared Knowledge Service, entity and alias resolution, and Banglish normalization.
2. **Query understanding and Supervisor:** original-query preservation, intent classification, entity resolution, ambiguity detection, routing.
3. **Direct SQL and RAG:** stable SQL generation and validation, document retrieval with citations, grounded and honest responses.
4. **Comparative analytics:** SQL-to-Pandas pipeline, calculation tools, comparison and trend analysis.
5. **Autonomous investigation:** planner, iterative SQL execution, Python analytics, analyst and evidence evaluator, execution budgets.
6. **Hybrid workflow:** combined document and SQL retrieval, unified evidence aggregation, cross-source validation.
7. **Production readiness:** SSE streaming, observability, access control, performance optimization, token and cost monitoring, evaluation suite.

## Evaluation

The system will be tested against a curated question set covering general company knowledge, simple SQL, Banglish input, typo tolerance, comparative analytics, investigations, hybrid questions, missing information, ambiguous questions, and evidence validation.

Key metrics include intent classification accuracy, entity resolution accuracy, SQL execution success and correctness, RAG retrieval precision, citation accuracy, calculation correctness, unsupported-answer rate, investigation completion rate, response latency, and cost per question.

## Documentation

- [Enterprise Knowledge & Analytics Assistant – Architecture & Implementation Plan](docs/Enterprise%20Knowledge%20%26%20Analytics%20Assistant.md)

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
