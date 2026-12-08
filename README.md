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
