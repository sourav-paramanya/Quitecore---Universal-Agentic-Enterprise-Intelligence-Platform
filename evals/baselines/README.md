# Assistant baselines

One entry per baseline run of `python -m evals run --pipeline assistant`. Record the date, the provider and model
(`LLM_PROVIDER`, `FAST_LLM_MODEL`), the embedding model, and from the report: overall pass rate, pass rate by category,
false 'supported' rate, latency p50/p95 per mode, average LLM calls and tokens, and the top failing checks.

Phase 2 "done" targets (spec §6): overall ≥ 70%, direct_sql ≥ 80%, false 'supported' ≤ 5%, no unverified number shown.

## Before the first run

1. Configure a provider in `.env`: `LLM_PROVIDER` (openai | anthropic | google_genai | openai_compatible),
   `LLM_API_KEY`, `LLM_BASE_URL` (openai_compatible only), `FAST_LLM_MODEL`, `REASONING_LLM_MODEL`.
2. Set `EMBEDDING_MODEL` to a multilingual model (the current `.env` value `BAAI/bge-small-en-v1.5` is English-only).
   Pick it with `python -m app.ingest compare --models intfloat/multilingual-e5-large
   sentence-transformers/paraphrase-multilingual-mpnet-base-v2 sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   (downloads the models; slow the first time).
3. `python -m app.ingest ingest` to load `data/docs` into Chroma.
4. `QUITECORE_LIVE_LLM=1 python -m pytest tests/live -q` (smoke test), then `python -m evals run --pipeline assistant`.

## Runs

_None yet._
