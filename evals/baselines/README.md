# Assistant baselines

One entry per baseline run of `python -m evals run --pipeline assistant`. Record the date, the provider and model
(`LLM_PROVIDER`, `FAST_LLM_MODEL`), the embedding model, and from the report: overall pass rate, pass rate by category,
false 'supported' rate, latency p50/p95 per mode, average LLM calls and tokens, and the top failing checks.

Phase 2 "done" targets (spec §6): overall ≥ 70%, direct_sql ≥ 80%, false 'supported' ≤ 5%, no unverified number shown.

## Before the first run

1. Configure the LLM in `.env` (see `.env.example`): `LLM_MODEL` and `LLM_API_KEY` are enough; `LLM_PROVIDER` (openai | anthropic | google_genai | openai_compatible) is optional,
   `LLM_API_KEY`, `LLM_BASE_URL` (openai_compatible only), `FAST_LLM_MODEL`, `REASONING_LLM_MODEL`.
2. Set `EMBEDDING_MODEL` to a multilingual model (the current `.env` value `BAAI/bge-small-en-v1.5` is English-only).
   Pick it with `python -m app.ingest compare --models intfloat/multilingual-e5-large
   sentence-transformers/paraphrase-multilingual-mpnet-base-v2 sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   (downloads the models; slow the first time).
3. `python -m app.ingest ingest` to load `data/docs` into Chroma.
4. `QUITECORE_LIVE_LLM=1 python -m pytest tests/live -q` (smoke test), then `python -m evals run --pipeline assistant`.

## Runs

_None yet._

## Understanding (offline)

`python -m evals understand` — deterministic understanding bundle only (no LLM). 147 cases, 2026-12-09.

| Measure | Before data fixes | After data fixes | After final review | Target (Phase 3 spec §6) |
|---|---|---|---|---|
| Entity recall (vs `expected.mentions`) | 100.0% | 100.0% | 100.0% | ≥ 90% |
| Entity recall, typo cases | 100.0% | 100.0% | 100.0% | ≥ 80% |
| Entity precision | 45.6% (bn 22.1%) | 66.5% (bn 65.5%) | 67.7% | — |
| Periods correct (extra periods now count as wrong) | 93/96 (96.9%) | 96/96 (100%) | 96/96 (100%) | 100% |
| Metrics found | 79/88 (89.8%) | 87/88 (98.9%) | 88/88 (100%) | ≥ 90% |

Data fixes (all draft vocabulary, no per-question code): time phrases "gato mashe", "ager {n} mash", "ei orthobochore";
metric aliases "sell", "supplies"/"supplied", "খাতে", "receive", "ট্রান্সমিশন"; Bangla generic words (গ্যাস, তেল, কোম্পানি …);
draft alias "জিটিসিএল". Code fixes: a full multi-word name made of common words still matches; Bangla case endings are
stripped only when 3+ letters remain; the danda "।" separates words; the "entity word is not a metric word" filter was removed
(it hid condensate).

Final-review fixes: month names no longer match inside words (মে in মেঘনা/মেট্রিক, march in marching); invalid dates are skipped; "fy" needs a word boundary; distribution/transmission companies make their metric the first reading of a generic word like "supply" (metrics.json `related_entities`); country/institution words are generic.

Formerly known miss (fixed by `related_entities`): cp-016 ("Titas Gas's average daily supply") is distribution, but the bare word "supply" maps to `gas_supply`;
telling them apart needs context, which is left to the LLM.

## Retrieval (offline, Phase 5)

`python -m app.ingest compare` on the 31 eval questions that cite a document page (hit@5: the cited page among the top 5
chunks), 2026-12-09, chunk size 1200 / overlap 200, `data/docs` (1 PDF, 11 pages).

| Embedding model | hit@5 |
|---|---|
| `intfloat/multilingual-e5-large` | **31/31 (100%)** |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 24/31 (77.4%) |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | not measured: download failed (no space left on device) |
| `BAAI/bge-small-en-v1.5` (current `.env` value, English-only) | not measured |

Winner: `intfloat/multilingual-e5-large` (already the code default). The owner's `.env` still sets
`EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`; change it to `EMBEDDING_MODEL=intfloat/multilingual-e5-large`.
Ingested with the winner: 32 chunks in Chroma (`data/chroma`).
