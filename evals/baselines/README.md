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

### 2026-12-09 (run 2) — same model, after the block-schema / forced-repair / token-budget fix (`f7ce60e`)

Report: `evals/reports/20261209-154803-assistant.md`.

| Measure | Run 1 | Run 2 |
|---|---|---|
| Overall | 20/154 (13.0%) | **39/154 (25.3%)**; 39/127 (30.7%) without rate-limited cases |
| By category | — | direct_sql 20/47, company_knowledge 10/27, ambiguous 3/10, out_of_scope 3/5, comparison 2/26, hybrid 1/13, investigation 0/14, unanswerable 0/12 |
| False 'supported' | 1.3% | 7.4% (target ≤ 5%) |
| Latency p50 / p95 (s) | single 5.45 / 8.95 | single 4.26 / 11.14, multi 9.52 / 15.11, investigation 15.67 / 30.48 |
| Avg LLM calls / input tokens | 5.4 / 50,315 | 5.6 / 56,339 |
| Checks | citations 0%, must_mention 0%, status 20% | citations 70%, must_mention 90%, status 55%, numbers 64%, entities 52%, route 66%, execution_mode 44% |

Remaining failure causes:
1. **Provider rate limit: 27/154** answers stopped with `GoogleRateLimitError` (no retry with back-off; these show as
   route `rag`, mode null).
2. **Unverified numbers removed: 32** answers (e.g. counts and totals the model wrote that are not in the evidence).
3. **Label disagreements:** execution_mode multi→single (30), route hybrid↔sql_analytics (15), clarification expected
   but answered (5).
4. Only 9 answers still failed validation outright (was 112).

### 2026-12-09 — Gemini `gemini-3.5-flash-lite` (both tiers), `intfloat/multilingual-e5-large`

Report: `evals/reports/20261209-144145-assistant.md`. **Not a fair measure of the model**: two defects found by this run
block most answers (below); rerun after fixing them.

| Measure | Value |
|---|---|
| Overall | **20/154 (13.0%)** |
| By category | ambiguous 4/10, company_knowledge 0/27, comparison 0/26, direct_sql 8/47, hybrid 0/13, investigation 2/14, out_of_scope 4/5, unanswerable 2/12 |
| By language | banglish 5/51, bn 6/40, en 9/61, mixed 0/2 |
| False 'supported' | 2/154 (1.3%) |
| Latency p50 / p95 (s) | single 5.45 / 8.95, multi 6.36 / 9.88, investigation 10.83 / 25.77 |
| Avg LLM calls / input tokens | 5.4 / 50,315 |
| Weakest checks | citations 0%, must_mention 0%, entities 8.7%, execution_mode 17.0%, status 20.1% |

Why: 129/154 answers ended `partial` — 112 "the answer could not be validated", 14 "token limit reached". The model
usually found the right figures (numbers check 57.9%, e.g. Padma 10,439 MT) but its `submit_answer` blocks had invented
shapes:
1. **Gemini never sees the block schemas.** langchain-google-genai drops `$defs` and the discriminated union, so
   `answer.blocks` reaches Gemini as an array of strings.
2. **`AGENT_MAX_INPUT_TOKENS=40000` is reached after 4–6 calls** (~9k tokens per call), which forces the final answer
   and leaves no repair turn for a schema error.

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
