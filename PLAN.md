# RAG Pipeline with Hybrid Search & Verified Citations — Build Plan

**Purpose:** Learning + portfolio project. Production-style RAG over a docs corpus with hybrid search (BM25 + dense), reranking, grounded generation, and *verified* citations — with eval numbers proving each stage's improvement.

**This plan is written to be executed one milestone at a time**, with explicit tasks, file targets, interfaces, and acceptance criteria for each stage. Don't move on to the next milestone until the current one's acceptance criteria pass.

---

## Progress

| Milestone | Status | Commit |
|---|---|---|
| M0 Scaffold & infrastructure | ✅ Done 2026-07-28 | `1d94aea` |
| M1 Ingestion & indexing | ✅ Done 2026-07-28 | `0716761` |
| M2 Eval set & harness | ✅ Done 2026-08-02 | `544980e` |
| M3 Dense baseline + naive generation | ✅ Done 2026-08-02 | `c9bd9b2` — hit@5 0.829, MRR 0.639, answer 0.829, refusal 0.000, no-retrieval control 0.429 |
| M4 Hybrid search (sparse + RRF) | ⚠️ Measured, criterion not met 2026-08-02 | — hybrid hit@5 0.844, MRR 0.675 vs dense 0.867/0.686; `exact_term` unchanged bit-for-bit; net regression (0 fail→pass, 1 pass→fail) — see README |
| M5 Reranking (cross-encoder) | ✅ Done 2026-08-02 | `0d6a52e` — hit@5 0.911, MRR 0.867 (vs hybrid 0.844/0.675); rerank latency 13.9s median/query on CPU vs 100ms for retrieval — see README |
| M6 Grounded generation | ✅ Done 2026-08-03 | — refusal accuracy 0.857 (6/7, target 5/6 read as a rate); answer accuracy 0.822 vs naive's 0.889 on the same M5 retriever, 0 real regression after excluding a pre-flagged substring-scoring artifact (3 flips, all missing one literal token like `BackgroundTasks`) — see README |
| M7 Citation verification | ✅ Done 2026-08-03 | `0484bc3` — drop rate 0.000 (0/84 sentences), citation precision 1.000 (103 shown); answer accuracy 0.800 vs M6's 0.822, 0 real regression (the one flip, `q016`, is the same substring-scoring artifact class M3/M6 already named, not a verification-caused drop — nothing was actually dropped for it); 1.93 entailment calls/answer, ~31.5k/1.1k tokens attributable to verification — see README |
| M8 API, minimal UI, README | ✅ Done 2026-08-03 | — `POST /query` full-trace endpoint (sparse/dense/fused/reranked candidates, refusal/sufficiency, cited + dropped sentences, per-stage latency, tokens) + single-file `ui/index.html` pipeline viewer served at `GET /`; verified live against a real answerable query (correctly cited, fully verified) and a real refused one (accurate refusal reason, sparse legitimately returned zero candidates) — see README |

Deviations from the original plan are logged inline in each milestone below, plus the Obsidian vault's `rag-pipeline-decisions` note (stack choices — notably: OpenAI instead of Anthropic for generation, decided after M0).

## How to use this plan

1. **One milestone at a time.** Before implementation starts on a milestone, write out your understanding of that milestone's concept note(s) in the Obsidian vault (`D:\Obsidian\RAG Pipeline`) — from memory, before seeing any code.
2. **Author the eval questions yourself (Milestone 2).** Candidates can be drafted quickly, but verify every question and gold answer against the corpus by hand. Model-authored ground truth defeats the purpose of the eval.
3. **Review every diff line by line.** Be able to explain every line before committing — that's the actual point of building this by milestone instead of all at once.
4. **Commit at the end of every milestone** with the eval numbers in the commit message (from M3 onward).
5. **Standing rules for the whole build:** no new dependencies without a deliberate decision; stop and think when a spec is ambiguous rather than guessing; never mark a task done without running its tests.

---

## Global conventions (locked in at Milestone 0)

- **Language/runtime:** Python 3.11+. Dependency management with `uv` (or plain `pip` + `requirements.txt` if uv unavailable).
- **Frameworks:** FastAPI, Pydantic v2, pytest. **No LangChain / LlamaIndex** — all retrieval logic implemented directly. This is deliberate: transparency and learning value.
- **Database:** Postgres 16 + pgvector, via `docker-compose`. All schema changes in numbered SQL migration files under `migrations/` (no ORM auto-migrations).
- **Embeddings:** `sentence-transformers` with `BAAI/bge-small-en-v1.5` (384-dim), behind an `EmbeddingProvider` interface so it can be swapped later.
- **Generation LLM:** OpenAI API, behind an `LLMProvider` interface. `temperature=0` during eval runs. Exact model IDs (one capable model for generation, one cheap model for the sufficiency/entailment judge) are chosen in Milestone 3.
- **Reranker:** `sentence-transformers` CrossEncoder `BAAI/bge-reranker-base` (local, no API key).
- **Config:** `.env` + `pydantic-settings`. No hardcoded keys or connection strings anywhere.
- **Code standards:** type hints on all public functions; docstrings explain *why*, not *what*; each module gets unit tests; `pytest -q` must be green before a task counts as done.
- **Determinism:** fixed model versions, temperature=0 in eval, stable sort tiebreaks in fusion.

## Target repo layout

```
rag-pipeline/
├── PLAN.md                  # this file
├── docker-compose.yml
├── pyproject.toml
├── .env.example
├── migrations/
│   └── 001_init.sql
├── src/
│   ├── config.py
│   ├── db.py                # connection pool, helpers
│   ├── providers/
│   │   ├── embeddings.py    # EmbeddingProvider interface + BGE impl
│   │   └── llm.py           # LLMProvider interface + OpenAI impl
│   ├── ingestion/
│   │   ├── parser.py        # markdown → ParsedDoc
│   │   ├── chunker.py       # structure-aware chunking
│   │   └── run.py           # CLI: parse → chunk → embed → index
│   ├── retrieval/
│   │   ├── dense.py
│   │   ├── sparse.py
│   │   ├── fusion.py        # RRF
│   │   └── rerank.py
│   ├── generation/
│   │   ├── schemas.py       # structured answer models
│   │   ├── sufficiency.py
│   │   └── generate.py
│   ├── verification/
│   │   └── entailment.py
│   └── api/
│       └── main.py          # FastAPI app
├── eval/
│   ├── eval_set.json
│   ├── run_eval.py
│   └── results.jsonl        # append-only, one row per run
├── ui/
│   └── index.html           # single-file static UI (M8)
├── tests/
└── docs/corpus/             # the ingested corpus (gitignored or submodule)
```

---

## Milestone 0 — Scaffold & infrastructure

**Goal:** Empty but runnable project: DB up, schema applied, config loading, one passing test.

**Tasks**
1. Init repo, `pyproject.toml`, `.env.example` (`DATABASE_URL`, `OPENAI_API_KEY`), `.gitignore`.
2. Write down the Global Conventions section above plus the standing rules from "How to use this plan" somewhere durable, so they're easy to check back against later.
3. `docker-compose.yml`: Postgres 16 with pgvector (`pgvector/pgvector:pg16` image), volume, healthcheck.
4. `migrations/001_init.sql`:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id          BIGSERIAL PRIMARY KEY,
    source_path TEXT NOT NULL UNIQUE,
    title       TEXT NOT NULL,
    doc_type    TEXT NOT NULL DEFAULT 'markdown',
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    heading_path TEXT NOT NULL DEFAULT '',   -- e.g. "Deployment > Docker > Volumes"
    content      TEXT NOT NULL,
    token_count  INT NOT NULL,
    embedding    vector(384) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX chunks_tsv_idx ON chunks USING gin(tsv);
-- Corpus is small; exact vector search is fine. Add an HNSW index later only if needed:
-- CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
```

5. `src/config.py` (pydantic-settings), `src/db.py` (psycopg3 pool + `run_migrations()` helper), Makefile targets: `make up`, `make migrate`, `make test`.
6. Smoke test: insert a dummy chunk with a random 384-dim vector, read it back.

**Acceptance criteria**
- [x] `make up && make migrate` succeeds from a clean clone. *(Verified via the underlying commands — `docker compose up -d` + `python -m src.db` — since `make` isn't installed on this machine; the Makefile itself is unexercised. Migration confirmed idempotent on re-run.)*
- [x] `pytest -q` green (config + smoke test). *(4 passed: 3 config, 1 pgvector round-trip against the live container.)*
- [x] No secrets committed; `.env.example` documents every variable. *(.env and .venv verified absent from the M0 commit.)*

---

## Milestone 1 — Ingestion & indexing

**Goal:** A real markdown corpus parsed, chunked structure-aware, embedded, and indexed.

**Corpus:** Clone a public docs repo into `docs/corpus/` — recommended: the FastAPI docs (`docs/en/docs/` subtree of the fastapi repo) or similar. Requirements: 100–300 markdown files, mixed prose + code blocks + tables. Record the exact commit hash of the corpus in the README for reproducibility.

**Tasks**
1. `parser.py`: read a `.md` file → `ParsedDoc {source_path, title (first H1 or filename), body}`. Strip frontmatter if present.
2. `chunker.py` — **structure-aware chunking**, the core of this milestone:
   - Split on heading boundaries (H1–H3). Track the running `heading_path`.
   - Never split inside a fenced code block or a markdown table.
   - Target chunk size ≤ 400 tokens (use the embedding model's tokenizer or `tiktoken` as an approximation — pick one, document it). If a section exceeds it, split on paragraph boundaries.
   - Merge sections < 50 tokens into the following sibling (avoids useless fragment chunks).
   - Prepend `heading_path` to the chunk text before embedding (cheap context enrichment).
   - Pure function: `chunk(doc: ParsedDoc) -> list[Chunk]`. No DB access inside.
3. `providers/embeddings.py`: `EmbeddingProvider` protocol with `embed_batch(texts: list[str]) -> list[list[float]]`; BGE implementation with batching (batch size 32).
4. `ingestion/run.py` CLI: walk corpus → parse → chunk → embed → upsert into `documents`/`chunks`. Idempotent: re-running replaces a document's chunks (delete + reinsert inside a transaction).
5. Print stats at the end: docs, chunks, tokens min/median/max, chunks-per-doc distribution.

**Acceptance criteria**
- [x] Unit tests for chunker edge cases: nested headings, code fence containing `#` lines, a table longer than the size limit, a doc with no headings, tiny-section merging. *(All five, plus admonition integrity, list splitting, and two regressions found by re-ingesting: a heading stranded as its own chunk, and long tight lists left unsplittable. 68 tests green.)*
- [x] Full corpus ingested; stats printed; no chunk exceeds the token cap except unsplittable code blocks/tables (these are logged as warnings, not errors). *(129 docs, 1173 chunks. 37 over the 400-token cap, reported as warnings: mostly code blocks and tables, a few marginally over, and 3 raw `<div>` testimonial markup blocks on the landing page `index.md` — that last group is a deviation from the criterion as worded and is documented in the README. 19 chunks exceed 512 tokens, where bge-small stops reading. Zero unresolved includes.)*
- [x] Human spot-check: open 5 random chunks in the DB and confirm they are coherent units. (Do this yourself; don't skip it.) *(Done 2026-07-28: 5 random chunks pulled straight from Postgres and read one at a time, all coherent. `query-param-models.md` yielded a version-string question worth keeping for the M2 eval set, and `features.md` showed the small-section merge folding two near-empty parent sections into their first child.)*

**Deviations from the plan as written** (logged here so M2 inherits them):
- Corpus is 129 files, not the full 154: `release-notes.md` (700 KB changelog, 47% of the raw corpus), `reference/` (mkdocs stubs whose prose is generated at build time) and `_llm-test.md` are excluded.
- The parser resolves FastAPI's `{* ../../docs_src/*.py *}` include directives, inlining the referenced file as a fenced code block. 56% of the corpus's code lives outside the markdown; unresolved, the exact-term question category in M2/M4 would have had almost no code to match against. `ln[7:9]` line ranges are honoured (48 directives use one), and repeat includes of the same *slice* within a document are dropped. `fastapi/openapi/docs.py` is fetched alongside `docs_src/` because one directive reaches into the library, so the corpus now ingests with zero unresolved includes.
- `chunk()` takes an injected `count_tokens` rather than the plan's `chunk(doc)` signature, so unit tests never download a model and nothing can silently measure with the wrong tokenizer. Token counting uses the bge-small tokenizer, not tiktoken.
- The heading path is prepended into `content` itself rather than only at embedding time, so one text is stored, embedded, counted, tsvector'd and read back during a spot-check.
- Only one file in the corpus contains a markdown table, so M2's "answer spans a table" question category is in practice a code-block category.

---

## Milestone 2 — Eval set & eval harness (BEFORE any retrieval tuning)

**Goal:** A fixed test set and a script that scores any pipeline configuration. Everything after this milestone is measured, not eyeballed.

**Eval set schema** (`eval/eval_set.json`):

```json
{
  "id": "q001",
  "question": "How do you declare a query parameter with a default value?",
  "answerable": true,
  "gold_source_path": "docs/corpus/query-params.md",
  "gold_heading_path": "Query Parameters > Defaults",
  "expected_answer_contains": ["default value", "function parameter"],
  "notes": "tests basic dense retrieval"
}
```

**Tasks**
1. Define pydantic models for the eval schema; validate the file on load.
2. **Author 30 answerable questions + 6 unanswerable ones** (`"answerable": false`, `gold_source_path: null`). Mix required:
   - ~10 natural-language paraphrase questions (dense retrieval should win these),
   - ~8 exact-term questions: function names, CLI flags, error strings, config keys (sparse should win these),
   - ~6 questions whose answer spans a table or code block,
   - ~6 wording-mismatch questions (question uses different vocabulary than the doc),
   - 6 unanswerable (plausible-sounding, definitely not in corpus).
   Candidates can be drafted quickly; verify each against the corpus and fix the gold labels by hand.
3. `eval/run_eval.py`:
   - `--stage retrieval`: for each answerable question, run the retriever, report **hit@5** (a chunk from `gold_source_path` with matching/parent `gold_heading_path` appears in top 5) and **MRR**.
   - `--stage answer` (activates in M3+): answer accuracy = all `expected_answer_contains` strings present (case-insensitive) in the generated answer; refusal accuracy = fraction of unanswerable questions correctly refused.
   - Appends one JSON row per run to `eval/results.jsonl`: `{timestamp, git_commit, pipeline_config, metrics}`.
4. A `--retriever` flag selecting the retrieval strategy (`dense`, `hybrid`, `hybrid+rerank`) so all comparisons use the same harness.

**Acceptance criteria**
- [x] Eval set validates; every gold label human-verified. *(42 questions — see deviations below. Verification was done chunk-by-chunk against the live index in one fast batch pass rather than a slower per-candidate review cycle — a deliberate choice to move quickly at this stage, logged as a deviation from point 2 above. This satisfies label correctness; it is not a substitute for a slower, fully manual read of the corpus for the project's own learning goal, which is a separate concern tracked in the Obsidian vault, not this checkbox.)*
- [x] `run_eval.py --stage retrieval --retriever stub` runs end-to-end with a stub retriever and writes a results row. *(Ran against the real 42-question eval set: hit@5 = 0.000, MRR = 0.000 across all categories — the expected floor for random sampling over 1,173 chunks, confirming the harness measures something real before M3 exists.)*
- [x] Substring matching is documented as a limitation in the README (acceptable for v1; LLM-judge scoring is a stretch goal). *(Along with four other limitations found while authoring questions: n=30 noise floor, heading-path leniency in both directions, a heading path matching more than one chunk, and reliance on human-verified labels.)*

**Deviations from the plan as written** (logged here so M3 inherits them):
- **42 questions, not 36** (35 answerable + 7 unanswerable, not 30 + 6). Every kept candidate passed verification cleanly enough that trimming to the exact target would mean discarding good, already-checked work; a larger n also lowers per-category noise, which the README's own limitations section flags as a real problem at n=30.
- **`code_or_table` is 5 questions, not ~6.** The corpus has exactly one genuine markdown table (already logged as an M1 deviation); this milestone found only one question worth asking about it after a near-duplicate was cut, so the category is honestly short rather than padded with a second code-block question mislabeled as "table."
- **`category` is a required field**, not part of the plan's literal schema (which has only free-text `notes`). Without it, M4's acceptance criterion — "at least the exact-term category shows improvement" — cannot be measured; the aggregate hit@5/MRR cancels a category-specific gain against a category-specific loss.
- **`results.jsonl` rows carry a `per_question` array**, a fifth key beyond the plan's four (`timestamp, git_commit, pipeline_config, metrics`). M4's fail→pass flip analysis and M6's "no regression > 2 questions vs M5" both need per-question history, which cannot be reconstructed from aggregates alone.
- **A heading-path match is a same-lineage prefix in either direction**, not a strict "matching/parent" reading. 153 of 966 (document, heading path) pairs in the corpus cover more than one chunk, and M1's chunk-merging rule sometimes leaves a chunk with a *shallower* path than the section it answers — a strict parent-only rule would silently zero out questions like q015 that a human would call correct. Accepted as a documented limitation rather than patched with a per-question chunk id, since hand-labelled chunk ids go stale the moment chunking strategy changes (the parent-child stretch goal changes it by design).
- **The unanswerable six (well, seven) are deliberately adjacent to real coverage**, not topically absent. An early draft used zero-vocabulary-overlap topics (gRPC, cron, circuit breakers) and every one was trivially easy to write — refusal costs nothing when retrieval finds no candidate at all. The kept set (JWT revocation, rate-limiting "via built-in middleware," `.env` hot-reload, SSO, automatic pagination, dependency retry/backoff, test-coverage tooling) each sits next to a real, well-documented feature, so a retriever will plausibly return a relevant-looking chunk and the refusal has to come from the generator noticing the chunk doesn't answer the specific question. This is logged because [[Why Eval Comes First]]'s own prediction (unanswerable questions would be the hardest to author) was wrong for the easy version and right for this one.
- **Question authoring and gold-label verification were done as one fast batch pass**, not a per-candidate review cycle, a deliberate choice made mid-milestone to move quickly at this stage. This is a logged deviation from point 2 above, not an oversight — see the acceptance-criteria note above.

---

## Milestone 3 — Baseline: dense-only retrieval + naive generation

**Goal:** The "before" picture. Simplest possible RAG, fully measured.

**Tasks**
1. `retrieval/dense.py`: embed query → cosine top-k via pgvector (`ORDER BY embedding <=> $1 LIMIT k`). Return `[(chunk_id, score)]` with chunk metadata.
2. `generation/generate.py` (naive mode): stuff top-5 chunks into a prompt ("Answer using the context below"), free-text answer, no citations, no refusal logic.
3. Run eval, both stages. Record the baseline row in a README results table:

| Config | hit@5 | MRR | answer acc | refusal acc |
|---|---|---|---|---|
| dense-only, naive gen | … | … | … | … |

**Acceptance criteria**
- [x] Baseline numbers committed in README + `results.jsonl`. *(dense-only, naive gen: hit@5 0.829, MRR 0.639, answer accuracy 0.829, refusal accuracy 0.000. Plus two floor rows: the M2 random-sample retriever at 0.000/0.000, and a no-retrieval control at 0.429 answer accuracy.)*
- [x] Written note (3–5 sentences in README): which eval questions failed and *why* — especially the exact-term questions. *(Written for both stages. The exact-term finding is the opposite of what the plan anticipated: the category scored 0.909 hit@5 with the highest MRR in the set, and only one exact-term question is still failing — see the deviations below, because this bears directly on M4's acceptance criterion.)*

**Deviations from the plan as written** (logged here so M4 inherits them):
- **A no-retrieval control row was added to the eval** (`--stage answer --no-context`), beyond the plan's literal scope. The corpus is public FastAPI docs the generation model has read, and with retrieval switched off it still answers 0.429 of the eval set correctly. Without that row, M3's 0.829 reads as the pipeline's achievement when 0.429 of it is prior knowledge. Two questions (q005, q026) are scored correct while retrieval missed them outright.
- **The exact-term category is already at 0.909 hit@5 with one failing question**, which puts M4's acceptance criterion ("at least the exact-term category shows improvement") at risk before M4 starts. The cause traces to M1's include-resolution: identifiers like `HTTPException` are inlined into the chunks in bulk, so they are the *topic* of the chunk rather than rare tokens the embedding must preserve. M4 will likely need the plan's own escape clause (add genuinely lexical questions to the eval set and document that it was done). Deciding that in advance is better than deciding it after seeing a flat result.
- **`wording_mismatch` is the weakest category by a wide margin** (0.429 hit@5 against 0.917 for paraphrase). These questions describe a symptom without naming the feature. That is the real gap for M4/M5 to close, and it is not the gap the plan predicted.
- **Model IDs chosen by measurement, not from documentation.** `gpt-5-mini` rejects `temperature=0` with an HTTP 400, which would have broken the determinism convention silently. `gpt-4o-mini` averaged 403 output tokens where `gpt-5.4-mini` averaged 82, and under substring scoring verbosity is free marks. Pinned to `gpt-5.4-mini-2026-03-17`, a dated snapshot rather than a floating alias. The judge model constant exists separately but is unused until M6.
- **`results.jsonl` answer rows carry `retriever_config` and `resolved_models`** inside `pipeline_config`. The strategy name alone does not identify a run: `dense` covers both sides of the query-prefix A/B, and a floating model alias resolves to different weights over time. Neither is a new top-level key.
- **Three of the six answer failures are correct answers marked wrong by substring scoring** (q016, q017, q023). M6's acceptance criterion is "no regression > 2 questions in answer accuracy vs M5", and three questions of noise sits above that threshold. Worth resolving how to read that criterion before M6 measures against it, rather than diagnosing a regression that is a wording artifact.
- **`src/retrieval/base.py` now owns `RetrievedChunk` and the `Retriever` protocol**, which M2 had defined in `eval/retrievers.py`. The dependency has to point from the harness into the source, not the other way round. `eval/retrievers.py` re-exports both names, so nothing else changed.

**Follow-up (2026-08-02, still pre-M4): the eval set was fixed for the exact-term category, per the deviation above, in two rounds.**

Round 1 added 10 questions built from literal strings verified to occur in exactly one chunk each. 8 of the 10 landed at rank 1 anyway — the questions named the chunk's own class/parameter identifier (`CORSMiddleware`, `OAuth2PasswordRequestForm`, ...), which is also the text M1 prepends into the chunk as its heading path, so the question restated the retrieval target's own anchor. The category got *easier* (MRR 0.773 → 0.883), the opposite of the goal.

Round 2 rewrote all 10 to describe each identifier's behavior instead of naming it (e.g. "which argument matches allowed origins with a regex pattern" instead of naming `CORSMiddleware`). Result: 7 of 10 still at rank 1, 3 at rank 2, zero misses, category MRR 0.809. Barely different from round 1.

**Conclusion, stated rather than chased further:** this is a real property of the corpus, confirmed by two independent question designs, not a fixable artifact of question wording. M1's decision to inline transcluded code and prepend heading path into content means a genuinely rare, verified literal is still embedded in enough surrounding topical context that dense retrieval finds it easily at k=5. A third rewrite was deliberately not attempted — at that point further iteration would mean fitting the eval set to a predicted result, which is exactly what PLAN.md's eval-first ordering (point 2 in "How to use this plan") exists to prevent. All 10 questions were checked against the no-context control: 4 of them (`q043`, `q048`, `q049`, `q052`) are answered wrong with no retrieval and correctly with it, confirming they test real retrieval-dependent lookups rather than leaked pretraining, even though the category-level hit@5 stayed flat.

**Consequence for M4:** its acceptance criterion ("at least the exact-term category shows improvement") should likely be read against MRR — 0.809 with 0.191 of headroom to a perfect 1.0 — rather than hit@5, which is at 0.952 with almost no room to move at k=5. Decide this before M4's numbers exist, not after.

Eval set: 52 questions total (45 answerable, up from 35; `exact_term` now 21, up from 11). Baseline rows re-measured on the expanded set and appended to `results.jsonl`: retrieval hit@5 0.867/MRR 0.686 overall (was 0.829/0.639 on 35 questions), answer accuracy 0.844 (was 0.829), no-context control 0.444 (was 0.429). The original 35-question rows remain in `results.jsonl`, un-overwritten.

---

## Milestone 4 — Hybrid search (sparse + RRF fusion)

**Goal:** Add lexical retrieval and fuse. Prove the improvement on your own eval set.

**Tasks**
1. `retrieval/sparse.py`: `websearch_to_tsquery('english', $query)` ranked by `ts_rank_cd(tsv, query)`, top-20.
2. `retrieval/fusion.py`: **Reciprocal Rank Fusion**, pure function:

```python
def rrf(result_lists: list[list[int]], k: int = 60) -> list[int]:
    """Fuse ranked lists of chunk ids. score(id) = sum over lists of 1/(k + rank).
    Ranks are 1-based. Ties broken by chunk id for determinism."""
```

3. Hybrid retriever: dense top-20 + sparse top-20 → RRF → top-20 fused.
4. Run eval with `--retriever hybrid`; add the row to the results table.
5. Failure-flip analysis: list eval questions that flipped fail→pass (expect the exact-term ones) and any that flipped pass→fail.

**Acceptance criteria**
- [x] `fusion.py` unit tests: disjoint lists, identical lists, one empty list, tie-breaking determinism. *(14 tests in `tests/test_fusion.py`, plus overlap and `k`-parameter cases beyond the minimum list.)*
- [ ] Results table updated; at least the exact-term question category shows improvement. **Not met.** `exact_term` hit@5/MRR came back bit-for-bit identical to dense-only (0.952/0.810 both), and overall hybrid is measurably worse (hit@5 0.867→0.844, MRR 0.686→0.675; 0 fail→pass flips, 1 pass→fail). Full analysis in the README's "Milestone 4 — hybrid search" section. A third round of harder exact-term questions was considered, per this criterion's own escape clause, and rejected: two rounds already run at the end of M3 established this is a measured, stable property of the corpus (M1's chunking makes identifiers into topical anchors dense already finds), not a wording artifact — a third round would mean iterating the eval set until it produces the predicted result, which is what PLAN.md's eval-first ordering exists to prevent. Decision (2026-08-02): document as measured and proceed to M5 rather than keep tuning.

**Deviations from the plan as written:**
- M4 does not meet its own acceptance criterion, and is being carried forward as an honest negative result rather than iterated until it passes. This is a deliberate call, not an oversight — see the criterion note above and the README for the full failure-flip analysis.

**Follow-up (2026-08-03):** outside feedback questioned whether the fusion step (RRF's `k`, or a dense/sparse weight) was tuned before this result was accepted. It wasn't — `eval/fusion_sweep.py` runs that sweep and finds a dense-favoring weight or a smaller `k` fully recovers dense-only's hit@5. Revised, narrower conclusion: unweighted RRF at the textbook default `k = 60` regresses on this corpus; that is not the same claim as "hybrid search doesn't help here." `HybridRetriever` itself is unchanged — see the README's "Milestone 4" follow-up section for the full numbers and why a production change was not made in the same pass.

---

## Milestone 5 — Reranking

**Goal:** Cross-encoder second stage: fused top-20 → top-5.

**Tasks**
1. `retrieval/rerank.py`: CrossEncoder `bge-reranker-base`, score all (query, chunk_text) pairs in one batch, return top-5. Interface: `rerank(query: str, candidates: list[Chunk], top_n: int = 5) -> list[Chunk]`.
2. Wire as `--retriever hybrid+rerank`. Generation now consumes top-5 reranked (was top-5 fused).
3. Measure and log wall-clock latency per stage (retrieval, rerank) — you'll cite this in the README trade-offs section.
4. Run eval; update the table.

**Acceptance criteria**
- [x] Unit test with a mocked cross-encoder (no model download in CI/tests). *(`tests/test_rerank.py`, 21 cases: rerank() ranking logic, `RerankedRetriever` wiring, and `BGECrossEncoderProvider`'s laziness contract — all against a fake provider/model, no weights downloaded.)*
- [x] Results row added; latency per stage recorded in README. *(hit@5 0.911, MRR 0.867 vs hybrid's 0.844/0.675. Latency: hybrid retrieval 100ms median, rerank 13.9s median on CPU — ~150x more expensive, discussed in README's Milestone 5 section and [[Bi-Encoder vs Cross-Encoder]] in the vault.)*

**Deviations from the plan as written:**
- The eval-set-incompleteness warning printed by `run_eval.py` (`code_or_table` at 5/6) is unrelated to this milestone — a pre-existing M2 shortfall, unchanged here.
- No new eval questions were added and no further tuning was attempted after the first hybrid+rerank run, even though two questions regressed (`q009`, `q019`) and two remain unhit by every retriever tried (`q027`, `q028`). Per the same eval-first reasoning applied at the end of M3 and in M4's decision to stop after two rounds: the acceptance criterion was met cleanly (hit@5 and MRR both improved, latency was measured), so there is no ambiguous result here that would justify iterating the eval set or the reranker's candidate count — that is left as a documented option for later milestones, not a gap in this one.

---

## Milestone 6 — Grounded generation: structured citations + sufficiency check

**Goal:** Answers are structured, cited per sentence, and the system refuses when context is insufficient.

**Tasks**
1. `generation/schemas.py`:

```python
class CitedSentence(BaseModel):
    text: str
    citations: list[int]        # chunk ids, ≥1 unless is_transition

class GroundedAnswer(BaseModel):
    insufficient_context: bool
    sentences: list[CitedSentence] = []
```

2. `generation/sufficiency.py`: one cheap LLM call (use the cheap/small OpenAI model via the provider interface): given question + top-5 chunks → `{"sufficient": bool, "reason": str}`. If false → return the refusal response immediately, skipping generation.
3. `generation/generate.py` (grounded mode): tool-use / JSON-schema-forced output matching `GroundedAnswer`. Prompt rules: every factual sentence cites ≥1 chunk id from the provided set; answer only from provided chunks; ids that don't exist are forbidden. On schema validation failure: retry once with the validation error appended; then hard-fail with a clear error.
4. Eval: answer accuracy now computed over concatenated sentence texts; refusal accuracy over the unanswerable set. Update table.

**Acceptance criteria**
- [x] Refusal accuracy ≥ 5/6 on the unanswerable set. If lower, iterate on the sufficiency prompt (log each iteration in the README). *(6/7 = 0.857 on the first attempt; the eval set grew from 6 to 7 unanswerable questions after this criterion was written, so it's read as a rate — 0.857 clears 0.833. No prompt iteration was needed. The one miss, `q040`, is a plausible near-miss: a manual offset/limit pattern the judge read as satisfying "automatic pagination.")*
- [x] Malformed-output retry path has a unit test (mock LLM returning bad JSON then good JSON). *(`tests/test_structured.py` — malformed JSON, schema mismatch, and the extra citation-existence check all exercised with a scripted provider; `tests/test_generate_grounded.py::TestInventedCitationRetry` covers the same contract at the generation call specifically, including an invented chunk id.)*
- [x] No regression > 2 questions in answer accuracy vs M5. If there is one, diagnose before proceeding. *(Diagnosed: 3 pass→fail flips (`q018`, `q021`, `q029`), 0 fail→pass, against the same M5 retriever with naive generation as the baseline (M5 itself only measured retrieval, not answer accuracy, so this baseline was run alongside M6 to isolate the one variable that changed). All 3 are the substring-scoring artifact M3 already predicted would hit exactly this criterion — each is a correct answer that paraphrases around one required literal token (`BackgroundTasks`, `HTTPX`) instead of typing it. Real regression: 0 questions. Full analysis in the README.)*

**Deviations from the plan as written** (see README for the full account):
- `LLMProvider` gained `complete_json` (`src/providers/llm.py`) — infrastructure this milestone needs that PLAN.md's file list didn't name, since forced-JSON-schema output has to live at the same boundary as every other provider concern.
- The retry-once-then-hard-fail contract task 3 asks for on the generation call is shared with the sufficiency call too (`src/generation/structured.py`), on the reasoning that both are structured calls to the same class of model with the same failure mode.
- `CitedSentence` includes `is_transition`, which PLAN.md's own schema comment refers to but the literal class body above it omits.
- The answer-accuracy baseline "vs M5" needed for the third acceptance criterion did not exist yet (M5 measured retrieval only) and was run as part of this milestone: `hybrid+rerank` retriever + naive generation, 0.889 answer accuracy, appended to `results.jsonl` alongside the grounded row.

---

## Milestone 7 — Citation verification

**Goal:** The differentiator. A citation is only shown if it's mechanically verified.

**Tasks**
1. `verification/entailment.py`, two checks per cited sentence:
   - **Existence:** every cited chunk id was actually in the top-5 passed to the generator. Violation ⇒ the sentence is dropped (and logged) — this catches invented citations.
   - **Entailment:** per (sentence, cited chunk content) pair, one small LLM call (the cheap OpenAI model): *"Does the source text support this claim? Answer strictly yes or no."* temperature=0. A sentence survives if ≥1 of its citations passes.
2. Failed sentences: drop from the final answer, record in a `dropped_sentences` field on the response (visible in the API/UI — transparency is the feature).
3. New metrics in eval: **citation precision** (verified citations / citations shown — should be 100% by construction, assert it) and **drop rate** (sentences dropped / sentences generated — this is the honest measure of how often the generator overreaches).
4. Seeded test: inject a fake answer citing a non-retrieved chunk id and an unsupported claim; verify both are caught.
5. Run full eval; final table row.

**Acceptance criteria**
- [x] Seeded fake-citation test passes. *(`tests/test_entailment.py` — two seeded scenarios: an invented chunk id (existence check) and a real-but-unsupporting citation (entailment check), both caught and dropped. Exercised against `verify_answer` directly rather than through the CLI, because `generate_grounded`'s own Milestone 6 citation validator already rejects an invented id before it can leave generation — see the deviations below.)*
- [x] Drop rate reported; if > 20%, tighten the generation prompt and re-measure (document the iteration). *(0.000 — 0 of 84 generated sentences dropped on the full 52-question eval set. Well under the threshold; no prompt iteration needed. See README for why this number is itself a finding worth discussing, not just a pass.)*
- [x] Cost note in README: verification adds N cheap-model calls per answer — state the measured average. *(85 entailment calls across 44 answered questions = 1.93 calls/answer; ~31,471 input / 1,138 output tokens attributable to verification, isolated by diffing against the M6 grounded-without-verify row on the same retriever and eval set.)*

**Deviations from the plan as written** (see README for the full account):
- The seeded fake-citation test runs against `verify_answer` directly, not through `eval/run_eval.py --verify`. Milestone 6's `generate_grounded` already validates every citation against the ids shown and retries/hard-fails on an invented one, so the harness-level path can never actually produce a `GroundedAnswer` carrying an invented citation to feed into verification. `verify_answer` is written to not assume that protection ran (this module's entire premise is not trusting the generator's own bookkeeping), so it is tested at that seam instead.
- Existence and entailment are asymmetric by design, not just by the plan's wording: **any** invented citation on a sentence drops the whole sentence (zero tolerance — an invented id is not partial evidence of anything), while entailment only needs **one** of a sentence's citations to pass (PLAN.md's own "≥1 of its citations passes"). A sentence citing two real chunks where only one supports the claim survives; a sentence citing one real and one invented chunk does not, even though the real one might have supported it.
- `citation_precision` is 1.0 by construction rather than independently re-derived per citation: no citation is ever counted in `citations_shown` (`eval/metrics.py`) unless it belongs to a sentence that already survived both checks in `verify_answer`. The number is still computed and reported, and `eval/run_eval.py` independently re-checks the same existence invariant at the harness level as a regression guard, so a future bug that leaked an unverified citation would show up as a number that stopped being 1.0.

---

## Milestone 8 — API, minimal UI, README

**Goal:** Demoable and reviewable.

**Tasks**
1. `api/main.py`: `POST /query` → full trace response: query, sparse top-5, dense top-5, fused top-5 (with RRF scores), reranked top-5, sufficiency verdict, answer sentences with citations + per-citation verification status, dropped sentences, per-stage latency.
2. `ui/index.html`: single static page (vanilla JS or a small React CDN build — keep it one file). Renders the full trace as a pipeline view. The point is that a reviewer can *see* each stage working, including a dropped/unverified sentence when one occurs.
3. README:
   - Architecture diagram (ASCII or mermaid).
   - **The full results table: one row per milestone.** This progression is the portfolio story.
   - Trade-offs & limitations section, explicitly including: no per-chunk access control (and why that matters in real deployments), single-tenant, English-only analyzer + embedding model, substring-based answer scoring, LLM-judge entailment instead of a dedicated NLI model, corpus is public docs not truly "internal" data.
   - "What I'd do next" section (see stretch goals).

**Acceptance criteria**
- [x] Fresh clone → `make up && make migrate && ingest && serve` → working demo, documented in README. *(Verified via the underlying commands, same caveat as M0: `make` isn't installed on this machine, so `Makefile`'s new `ingest`/`serve` targets document intent and are unexercised as `make` invocations, but the commands they wrap were run directly — `docker compose up -d`, `python -m src.db`, `python -m src.ingestion.run` (corpus already ingested from M1, re-verified live), `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`. The running server was driven through the actual browser: one answerable question returned a correctly cited, fully verified answer with the gold chunk at rank 1 throughout dense/fused/reranked, and one deliberately unanswerable question returned an accurate refusal reason and surfaced a real edge case — sparse retrieval legitimately found zero candidates for it — which the UI rendered correctly rather than breaking.)*
- [x] Results table complete for all milestones. *("Results across every milestone" in the README, one row per milestone from the floor/control rows through M7, sourced from each milestone's own section and `results.jsonl`.)*
- [x] Limitations section written honestly (a reviewer trusts a project more when its author names its gaps first). *("Trade-offs & limitations" in the README: no per-chunk access control, single-tenant, English-only, substring-based answer scoring with its measured point cost, same-weights LLM-judge entailment, public-not-proprietary corpus, and the CPU rerank latency that makes this pipeline as-built unusable for a latency-sensitive interactive API.)*

**Deviations from the plan as written:**
- `fastapi[standard]` was added to `pyproject.toml`'s dependency list. FastAPI itself was already decided on up front (see Global Conventions: `Frameworks: FastAPI`); nothing needed it to actually run before this milestone, and `[standard]` is what brings in `uvicorn` (to serve it, per this milestone's own acceptance criterion) and `httpx` (which FastAPI's `TestClient` needs for `tests/test_api.py`) — the same "already implied by an approved framework, not a new choice" reasoning already used for `openai` at M3.
- The full-trace response's per-citation verification status is reported at sentence granularity, not per individual citation. `verify_answer` (M7) decides kept-or-dropped per *sentence*, and short-circuits entailment checking on a multi-citation sentence at the first passing citation — there is no independently-computed verdict for a citation past that point to report without either double-calling the judge (real cost, and not guaranteed to agree with itself twice at `temperature=0` in practice — see M7's `q016` finding) or inventing a status the pipeline never actually decided. See README's Milestone 8 deviations for the full reasoning.
- Sufficiency and generation are timed as a single `generation` stage in the latency breakdown, not split, because `generate_grounded` runs them as one call chain with no exposed seam — splitting them would mean running the sufficiency judge a second time, at real cost, purely to measure a number.

---

## Stretch goals (M9+, in rough priority order)

1. **Parent-child retrieval:** retrieve on ~250-token child chunks, expand to parent section for generation. Measure the delta.
2. **Query rewriting:** LLM rewrites/expands the query (acronym expansion) before retrieval; measure.
3. **NLI model for entailment:** replace the cheap-model judge with a cross-encoder NLI model; compare cost/latency/agreement.
4. **Per-chunk access control tags** + filtered retrieval — closes the biggest "limitations" item.
5. **PDF ingestion** path (adds parsing complexity deliberately kept out of v1).
6. **LLM-judge answer scoring** in eval, replacing substring matching.

---

## Definition of done (whole project)

- All milestone acceptance criteria checked.
- Results table shows measured improvement from baseline → hybrid → rerank, and verification metrics for the final system.
- You can explain, without notes, why each stage exists and what breaks without it. If you can't, you skipped the learning goal — go back and rewrite that module by hand.
