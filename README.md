# RAG Pipeline with Hybrid Search & Verified Citations

[![GitHub repo](https://img.shields.io/badge/GitHub-rag--pipeline--hybrid--search-181717?logo=github)](https://github.com/saqibmursleen/rag-pipeline-hybrid-search)

Production-style retrieval-augmented generation over a documentation corpus:
hybrid search (BM25 + dense), cross-encoder reranking, grounded generation with
per-sentence citations, and mechanical verification of every citation shown.

Built one milestone at a time from [`PLAN.md`](PLAN.md), covering Milestones 0
through 8: infrastructure, ingestion, evaluation, three retrieval upgrades,
grounded generation, citation verification, and finally an API and UI that
expose the whole pipeline for a live query.

## Corpus

The ingested corpus is the English FastAPI documentation, pinned for
reproducibility:

| | |
|---|---|
| Source | https://github.com/fastapi/fastapi |
| Commit | `98b12fe56f97107e71a20fc1cf334ccfa590efb5` |
| Subtree | `docs/en/docs/` |
| Ingested | 129 markdown files, 758 KB |

`docs/corpus/` is gitignored. Reproduce it with a sparse checkout:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/fastapi/fastapi.git /tmp/fastapi-src
cd /tmp/fastapi-src && git checkout 98b12fe56f97107e71a20fc1cf334ccfa590efb5 && git sparse-checkout set docs/en/docs
```

Then copy, all from the same commit (every one of these directories is
gitignored):

| From the fastapi repo | To |
|---|---|
| `docs/en/docs/**/*.md` | `docs/corpus/` |
| `docs_src/` | `docs/docs_src/` |
| `fastapi/openapi/docs.py` | `docs/fastapi/openapi/docs.py` |

The last two are not optional. Roughly 56% of the code in these docs is not in
the markdown at all. It is transcluded at documentation build time via
`{* ../../docs_src/tutorial001.py *}` directives, which the parser resolves and
inlines as fenced code blocks. Without them the tutorial pages are prose about
code the retriever cannot see. One directive reaches outside `docs_src/` into
the library itself, which is why `fastapi/openapi/docs.py` is fetched too. With
it, the corpus ingests with no unresolved-include warnings.

Directives may also carry a line range (`ln[7:9]`), and 48 of them do. The
parser honours it: these quote a few lines of a tutorial file to show one step,
and inlining the whole file instead buries the step in a hundred lines of
unrelated context. The dedupe key includes the range, so a tutorial that walks
through one file in ten slices keeps all ten.

Excluded from `docs/corpus/`:

- **`release-notes.md`**: 700 KB of changelog entries (47% of the raw corpus by
  size). Its chunks are PR links and one-line fix summaries: high volume, almost
  no answerable content, and enough of it to skew retrieval precision.
- **`reference/`**: mkdocstrings stubs (`::: fastapi.FastAPI` plus an options
  block). The API reference prose is generated at documentation build time, so
  the raw markdown holds no retrievable text.
- **`_llm-test.md`**: an upstream test fixture, not documentation.

### Known corpus limitation

Exactly one file in this corpus contains a markdown table
(`tutorial/metadata.md`). The chunker's "never split a table" rule is therefore
exercised by unit tests but effectively never on real ingest, and Milestone 2's
"answer spans a table or code block" eval category is in practice a code-block
category. This was a deliberate trade: FastAPI's docs are unusually rich in code
blocks and exact-term content (decorators, CLI flags, config keys), which is
what the hybrid-search milestone needs most.

## Ingestion

```bash
python -m src.ingestion.run
```

Walks the corpus, parses, chunks, embeds and indexes it. Re-running is safe:
each document's chunks are deleted and reinserted inside one transaction, so a
re-ingest after a chunker change never leaves a document half-indexed or holding
stale chunks from a previous run. `--dry-run` skips the database, `--limit N`
stops after N files.

### Chunking

Structure-aware, in `src/ingestion/chunker.py`:

- Sections split on H1-H3 boundaries; H4+ stays inside its parent.
- Code blocks, tables and `///` admonitions are never split.
- Long lists split between items, never mid-item.
- 400-token cap, counted with the bge-small tokenizer, the one that actually
  truncates at 512, so the number means something.
- Sections under 50 tokens merge into the following sibling.
- The heading path is prepended to the chunk text, so `Query Parameters >
  Defaults` is embedded, indexed for full-text search, and visible in citations.

Current corpus, 129 documents:

| | |
|---|---|
| Chunks | 1,173 |
| Tokens per chunk | min 15, median 198, p90 366, max 1781 |
| Chunks per document | min 1, median 7, p90 19, max 36 |
| Total tokens | 261,168 |

37 chunks exceed the 400-token cap and are reported as warnings, not errors.
Most are code blocks or tables that cannot be split without destroying them, a
few are marginally over, and 3 are raw `<div>` testimonial markup on the
landing page. 19 of them run past 512 tokens, where the embedding model stops
reading. Those are retrievable only by their opening, which is the accepted
cost of keeping code samples and tables intact.

## Evaluation

Every retrieval and generation change from here on is scored against a fixed
set of hand-authored questions in `eval/eval_set.json`, by a single harness with
a `--retriever` flag. One harness rather than one script per stage, so that two
rows of the results table differ only by the thing being compared.

```bash
python -m eval.schema                                     # validate the eval set
python -m eval.run_eval --stage retrieval --retriever dense
python -m eval.run_eval --stage answer --retriever dense  # needs OPENAI_API_KEY
python -m eval.run_eval --stage answer --no-context       # the control run below
```

Retrieval needs no API key. The answer stage does, and `--no-context` is a
control that generates from the question alone: the corpus is public
documentation the generation model has almost certainly read, so part of any
answer accuracy is prior knowledge rather than retrieval. Whatever the control
scores is the floor this pipeline has to beat.

`results.jsonl` is append-only. Each row carries the timestamp, the git commit
(suffixed `-dirty` if the tree had uncommitted changes), the pipeline config,
the metrics, and the per-question outcomes.

**Metrics.** `hit@5` is the fraction of questions where a gold chunk reached the
top 5; `MRR` is the mean reciprocal rank of the first gold chunk. They are always
reported together, because either one alone hides a real change. `MRR` is
dominated by movement at ranks 1-2, so a coverage win that lands new chunks
mid-pack barely moves it, while `hit@5` is blind to order, so a reranking stage
whose whole contribution is reordering shows up as nothing. `MRR <= hit@5`
always, and the gap between them is the reordering headroom.

Both are also broken down per question category, since the aggregate cannot
test a claim about one category, and the hybrid-search milestone's criterion is
exactly that.

### Known limitations of the eval

- **Answer scoring is case-insensitive substring matching.** A correct answer is
  one containing every string in `expected_answer_contains`. This cannot tell a
  correct answer from one that happens to contain the right words in the wrong
  relation, and it will fail a correct answer phrased differently. It is used
  anyway because it is deterministic and free, and because an LLM judge would put
  the same model on both sides of the measurement. Replacing it with a judged
  score is a stretch goal. **Measured cost, Milestone 3:** 3 of the 6 answer
  failures were substantively correct answers marked wrong on wording, so this
  metric currently understates answer quality by roughly 8 points.
- **n = 45 answerable questions** (35 through Milestone 3, +10 lexical questions
  added for Milestone 4, see "Fixing the eval set for M4"). One question is
  2.2 points of `hit@5` overall; within the smallest category (7 questions) one
  question is still 14.3 points. Differences smaller than about three questions
  are not signal, which is why the milestones report named fail/pass flips
  alongside the deltas.
- **Heading-path matching is lenient in both directions.** A gold label and a
  chunk match when one heading path is a segment-wise prefix of the other, so a
  label one level too shallow or too deep still counts, as long as the chunk comes
  from the gold document. The alternative risks a false negative, which is an
  invisible permanent zero that reads as a retrieval failure. The rule name is
  written into every results row so a future change cannot silently reinterpret
  old rows.
- **A gold heading path can match more than one chunk.** 153 of 966
  (document, heading path) pairs in the corpus cover more than one chunk (31%
  of all chunks live under a shared path), because the chunker groups a section
  and its small trailing siblings under one label. For most questions this is
  harmless, since the sibling chunks are on the same topic, but for a handful
  (the API-metadata table, a `first-steps.md` decorator explanation) one sibling
  is a section intro with no answer in it, and retrieving it still scores a
  hit. Accepted rather than patched with a per-question chunk id, since a
  hand-labelled chunk id would go stale the moment chunking strategy changes
  (the parent-child stretch goal changes it by design). Under this limitation,
  `hit@5` measures "the retriever found the right neighbourhood," not "found
  the exact chunk," which is worth remembering when a hit@5 number looks
  better than the generated answers that come out of it in M6+.
- **Gold labels are human-verified, not authoritative.** The metrics measure
  agreement with `eval_set.json`. A mislabelled question scores zero in every
  milestone and looks like a retrieval problem.
- **Only the first gold chunk counts.** Neither metric notices whether an answer
  needing two chunks got both.

## Results

Every row below was produced by the same harness, the same 42 questions and the
same scoring rule. `k = 5` throughout.

| Config | hit@5 | MRR | answer acc | refusal acc |
|---|---|---|---|---|
| random sample of the index (floor) | 0.000 | 0.000 | n/a | n/a |
| no retrieval at all (control) | n/a | n/a | 0.444 | 0.000 |
| dense-only, naive generation | **0.867** | **0.686** | **0.844** | **0.000** |

45 answerable questions (52 total). Ten `exact_term` questions were added after
the initial 42-question run, to make the hybrid-search milestone's acceptance
criterion testable at all (see "Fixing the eval set for M4" below). The dense
numbers above supersede the original 42-question run; the retrieval and answer
rows that produced them, and the original run they replace, are both preserved
in `results.jsonl`.

Generation is `gpt-5.4-mini-2026-03-17` at `temperature=0`, pinned to a dated
snapshot rather than a floating alias so that later rows stay comparable.

Two of these rows are floors rather than results, and both matter.

The **random sample** floor is a retriever that draws real chunks from the index
at random. Over 1,173 chunks it finds nothing, 35 times out of 35, which is what
makes 0.829 read as a result rather than as a number.

The **no-retrieval control** is the more uncomfortable one. It answers from the
question alone, with retrieval skipped, and it gets 43% of the eval set right.
The corpus is public FastAPI documentation that the generation model has
evidently read, so a naive RAG pipeline over it starts from 0.429, not from
zero. Reported as its own row because the alternative is quoting 0.829 as though
the pipeline earned all of it. **Retrieval's actual contribution is 0.429 to
0.829:** 15 questions gained, 1 lost, 5 wrong either way.

Refusal accuracy is 0.000 by construction, not by measurement. Naive generation
has no refusal path, so all 7 unanswerable questions were answered. That number
is the baseline the sufficiency check has to beat.

Token cost of one full answer run: 45,644 in / 5,171 out with context, 2,078 in
/ 4,852 out for the control.

Per category, dense-only:

| Category | n | hit@5 | MRR |
|---|---|---|---|
| code_or_table | 5 | 1.000 | 0.717 |
| exact_term | 21 | 0.952 | 0.809 |
| paraphrase | 12 | 0.917 | 0.711 |
| wording_mismatch | 7 | 0.429 | 0.250 |
| **overall** | **45** | **0.867** | **0.686** |

Reordering headroom (`hit@5 - MRR`) is 0.190. That is the improvement available
from sorting the top 5 better without retrieving anything new, and it is the
budget the reranking milestone has to work with.

Retrieval costs about 95 ms per question end to end once the embedding model is
resident in memory. Loading the model is a one-off of roughly two minutes on
this machine, paid by the first query of a run, not per query.

### Query prefix: measured, not assumed

BGE retrieval models are trained asymmetrically, with passages embedded bare and
queries embedded behind a short instruction. Ingestion already embedded chunks
bare, so only the query side was open. Both sides were run against the full eval
set:

| Query embedding | hit@5 | MRR |
|---|---|---|
| with `Represent this sentence for searching relevant passages:` | 0.829 | 0.639 |
| bare | 0.800 | 0.626 |

The prefix wins by exactly one question (`q019`), which is inside this eval
set's own noise floor. It is kept as the default because it is the documented
usage of the model and it loses nothing anywhere, but it should not be quoted as
a 3-point improvement. `retriever_config` in every results row records which way
a given run went, so two rows differing only by this cannot be mistaken for a
retrieval change.

### What failed, and why

Six questions missed at `k = 5`: `q005`, `q016`, `q026`, `q027`, `q028`, `q029`.
Four of the six have their gold chunk sitting at rank 7 to 16, one at rank 25,
and only one (`q028`) is absent from the top 50 entirely, so most of this
milestone's failures are ranking failures rather than coverage failures. The
single clean exact-term miss is the textbook case for lexical retrieval:
`q005` asks which `detail` string a tutorial's 404 returns, and dense retrieval
spent all five slots on `schema-extra-example.md`, a page about example data
that is topically adjacent and contains none of the literal string, while the
gold chunk waited at rank 12. Five of the remaining misses are questions that
describe a symptom instead of naming the feature (`q027` "the browser is
blocking my JavaScript" for CORS, `q029` "the confirmation should reach the
user immediately" for background tasks), where the embedding lands on the
vocabulary of the symptom rather than the vocabulary of the fix.

The scores make the case for the sufficiency check in Milestone 6 better than
any argument could. Every top-1 similarity in this run falls between 0.66 and
0.72, and `q028`, the one total miss, scored 0.704 at rank 1, higher than most
questions that were answered correctly. There is no threshold on this scale that
separates "found it" from "found something that looks like it," which is
exactly why refusal has to come from a model reading the chunk rather than from
a number.

### What the answer stage showed

Six answerable questions produced a wrong answer: `q016`, `q017`, `q023`,
`q027`, `q028`, `q029`. Reading them changes what the number means.

**Three of the six are correct answers that the metric marked wrong.** `q017`
("what is middleware and when does it run") got a correct explanation that never
used the word `every`, which `expected_answer_contains` requires. `q023` says
the decorator means the function "should handle GET requests" where the label
wants the phrase "handling requests". `q016` gives the right rule, declare the
specific route before the general one, and illustrates it with `/items/me` where
the label expects the doc's own `/users/me`. Substring matching is documented
above as a known limitation; this is what it costs in practice, and it means the
true answer accuracy is meaningfully above 0.829. It also matters for Milestone
6, whose acceptance criterion is "no regression greater than 2 questions": three
questions of this eval's spread are scoring noise, not quality.

**Retrieval measurably hurt exactly one question.** `q017` is correct in the
control run and wrong with context, for the wording reason above. There is no
case in this run where retrieved context made a substantively correct answer
wrong.

**Two questions were answered correctly despite retrieval missing entirely.**
`q005` and `q026` both scored a retrieval miss and a correct answer, and the
control run also got both right. Those are two questions where the results table
credits the pipeline for something the model already knew. This is the leak the
control row exists to expose, and it is the reason the retrieval metrics and the
answer metrics have to be read side by side rather than either alone.

**All seven unanswerable questions were answered confidently.** Asked how to
revoke a JWT before it expires, a thing this corpus does not cover, the naive
pipeline produced a fluent and technically reasonable answer about denylists,
`jti` claims and short-lived tokens with refresh. It is not nonsense, which is
what makes it the strongest possible argument for the sufficiency check and
citation verification in the milestones that follow. A wrong answer that looks
wrong is a nuisance; a wrong answer that looks right is the actual failure mode
of retrieval-augmented generation.

### Fixing the eval set for M4

Milestone 4's acceptance criterion is a claim about one category: "at least the
exact-term category shows improvement." At the end of Milestone 3 that category
had 11 questions and exactly one failure, which leaves no room for hybrid search
to demonstrate anything. A category already at 0.909 hit@5 cannot show a
measurable gain from one more retrieval method.

**First attempt (rejected).** Ten questions were added by mining literal strings
that occur in exactly one chunk each (`allow_origin_regex`, `check_same_thread`,
`OAuth2PasswordRequestFormStrict`, and seven more), each verified against the
index before use. Every gold label resolved correctly. But 8 of the 10 hit rank
1, because the questions named the identifier's own class or parameter family
verbatim: "which `CORSMiddleware` argument...", "which class instead of
`OAuth2PasswordRequestForm`...". Milestone 1 prepends each chunk's heading path
into its embedded text, so asking about `CORSMiddleware` is asking for the
chunk whose heading says `CORSMiddleware`. The questions had accidentally
handed dense retrieval the same anchor it uses to win paraphrase questions. The
category MRR moved from 0.773 to 0.883. It got *easier*.

**Second attempt.** All ten were rewritten to describe each identifier's
*behaviour* instead of naming it, "which argument matches allowed origins with
a regex pattern" instead of "which `CORSMiddleware` argument...". Labels were
re-verified against the index before any measurement. The result: 7 of 10 still
landed at rank 1, 3 at rank 2, zero misses, category MRR 0.809, barely
different from the first attempt.

**That is the finding, not a design failure to iterate away.** Milestone 1's two
decisions, inlining FastAPI's transcluded code so identifiers sit inside
topic-coherent chunks, and prepending heading path into content, mean a real,
verifiable, rare literal in this corpus is still embedded next to enough
surrounding context that a bi-encoder finds it easily at k=5, independent of how
the question is phrased. A third rewrite was not attempted. At that point
further tuning would mean fitting the eval set to a predicted result rather than
measuring the corpus honestly, which is the exact failure mode PLAN.md's
eval-first ordering exists to prevent.

**Read against the no-context control, these questions are doing real work
despite the flat hit@5.** Four of the ten (`q043` CORS regex, `q048`
`TrustedHostMiddleware`, `q049` GZip minimum size, `q052` the timing header) were
answered *wrong* with no context and correctly with it, genuine
retrieval-dependent lookups, not leaked pretraining. The category isn't easy
because the questions are bad; it's easy because dense retrieval is genuinely
strong at this task on this corpus.

**Consequence for Milestone 4.** Its acceptance criterion should probably be
read against MRR (0.809, with 0.191 of headroom to a perfect 1.0) rather than
hit@5 (0.952, with almost no room to move), or against a stricter cutoff than
k=5. Deciding that now, before M4's numbers exist, is the point of writing it
down here rather than after seeing whether hybrid search "worked."

### Two predictions this milestone falsified

Both were written into the Obsidian concept note before any of this code
existed, which is the only reason they are worth reporting.

**Exact-term questions were predicted to be the worst category, plausibly under
0.50.** They came in at 0.909 `hit@5` on the original 11 questions (0.952 on 21,
after the deliberately harder additions above) with the highest MRR of any
category. The likely cause is a decision made back in Milestone 1: FastAPI
transcludes 56% of its code from outside the markdown, and the parser inlines
it, so identifiers like `HTTPException` are not rare tokens the embedding has to
preserve. They are the dominant topic of the chunks that contain them, and dense
retrieval is good at topic. Two rounds of deliberately harder lexical questions
(see "Fixing the eval set for M4" above) confirmed this is a real property of
the corpus rather than a fluke of question phrasing.

**Wording-mismatch questions were predicted to be dense retrieval's second-best
category.** They are its worst by a wide margin, 0.429 against 0.917 for
paraphrase. The distinction turns out to be sharper than expected: a paraphrase
reuses the domain's concepts in different words, and the embedding handles that
easily, while these questions describe a symptom and never name the concept at
all. That gap is a real finding about what a bi-encoder does and does not
generalise over, and it is also a check passing. This eval category was
drafted in a fast batch pass rather than by hand (logged in `PLAN.md` as a
Milestone 2 deviation), and the worry with quickly-drafted questions is that
they quietly reuse the corpus's own vocabulary. If that had happened,
`wording_mismatch` would have scored like `paraphrase`. It did not.

## Milestone 4: hybrid search

`SparseRetriever` (`websearch_to_tsquery` + `ts_rank_cd`) and `fusion.rrf`
(Reciprocal Rank Fusion, `k = 60`) combine into `HybridRetriever`: dense top-20
and sparse top-20, fused by rank, top-5 returned. Retrieval-stage results,
same 45-question set, same `k = 5`:

| Config | hit@5 | MRR |
|---|---|---|
| dense-only | 0.867 | 0.686 |
| hybrid (dense + sparse, RRF) | 0.844 | 0.675 |

Per category:

| Category | n | dense hit@5 | hybrid hit@5 | dense MRR | hybrid MRR |
|---|---|---|---|---|---|
| code_or_table | 5 | 1.000 | 1.000 | 0.717 | 0.717 |
| exact_term | 21 | 0.952 | 0.952 | 0.810 | 0.810 |
| paraphrase | 12 | 0.917 | 0.833 | 0.711 | 0.669 |
| wording_mismatch | 7 | 0.429 | 0.429 | 0.250 | 0.250 |
| **overall** | **45** | **0.867** | **0.844** | **0.686** | **0.675** |

**This does not meet the acceptance criterion as written**, and is being kept
as an honest negative result rather than iterated until it passes (decided
2026-08-02). `exact_term` is bit-for-bit unchanged, not merely
flat: hybrid returns the identical hit@5 and MRR dense already had. Overall,
hybrid is strictly worse.

**Failure-flip analysis.** Fail to pass: none. Pass to fail: `q024`
(`paraphrase`). Dense placed `q024`'s gold chunk at rank 2; sparse's top-20 for
that query does not contain that chunk at all (verified directly against the
index), so it enters fusion with only dense's rank-2 contribution
(`1/(60+2) ≈ 0.0161`) while several chunks dense ranked outside its own top 5
appear in *both* top-20 lists and out-score it by accumulating two
contributions each. This is RRF working as designed, not a bug: a chunk needs
to be a strong single-source match or a consistent moderate match across both
sources, and `q024`'s gold chunk was neither once sparse's 20 slots were spent
on other, more lexically matching chunks. It is the cost side of the same
mechanism the exact-term category was supposed to show the benefit side of.

**Why `exact_term` shows zero movement, not modest movement.** M3's "Fixing the
eval set for M4" section already predicted this: two rounds of deliberately
harder lexical questions found that this corpus's identifiers are not rare
tokens to dense retrieval, because Milestone 1 inlines transcluded code and
prepends heading path into content, making identifiers into topical anchors a
bi-encoder finds natively. Sparse retrieval's entire value proposition is
finding literals dense retrieval treats as noise, and on this corpus, dense
already treats them as signal. There is no floor left for sparse to add to.

**Per PLAN.md's own escape clause**, "If it doesn't [improve], the eval set
lacks genuinely lexical questions, fix the eval set... and document that you
did so," a third round of harder exact-term questions was considered and
rejected, for the same reason the second round's write-up gave: two independent
attempts already confirmed this is a measured property of the corpus, not an
artifact of question wording, and a third attempt would mean iterating the eval
set until it produces the result the plan expected rather than reporting the
one it found. That is the exact failure mode PLAN.md's eval-first ordering (see
"Why Eval Comes First" in the Obsidian vault) exists to prevent.

**fusion.py unit tests** (`tests/test_fusion.py`, 14 cases): disjoint lists,
identical lists, one/all empty lists, tie-breaking by ascending chunk id
regardless of input order, an overlap case where a moderate rank in both lists
outranks a single rank-1 hit, and the `k` parameter's effect on how sharply
rank 1 dominates.

### Follow-up (2026-08-03): does fusion tuning change the result?

Outside feedback pushed back on the conclusion above: a hybrid regression
usually means the fusion step is untuned, not that sparse retrieval hurts, and
asked directly whether `k` or a dense/sparse weight was swept before this
result was kept. It wasn't. `HybridRetriever` uses plain, unweighted RRF at
`k = 60`, the default from the original paper, run once. That's a fair gap to
name, so `eval/fusion_sweep.py` runs the sweep: dense and sparse top-20 are
fetched once per question and cached, then re-fused under every `k` and
weight variant without re-querying the database, so the sweep itself costs
nothing beyond the one retrieval pass.

**A dense-favoring weight recovers the loss entirely.** Keeping `k = 60` but
weighting dense at 1.5x sparse (`score = 1.5/(60+rank_dense) + 1/(60+rank_sparse)`)
brings hit@5 back to 0.867, matching dense-only exactly, and `q024` (the
question that flipped pass to fail in the unweighted run) returns to the top
5 at rank 4. Weighting dense higher still (5-10x) holds that recovery. `q024`
itself is a clean case of the mechanism named above: dense finds its gold
chunk unassisted at rank 2, sparse never finds it at all (absent from
sparse's own top-20), and unweighted RRF let two chunks that appeared
moderately in *both* lists outscore that one strong single-source hit.
Weighting dense higher is a direct fix for exactly that failure mode.

**The chunk-level trace confirms the mechanism exactly**, not just the
aggregate numbers. `q024`'s actual gold chunk (id `4001`, heading `FastAPI in
Containers - Docker > Replication - Number of Processes > One Process per
Container`) sits at dense rank 2, is completely absent from sparse's own
top-20 (zero shared vocabulary with the question), and lands at fused rank 6
under unweighted RRF, one spot outside the `k = 5` cutoff. The two chunks
that beat it into the fused top 5 are both genuine consensus winners,
present in *both* the dense and sparse top-20 lists, and one of them
(`Containers with Multiple Processes and Special Cases`) is the sibling
section immediately next to the correct answer on the same page, close
enough in topic to pick up a respectable dense score and matching sparse
terms at once. Unweighted RRF at k=60 is, in effect, consensus voting: it
rewarded two chunks for showing up twice over one chunk for being right
once, on a question where dense alone was already right. `q024`'s dense-only
rank (2) and fused rank (6) are reproducible directly:
`eval/double_source_check.py` prints this exact trace for any eval question.

**A smaller `k` fixes the same question without touching the weights.** At
`k = 1` or `k = 5` (still equal weights), hit@5 also recovers to 0.867 and
`q024` returns at rank 4-5. A smaller `k` sharpens RRF's rank-1-vs-rank-2
sensitivity, which has a similar effect here to favoring dense, since dense's
ranks are generally the stronger signal on this corpus.

**`exact_term` does not move at all**, 0.952/0.809, across every `k` from 1
to 200 and every dense weight from 1x to 10x tested. That reinforces M3's
finding that this category's ceiling is set by dense retrieval itself, not by
how retrieval results get fused.

**Revised conclusion.** The original claim, "hybrid search regresses on this
corpus," was too broad. The accurate claim is "unweighted RRF at the textbook
default `k = 60` regresses on this corpus, and a dense-favoring weight or a
smaller `k` fixes it." `HybridRetriever` itself was not changed. Rerunning
the full answer-stage eval on a re-weighted retriever would touch every
milestone from M5 onward that builds on `hybrid+rerank`, which is a real
follow-up worth doing deliberately rather than folding into a same-day fix.
Recorded here as a confirmed, tested direction rather than a speculative one:
`eval/fusion_sweep.py` reproduces the exact M3/M4 baselines before running
the sweep, so the numbers above are anchored to the same eval set and the
same retrieval code already in this repo.

## Milestone 5: reranking

`RerankedRetriever` (`src/retrieval/rerank.py`) wraps `HybridRetriever`: fused
top-20 candidates go through a cross-encoder (`BAAI/bge-reranker-base`, local,
no API key) scored as (query, chunk_text) pairs in one batch, and the top-5
by cross-encoder score are what generation sees. Retrieval-stage results,
same 45-question set, same `k = 5`:

| Config | hit@5 | MRR | headroom (hit@5 - MRR) |
|---|---|---|---|
| dense-only | 0.867 | 0.686 | 0.190 |
| hybrid (dense + sparse, RRF) | 0.844 | 0.675 | 0.169 |
| hybrid + rerank | **0.911** | **0.867** | **0.044** |

Per category:

| Category | n | dense hit@5 | hybrid hit@5 | rerank hit@5 | dense MRR | hybrid MRR | rerank MRR |
|---|---|---|---|---|---|---|---|
| code_or_table | 5 | 1.000 | 1.000 | 1.000 | 0.717 | 0.717 | 1.000 |
| exact_term | 21 | 0.952 | 0.952 | **1.000** | 0.810 | 0.810 | **0.929** |
| paraphrase | 12 | 0.917 | 0.833 | 0.917 | 0.711 | 0.669 | 0.875 |
| wording_mismatch | 7 | 0.429 | 0.429 | **0.571** | 0.250 | 0.250 | **0.571** |
| **overall** | **45** | **0.867** | **0.844** | **0.911** | **0.686** | **0.675** | **0.867** |

Reranking is the first stage that actually moves the eval set's two known weak
spots. `exact_term` closes its one remaining gap entirely: the last question
that had survived M3's two rounds of deliberately harder lexical questions now
lands at rank 1. `wording_mismatch`, flagged in M3 as the corpus's real gap and
untouched by hybrid search in M4, improves from 0.429/0.250 to 0.571/0.571,
more than doubling its MRR. The gap between hit@5 and MRR, which measures how
much of the improvement is *reordering* rather than *finding new candidates*,
shrinks from dense's 0.190 down to 0.044. Nearly every gold chunk the pipeline
finds at all is now landing at rank 1, which is exactly what a rescoring stage
over an already-fixed candidate set should do and a retrieval stage alone
cannot.

**Failure-flip analysis (vs hybrid).** Fail to pass: `q005` (exact_term),
`q016`, `q024` (paraphrase), `q026`, `q029` (wording_mismatch), five questions,
all landing at rank 1 post-rerank. Pass to fail: `q009` (wording_mismatch,
hybrid rank 2) and `q019` (paraphrase, hybrid rank 5), both drop out of the top
5 entirely (`first_gold_rank` is `null` post-rerank), meaning the cross-encoder
judged some other candidate in the same 20 more relevant, not that the gold
chunk fell out of the candidate set. This is the cost side of the same
joint-attention mechanism that produces the gains: a bi-encoder's query/chunk
independence means it can never be *confidently* wrong about a pair the way a
cross-encoder occasionally can. Two questions (`q027`, `q028`, both
`wording_mismatch`) remain missed by every retriever tried so far, dense,
hybrid, and reranked alike, and are a candidate for Milestone 6+'s "what I'd do
next" rather than something this stage could have fixed.

**Latency, measured on this machine (CPU, no GPU), 45 questions, 20
candidates reranked per question:**

| Stage | mean | median | p95 |
|---|---|---|---|
| hybrid retrieval (dense top-20 + sparse top-20 + RRF) | 105 ms | 100 ms | 153 ms |
| rerank (cross-encoder, 20 candidates) | 15.8 s | 13.9 s | 22.7 s |

Reranking costs roughly **150x** the entire retrieval stage combined. Dense
and sparse retrieval are cheap because their expensive half (embedding the
corpus, building the tsvector index) happened once at ingestion time; the
cross-encoder has no precomputable half, so every candidate is a fresh forward
pass at query time (see [[Bi-Encoder vs Cross-Encoder]] in the vault for the
full argument). At this corpus's size and on CPU, that makes the reranked
pipeline unusable for an interactive API as built. A real deployment would
need a GPU, a smaller/distilled cross-encoder, or fewer than 20 candidates
reranked. That trade-off is now a measured number rather than a guess, which
is the whole point of measuring it before Milestone 8 builds an API around it.

## Milestone 6: grounded generation, structured citations and a sufficiency check

`generation/schemas.py` defines `GroundedAnswer`: a refusal flag, or a list of
`CitedSentence`s, each carrying the chunk ids it claims to be grounded in
(empty only when `is_transition=true` marks a purely connective sentence).
`generation/sufficiency.py` runs one cheap structured call *before*
generation, question plus the retrieved chunks in, `{sufficient, reason}` out,
and on a clear "no", generation is skipped entirely and the refusal is
returned immediately. `generation/generate.py` adds `generate_grounded`, a
second path alongside (not replacing) Milestone 3's `generate_naive`: it
forces the model's output through `GroundedAnswer`'s JSON schema via the
provider's new `complete_json`, and validates every cited id against the ids
actually shown, treating an invented id as a validation failure, not a silent
pass. Both the sufficiency call and the generation call share one retry
contract (`generation/structured.py`'s `call_structured`): on a schema or
citation validation failure, retry once with the error appended to the
prompt; fail a second time and raise rather than return something that looks
like an answer. See [[Grounded Generation and Sufficiency]] in the vault for
why the sufficiency check is a separate call rather than a "refuse if you
can't answer" instruction folded into generation.

Both rows below use the Milestone 5 retriever (`hybrid+rerank`), so the only
variable is the generation method:

| Config | answer accuracy | refusal accuracy | false refusals | tokens (in/out) |
|---|---|---|---|---|
| hybrid+rerank, naive gen (M3-style) | 0.889 | 0.000 | 0 | 58,241 / 5,555 |
| hybrid+rerank, grounded gen (M6) | 0.822 | **0.857** | 2 | 124,371 / 7,494 |

**Refusal accuracy: 6/7, meets the target.** PLAN.md's acceptance criterion
("refusal accuracy ≥ 5/6") predates the eval set's Milestone 3 expansion from
6 to 7 unanswerable questions. Read as a rate (≥ 0.833) rather than a literal
fraction, 6/7 = 0.857 clears it on the first attempt, no prompt iteration
needed. The one miss, `q040` (automatic pagination via a query model), is a
plausible near-miss: the excerpts show a manual `offset`/`limit` pattern that
is genuinely adjacent to what the question asks, and the judge read that as
sufficient rather than noticing "automatic" was the operative word it doesn't
support.

**Answer accuracy dropped 5 points, but the real regression is zero
questions, not three.** Naive's 5 wrong answers (`q019`, `q023`, `q027`,
`q028`, `q034`) are all still wrong under grounded generation, no fail-to-pass
flips, but three more flip pass-to-fail: `q018`, `q021`, `q029`. All three are
the substring-scoring artifact M3 already named and predicted would resurface
here ("three questions of noise sits above [the >2] threshold... decide this
before M6 measures against it, rather than diagnosing a regression that is a
wording artifact"). Each one's `expected_answer_contains` is a single literal
identifier, `BackgroundTasks` (`q018`, `q029`) or `HTTPX` (`q021`), that
naive's verbose, code-example-laden prose happens to spell out and grounded's
terser, per-sentence-cited prose paraphrases around ("background tasks",
"AsyncClient") without ever typing the literal token. Manually reading all
three grounded answers confirms they correctly describe the mechanism the gold
label asks for. Net real regression: **0 questions**, well inside the ≤2
budget. The criterion is met once the pre-flagged scoring artifact is
excluded, exactly as M3 anticipated.

**The two false refusals are a retrieval miss inherited from Milestone 5, not
a sufficiency-prompt problem.** `q027` and `q028` (both `wording_mismatch`)
are the same two questions M5's README already named as "missed by every
retriever tried so far... a candidate for Milestone 6+'s 'what I'd do next'
rather than something [M5] could have fixed." Their gold chunk sits outside
the top-5 the reranker hands to generation. The sufficiency judge correctly
determined the *chunks it was actually shown* do not answer the question;
refusing on genuinely insufficient context is the check working as designed.
Iterating the sufficiency prompt would not fix this. The fix is retrieval
finding the right chunk in the first place, unchanged scope for this
milestone.

**Cost: the sufficiency gate roughly doubles token spend.** 124k/7.5k tokens
vs naive's 58k/5.6k. Every question pays for a sufficiency call whether or not
generation runs afterward, and answerable questions pay for both calls plus a
citation-vocabulary-labelled context (chunk ids prepended to every chunk) that
naive's prompt deliberately omits. This is the price of turning "is this
grounded" from an unverifiable property of prose into a structural, checkable
one. Milestone 7 adds a further per-sentence entailment call on top of this,
so the real per-answer cost curve is written up there.

**Retry mechanics, exercised with a mocked LLM** (`tests/test_structured.py`,
`tests/test_generate_grounded.py::TestInventedCitationRetry`): a malformed-JSON
response and an invented-citation-id response both trigger exactly one retry
with the specific error appended to the prompt, and two consecutive failures
raise `StructuredOutputError` rather than returning a degraded result.

**Deviations from the plan as written:**
- `LLMProvider` gained a `complete_json(system, user, json_schema, ...)`
  method (`src/providers/llm.py`), not named in PLAN.md's file list for this
  milestone. Forced JSON-schema output has to come from somewhere below
  `generate.py`, and the provider boundary, already the one seam every call
  that costs money crosses, is where every other cross-cutting concern in
  this codebase (token counting, the missing-key error) already lives.
  `complete` is untouched; every Milestone 3 test still passes unmodified.
- The retry-once-then-hard-fail contract PLAN.md's task 3 asks for on the
  *generation* call (`generation/structured.py`) is applied to the
  *sufficiency* call too. Both are structured calls to the same class of
  model with the same failure mode (occasional malformed JSON), and giving
  the judge no retry would make refusal accuracy hostage to a strictly
  more fragile call than the one PLAN.md explicitly hardened.
- PLAN.md's literal `CitedSentence` class body omits `is_transition`, which
  its own comment on the same class refers to (`# chunk ids, >=1 unless
  is_transition`). Implemented per the comment, since dropping it would make
  a purely connective sentence unable to satisfy the schema at all.

## Milestone 7: citation verification

`verification/entailment.py` adds a second, independent check on top of what
Milestone 6 already does. Milestone 6 makes the LLM *say* every sentence is
grounded (a chunk id per claim, an invented id rejected inside the generation
call's own retry loop); this milestone checks whether that's actually true,
from the outside, without trusting the generator's own bookkeeping. Two
checks run per non-transition sentence: **existence** (every cited id must be
among the ids actually retrieved for this question, any invented id drops
the whole sentence, zero tolerance) and **entailment** (one cheap-model call
per cited chunk, "does this excerpt support this claim, yes or no," the
sentence survives if at least one citation passes). Failed sentences are
dropped from the answer and logged in `dropped_sentences` with a reason.
`eval/run_eval.py --verify` (grounded generation only) wires this into
scoring: the eval reads the *verified* text, not the raw generated one. See
[[Citation Verification]] in the vault for why this can't just be folded into
the generation prompt's citation instruction.

| Config | answer accuracy | refusal accuracy | drop rate | citation precision | entailment calls/answer |
|---|---|---|---|---|---|
| hybrid+rerank, grounded gen (M6, unverified) | 0.822 | 0.857 | — | — | — |
| hybrid+rerank, grounded gen + verify (M7) | 0.800 | 0.857 | **0.000** | **1.000** | 1.93 |

**Drop rate is 0.000, and the finding is that the check almost never fires,
not that it doesn't matter.** Across 84 generated sentences on the full
52-question eval set, not one was dropped: every citation the model produced
was both real and (per the judge) supported by its cited excerpt. That is a
property of this specific setup, a small, cheap, well-instructed model
generating short per-sentence claims against numbered context it was just
shown, on a public corpus it likely also has parametric knowledge of, judged
by a judge sharing weights with the generator (`DEFAULT_JUDGE_MODEL ==
DEFAULT_GENERATION_MODEL`, a limitation already named in `providers/llm.py`).
It is not evidence that citation hallucination isn't a real failure mode in
general. The seeded tests in `tests/test_entailment.py` exist precisely
because the live corpus never produces a positive case: without them, this
milestone's two checks would ship with zero test coverage of the failure they
exist to catch. **Citation precision is 1.000 by construction** (see
PLAN.md's deviation note) and is asserted independently at the harness level
(`eval/run_eval.py`) rather than only trusted from `verify_answer`'s own
contract.

**Answer accuracy dropped 2.2 points (0.822 to 0.800), but the real
regression is zero questions, same pattern as Milestone 6.** The only
newly-wrong question, `q016`, had **no sentences dropped at all**; its
`dropped_sentences` list is empty. The two runs simply generated different
answer text on two separate API calls (`gpt-5.4-mini` at `temperature=0` is
not perfectly deterministic in practice), and the new phrasing happens to
drop the literal word "order" from `expected_answer_contains: ["order",
"/users/me"]` while still correctly explaining that path order matters. This
is the same substring-scoring artifact class M3 predicted and M6 already hit
three times. Verification did not cause this regression, and there is
nothing for the verifier to have caught here since nothing it checks
(citation existence, citation entailment) changed between the two answers.

**Cost: verification adds ~1.93 entailment calls per answered question,
roughly 370 input / 13 output tokens each.** 85 entailment calls across 44
answered questions (45 answerable minus 2 false refusals, plus the 1
unanswerable question answered anyway). Isolated by diffing this run's total
token spend against the M6 (unverified) row on the same retriever and eval
set: ~31,471 input / 1,138 output tokens attributable to verification alone,
on top of the sufficiency-plus-generation cost Milestone 6 already measured.
Existence checks are free (a local set-membership test); every dollar here is
the entailment judge.

**Seeded tests, not a live failure.** `tests/test_entailment.py` constructs a
`GroundedAnswer` directly rather than going through `generate_grounded`,
because Milestone 6's own citation validator already rejects an invented id
before it can leave generation. The harness-level path literally cannot
produce the input this milestone's existence check is built to catch. Two
scenarios are seeded: a citation to a chunk id never retrieved (existence
check drops the sentence, no entailment call made), and a citation to a real,
retrieved chunk whose content does not support the claim (entailment check
drops the sentence after one judge call). Both are caught. See PLAN.md's
Milestone 7 deviations for the full reasoning.

**Deviations from the plan as written:**
- Existence and entailment are asymmetric: *any* invented citation drops the
  whole sentence (zero tolerance), while entailment only needs *one* citation
  to pass. PLAN.md's own wording for entailment ("a sentence survives if ≥1
  of its citations passes") has no equivalent leniency clause for existence,
  and treating a fabricated id as equivalent to a real-but-unsupporting one
  would be treating two very different failure modes as one.
- `citation_precision` is 1.0 by construction rather than independently
  re-derived per citation. See PLAN.md's deviation note for why, and why
  that is not the same as hardcoding it.
- The seeded fake-citation test runs against `verify_answer` directly, not
  through the CLI (see above).

## Milestone 8: API, minimal UI, README

`src/api/main.py` wires the whole pipeline (dense, sparse, RRF fusion,
cross-encoder rerank, sufficiency-gated grounded generation, citation
verification) behind one FastAPI endpoint, `POST /query`, and returns every
stage's output, not just the final answer: sparse top-k, dense top-k, fused
top-k with RRF scores, the reranked candidates actually passed to generation,
the refusal/sufficiency outcome, surviving cited sentences, dropped sentences
with their drop reason, per-stage latency, and token cost. `ui/index.html` is
a single static page, served at `GET /`, that renders that trace as a
pipeline view. The point, per PLAN.md, is that a reviewer can *see* each
stage working, including a dropped or refused answer, rather than reading
only the final text. See "Full-Trace API and UI" in the Obsidian vault for
why the trace is the deliverable here, not the answer alone.

**Why this shape.** Every milestone from M3 onward earned its place by a
per-question or per-stage measurement that the aggregate number alone hid.
M4's regression was invisible except as a fail/pass flip list; M7's 0.000
drop rate mattered because it was checked against per-sentence detail. This
endpoint is that same idea, live and per-query, instead of only in
`results.jsonl`.

**Verified on a running instance** (2026-08-03, DB populated, real OpenAI
key): an answerable question (`"How do you declare a query parameter with a
default value?"`) returned a correctly cited, fully-verified three-sentence
answer with the gold chunk (`#4562`) at rank 1 in dense, fused, and reranked;
a deliberately unanswerable one (`"Does FastAPI support GraphQL subscriptions
natively?"`) returned a refused answer with a specific, accurate reason, and
incidentally exercised a real edge case: sparse retrieval found zero
candidates for that query (no shared vocabulary with the corpus), which the
UI renders as "no candidates" rather than breaking. Per-stage latency in that
run: dense 48s cold / 127ms warm, sparse <20ms, fusion ~1ms, rerank 19-37s
(CPU, matches M5's measured cost), generation 2-14s, verification 0-6s,
consistent with every per-stage number already measured in M3-M7, now visible
on a live request instead of only in an aggregate eval row.

**Deviations from the plan as written:**
- `fastapi[standard]` (which pulls in `uvicorn` to serve it and `httpx` for
  its own `TestClient`) was added to `pyproject.toml`. FastAPI itself was
  already decided on up front (see PLAN.md's "Global conventions":
  `Frameworks: FastAPI`), but nothing needed it to actually run before this
  milestone, same reasoning already used for `openai` in that same list.
- The response's "per-citation verification status" is sentence-level, not
  citation-level. `verify_answer` (M7) decides per *sentence*, kept whole or
  dropped whole, and on a multi-citation sentence, checks entailment on the
  first citation, then stops on the first pass (`verify_answer`'s own
  short-circuit, `entailment.py`). There is no real per-citation verdict for
  a citation past the first passing one to report; inventing one would mean
  either re-running entailment a second time (double cost, and a second call
  can disagree with the first at `temperature=0` in practice, see M7's
  `q016` note) or fabricating a status the pipeline never actually computed.
  The trace reports what was actually decided: which sentences survived,
  which were dropped, and why.
- Sufficiency and generation are timed as one `generation` stage, not split.
  `generate_grounded` runs them as one call chain with no exposed seam
  between them; splitting the timing would require calling the sufficiency
  judge a second time for the trace alone, at real dollar cost, to measure a
  number this project's own conventions (everything else here is measured,
  not estimated) would then have to caveat as unmeasured-as-designed.

## Status

| Milestone | Status |
|---|---|
| M0 Scaffold & infrastructure | done |
| M1 Ingestion & indexing | done |
| M2 Eval set & harness | done |
| M3 Dense baseline & naive generation | done |
| M4 Hybrid search | measured, criterion not met (documented, not iterated), see note above |
| M5 Reranking | done, hit@5 0.911, MRR 0.867, see note above |
| M6 Grounded generation | done, refusal accuracy 0.857 (6/7), answer accuracy 0.822 (5-pt drop, 0 real regression after excluding a pre-flagged substring-scoring artifact), see note above |
| M7 Citation verification | done, drop rate 0.000, citation precision 1.000, 1.93 entailment calls/answer; answer accuracy 0.800 (2-pt drop, 0 real regression), see note above |
| M8 API, minimal UI, README | done, `POST /query` full-trace endpoint + single-file UI, verified live against a real query and a real refusal, see note above |

## Results across every milestone

One row per milestone, all on the same 45-question eval set (52 total,
including 7 unanswerable) and the same scoring rule. This progression,
baseline, hybrid, rerank, grounded generation, verification, is the
portfolio story; every number below is sourced from the milestone sections
above and `eval/results.jsonl`.

| Milestone | Retriever | Generation | hit@5 | MRR | answer acc | refusal acc |
|---|---|---|---|---|---|---|
| — (floor) | random sample | — | 0.000 | 0.000 | n/a | n/a |
| — (control) | no retrieval | naive | n/a | n/a | 0.444 | 0.000 |
| M3 | dense-only | naive | 0.867 | 0.686 | 0.844 | 0.000 |
| M4 | hybrid (dense+sparse, RRF) | naive | 0.844 | 0.675 | — | — |
| M5 | hybrid + rerank | naive | **0.911** | **0.867** | 0.889 | 0.000 |
| M6 | hybrid + rerank | grounded (cited, sufficiency-gated) | 0.911 | 0.867 | 0.822 | **0.857** |
| M7 | hybrid + rerank | grounded + verified citations | 0.911 | 0.867 | 0.800 | 0.857 |

Retrieval quality (hit@5/MRR) is set once by the retriever and unaffected by
what generation does with the result, so M6/M7 inherit M5's numbers on those
two columns. The interesting movement in those rows is in answer/refusal
accuracy, not retrieval. M4 has no answer/refusal row: it was never wired
into the answer stage, since it did not clear its own acceptance criterion
and M5 (which did) became the retriever every later milestone builds on. Read
the full context for each number in its own milestone section above; in
particular, M6 and M7's answer-accuracy drops are 0 real regressions once a
recurring substring-scoring artifact is excluded, not genuine quality loss.

## Architecture

```
                        POST /query
                             |
                             v
        +--------------------------------------+
        |  question                             |
        +--------------------------------------+
             |                        |
             v                        v
      [ dense retrieval ]      [ sparse retrieval ]      M3 / M4
      cosine top-20            ts_rank_cd top-20
      (pgvector)               (websearch_to_tsquery)
             |                        |
             +-----------+------------+
                         v
                [ RRF fusion, top-20 ]                   M4
                         |
                         v
              [ cross-encoder rerank ]                   M5
              bge-reranker-base, top-5
                         |
                         v
              [ sufficiency check ]  -- insufficient --> refuse, stop
                         |                                          M6
                       sufficient
                         v
              [ grounded generation ]
              JSON-schema-forced, per-sentence citations
                         |
                         v
              [ citation verification ]                 M7
              existence + entailment, per sentence
                         |
                         v
        answer: surviving sentences + dropped_sentences
                         |
                         v
              full trace returned to caller               M8
              (every box above, plus latency/tokens)
                         |
                         v
              ui/index.html renders the trace
```

Each box is a stage a milestone introduced and measured independently before
the next one was built on top of it. The eval-first ordering in
`PLAN.md`/"Why Eval Comes First" is what makes this diagram more than a
picture of the final code: every arrow in it is backed by a row in the
results table above showing what that stage actually changed.

## Trade-offs & limitations

Named here deliberately, before a reviewer has to find them:

- **No per-chunk access control.** Every chunk in the index is retrievable by
  every query; there is no notion of a user, a permission, or a document
  being restricted to some audience. A real internal-docs deployment (as
  opposed to this project's public FastAPI corpus) would need retrieval
  filtered by the caller's access before ranking, not after. Closing this
  is the top stretch goal below.
- **Single-tenant.** One corpus, one index, no isolation between callers.
- **English-only.** The analyzer (`websearch_to_tsquery('english', ...)`)
  and the embedding model (`bge-small-en-v1.5`) are both English-specific;
  neither ingestion nor query-time language detection exists.
- **Substring-based answer scoring**, used throughout the eval (see
  "Known limitations of the eval" above). Measured cost: 3-4 points of
  answer accuracy across M3, M6, and M7 are scoring artifacts (paraphrases
  around a single required literal token), not quality differences,
  documented per-milestone rather than smoothed over, because the point of
  naming a measurement's limitation is knowing when to distrust the number
  it produces.
- **LLM-judge entailment instead of a dedicated NLI model**, and the judge
  shares weights with the generator (`DEFAULT_JUDGE_MODEL ==
  DEFAULT_GENERATION_MODEL`). M7 already names this: a same-weights judge is
  structurally biased toward finding the generator's own output
  well-supported, and the 0.000 drop rate measured there cannot distinguish
  "the generator never overreaches" from "the judge is too lenient to catch
  it when it does."
- **The corpus is public documentation**, not proprietary internal data the
  generation model has no prior exposure to. M3's no-retrieval control
  (0.444 answer accuracy with zero context) exists specifically because this
  matters: some fraction of every answer-accuracy number in this project is
  the model's own pretraining on FastAPI's public docs, not retrieval.
- **Rerank latency makes the reranked pipeline unusable for a
  latency-sensitive interactive API as built**, 13.9s median on CPU per
  M5's measurement, confirmed live in M8's own test run (19-37s depending on
  candidate count and whether the model was already warm in memory). A real
  deployment needs a GPU, a smaller/distilled cross-encoder, or fewer
  reranked candidates; none of those were built here because M5's job was to
  measure the trade-off, not resolve it.
- **No caching, no streaming, no concurrent-request load testing.** The API
  is a demo of the pipeline's correctness and observability, not a
  production service: one query at a time, synchronous, no rate limiting.

## What I'd do next

In roughly the priority order `PLAN.md` lists them:

1. **Parent-child retrieval**: retrieve on smaller child chunks, expand to
   the parent section before generation, and measure whether that helps the
   two questions (`q027`, `q028`) that stayed missed through every retriever
   tried from M3 through M5.
2. **Per-chunk access control**: the biggest gap in "Trade-offs &
   limitations" above, and the one that would matter most for any real
   (non-public-docs) deployment of this design.
3. **A dedicated NLI model for entailment**, replacing the same-weights LLM
   judge M7 already flagged as unable to distinguish a genuinely clean
   answer from a judge too lenient to catch a bad one.
4. **Query rewriting** (acronym expansion, symptom-to-feature translation)
   aimed squarely at `wording_mismatch`, the corpus's one durable weak spot
   across every milestone from M3 onward.
5. **LLM-judge answer scoring**, replacing the substring match this README
   repeatedly documents as costing several points of measured accuracy.
6. **A smaller/distilled reranker or GPU inference**, to make the M5
   retriever usable in an interactive setting rather than only in an
   eval-batch or demo-with-a-visible-spinner setting.

## Running it

Requires Docker and Python 3.11+.

```bash
docker compose up -d
python -m src.db
python -m src.ingestion.run
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000`. The API serves `ui/index.html` directly
at `/`, so there is nothing separate to host. Ask a question in the box; the
page renders the full trace (sparse/dense/fused/reranked candidates, the
answer or refusal, dropped sentences if any, and per-stage latency/cost) for
that exact query. A real `OPENAI_API_KEY` in `.env` is required for the
generation and verification stages; retrieval alone (`hit@5`/MRR) works
without one.

The `Makefile` documents intent (`make up`, `make migrate`, `make test`) but
`make` is not installed on the machine this was built on; the commands above
are the underlying calls it would run.
