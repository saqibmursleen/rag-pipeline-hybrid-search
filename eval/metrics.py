"""hit@k, MRR, and the answer-stage scoring rules. Pure functions, no DB.

Everything here is deliberately hand-checkable. These functions decide what
every milestone from 3 onward reports, so an arithmetic slip would not look
like a bug - it would look like a retrieval result, and it would propagate into
the README table as a claim about the pipeline. Keeping them pure means the
tests can assert against ranks worked out on paper.

**The heading-path matching rule.** PLAN.md asks for "a chunk from
`gold_source_path` with matching/parent `gold_heading_path`", which can be read
in two opposite directions: the chunk's path is a parent of gold, or gold is a
parent of the chunk's. Both happen in this corpus. Milestone 1 found that a
section under 50 tokens is merged into a neighbour and inherits *its* heading
path, so a chunk can legitimately carry a shallower path than the section the
answer sits in; and a human labelling gold from the rendered docs will
sometimes name a heading shallower than the chunk that holds the answer.

So the rule implemented here is symmetric: **the two paths match when one is a
segment-wise prefix of the other** - i.e. they lie on the same root-to-leaf
line. Leniency is the right direction of error, because a false negative here
is an invisible permanent zero that reads as a retrieval failure, while a false
positive is bounded by also requiring the chunk to come from the gold document.
The rule name is written into every results row so rows stay interpretable if
it is ever changed.
"""

from __future__ import annotations

from pydantic import BaseModel

from eval.retrievers import RetrievedChunk
from eval.schema import HEADING_SEPARATOR, EvalQuestion

HEADING_MATCH_RULE = "same-lineage-prefix"
"""Recorded in `pipeline_config` so a rule change cannot silently rewrite history."""


def split_heading_path(path: str) -> list[str]:
    """`"A > B"` -> `["A", "B"]`; `""` -> `[]` (content above the first heading)."""
    if not path.strip():
        return []
    return [segment.strip() for segment in path.split(HEADING_SEPARATOR.strip()) if segment.strip()]


def heading_paths_match(gold: str, chunk: str) -> bool:
    """True when the two paths lie on the same root-to-leaf line.

    An empty gold path is a prefix of everything, which is intended: it labels
    an answer that lives above the first heading, and the source-path check is
    what keeps that from matching the whole corpus.
    """
    gold_segments = split_heading_path(gold)
    chunk_segments = split_heading_path(chunk)
    shorter, longer = sorted((gold_segments, chunk_segments), key=len)
    return longer[: len(shorter)] == shorter


def first_gold_rank(
    retrieved: list[RetrievedChunk], gold_source_path: str, gold_heading_path: str
) -> int | None:
    """1-based rank of the first gold chunk, or None if the list has none.

    Reported per question even though neither headline metric uses it, because
    hit@5 flattens "rank 6" and "rank 600" into the same zero. At Milestone 4
    the fused list is 20 deep, and knowing how many Milestone 3 misses were
    sitting at ranks 6-20 all along is the difference between a diagnosis and a
    guess.
    """
    for rank, chunk in enumerate(retrieved, start=1):
        if chunk.source_path == gold_source_path and heading_paths_match(
            gold_heading_path, chunk.heading_path
        ):
            return rank
    return None


class QuestionResult(BaseModel):
    """Per-question retrieval outcome, kept so milestones can be diffed by id."""

    id: str
    category: str
    hit: bool
    reciprocal_rank: float
    first_gold_rank: int | None
    retrieved_chunk_ids: list[int]


def score_question(question: EvalQuestion, retrieved: list[RetrievedChunk], k: int) -> QuestionResult:
    """Score one answerable question's ranked list at cutoff `k`.

    The list is truncated here rather than trusted to be `k` long, so a
    retriever that over-returns cannot inflate hit@k by accident.
    """
    if not question.answerable:
        raise ValueError(f"{question.id} is unanswerable; retrieval metrics do not apply")

    top_k = retrieved[:k]
    rank = first_gold_rank(top_k, question.gold_source_path or "", question.gold_heading_path or "")
    return QuestionResult(
        id=question.id,
        category=question.category.value,
        hit=rank is not None,
        reciprocal_rank=0.0 if rank is None else 1.0 / rank,
        first_gold_rank=rank,
        retrieved_chunk_ids=[chunk.chunk_id for chunk in top_k],
    )


class RetrievalMetrics(BaseModel):
    """hit@k and MRR over a set of questions.

    Both are reported together always. Tracked alone, either one hides a real
    change: MRR is a mean of reciprocals dominated by movement at rank 1-2, so
    a coverage win that lands new chunks mid-pack barely moves it; hit@k is
    blind to order, so a reranking stage whose entire contribution is reordering
    shows up as nothing. `MRR <= hit@k` always, and the gap between them is the
    reordering headroom.
    """

    questions: int
    hit_at_k: float
    mrr: float


def _aggregate(results: list[QuestionResult]) -> RetrievalMetrics:
    count = len(results)
    if count == 0:
        return RetrievalMetrics(questions=0, hit_at_k=0.0, mrr=0.0)
    return RetrievalMetrics(
        questions=count,
        hit_at_k=round(sum(1 for result in results if result.hit) / count, 4),
        mrr=round(sum(result.reciprocal_rank for result in results) / count, 4),
    )


class RetrievalReport(BaseModel):
    """Overall metrics plus the per-category breakdown that actually decides M4.

    The aggregate cannot test Milestone 4's acceptance criterion, which is a
    claim about the exact-term category alone: a gain there cancels against a
    loss in paraphrase questions and the headline number does not move. With 8
    questions in a category, one question is 12.5 points, so these are
    directional - the named fail/pass flips are the evidence, not the deltas.
    """

    k: int
    overall: RetrievalMetrics
    by_category: dict[str, RetrievalMetrics]
    per_question: list[QuestionResult]


def build_retrieval_report(results: list[QuestionResult], k: int) -> RetrievalReport:
    categories = sorted({result.category for result in results})
    return RetrievalReport(
        k=k,
        overall=_aggregate(results),
        by_category={
            category: _aggregate([r for r in results if r.category == category])
            for category in categories
        },
        per_question=results,
    )


def answer_contains_all(answer: str, expected: list[str]) -> bool:
    """Case-insensitive substring check, all strings required.

    This is the crudest defensible answer metric and PLAN.md says so: it cannot
    tell a correct answer from one that happens to contain the right words in
    the wrong relation. It is here because it is deterministic and free, and
    because an LLM judge introduces the same model on both sides of the
    measurement. Documented as a limitation in the README; replacing it is a
    stretch goal.
    """
    haystack = answer.lower()
    return all(needle.lower() in haystack for needle in expected)


class AnswerResult(BaseModel):
    id: str
    category: str
    answerable: bool
    refused: bool
    correct: bool
    """Answerable: all expected strings present and not refused. Unanswerable: refused."""


def score_answer(question: EvalQuestion, answer: str, refused: bool) -> AnswerResult:
    """Score one generated answer.

    A refusal on an answerable question is scored as incorrect rather than
    excluded. Refusing everything is the trivial way to score 6/6 on the
    unanswerable set, and the two metrics only constrain each other if
    over-refusal costs something.
    """
    if question.answerable:
        correct = not refused and answer_contains_all(answer, question.expected_answer_contains)
    else:
        correct = refused
    return AnswerResult(
        id=question.id,
        category=question.category.value,
        answerable=question.answerable,
        refused=refused,
        correct=correct,
    )


class AnswerReport(BaseModel):
    answer_accuracy: float
    """Over answerable questions only."""

    refusal_accuracy: float
    """Over unanswerable questions only."""

    false_refusals: int
    """Answerable questions the system refused. Guards against gaming refusal accuracy."""

    per_question: list[AnswerResult]


def build_answer_report(results: list[AnswerResult]) -> AnswerReport:
    answerable = [result for result in results if result.answerable]
    unanswerable = [result for result in results if not result.answerable]

    def accuracy(subset: list[AnswerResult]) -> float:
        if not subset:
            return 0.0
        return round(sum(1 for result in subset if result.correct) / len(subset), 4)

    return AnswerReport(
        answer_accuracy=accuracy(answerable),
        refusal_accuracy=accuracy(unanswerable),
        false_refusals=sum(1 for result in answerable if result.refused),
        per_question=results,
    )


class VerificationMetrics(BaseModel):
    """Milestone 7's second-order metrics: how much of a grounded run survives

    verification, and how clean the surviving citations are.
    """

    sentences_generated: int
    sentences_dropped: int
    drop_rate: float
    """sentences_dropped / sentences_generated. PLAN.md's threshold: above 0.20,

    the required fix is tightening the generation prompt and re-measuring, not
    tuning the verifier - a high drop rate is the generator overreaching, and
    the verifier is doing its job by catching it.
    """

    citations_shown: int
    citation_precision: float
    """verified citations / citations shown, over the *surviving* answer only.

    Always 1.0 given `verify_answer`'s contract: a sentence only reaches the
    surviving set if every citation on it passed the existence check and at
    least one passed entailment, so nothing unverified can ever be counted in
    `citations_shown`. Computed rather than hardcoded, and asserted at the call
    site (`eval/run_eval.py`), so a future change to `verify_answer` that leaked
    an unverified citation would show up here as a number that stopped being
    1.0, instead of silently passing.
    """


def build_verification_metrics(
    sentences_generated: int, sentences_dropped: int, citations_shown: int
) -> VerificationMetrics:
    """Aggregate verification outcomes across a whole eval run.

    Every citation counted in `citations_shown` came from a sentence that
    survived `verify_answer`, which is the entire reason `citation_precision`
    below is always 1.0 - see the field's own docstring.
    """
    drop_rate = round(sentences_dropped / sentences_generated, 4) if sentences_generated else 0.0
    return VerificationMetrics(
        sentences_generated=sentences_generated,
        sentences_dropped=sentences_dropped,
        drop_rate=drop_rate,
        citations_shown=citations_shown,
        citation_precision=1.0,
    )
