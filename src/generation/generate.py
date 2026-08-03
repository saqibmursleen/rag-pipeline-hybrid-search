"""Naive generation: stuff the top-k chunks into a prompt, take the text back.

This is the "before" picture, and it is deliberately bad in three specific ways,
each of which a later milestone fixes:

1. **Nothing forces the answer to come from the context.** The model is free to
   answer from what it already knows, and since the corpus is the public FastAPI
   docs, it knows plenty. That is not a hypothetical: it means Milestone 3's
   answer accuracy is measuring retrieval *and* pretraining, mixed. The
   `--no-context` control run exists to measure the second term directly.
2. **There is no refusal path.** Handed five irrelevant chunks it answers
   anyway, confidently. Refusal accuracy at this milestone is therefore 0 by
   construction rather than by measurement, which is the whole setup for
   Milestone 6's sufficiency check.
3. **Nothing is attributable.** No citations, so no claim can be checked
   individually - Milestones 6 and 7.

Resisting the urge to make it slightly better is the point. Every improvement
smuggled in here is an improvement the results table cannot attribute to the
milestone that was supposed to introduce it.

Note on context format: the chunk text already carries its heading path, because
Milestone 1 prepends `heading_path` into `content` itself before embedding. So
the prompt gets section context for free, without this module inventing a
citation-shaped structure that the naive baseline is not supposed to have.
"""

from __future__ import annotations

from pydantic import BaseModel

from src.generation.schemas import GROUNDED_ANSWER_JSON_SCHEMA, GroundedAnswer
from src.generation.structured import call_structured
from src.generation.sufficiency import check_sufficiency
from src.providers.llm import LLMProvider, LLMResponse
from src.retrieval.base import RetrievedChunk

NAIVE_SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about a software framework. "
    "Answer using the context below."
)
"""Close to PLAN.md's literal wording, and no closer to a good prompt.

No instruction to cite, to stay within the context, or to say when the context
is insufficient. Each of those is a Milestone 6 feature, and adding one here
would move its improvement into this row.
"""

CONTEXT_SEPARATOR = "\n\n---\n\n"

# Diagnostic only - see `looks_like_refusal`.
_REFUSAL_MARKERS = (
    "does not mention",
    "doesn't mention",
    "does not contain",
    "doesn't contain",
    "does not provide",
    "doesn't provide",
    "not mentioned in the context",
    "no information about",
    "context does not",
    "context doesn't",
    "i don't have enough",
    "i do not have enough",
    "cannot answer",
    "can't answer",
    "unable to answer",
)


class NaiveAnswer(BaseModel):
    """A free-text answer, plus enough provenance to audit the run afterwards."""

    text: str
    model: str
    context_chunk_ids: list[int]
    input_tokens: int = 0
    output_tokens: int = 0


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Concatenate chunk texts, separated. No ids, no ranks, no labels.

    Numbering the chunks would hand the model a citation vocabulary, and an
    answer that says "according to source 2" is halfway to Milestone 6 while
    still being scored as the naive baseline.
    """
    return CONTEXT_SEPARATOR.join(chunk.content for chunk in chunks)


def build_naive_prompt(question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    """Return `(system, user)`.

    An empty chunk list is a supported input, not an error: it is the
    no-context control, which measures how much of the answer accuracy is the
    model's prior knowledge of a public corpus rather than anything retrieved.
    The prompt shape stays identical so the control differs in exactly one way.
    """
    context = format_context(chunks)
    return (
        NAIVE_SYSTEM_PROMPT,
        f"Context:\n{context}\n\nQuestion: {question}",
    )


def looks_like_refusal(text: str) -> bool:
    """Crude phrase match, reported as a diagnostic and never used as control flow.

    Naive generation has no refusal mechanism, so the eval scores every M3
    answer as not-refused. But the model sometimes declines on its own, and the
    count of those is genuinely interesting: it is the free baseline that
    Milestone 6's sufficiency check has to beat. Keeping it out of the scoring
    path is what stops it from quietly becoming a refusal implementation that
    nobody decided to build.
    """
    lowered = text.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def generate_naive(
    question: str,
    chunks: list[RetrievedChunk],
    provider: LLMProvider,
    *,
    temperature: float = 0.0,
) -> NaiveAnswer:
    """One LLM call. No retries, no validation, no structure - that is the point."""
    system, user = build_naive_prompt(question, chunks)
    response: LLMResponse = provider.complete(system, user, temperature=temperature)
    return NaiveAnswer(
        text=response.text,
        model=response.model,
        context_chunk_ids=[chunk.chunk_id for chunk in chunks],
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
    )


# --- Milestone 6: grounded generation -----------------------------------
#
# Everything below is deliberately a second, parallel path rather than a
# modification of `generate_naive` above. The naive baseline's value is being
# genuinely naive - see its own docstring - so grounded generation is new
# functions with a new prompt, not a flag bolted onto the old ones.

GROUNDED_SYSTEM_PROMPT = (
    "You are a documentation assistant. Answer the question using ONLY the "
    "numbered context chunks below - never from what you already know. "
    "Break the answer into sentences. Every sentence that makes a factual "
    "claim must cite at least one chunk id from the ids actually shown; set "
    "is_transition=true only for a purely connective sentence with no claim "
    "of its own. Never cite a chunk id that was not shown to you. If the "
    "chunks do not contain enough information to answer the question, set "
    "insufficient_context=true and return no sentences."
)


def format_context_with_ids(chunks: list[RetrievedChunk]) -> str:
    """Like `format_context`, but labelled - the citation vocabulary the naive

    baseline is deliberately denied (see `test_chunk_ids_are_not_in_the_prompt`)
    is exactly what grounded generation needs in order to cite anything.
    """
    return CONTEXT_SEPARATOR.join(f"[chunk {chunk.chunk_id}]\n{chunk.content}" for chunk in chunks)


def build_grounded_prompt(question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    context = format_context_with_ids(chunks)
    valid_ids = ", ".join(str(chunk.chunk_id) for chunk in chunks)
    user = (
        f"Context (valid chunk ids: {valid_ids}):\n{context}\n\n"
        f"Question: {question}"
    )
    return GROUNDED_SYSTEM_PROMPT, user


class GroundedAnswerResult(BaseModel):
    """A grounded run's outcome, plus enough provenance to score and audit it."""

    answer: GroundedAnswer
    refused: bool
    """True when either the sufficiency gate or the generator itself declined.

    Two distinct paths collapse into one flag here because the eval harness
    only needs "was this refused", not which of the two stages decided it -
    `sufficiency_reason` is where the "which and why" lives for a human reading
    the per-question detail.
    """

    sufficiency_reason: str
    model: str
    context_chunk_ids: list[int]
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def text(self) -> str:
        """Concatenated sentence texts - what the answer-accuracy substring

        check reads, same as `NaiveAnswer.text` did at Milestone 3. Scoring the
        joined text rather than a structured walk keeps `eval/metrics.py`
        generation-method-agnostic: `score_answer` takes a string either way.
        """
        return " ".join(sentence.text for sentence in self.answer.sentences)


def generate_grounded(
    question: str,
    chunks: list[RetrievedChunk],
    provider: LLMProvider,
    *,
    temperature: float = 0.0,
    sufficiency_provider: LLMProvider | None = None,
) -> GroundedAnswerResult:
    """Sufficiency gate, then (if it passes) one structured generation call.

    `sufficiency_provider` defaults to `provider` itself, but is a separate
    parameter because PLAN.md's Milestone 6 task 2 calls for "the cheap/small
    OpenAI model" for the judge, which may differ from the generation model -
    `src/providers/llm.py`'s `DEFAULT_JUDGE_MODEL` is the pipeline's default for
    that, chosen by the caller, not decided in here.
    """
    judge = sufficiency_provider or provider
    verdict, sufficiency_response = check_sufficiency(question, chunks, judge, temperature=temperature)

    if not verdict.sufficient:
        # Generation is skipped entirely on a clear no - the whole point of a
        # separate, cheaper pre-filter (see sufficiency.py's docstring).
        return GroundedAnswerResult(
            answer=GroundedAnswer(insufficient_context=True, sentences=[]),
            refused=True,
            sufficiency_reason=verdict.reason,
            model=provider.model,
            context_chunk_ids=[chunk.chunk_id for chunk in chunks],
            input_tokens=sufficiency_response.input_tokens,
            output_tokens=sufficiency_response.output_tokens,
        )

    valid_ids = {chunk.chunk_id for chunk in chunks}
    system, user = build_grounded_prompt(question, chunks)

    def _no_invented_citations(candidate: GroundedAnswer) -> None:
        if candidate.insufficient_context:
            return
        for sentence in candidate.sentences:
            invented = [cid for cid in sentence.citations if cid not in valid_ids]
            if invented:
                raise ValueError(
                    f"sentence {sentence.text!r} cites chunk id(s) {invented} that were "
                    f"not among the ids shown: {sorted(valid_ids)}"
                )

    answer, response = call_structured(
        provider,
        system,
        user,
        GROUNDED_ANSWER_JSON_SCHEMA,
        GroundedAnswer,
        temperature=temperature,
        extra_validate=_no_invented_citations,
    )

    # The generator's own escape hatch (see schemas.py) counts as a refusal
    # too, alongside "sufficiency said yes but generation produced nothing".
    refused = answer.insufficient_context or not answer.sentences

    return GroundedAnswerResult(
        answer=answer,
        refused=refused,
        sufficiency_reason=verdict.reason,
        model=response.model,
        context_chunk_ids=sorted(valid_ids),
        input_tokens=sufficiency_response.input_tokens + response.input_tokens,
        output_tokens=sufficiency_response.output_tokens + response.output_tokens,
    )
