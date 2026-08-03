"""The second, independent check: not just "did the model cite something", but
"is what it cited real, and does it actually say what the sentence claims".

Milestone 6 already forces every factual sentence to carry a chunk id and
rejects an invented one *inside* `generate_grounded`'s own retry loop - so by
construction, output that comes through that path cannot fail existence. This
module re-checks it anyway, from the outside, against whatever `chunks` the
caller says were actually retrieved. Two reasons: first, the seeded test this
milestone requires (inject a fake answer citing a non-retrieved id) has to
exercise a code path that does not assume M6's protections ran; second, an
external, structural check that does not trust the generator's own bookkeeping
is the whole point of "verified" - see [[Citation Verification]] in the vault.

Existence and entailment are deliberately asymmetric. Existence is zero
tolerance: a sentence citing even one invented id is dropped outright, because
an invented id is not evidence of anything - there is no chunk behind it to
partially trust. Entailment is per-citation and the sentence survives on the
first citation that passes ("≥1 of its citations passes", PLAN.md's own
wording) - a sentence can legitimately be grounded by one chunk while citing a
second, weaker one alongside it, and dropping it for that would punish
over-citing more than under-citing, the wrong direction of error for a system
whose failure mode to avoid is unsupported claims, not thorough ones.
"""

from __future__ import annotations

from pydantic import BaseModel

from src.generation.schemas import CitedSentence, GroundedAnswer
from src.generation.structured import call_structured
from src.providers.llm import LLMProvider, LLMResponse
from src.retrieval.base import RetrievedChunk

ENTAILMENT_SYSTEM_PROMPT = (
    "You judge whether one source excerpt supports one claim - nothing else. "
    "You are not answering a question or judging the claim's truth in "
    "general, only whether this specific excerpt provides evidence for it. "
    "Answer strictly yes or no."
)

ENTAILMENT_JSON_SCHEMA = {
    "type": "object",
    "properties": {"supported": {"type": "boolean"}},
    "required": ["supported"],
    "additionalProperties": False,
}


class EntailmentVerdict(BaseModel):
    supported: bool


def build_entailment_prompt(claim: str, source_text: str) -> tuple[str, str]:
    user = (
        f"Source excerpt:\n{source_text}\n\n"
        f"Claim: {claim}\n\n"
        "Does the source excerpt support this claim?"
    )
    return ENTAILMENT_SYSTEM_PROMPT, user


def check_entailment(
    claim: str,
    source_text: str,
    provider: LLMProvider,
    *,
    temperature: float = 0.0,
) -> tuple[EntailmentVerdict, LLMResponse]:
    """One structured judge call: does `source_text` support `claim`?"""
    system, user = build_entailment_prompt(claim, source_text)
    return call_structured(
        provider, system, user, ENTAILMENT_JSON_SCHEMA, EntailmentVerdict, temperature=temperature
    )


class DroppedSentence(BaseModel):
    """A sentence that failed verification, kept for the transparency the plan asks for."""

    text: str
    citations: list[int]
    reason: str


class VerificationResult(BaseModel):
    """The verified answer: sentences that survived, and an audit trail of what didn't."""

    sentences: list[CitedSentence]
    dropped_sentences: list[DroppedSentence]
    entailment_calls: int
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def text(self) -> str:
        """Concatenated surviving sentence texts - same shape `GroundedAnswerResult.text` uses."""
        return " ".join(sentence.text for sentence in self.sentences)

    @property
    def sentences_generated(self) -> int:
        return len(self.sentences) + len(self.dropped_sentences)

    @property
    def citations_shown(self) -> int:
        """Citations in the *surviving* answer only - what a reader would actually see."""
        return sum(len(sentence.citations) for sentence in self.sentences)


def verify_answer(
    answer: GroundedAnswer,
    chunks: list[RetrievedChunk],
    provider: LLMProvider,
    *,
    temperature: float = 0.0,
) -> VerificationResult:
    """Existence then entailment, sentence by sentence. Pure orchestration, no retries here -

    `call_structured` (via `check_entailment`) already owns the retry-then-hard-fail
    contract for a malformed judge response; a judge that can't be parsed twice
    is a pipeline failure, not a "claim unsupported" verdict, so it is left to
    raise rather than being caught and silently scored as a drop.
    """
    valid_ids = {chunk.chunk_id for chunk in chunks}
    content_by_id = {chunk.chunk_id: chunk.content for chunk in chunks}

    kept: list[CitedSentence] = []
    dropped: list[DroppedSentence] = []
    entailment_calls = 0
    input_tokens = 0
    output_tokens = 0

    for sentence in answer.sentences:
        if sentence.is_transition:
            kept.append(sentence)
            continue

        invented = [cid for cid in sentence.citations if cid not in valid_ids]
        if invented:
            dropped.append(
                DroppedSentence(
                    text=sentence.text,
                    citations=sentence.citations,
                    reason=(
                        f"cited chunk id(s) {invented} were not among the ids "
                        "actually retrieved (existence check failed)"
                    ),
                )
            )
            continue

        supported = False
        for chunk_id in sentence.citations:
            verdict, response = check_entailment(
                sentence.text, content_by_id[chunk_id], provider, temperature=temperature
            )
            entailment_calls += 1
            input_tokens += response.input_tokens
            output_tokens += response.output_tokens
            if verdict.supported:
                supported = True
                break  # >=1 passing citation is enough - see module docstring.

        if supported:
            kept.append(sentence)
        else:
            dropped.append(
                DroppedSentence(
                    text=sentence.text,
                    citations=sentence.citations,
                    reason="none of the cited chunks' content entailed the claim (entailment check failed)",
                )
            )

    return VerificationResult(
        sentences=kept,
        dropped_sentences=dropped,
        entailment_calls=entailment_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
