"""Citation verification: existence and entailment, exercised against a scripted judge.

Same pattern as `test_sufficiency.py` and `test_generate_grounded.py` - no
network, no key. `verify_answer` takes a plain `GroundedAnswer` rather than
calling `generate_grounded` itself, which is what lets the seeded fake-citation
test (PLAN.md's Milestone 7 acceptance criterion) inject an answer that cites
a chunk id the generator was never actually shown, without needing to defeat
`generate_grounded`'s own retry/validation to get one.
"""

from __future__ import annotations

import json

from src.generation.schemas import CitedSentence, GroundedAnswer
from src.providers.llm import LLMResponse
from src.retrieval.base import RetrievedChunk
from src.verification.entailment import (
    build_entailment_prompt,
    check_entailment,
    verify_answer,
)


def chunk(chunk_id: int, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path="docs/corpus/tutorial/query-params.md",
        heading_path="Query Parameters",
        content=content,
        score=0.9,
    )


CHUNKS = [
    chunk(11, "You can give a query parameter a default value by assigning one in the function signature."),
    chunk(22, "Optional parameters use a default of None."),
]


def supported(value: bool) -> str:
    return json.dumps({"supported": value})


class ScriptedProvider:
    """Returns each scripted JSON string in turn from `complete_json`, in call order."""

    def __init__(self, model: str, *texts: str) -> None:
        self.model = model
        self.texts = list(texts)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user, *, temperature=0.0):
        raise NotImplementedError("entailment checking only calls complete_json")

    def complete_json(self, system, user, json_schema, *, temperature=0.0):
        self.calls.append((system, user))
        text = self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]
        return LLMResponse(text=text, model=self.model, input_tokens=40, output_tokens=5)


def sentence(text: str, citations: list[int], is_transition: bool = False) -> CitedSentence:
    return CitedSentence(text=text, citations=citations, is_transition=is_transition)


class TestBuildEntailmentPrompt:
    def test_claim_and_source_both_reach_the_prompt(self):
        _, user = build_entailment_prompt("defaults are supported", "you can assign a default value")
        assert "defaults are supported" in user
        assert "you can assign a default value" in user


class TestCheckEntailment:
    def test_parses_a_supported_verdict(self):
        provider = ScriptedProvider("scripted", supported(True))
        verdict, response = check_entailment("claim", "source", provider)
        assert verdict.supported is True
        assert (response.input_tokens, response.output_tokens) == (40, 5)

    def test_parses_an_unsupported_verdict(self):
        provider = ScriptedProvider("scripted", supported(False))
        verdict, _ = check_entailment("claim", "source", provider)
        assert verdict.supported is False

    def test_retries_once_on_malformed_json(self):
        provider = ScriptedProvider("scripted", "not json", supported(True))
        verdict, _ = check_entailment("claim", "source", provider)
        assert verdict.supported is True
        assert len(provider.calls) == 2


class TestVerifyAnswerExistence:
    def test_seeded_fake_citation_is_caught_and_dropped(self):
        """PLAN.md's required seeded test: inject a fake answer citing a
        non-retrieved chunk id and verify the existence check catches it."""
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[sentence("Query params can have defaults, per chunk 999.", [999])],
        )
        provider = ScriptedProvider("scripted")  # no entailment call should happen
        result = verify_answer(answer, CHUNKS, provider)

        assert result.sentences == []
        assert len(result.dropped_sentences) == 1
        assert result.dropped_sentences[0].reason.startswith("cited chunk id(s) [999]")
        assert provider.calls == []  # existence failure short-circuits before any judge call

    def test_one_invented_id_among_real_ones_still_drops_the_whole_sentence(self):
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[sentence("Claim citing a real and a fake id.", [11, 999])],
        )
        provider = ScriptedProvider("scripted")
        result = verify_answer(answer, CHUNKS, provider)

        assert result.sentences == []
        assert len(result.dropped_sentences) == 1
        assert "[999]" in result.dropped_sentences[0].reason


class TestVerifyAnswerEntailment:
    def test_seeded_unsupported_claim_is_caught_and_dropped(self):
        """PLAN.md's required seeded test, second half: an existing citation
        whose source text does not actually support the claim."""
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[sentence("FastAPI supports GraphQL subscriptions natively.", [11])],
        )
        provider = ScriptedProvider("scripted", supported(False))
        result = verify_answer(answer, CHUNKS, provider)

        assert result.sentences == []
        assert len(result.dropped_sentences) == 1
        assert "entailment check failed" in result.dropped_sentences[0].reason
        assert len(provider.calls) == 1

    def test_sentence_survives_on_one_passing_citation_among_several(self):
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[sentence("Params can have defaults.", [11, 22])],
        )
        # First citation (11) passes; short-circuits before checking 22.
        provider = ScriptedProvider("scripted", supported(True))
        result = verify_answer(answer, CHUNKS, provider)

        assert len(result.sentences) == 1
        assert result.dropped_sentences == []
        assert len(provider.calls) == 1

    def test_transition_sentences_pass_through_without_any_judge_call(self):
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[sentence("Here is how that works:", [], is_transition=True)],
        )
        provider = ScriptedProvider("scripted")
        result = verify_answer(answer, CHUNKS, provider)

        assert result.sentences == answer.sentences
        assert result.dropped_sentences == []
        assert provider.calls == []

    def test_mixed_answer_keeps_good_sentences_and_drops_bad_ones(self):
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[
                sentence("Here is how defaults work:", [], is_transition=True),
                sentence("You can assign a default value to a query parameter.", [11]),
                sentence("It also supports GraphQL out of the box.", [22]),
            ],
        )
        provider = ScriptedProvider("scripted", supported(True), supported(False))
        result = verify_answer(answer, CHUNKS, provider)

        assert [s.text for s in result.sentences] == [
            "Here is how defaults work:",
            "You can assign a default value to a query parameter.",
        ]
        assert len(result.dropped_sentences) == 1
        assert result.dropped_sentences[0].text == "It also supports GraphQL out of the box."


class TestVerificationResultProperties:
    def test_text_joins_only_surviving_sentences(self):
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[
                sentence("Kept sentence.", [11]),
                sentence("Dropped sentence.", [999]),
            ],
        )
        provider = ScriptedProvider("scripted", supported(True))
        result = verify_answer(answer, CHUNKS, provider)
        assert result.text == "Kept sentence."

    def test_sentences_generated_counts_kept_plus_dropped(self):
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[sentence("A.", [11]), sentence("B.", [999])],
        )
        provider = ScriptedProvider("scripted", supported(True))
        result = verify_answer(answer, CHUNKS, provider)
        assert result.sentences_generated == 2

    def test_citations_shown_is_over_surviving_sentences_only(self):
        """Citation precision (verified / shown) is 1.0 by construction: nothing

        that fails verification ever reaches `sentences`, so every citation
        counted here already passed both checks.
        """
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[sentence("Kept, two citations.", [11, 22]), sentence("Dropped.", [999])],
        )
        provider = ScriptedProvider("scripted", supported(True))
        result = verify_answer(answer, CHUNKS, provider)
        assert result.citations_shown == 2

    def test_token_usage_accumulates_across_entailment_calls(self):
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[sentence("A.", [11]), sentence("B.", [22])],
        )
        provider = ScriptedProvider("scripted", supported(True), supported(True))
        result = verify_answer(answer, CHUNKS, provider)
        assert result.entailment_calls == 2
        assert (result.input_tokens, result.output_tokens) == (80, 10)

    def test_empty_answer_is_a_supported_input(self):
        answer = GroundedAnswer(insufficient_context=False, sentences=[])
        provider = ScriptedProvider("scripted")
        result = verify_answer(answer, CHUNKS, provider)
        assert result.sentences == []
        assert result.dropped_sentences == []
        assert result.entailment_calls == 0
