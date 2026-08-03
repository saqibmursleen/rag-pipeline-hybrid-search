"""GroundedAnswer/CitedSentence: the shape Milestone 6 forces generation into.

The rules under test are exactly the ones the module docstring names as the
point of having a schema at all - a factual sentence must carry a citation, and
a refusal must not smuggle sentences along with it. Both are enforced by
pydantic validators rather than by convention, so a bug that violates either is
a `ValidationError` at construction time, not a silent bad row in `results.jsonl`.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.generation.schemas import GROUNDED_ANSWER_JSON_SCHEMA, CitedSentence, GroundedAnswer


class TestCitedSentence:
    def test_a_cited_sentence_is_valid(self):
        sentence = CitedSentence(text="Declare a default value.", citations=[11])
        assert sentence.citations == [11]

    def test_multiple_citations_are_allowed(self):
        sentence = CitedSentence(text="Two sources agree.", citations=[11, 22])
        assert sentence.citations == [11, 22]

    def test_an_uncited_factual_sentence_is_rejected(self):
        with pytest.raises(ValidationError, match="needs at least one citation"):
            CitedSentence(text="Declare a default value.", citations=[])

    def test_a_transition_sentence_needs_no_citation(self):
        sentence = CitedSentence(text="Here is how that works:", citations=[], is_transition=True)
        assert sentence.citations == []

    def test_a_transition_sentence_may_still_carry_citations(self):
        # is_transition is an escape hatch from the requirement, not a ban.
        sentence = CitedSentence(text="Building on that:", citations=[11], is_transition=True)
        assert sentence.citations == [11]


class TestGroundedAnswer:
    def test_a_refusal_carries_no_sentences(self):
        answer = GroundedAnswer(insufficient_context=True, sentences=[])
        assert answer.sentences == []

    def test_a_refusal_with_sentences_is_rejected(self):
        with pytest.raises(ValidationError, match="must not carry any sentences"):
            GroundedAnswer(
                insufficient_context=True,
                sentences=[CitedSentence(text="x", citations=[1])],
            )

    def test_an_answer_carries_sentences(self):
        answer = GroundedAnswer(
            insufficient_context=False,
            sentences=[CitedSentence(text="Declare a default value.", citations=[11])],
        )
        assert len(answer.sentences) == 1

    def test_an_answer_with_no_sentences_is_allowed_by_the_schema(self):
        # Structurally valid (empty is not the same shape as "true"), even
        # though generate.py treats it as a refusal at the application layer.
        answer = GroundedAnswer(insufficient_context=False, sentences=[])
        assert answer.sentences == []


class TestJsonSchema:
    def test_every_field_is_required_for_strict_mode(self):
        assert set(GROUNDED_ANSWER_JSON_SCHEMA["required"]) == {
            "insufficient_context",
            "sentences",
        }
        sentence_schema = GROUNDED_ANSWER_JSON_SCHEMA["properties"]["sentences"]["items"]
        assert set(sentence_schema["required"]) == {"text", "citations", "is_transition"}

    def test_no_additional_properties_anywhere(self):
        assert GROUNDED_ANSWER_JSON_SCHEMA["additionalProperties"] is False
        sentence_schema = GROUNDED_ANSWER_JSON_SCHEMA["properties"]["sentences"]["items"]
        assert sentence_schema["additionalProperties"] is False
