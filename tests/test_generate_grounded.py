"""Grounded generation: the sufficiency gate, the citation contract, the refusal path.

Everything here runs against scripted providers - no network, no key - the same
pattern `test_structured.py` and `test_sufficiency.py` use. A single
`ScriptedProvider` plays both the judge and the generator in most tests, since
`generate_grounded` defaults `sufficiency_provider` to `provider` when the
caller does not pass a separate one.
"""

from __future__ import annotations

import json

from src.generation.generate import (
    GROUNDED_SYSTEM_PROMPT,
    build_grounded_prompt,
    format_context_with_ids,
    generate_grounded,
)
from src.providers.llm import LLMResponse
from src.retrieval.base import RetrievedChunk


def chunk(chunk_id: int, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path="docs/corpus/tutorial/query-params.md",
        heading_path="Query Parameters",
        content=content,
        score=0.9,
    )


CHUNKS = [chunk(11, "You can give a query parameter a default value."), chunk(22, "Optional params use None.")]


def sufficient(reason: str = "the excerpts answer it") -> str:
    return json.dumps({"sufficient": True, "reason": reason})


def insufficient(reason: str = "off topic") -> str:
    return json.dumps({"sufficient": False, "reason": reason})


def grounded(sentences: list[dict], insufficient_context: bool = False) -> str:
    return json.dumps({"insufficient_context": insufficient_context, "sentences": sentences})


class ScriptedProvider:
    """Returns each scripted JSON string in turn from `complete_json`, in call order."""

    def __init__(self, model: str, *texts: str) -> None:
        self.model = model
        self.texts = list(texts)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user, *, temperature=0.0):
        raise NotImplementedError("grounded generation only calls complete_json")

    def complete_json(self, system, user, json_schema, *, temperature=0.0):
        self.calls.append((system, user))
        text = self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]
        return LLMResponse(text=text, model=self.model, input_tokens=100, output_tokens=20)


class TestPrompt:
    def test_chunk_ids_reach_the_prompt(self):
        # The opposite rule from the naive baseline: grounded generation needs
        # a citation vocabulary, so ids must appear here.
        _, user = build_grounded_prompt("how?", CHUNKS)
        assert "chunk 11" in user
        assert "chunk 22" in user

    def test_valid_ids_are_listed_explicitly(self):
        _, user = build_grounded_prompt("how?", CHUNKS)
        assert "valid chunk ids: 11, 22" in user

    def test_citation_instruction_is_present(self):
        assert "cite" in GROUNDED_SYSTEM_PROMPT.lower()

    def test_forbids_inventing_ids(self):
        assert "never cite a chunk id that was not shown" in GROUNDED_SYSTEM_PROMPT.lower()

    def test_context_chunks_are_labelled_and_separated(self):
        text = format_context_with_ids(CHUNKS)
        assert "[chunk 11]" in text
        assert "[chunk 22]" in text


class TestSufficiencyGate:
    def test_insufficient_context_skips_generation_entirely(self):
        provider = ScriptedProvider("gen-model", insufficient())
        result = generate_grounded("how?", CHUNKS, provider)
        assert result.refused is True
        assert result.answer.insufficient_context is True
        assert result.answer.sentences == []
        # Only the sufficiency call happened - one call total, not two.
        assert len(provider.calls) == 1

    def test_sufficient_context_proceeds_to_generation(self):
        provider = ScriptedProvider(
            "gen-model",
            sufficient(),
            grounded([{"text": "Give it a default value.", "citations": [11], "is_transition": False}]),
        )
        result = generate_grounded("how?", CHUNKS, provider)
        assert result.refused is False
        assert len(provider.calls) == 2

    def test_a_separate_judge_provider_is_used_when_given(self):
        judge = ScriptedProvider("judge-model", insufficient("nothing relevant"))
        generator = ScriptedProvider("gen-model")
        result = generate_grounded("how?", CHUNKS, generator, sufficiency_provider=judge)
        assert result.sufficiency_reason == "nothing relevant"
        assert len(judge.calls) == 1
        assert len(generator.calls) == 0

    def test_sufficiency_reason_is_carried_through(self):
        provider = ScriptedProvider("gen-model", insufficient("the docs never mention this"))
        result = generate_grounded("how?", CHUNKS, provider)
        assert result.sufficiency_reason == "the docs never mention this"

    def test_tokens_are_counted_even_on_refusal(self):
        provider = ScriptedProvider("gen-model", insufficient())
        result = generate_grounded("how?", CHUNKS, provider)
        assert (result.input_tokens, result.output_tokens) == (100, 20)


class TestGeneratedAnswer:
    def test_returns_the_cited_sentences(self):
        provider = ScriptedProvider(
            "gen-model",
            sufficient(),
            grounded(
                [
                    {"text": "Give the parameter a default value.", "citations": [11], "is_transition": False},
                    {"text": "None makes it optional.", "citations": [22], "is_transition": False},
                ]
            ),
        )
        result = generate_grounded("how?", CHUNKS, provider)
        assert result.text == "Give the parameter a default value. None makes it optional."
        assert [s.citations for s in result.answer.sentences] == [[11], [22]]

    def test_context_chunk_ids_are_recorded(self):
        provider = ScriptedProvider(
            "gen-model",
            sufficient(),
            grounded([{"text": "x", "citations": [11], "is_transition": False}]),
        )
        result = generate_grounded("how?", CHUNKS, provider)
        assert result.context_chunk_ids == [11, 22]

    def test_tokens_sum_the_judge_and_generation_calls(self):
        provider = ScriptedProvider(
            "gen-model",
            sufficient(),
            grounded([{"text": "x", "citations": [11], "is_transition": False}]),
        )
        result = generate_grounded("how?", CHUNKS, provider)
        assert (result.input_tokens, result.output_tokens) == (200, 40)

    def test_the_generators_own_refusal_flag_also_counts_as_refused(self):
        # Sufficiency said yes, but generation itself found it could not answer.
        provider = ScriptedProvider("gen-model", sufficient(), grounded([], insufficient_context=True))
        result = generate_grounded("how?", CHUNKS, provider)
        assert result.refused is True
        assert result.answer.insufficient_context is True

    def test_empty_sentences_without_the_flag_still_counts_as_refused(self):
        provider = ScriptedProvider("gen-model", sufficient(), grounded([]))
        result = generate_grounded("how?", CHUNKS, provider)
        assert result.refused is True


class TestInventedCitationRetry:
    def test_a_citation_outside_the_valid_set_triggers_a_retry(self):
        bad = grounded([{"text": "x", "citations": [999], "is_transition": False}])
        good = grounded([{"text": "x", "citations": [11], "is_transition": False}])
        provider = ScriptedProvider("gen-model", sufficient(), bad, good)
        result = generate_grounded("how?", CHUNKS, provider)
        assert result.answer.sentences[0].citations == [11]
        # sufficiency + first (bad) generation + retry generation = 3 calls
        assert len(provider.calls) == 3

    def test_the_retry_prompt_names_the_invented_id(self):
        bad = grounded([{"text": "x", "citations": [999], "is_transition": False}])
        good = grounded([{"text": "x", "citations": [11], "is_transition": False}])
        provider = ScriptedProvider("gen-model", sufficient(), bad, good)
        generate_grounded("how?", CHUNKS, provider)
        retry_prompt = provider.calls[2][1]
        assert "999" in retry_prompt

    def test_malformed_json_also_triggers_a_retry(self):
        good = grounded([{"text": "x", "citations": [11], "is_transition": False}])
        provider = ScriptedProvider("gen-model", sufficient(), "not json", good)
        result = generate_grounded("how?", CHUNKS, provider)
        assert result.answer.sentences[0].citations == [11]
        assert len(provider.calls) == 3

    def test_two_invented_citations_in_a_row_hard_fails(self):
        import pytest

        from src.generation.structured import StructuredOutputError

        bad = grounded([{"text": "x", "citations": [999], "is_transition": False}])
        provider = ScriptedProvider("gen-model", sufficient(), bad, bad)
        with pytest.raises(StructuredOutputError):
            generate_grounded("how?", CHUNKS, provider)


class TestNoContextControl:
    def test_empty_chunk_list_is_supported_and_refuses(self):
        provider = ScriptedProvider("gen-model", insufficient("no context was retrieved"))
        result = generate_grounded("how?", [], provider)
        assert result.refused is True
        assert result.context_chunk_ids == []
