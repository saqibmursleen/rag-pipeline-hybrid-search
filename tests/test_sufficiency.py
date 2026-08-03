"""The sufficiency gate, exercised against a scripted provider - no network, no key."""

from __future__ import annotations

from src.generation.sufficiency import (
    SufficiencyVerdict,
    build_sufficiency_prompt,
    check_sufficiency,
    format_chunks_for_judging,
)
from src.retrieval.base import RetrievedChunk
from src.providers.llm import LLMResponse


def chunk(chunk_id: int, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path="docs/corpus/tutorial/query-params.md",
        heading_path="Query Parameters",
        content=content,
        score=0.9,
    )


class ScriptedProvider:
    model = "scripted"

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user, *, temperature=0.0):
        raise NotImplementedError

    def complete_json(self, system, user, json_schema, *, temperature=0.0):
        self.calls.append((system, user))
        text = self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]
        return LLMResponse(text=text, model=self.model, input_tokens=50, output_tokens=10)


class TestFormatting:
    def test_no_chunks_says_so_explicitly(self):
        assert format_chunks_for_judging([]) == "(no context was retrieved)"

    def test_chunks_are_numbered_not_id_labelled(self):
        text = format_chunks_for_judging([chunk(11, "body one"), chunk(22, "body two")])
        assert "Excerpt 1:" in text
        assert "Excerpt 2:" in text
        # The judge never cites, so leaking a real chunk id would be a
        # vocabulary it has no use for and no instruction to avoid using.
        assert "11" not in text
        assert "22" not in text

    def test_question_reaches_the_prompt(self):
        _, user = build_sufficiency_prompt("how do i declare a default?", [chunk(1, "x")])
        assert "how do i declare a default?" in user


class TestCheckSufficiency:
    def test_parses_a_sufficient_verdict(self):
        provider = ScriptedProvider('{"sufficient": true, "reason": "directly answers it"}')
        verdict, _ = check_sufficiency("how?", [chunk(1, "body")], provider)
        assert verdict == SufficiencyVerdict(sufficient=True, reason="directly answers it")

    def test_parses_an_insufficient_verdict(self):
        provider = ScriptedProvider('{"sufficient": false, "reason": "off topic"}')
        verdict, _ = check_sufficiency("how?", [chunk(1, "unrelated body")], provider)
        assert verdict.sufficient is False

    def test_empty_chunk_list_is_a_supported_input(self):
        provider = ScriptedProvider('{"sufficient": false, "reason": "nothing retrieved"}')
        verdict, _ = check_sufficiency("how?", [], provider)
        assert verdict.sufficient is False
        assert "no context was retrieved" in provider.calls[0][1]

    def test_retries_once_on_malformed_json(self):
        provider = ScriptedProvider("not json", '{"sufficient": true, "reason": "ok"}')
        verdict, _ = check_sufficiency("how?", [chunk(1, "body")], provider)
        assert verdict.sufficient is True
        assert len(provider.calls) == 2

    def test_token_usage_is_returned_alongside_the_verdict(self):
        provider = ScriptedProvider('{"sufficient": true, "reason": "ok"}')
        _, response = check_sufficiency("how?", [chunk(1, "body")], provider)
        assert (response.input_tokens, response.output_tokens) == (50, 10)
