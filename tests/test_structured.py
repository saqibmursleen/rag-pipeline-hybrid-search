"""call_structured: the retry-once-then-hard-fail contract, exercised offline.

This is the test PLAN.md's Milestone 6 acceptance criteria names explicitly
("malformed-output retry path has a unit test - mock LLM returning bad JSON
then good JSON"). The fake provider below returns a scripted sequence of raw
strings, so every case here runs with no network and no key.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from src.generation.structured import StructuredOutputError, call_structured
from src.providers.llm import LLMResponse

SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
    "additionalProperties": False,
}


class Thing(BaseModel):
    n: int


class ScriptedProvider:
    """Returns each scripted string in turn from `complete_json`; records calls."""

    model = "scripted"

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user, *, temperature=0.0):
        raise NotImplementedError("this fake only implements complete_json")

    def complete_json(self, system, user, json_schema, *, temperature=0.0):
        self.calls.append((system, user))
        text = self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]
        return LLMResponse(text=text, model=self.model, input_tokens=10, output_tokens=5)


class TestHappyPath:
    def test_valid_json_on_the_first_try_needs_no_retry(self):
        provider = ScriptedProvider('{"n": 7}')
        result, response = call_structured(provider, "sys", "usr", SCHEMA, Thing)
        assert result == Thing(n=7)
        assert response.text == '{"n": 7}'
        assert len(provider.calls) == 1


class TestRetryOnMalformedJson:
    def test_bad_json_then_good_json_succeeds_on_retry(self):
        provider = ScriptedProvider("not json at all", '{"n": 7}')
        result, _ = call_structured(provider, "sys", "usr", SCHEMA, Thing)
        assert result == Thing(n=7)
        assert len(provider.calls) == 2

    def test_the_retry_prompt_carries_the_original_question_and_the_error(self):
        provider = ScriptedProvider("not json at all", '{"n": 7}')
        call_structured(provider, "sys", "what is n?", SCHEMA, Thing)
        retry_prompt = provider.calls[1][1]
        assert "what is n?" in retry_prompt
        assert "failed validation" in retry_prompt

    def test_schema_mismatch_then_good_json_succeeds_on_retry(self):
        # Valid JSON, wrong shape - a field of the wrong type - is the same
        # failure mode as unparseable JSON from call_structured's point of view.
        provider = ScriptedProvider('{"n": "not a number"}', '{"n": 7}')
        result, _ = call_structured(provider, "sys", "usr", SCHEMA, Thing)
        assert result == Thing(n=7)

    def test_two_bad_responses_hard_fails(self):
        provider = ScriptedProvider("garbage", "still garbage")
        with pytest.raises(StructuredOutputError, match="failed validation twice"):
            call_structured(provider, "sys", "usr", SCHEMA, Thing)
        assert len(provider.calls) == 2

    def test_hard_fail_does_not_retry_a_third_time(self):
        provider = ScriptedProvider("garbage", "still garbage", '{"n": 7}')
        with pytest.raises(StructuredOutputError):
            call_structured(provider, "sys", "usr", SCHEMA, Thing)
        assert len(provider.calls) == 2


class TestExtraValidate:
    def test_extra_validate_can_fail_syntactically_valid_json(self):
        provider = ScriptedProvider('{"n": 3}', '{"n": 4}')

        def even_only(thing: Thing) -> None:
            if thing.n % 2 != 0:
                raise ValueError(f"n must be even, got {thing.n}")

        result, _ = call_structured(
            provider, "sys", "usr", SCHEMA, Thing, extra_validate=even_only
        )
        assert result == Thing(n=4)
        assert len(provider.calls) == 2

    def test_extra_validate_error_reaches_the_retry_prompt(self):
        provider = ScriptedProvider('{"n": 3}', '{"n": 4}')

        def even_only(thing: Thing) -> None:
            if thing.n % 2 != 0:
                raise ValueError(f"n must be even, got {thing.n}")

        call_structured(provider, "sys", "usr", SCHEMA, Thing, extra_validate=even_only)
        assert "n must be even, got 3" in provider.calls[1][1]

    def test_extra_validate_failing_twice_hard_fails(self):
        provider = ScriptedProvider('{"n": 3}', '{"n": 5}')

        def even_only(thing: Thing) -> None:
            if thing.n % 2 != 0:
                raise ValueError("odd")

        with pytest.raises(StructuredOutputError, match="odd"):
            call_structured(provider, "sys", "usr", SCHEMA, Thing, extra_validate=even_only)


class TestTemperaturePassThrough:
    def test_temperature_reaches_the_provider(self):
        calls = []

        class RecordingProvider(ScriptedProvider):
            def complete_json(self, system, user, json_schema, *, temperature=0.0):
                calls.append(temperature)
                return super().complete_json(system, user, json_schema, temperature=temperature)

        provider = RecordingProvider('{"n": 1}')
        call_structured(provider, "sys", "usr", SCHEMA, Thing, temperature=0.5)
        assert calls == [0.5]
