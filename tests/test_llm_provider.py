"""The LLM provider boundary, exercised with a fake client. No network, no key.

The seam being tested is the one that costs money, so the tests care about two
things: that a missing key fails with an instruction rather than 42 identical
401s from inside an eval loop, and that token usage survives the mapping - the
cost note Milestone 7 asks for is computed from those numbers.
"""

from __future__ import annotations

import pytest

from src.providers.llm import (
    DEFAULT_GENERATION_MODEL,
    LLMProvider,
    LLMResponse,
    OpenAIProvider,
)


class FakeCompletions:
    def __init__(self, response) -> None:
        self._response = response
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


class FakeClient:
    """Mimics `client.chat.completions.create` and nothing else."""

    def __init__(self, text: str = "an answer", usage=None, model: str = "fake-model") -> None:
        message = type("Message", (), {"content": text})()
        choice = type("Choice", (), {"message": message})()
        response = type("Completion", (), {"choices": [choice], "usage": usage, "model": model})()
        self.chat = type("Chat", (), {"completions": FakeCompletions(response)})()

    @property
    def calls(self) -> list[dict]:
        return self.chat.completions.calls


def usage(prompt_tokens: int, completion_tokens: int):
    return type(
        "Usage",
        (),
        {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    )()


class TestKeyHandling:
    def test_placeholder_key_names_the_fix(self):
        provider = OpenAIProvider(api_key="sk-your-key-here")
        with pytest.raises(RuntimeError, match="placeholder"):
            provider.complete("system", "user")

    def test_empty_key_is_refused_too(self):
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            OpenAIProvider(api_key="").complete("system", "user")

    def test_the_error_says_retrieval_runs_are_unaffected(self):
        # A fresh clone can reproduce every hit@5/MRR row with no key at all,
        # and the error is the only place anyone will learn that.
        with pytest.raises(RuntimeError, match="retrieval"):
            OpenAIProvider(api_key="").complete("system", "user")

    def test_an_injected_client_needs_no_key(self):
        provider = OpenAIProvider(client=FakeClient(), api_key="")
        assert provider.complete("system", "user").text == "an answer"


class TestCompletion:
    def test_sends_system_and_user_as_two_messages(self):
        client = FakeClient()
        OpenAIProvider(client=client).complete("be helpful", "what is a path parameter?")
        messages = client.calls[0]["messages"]
        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[0]["content"] == "be helpful"
        assert messages[1]["content"] == "what is a path parameter?"

    def test_temperature_defaults_to_zero(self):
        # Sampling would make a rerun of the same config disagree with itself,
        # and that disagreement is indistinguishable from a retrieval change.
        client = FakeClient()
        OpenAIProvider(client=client).complete("s", "u")
        assert client.calls[0]["temperature"] == 0.0

    def test_temperature_is_still_overridable(self):
        client = FakeClient()
        OpenAIProvider(client=client).complete("s", "u", temperature=0.7)
        assert client.calls[0]["temperature"] == 0.7

    def test_token_usage_survives_the_mapping(self):
        client = FakeClient(usage=usage(1234, 56))
        response = OpenAIProvider(client=client).complete("s", "u")
        assert (response.input_tokens, response.output_tokens) == (1234, 56)
        assert response.total_tokens == 1290

    def test_missing_usage_is_zero_not_a_crash(self):
        # Some OpenAI-compatible endpoints omit the usage block entirely; losing
        # the cost note is acceptable, losing the answer is not.
        response = OpenAIProvider(client=FakeClient(usage=None)).complete("s", "u")
        assert response.total_tokens == 0
        assert response.text == "an answer"

    def test_records_the_model_the_api_actually_used(self):
        # The response's model id is more specific than the requested one
        # (aliases resolve to a dated version), and that is the one worth
        # writing into a results row.
        response = OpenAIProvider(client=FakeClient(model="gpt-4o-mini-2024-07-18")).complete("s", "u")
        assert response.model == "gpt-4o-mini-2024-07-18"

    def test_null_content_becomes_empty_string(self):
        response = OpenAIProvider(client=FakeClient(text=None)).complete("s", "u")
        assert response.text == ""


class TestCompleteJson:
    """`complete_json`: same mapping as `complete`, plus the forced schema."""

    SCHEMA = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    def test_sends_response_format_json_schema_strict(self):
        client = FakeClient(text='{"ok": true}')
        OpenAIProvider(client=client).complete_json("s", "u", self.SCHEMA)
        response_format = client.calls[0]["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["schema"] == self.SCHEMA
        assert response_format["json_schema"]["strict"] is True

    def test_returns_the_raw_json_text_unparsed(self):
        client = FakeClient(text='{"ok": true}')
        response = OpenAIProvider(client=client).complete_json("s", "u", self.SCHEMA)
        assert response.text == '{"ok": true}'

    def test_token_usage_survives_the_mapping(self):
        client = FakeClient(text='{"ok": true}', usage=usage(500, 40))
        response = OpenAIProvider(client=client).complete_json("s", "u", self.SCHEMA)
        assert (response.input_tokens, response.output_tokens) == (500, 40)

    def test_temperature_defaults_to_zero(self):
        client = FakeClient(text='{"ok": true}')
        OpenAIProvider(client=client).complete_json("s", "u", self.SCHEMA)
        assert client.calls[0]["temperature"] == 0.0

    def test_missing_key_fails_like_complete(self):
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            OpenAIProvider(api_key="").complete_json("s", "u", self.SCHEMA)


class TestConfiguration:
    def test_model_defaults_to_the_milestone_3_choice(self):
        assert OpenAIProvider(client=FakeClient()).model == DEFAULT_GENERATION_MODEL

    def test_explicit_model_wins(self):
        provider = OpenAIProvider("some-other-model", client=FakeClient())
        assert provider.model == "some-other-model"
        provider.complete("s", "u")
        assert provider._client.calls[0]["model"] == "some-other-model"

    def test_satisfies_the_provider_protocol(self):
        assert isinstance(OpenAIProvider(client=FakeClient()), LLMProvider)


def test_response_totals_add_up():
    assert LLMResponse(text="", model="m", input_tokens=10, output_tokens=5).total_tokens == 15
