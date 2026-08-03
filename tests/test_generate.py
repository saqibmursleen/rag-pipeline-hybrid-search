"""Naive generation: what goes into the prompt, and what deliberately does not.

Most of these assert an *absence*. The baseline's value comes from being
genuinely naive, so the tests that matter are the ones that fail if someone
improves it - a citation vocabulary, a refusal instruction, a grounding
constraint. Each of those belongs to a later milestone, and smuggling one in
here would move that milestone's improvement into this row.
"""

from __future__ import annotations

from src.generation.generate import (
    NAIVE_SYSTEM_PROMPT,
    build_naive_prompt,
    format_context,
    generate_naive,
    looks_like_refusal,
)
from src.retrieval.base import RetrievedChunk


class FakeLLM:
    """Returns a canned answer, records every call."""

    model = "fake-model"

    def __init__(self, text: str = "You use a query parameter with a default value.") -> None:
        self.text = text
        self.calls: list[tuple[str, str, float]] = []

    def complete(self, system: str, user: str, *, temperature: float = 0.0):
        from src.providers.llm import LLMResponse

        self.calls.append((system, user, temperature))
        return LLMResponse(
            text=self.text, model=self.model, input_tokens=100, output_tokens=20
        )


def chunk(chunk_id: int, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path="docs/corpus/tutorial/query-params.md",
        heading_path="Query Parameters",
        content=content,
        score=0.9,
    )


CHUNKS = [chunk(11, "first chunk body"), chunk(22, "second chunk body")]


class TestPrompt:
    def test_every_chunk_body_reaches_the_prompt(self):
        _, user = build_naive_prompt("how?", CHUNKS)
        assert "first chunk body" in user
        assert "second chunk body" in user

    def test_the_question_reaches_the_prompt(self):
        _, user = build_naive_prompt("how do i declare a query parameter?", CHUNKS)
        assert "how do i declare a query parameter?" in user

    def test_chunk_ids_are_not_in_the_prompt(self):
        # Handing the model an id vocabulary is halfway to Milestone 6's cited
        # sentences while still being scored as the naive baseline.
        _, user = build_naive_prompt("how?", CHUNKS)
        assert "11" not in user
        assert "22" not in user

    def test_no_refusal_instruction(self):
        system, user = build_naive_prompt("how?", CHUNKS)
        combined = (system + user).lower()
        for forbidden in ("if the context", "insufficient", "do not know", "say so"):
            assert forbidden not in combined

    def test_no_citation_instruction(self):
        system, _ = build_naive_prompt("how?", CHUNKS)
        assert "cite" not in system.lower()

    def test_system_prompt_is_the_plans_wording(self):
        assert "Answer using the context below." in NAIVE_SYSTEM_PROMPT

    def test_chunks_are_separated_not_run_together(self):
        # Without a separator the last sentence of one chunk and the first of the
        # next read as one claim, which invents a relationship the corpus never had.
        assert "first chunk body" != format_context(CHUNKS)
        assert format_context(CHUNKS).count("first chunk body") == 1
        assert "\n" in format_context(CHUNKS)


class TestNoContextControl:
    """The control that separates retrieval from what the model already knew."""

    def test_empty_chunks_is_supported(self):
        _, user = build_naive_prompt("how?", [])
        assert "how?" in user

    def test_prompt_shape_is_otherwise_identical(self):
        # The control has to differ in exactly one way, or it measures two things.
        system_with, user_with = build_naive_prompt("how?", CHUNKS)
        system_without, user_without = build_naive_prompt("how?", [])
        assert system_with == system_without
        assert user_with.replace(format_context(CHUNKS), "") == user_without

    def test_no_chunk_content_leaks_into_the_control(self):
        _, user = build_naive_prompt("how?", [])
        assert "first chunk body" not in user


class TestGenerate:
    def test_returns_the_models_text(self):
        answer = generate_naive("how?", CHUNKS, FakeLLM("because reasons"))
        assert answer.text == "because reasons"

    def test_records_which_chunks_were_in_context(self):
        # Milestone 7 checks that a cited chunk was actually in the top-k passed
        # to the generator; that check needs this list to have been recorded
        # from the start, not reconstructed later.
        answer = generate_naive("how?", CHUNKS, FakeLLM())
        assert answer.context_chunk_ids == [11, 22]

    def test_control_run_records_an_empty_context(self):
        assert generate_naive("how?", [], FakeLLM()).context_chunk_ids == []

    def test_token_usage_is_carried_through(self):
        answer = generate_naive("how?", CHUNKS, FakeLLM())
        assert (answer.input_tokens, answer.output_tokens) == (100, 20)

    def test_exactly_one_call_per_question(self):
        # No retry, no self-critique, no second pass. Those are later milestones,
        # and each would change what this row costs and measures.
        llm = FakeLLM()
        generate_naive("how?", CHUNKS, llm)
        assert len(llm.calls) == 1

    def test_defaults_to_temperature_zero(self):
        llm = FakeLLM()
        generate_naive("how?", CHUNKS, llm)
        assert llm.calls[0][2] == 0.0


class TestRefusalDiagnostic:
    """Reported, never scored. It is a measurement, not a mechanism."""

    def test_spots_a_plain_refusal(self):
        assert looks_like_refusal("The context does not mention rate limiting.")

    def test_spots_a_contraction(self):
        assert looks_like_refusal("The provided context doesn't contain that.")

    def test_a_normal_answer_is_not_a_refusal(self):
        assert not looks_like_refusal(
            "Declare a default by giving the function parameter a default value."
        )

    def test_case_insensitive(self):
        assert looks_like_refusal("I CANNOT ANSWER THAT FROM THE CONTEXT.")
