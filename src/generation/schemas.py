"""The structured shape grounded generation is forced to produce.

PLAN.md's `GroundedAnswer` is the whole point of Milestone 6: a free-text
`NaiveAnswer` (Milestone 3) cannot be checked sentence by sentence, so nothing
about it is verifiable after the fact. `GroundedAnswer` exists so that "is this
claim grounded" becomes a question about *structure* (does this sentence carry
a citation id, does that id exist) rather than a question about prose that only
another LLM call could answer - which is exactly the gap Milestone 7's
existence/entailment checks are built to close, and can only close because the
citations are already a list of ids, not a footnote inside a sentence.

`is_transition` is named in PLAN.md's own comment (`# chunk ids, >=1 unless
is_transition`) even though the literal class body shown does not declare the
field - the plan's pseudocode is incomplete here, and honouring the comment
over the omission is the only reading that makes "unless is_transition" mean
anything. Without an escape hatch, a purely connective sentence ("Here is how
that works:") would have to either invent a citation or make the schema
reject every answer with more than one idea in it.
"""

from __future__ import annotations

from pydantic import BaseModel, model_validator


class CitedSentence(BaseModel):
    """One sentence of the answer, with the chunk ids it claims to be grounded in.

    Citations are chunk ids, not ranks or excerpts: the id is the only handle
    Milestone 7's existence check can use to go back and ask "was this chunk
    actually in the top-5 passed to the generator?".
    """

    text: str
    citations: list[int] = []
    is_transition: bool = False
    """A connective sentence with no factual claim of its own (e.g. "Here is how

    that works:"). The only case where an empty `citations` list is not a
    grounding failure - see the module docstring.
    """

    @model_validator(mode="after")
    def _citations_required_unless_transition(self) -> CitedSentence:
        if not self.citations and not self.is_transition:
            raise ValueError(
                "a non-transition sentence needs at least one citation "
                "(set is_transition=true for a purely connective sentence)"
            )
        return self


class GroundedAnswer(BaseModel):
    """The generator's structured output: a refusal flag, or cited sentences - never both.

    `insufficient_context` duplicates part of what `sufficiency.py`'s separate
    call already decides before generation runs at all. That is deliberate
    redundancy, not a second refusal mechanism competing with the first: the
    sufficiency call is a cheap pre-filter that skips generation entirely on a
    clear "no"; this flag is the generator's own escape hatch for the case
    where the pre-filter said "maybe" and the generator, actually looking at
    the chunks sentence by sentence, finds it still cannot support a claim.
    """

    insufficient_context: bool
    sentences: list[CitedSentence] = []

    @model_validator(mode="after")
    def _refusal_carries_no_sentences(self) -> GroundedAnswer:
        if self.insufficient_context and self.sentences:
            raise ValueError("insufficient_context=true must not carry any sentences")
        return self


GROUNDED_ANSWER_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "insufficient_context": {"type": "boolean"},
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "integer"}},
                    "is_transition": {"type": "boolean"},
                },
                "required": ["text", "citations", "is_transition"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["insufficient_context", "sentences"],
    "additionalProperties": False,
}
"""Handed to the provider's forced-JSON-schema mode (OpenAI "strict" structured

outputs require every property listed in `required` and `additionalProperties:
false` at every level), so this is kept in sync by hand rather than derived
from `GroundedAnswer.model_json_schema()` - Pydantic's default schema allows
field defaults to make a key optional, which strict mode does not accept.
"""
