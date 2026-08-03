"""The pre-generation gate: can this question be answered from these chunks at all?

Split out from generation on purpose - see [[Grounded Generation and
Sufficiency]] in the Obsidian vault for the full reasoning, but in short: a
model mid-way through drafting an answer has every incentive to keep going and
rationalize a connection to the question rather than back out, and a single
prompt asked to both judge sufficiency and write a well-formed cited answer is
asked to do two gradable things at once instead of one. A dedicated call whose
only output is `{sufficient, reason}` has neither problem, and it lets
`generate.py` skip the (more expensive) generation call entirely on a clear no.
"""

from __future__ import annotations

from pydantic import BaseModel

from src.generation.structured import call_structured
from src.providers.llm import LLMProvider, LLMResponse
from src.retrieval.base import RetrievedChunk

SUFFICIENCY_SYSTEM_PROMPT = (
    "You judge whether a set of documentation excerpts contains enough "
    "information to answer a question - nothing else. You are not answering "
    "the question yourself. Say the context is sufficient only if it directly "
    "supports a specific, correct answer to exactly what was asked; a chunk "
    "that is merely on the same topic, or that answers a related but "
    "different question, is not sufficient."
)

SUFFICIENCY_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "sufficient": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["sufficient", "reason"],
    "additionalProperties": False,
}


class SufficiencyVerdict(BaseModel):
    sufficient: bool
    reason: str
    """Why. Kept even though nothing scores it, because a "false" with no reason

    is unauditable when the eval later asks why refusal accuracy fell short of
    Milestone 6's 5/6 target - the plan's own remedy is "iterate the sufficiency
    prompt", which needs to know what the judge was thinking to iterate on.
    """


def format_chunks_for_judging(chunks: list[RetrievedChunk]) -> str:
    """Numbered, so the reason can refer to "chunk 3" without the id vocabulary

    that `generate.py`'s grounded prompt needs - the judge never cites, it only
    decides yes or no, so chunk ids here would be a vocabulary with no use.
    """
    if not chunks:
        return "(no context was retrieved)"
    return "\n\n".join(f"Excerpt {i}:\n{chunk.content}" for i, chunk in enumerate(chunks, start=1))


def build_sufficiency_prompt(question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    context = format_chunks_for_judging(chunks)
    user = (
        f"Excerpts:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Do the excerpts above contain enough information to answer this "
        "specific question correctly?"
    )
    return SUFFICIENCY_SYSTEM_PROMPT, user


def check_sufficiency(
    question: str,
    chunks: list[RetrievedChunk],
    provider: LLMProvider,
    *,
    temperature: float = 0.0,
) -> tuple[SufficiencyVerdict, LLMResponse]:
    """One structured judge call. Returns the verdict and what it cost."""
    system, user = build_sufficiency_prompt(question, chunks)
    return call_structured(
        provider, system, user, SUFFICIENCY_JSON_SCHEMA, SufficiencyVerdict, temperature=temperature
    )
