"""What every retrieval strategy returns, and the contract it satisfies.

These two definitions were written in `eval/retrievers.py` at Milestone 2,
when the stub was the only retriever and the harness was the only caller. They
move here now that a real retriever exists, because the dependency has to point
the other way: `eval/` is test tooling and may import from `src/`, but nothing
in `src/` should have to import from the harness to describe its own output.
`eval/retrievers.py` re-exports both names, so existing imports still work.

`Retriever` stays a `Protocol` rather than becoming a base class. Structural
typing means Milestones 4 and 5 conform by having the right method, without
inheriting from anything, and the eval harness keeps working against a hand
written fake that has no relationship to this module at all.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    """One chunk returned by a retriever, with everything scoring needs.

    Carries `source_path` and `heading_path` rather than just an id so the
    metric never has to go back to the database mid-scoring, which keeps the
    metric functions pure and unit-testable against hand-written fixtures.
    """

    chunk_id: int
    source_path: str
    heading_path: str
    content: str
    score: float
    """Higher is better, always, whatever the underlying strategy measures.

    pgvector's `<=>` returns a *distance*, so the dense retriever converts it
    before it gets here. Every ranked list in this project sorts descending by
    this field, and a stage that leaked a distance through would silently
    reverse the ranking rather than fail.
    """


@runtime_checkable
class Retriever(Protocol):
    """Anything that turns a question into a ranked list of chunks.

    `name` is recorded in the results row, so it must identify the strategy
    precisely enough that two rows with the same name are comparable.
    """

    name: str

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        """Return up to `k` chunks, best first. Rank is list position, 1-based."""
        ...
