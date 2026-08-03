"""The retriever registry the eval harness scores against, plus the stub.

`Retriever` and `RetrievedChunk` now live in `src/retrieval/base.py` and are
re-exported here, unchanged, so that `from eval.retrievers import ...` keeps
working. They moved at Milestone 3, when the first real retriever appeared and
the dependency had to point the other way: `eval/` may import from `src/`, but
nothing in `src/` should depend on the test harness to describe its own output.
`Retriever` is still a `Protocol`, so Milestones 4-5 conform structurally.

The stub was the point of this module at Milestone 2. It exists to separate two
failure modes that are otherwise indistinguishable when the first real numbers
come back low: *the retriever is bad* and *the harness is lying*. It samples
real chunks from the index - real ids, real source paths, real heading paths -
so the whole scoring path including gold-label matching is exercised, and only
the ranking is fake.

That also makes its score meaningful rather than merely non-crashing: random
retrieval over ~1,200 chunks is the floor the Milestone 3 baseline has to beat,
and having it as a row in the results table is what makes "hit@5 = 0.63" read
as a result rather than a number.
"""

from __future__ import annotations

import hashlib
import random

from src.db import get_pool
from src.retrieval.base import RetrievedChunk, Retriever

__all__ = [
    "RETRIEVER_NAMES",
    "RetrievedChunk",
    "Retriever",
    "StubRetriever",
    "build_retriever",
]


class StubRetriever:
    """Deterministic pseudo-random sample of real chunks. Proves the plumbing.

    Determinism comes from seeding on a stable hash of the query text:
    Python's built-in `hash()` is salted per process, so using it here would
    make two runs of the same eval disagree and quietly violate the project's
    determinism convention.
    """

    name = "stub"

    def __init__(self, seed_salt: str = "m2-stub") -> None:
        self._seed_salt = seed_salt
        self._chunk_ids: list[int] | None = None

    def _all_chunk_ids(self) -> list[int]:
        """Fetch and cache every chunk id, ordered, so sampling is reproducible."""
        if self._chunk_ids is None:
            with get_pool().connection() as conn:
                rows = conn.execute("SELECT id FROM chunks ORDER BY id").fetchall()
            self._chunk_ids = [row[0] for row in rows]
        return self._chunk_ids

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        chunk_ids = self._all_chunk_ids()
        if not chunk_ids:
            return []

        digest = hashlib.blake2b(
            f"{self._seed_salt}:{query}".encode("utf-8"), digest_size=8
        ).digest()
        sampler = random.Random(int.from_bytes(digest, "big"))
        selected = sampler.sample(chunk_ids, k=min(k, len(chunk_ids)))

        with get_pool().connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, d.source_path, c.heading_path, c.content
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.id = ANY(%s)
                """,
                (selected,),
            ).fetchall()

        by_id = {row[0]: row for row in rows}
        # Rebuild in sampled order: ANY() does not preserve it, and the whole
        # point of a ranked list is that position means something.
        return [
            RetrievedChunk(
                chunk_id=by_id[chunk_id][0],
                source_path=by_id[chunk_id][1],
                heading_path=by_id[chunk_id][2],
                content=by_id[chunk_id][3],
                # Descending so the shape matches a real scored list; the value
                # itself is meaningless and should not be read as a similarity.
                score=1.0 - (rank / max(len(selected), 1)),
            )
            for rank, chunk_id in enumerate(selected)
            if chunk_id in by_id
        ]


RETRIEVER_NAMES = ("stub", "dense", "hybrid", "hybrid+rerank")

# Which milestone each strategy arrives in. Selecting one early should say so,
# rather than failing with an import error that reads like a broken install.
_NOT_YET_BUILT: dict[str, str] = {}


def build_retriever(name: str) -> Retriever:
    """Map a `--retriever` flag onto an implementation."""
    if name == "stub":
        return StubRetriever()
    if name == "dense":
        # Imported lazily: constructing it is cheap, but the module pulls in the
        # embedding provider, and `--retriever stub` should not pay for that.
        from src.retrieval.dense import DenseRetriever

        return DenseRetriever()
    if name == "hybrid":
        from src.retrieval.hybrid import HybridRetriever

        return HybridRetriever()
    if name == "hybrid+rerank":
        from src.retrieval.rerank import RerankedRetriever

        return RerankedRetriever()
    if name in _NOT_YET_BUILT:
        raise NotImplementedError(f"retriever {name!r} arrives in {_NOT_YET_BUILT[name]}")
    raise ValueError(f"unknown retriever {name!r}; expected one of {', '.join(RETRIEVER_NAMES)}")
