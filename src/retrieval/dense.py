"""Dense retrieval: embed the query, cosine top-k against pgvector.

The mechanism in one sentence: the chunk vector was computed at ingestion time
without the query, the query vector is computed now without the chunk, and the
two meet only as a single number. That independence is the whole trade. It is
what makes search cheap (every chunk vector is precomputed and the model is not
touched at query time) and what caps the ceiling (nothing here can notice that
*this* word in the query is the same token as *that* word in the chunk). The
cross-encoder in Milestone 5 exists to buy back exactly that, at a cost that
only makes sense over ~20 candidates rather than ~1,200.

Two things in here are easy to get wrong in a way that degrades quality
silently rather than failing:

**The query instruction prefix.** BGE retrieval models are trained
asymmetrically - passages are embedded bare, queries are embedded behind a
short instruction. Ingestion embedded `chunk.content` with no prefix, which is
the passage side done correctly, so the only open question is the query side.
It is a constructor argument rather than a constant because the honest way to
settle it is to run the eval both ways; the default records which way won.

**Distance versus similarity.** `<=>` is cosine *distance*: smaller is better.
`RetrievedChunk.score` is defined the other way round. The conversion happens
in the SQL, once, so nothing downstream has to remember which convention it is
holding.
"""

from __future__ import annotations

from pgvector import Vector

from src.db import get_pool, register_vector_type
from src.providers.embeddings import BGEEmbeddingProvider, EmbeddingProvider
from src.retrieval.base import RetrievedChunk

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
"""The instruction BAAI documents for bge-*-en-v1.5 retrieval queries.

Applied to queries only, never to passages - prefixing both sides would be a
different (and worse) thing than prefixing neither, since the shared tokens
would pull every pair slightly closer without adding information.
"""

# Exact search over ~1,200 rows of 384 floats is sub-millisecond and needs no
# index; 001_init.sql says so and leaves the HNSW index commented out. The
# measurable cost of a query is the encoder forward pass, not the scan, which
# is worth remembering when Milestone 5's latency table makes the reranker look
# expensive by comparison.
_SEARCH_SQL = """
SELECT
    c.id,
    d.source_path,
    c.heading_path,
    c.content,
    1 - (c.embedding <=> %(query_vector)s) AS similarity
FROM chunks c
JOIN documents d ON d.id = c.document_id
ORDER BY c.embedding <=> %(query_vector)s, c.id
LIMIT %(limit)s
"""


class DenseRetriever:
    """Cosine nearest neighbours over the chunk embeddings.

    The embedding provider is injected so tests can exercise the SQL and the
    ranking with a fake that returns hand-written vectors, and so a future
    model swap is a constructor argument rather than an edit to this file.
    """

    name = "dense"

    def __init__(
        self,
        provider: EmbeddingProvider | None = None,
        *,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
    ) -> None:
        self._provider = provider if provider is not None else BGEEmbeddingProvider()
        self.query_instruction = query_instruction

    @property
    def config(self) -> dict[str, object]:
        """Everything about this retriever that could move the numbers.

        Recorded in the results row. A row that says only `retriever: dense` is
        not reproducible: the same name covers both sides of the query-prefix
        A/B, and two rows that differ by that alone would look like a retrieval
        change rather than a configuration one.
        """
        return {
            "embedding_model": getattr(self._provider, "model_id", "unknown"),
            "query_instruction": self.query_instruction,
            "distance": "cosine",
        }

    def embed_query(self, query: str) -> list[float]:
        """Embed one query the way this retriever will search with it."""
        return self._provider.embed_batch([self.query_instruction + query])[0]

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            return []

        query_vector = self.embed_query(query)

        with get_pool().connection() as conn:
            # Registering per checkout rather than pool-wide: src/db.py explains
            # that the type lookup fails against a database whose migrations
            # have not run, and pool-wide setup would break bootstrapping.
            register_vector_type(conn)
            rows = conn.execute(
                _SEARCH_SQL,
                {"query_vector": Vector(query_vector), "limit": k},
            ).fetchall()

        return [
            RetrievedChunk(
                chunk_id=row[0],
                source_path=row[1],
                heading_path=row[2],
                content=row[3],
                score=float(row[4]),
            )
            for row in rows
        ]
