"""Sparse retrieval: lexical search over the `tsv` column already built at ingest.

Where dense retrieval finds the topically closest chunk, this finds the chunk
that contains the query's literal terms, weighted by how rare those terms are
in the corpus. `websearch_to_tsquery` parses the query the way a search engine
would (quoted phrases, bare terms ANDed together, `-` for exclusion), and
`ts_rank_cd` scores by term frequency and lexeme weight, which is what makes it
find a chunk containing an exact error string or config key without needing to
"understand" it the way an embedding does.

No embedding model, no API call, no state beyond the database connection - this
retriever exists entirely as one SQL query.
"""

from __future__ import annotations

from src.db import get_pool
from src.retrieval.base import RetrievedChunk

_SEARCH_SQL = """
SELECT
    c.id,
    d.source_path,
    c.heading_path,
    c.content,
    ts_rank_cd(c.tsv, query) AS rank
FROM chunks c
JOIN documents d ON d.id = c.document_id
CROSS JOIN websearch_to_tsquery('english', %(query)s) AS query
WHERE c.tsv @@ query
ORDER BY rank DESC, c.id
LIMIT %(limit)s
"""


class SparseRetriever:
    """`websearch_to_tsquery` + `ts_rank_cd` over the chunks table.

    Stateless: unlike `DenseRetriever` there is no provider to inject, so the
    only thing worth recording in `config` is the ranking function itself, in
    case a future change (e.g. a different `ts_rank` weighting) needs to be
    distinguishable in results.jsonl.
    """

    name = "sparse"

    @property
    def config(self) -> dict[str, object]:
        return {
            "query_parser": "websearch_to_tsquery",
            "rank_function": "ts_rank_cd",
            "language": "english",
        }

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            return []

        with get_pool().connection() as conn:
            rows = conn.execute(
                _SEARCH_SQL,
                {"query": query, "limit": k},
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
