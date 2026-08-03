"""Sparse retrieval: the query parsing contract, and the SQL against the real index.

Unlike dense retrieval there is no provider to fake, so every test here talks
to the real database. A distinctive literal pulled straight from a chunk's own
content is the sparse equivalent of dense's "a chunk's own embedding" trick: it
turns "does lexical search work" into a question with a known answer.
"""

from __future__ import annotations

import re

import pytest

from src.retrieval.base import RetrievedChunk, Retriever
from src.retrieval.sparse import SparseRetriever


class TestContract:
    def test_satisfies_the_retriever_protocol(self):
        assert isinstance(SparseRetriever(), Retriever)

    def test_name_matches_the_cli_flag(self):
        assert SparseRetriever().name == "sparse"

    def test_config_records_the_ranking_function(self):
        config = SparseRetriever().config
        assert config["query_parser"] == "websearch_to_tsquery"
        assert config["rank_function"] == "ts_rank_cd"


class TestEdgeCases:
    def test_k_zero_returns_empty(self):
        assert SparseRetriever().retrieve("anything", k=0) == []

    def test_negative_k_returns_empty(self):
        # LIMIT -1 is a Postgres error; catching it here keeps a caller's
        # arithmetic slip from looking like a database problem.
        assert SparseRetriever().retrieve("anything", k=-1) == []


@pytest.mark.usefixtures("_requires_index")
class TestAgainstTheIndex:
    """websearch_to_tsquery parsing and ts_rank_cd ordering against the real corpus."""

    def _sample_chunk_with_term(self) -> tuple[int, str, str, str, str]:
        """A chunk plus a term rare enough in the corpus to rank it in the top 5.

        Picking any 8+ letter word isn't enough - common words like
        "including" or "documentation" appear in dozens of chunks and would
        never surface this one specific chunk at k=5. Checking each
        candidate's own document frequency against the index is what makes
        this test mirror dense's "known answer" trick rather than being flaky.
        """
        from src.db import get_pool

        with get_pool().connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, d.source_path, c.heading_path, c.content
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY c.id
                LIMIT 200
                """
            ).fetchall()
            for chunk_id, source_path, heading_path, content in rows:
                for term in re.findall(r"[A-Za-z]{8,}", content):
                    # A word embedded in a `path/like/this` or URL can fail to
                    # tokenize as its own lexeme (Postgres treats the whole
                    # slash-joined thing as one "file"-type token), so require
                    # the match against *this* chunk's own tsv, not just a
                    # low document frequency across the corpus.
                    (matches_this_chunk,) = conn.execute(
                        "SELECT tsv @@ websearch_to_tsquery('english', %s) FROM chunks WHERE id = %s",
                        (term, chunk_id),
                    ).fetchone()
                    if not matches_this_chunk:
                        continue
                    (doc_freq,) = conn.execute(
                        "SELECT count(*) FROM chunks WHERE tsv @@ websearch_to_tsquery('english', %s)",
                        (term,),
                    ).fetchone()
                    if doc_freq <= 3:
                        return chunk_id, source_path, heading_path, content, term
        pytest.skip("no chunk in the first 200 had a sufficiently rare term")

    def test_a_chunks_own_distinctive_term_retrieves_that_chunk(self):
        chunk_id, source_path, heading_path, content, term = self._sample_chunk_with_term()
        results = SparseRetriever().retrieve(term, k=5)

        assert any(chunk.chunk_id == chunk_id for chunk in results)
        hit = next(chunk for chunk in results if chunk.chunk_id == chunk_id)
        assert hit.source_path == source_path
        assert hit.heading_path == heading_path
        assert hit.content == content

    def test_scores_descend(self):
        _, _, _, _, term = self._sample_chunk_with_term()
        results = SparseRetriever().retrieve(term, k=10)
        scores = [chunk.score for chunk in results]
        assert scores == sorted(scores, reverse=True)

    def test_returns_at_most_k_chunks(self):
        _, _, _, _, term = self._sample_chunk_with_term()
        results = SparseRetriever().retrieve(term, k=3)
        assert len(results) <= 3
        assert all(isinstance(chunk, RetrievedChunk) for chunk in results)

    def test_no_matching_terms_returns_empty_not_an_error(self):
        # A query with no lexical overlap anywhere in the corpus should behave
        # like "no results," not raise - dense retrieval has no such notion
        # (everything has *some* cosine similarity), so this is sparse-specific.
        results = SparseRetriever().retrieve(
            "zzznonexistentlexemezzz qqqxyzneverindexedqqq", k=5
        )
        assert results == []

    def test_is_deterministic_across_instances(self):
        _, _, _, _, term = self._sample_chunk_with_term()
        first = [c.chunk_id for c in SparseRetriever().retrieve(term, 10)]
        second = [c.chunk_id for c in SparseRetriever().retrieve(term, 10)]
        assert first == second
