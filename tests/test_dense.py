"""Dense retrieval: the query-side contract, and the SQL against the real index.

No test here loads the embedding model. The unit tests inject a provider that
returns a fixed vector, and the index-backed tests use a *chunk's own stored
embedding* as the query vector - which turns "does cosine search work" into a
question with a known answer (that chunk, at rank 1, similarity 1.0) without a
130 MB download or a single forward pass.
"""

from __future__ import annotations

import pytest

from src.retrieval.base import RetrievedChunk, Retriever
from src.retrieval.dense import BGE_QUERY_INSTRUCTION, DenseRetriever


class FixedVectorProvider:
    """Ignores the text, returns a preset vector, remembers what it was asked.

    Recording the input is the point for the prefix tests: the vector is not
    what is under test, the string that produced it is.
    """

    model_id = "fixed-vector-fake"
    dimensions = 384

    def __init__(self, vector: list[float] | None = None) -> None:
        self.vector = vector if vector is not None else [0.0] * 384
        self.seen: list[str] = []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.seen.extend(texts)
        return [list(self.vector) for _ in texts]


class TestQuerySide:
    """What gets embedded, which is the half of dense retrieval that has a query in it."""

    def test_instruction_prefixes_the_query_by_default(self):
        provider = FixedVectorProvider()
        DenseRetriever(provider).embed_query("how do i declare a query parameter?")
        assert provider.seen == [
            BGE_QUERY_INSTRUCTION + "how do i declare a query parameter?"
        ]

    def test_instruction_can_be_turned_off(self):
        # The A/B is the only honest way to settle whether the prefix helps on
        # this corpus, so both sides have to be reachable from the constructor.
        provider = FixedVectorProvider()
        DenseRetriever(provider, query_instruction="").embed_query("query parameters")
        assert provider.seen == ["query parameters"]

    def test_one_call_per_query_not_one_per_chunk(self):
        # A bi-encoder embeds the query once and compares against precomputed
        # vectors. Embedding per candidate would be a cross-encoder's cost
        # profile with none of its accuracy.
        provider = FixedVectorProvider()
        DenseRetriever(provider).embed_query("anything")
        assert len(provider.seen) == 1

    def test_k_zero_returns_empty_without_embedding_anything(self):
        provider = FixedVectorProvider()
        assert DenseRetriever(provider).retrieve("anything", k=0) == []
        assert provider.seen == []

    def test_negative_k_is_empty_too(self):
        # LIMIT -1 is a Postgres error; catching it here keeps a caller's
        # arithmetic slip from looking like a database problem.
        assert DenseRetriever(FixedVectorProvider()).retrieve("anything", k=-1) == []


class TestContract:
    def test_satisfies_the_retriever_protocol(self):
        assert isinstance(DenseRetriever(FixedVectorProvider()), Retriever)

    def test_name_matches_the_cli_flag(self):
        assert DenseRetriever(FixedVectorProvider()).name == "dense"

    def test_config_records_what_would_move_the_numbers(self):
        config = DenseRetriever(FixedVectorProvider()).config
        assert config["embedding_model"] == "fixed-vector-fake"
        assert config["query_instruction"] == BGE_QUERY_INSTRUCTION
        assert config["distance"] == "cosine"

    def test_config_distinguishes_the_two_sides_of_the_ab(self):
        # Two runs that differ only by the prefix must not produce
        # indistinguishable results rows.
        with_prefix = DenseRetriever(FixedVectorProvider()).config
        without = DenseRetriever(FixedVectorProvider(), query_instruction="").config
        assert with_prefix != without


def _sample_chunk(chunk_id_offset: int = 0) -> tuple[int, list[float], str, str, str]:
    """Pull one real chunk and its stored embedding straight from the index."""
    from src.db import get_pool, register_vector_type

    with get_pool().connection() as conn:
        register_vector_type(conn)
        row = conn.execute(
            """
            SELECT c.id, c.embedding, d.source_path, c.heading_path, c.content
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.id
            OFFSET %s
            LIMIT 1
            """,
            (chunk_id_offset,),
        ).fetchone()
    assert row is not None
    # psycopg hands back pgvector's own `Vector` wrapper, not a list.
    return row[0], [float(value) for value in row[1].to_list()], row[2], row[3], row[4]


@pytest.mark.usefixtures("_requires_index")
class TestAgainstTheIndex:
    """The SQL, the ordering, and the distance-to-similarity conversion."""

    def test_a_chunks_own_embedding_retrieves_that_chunk_first(self):
        chunk_id, vector, source_path, heading_path, _ = _sample_chunk()
        results = DenseRetriever(FixedVectorProvider(vector)).retrieve("ignored", k=5)

        assert results[0].chunk_id == chunk_id
        # cos(v, v) = 1, so similarity 1.0. If `<=>` were being read as a
        # similarity rather than a distance, this chunk would rank last and
        # score 0 - the failure this assertion exists to catch.
        assert results[0].score == pytest.approx(1.0, abs=1e-6)
        assert results[0].source_path == source_path
        assert results[0].heading_path == heading_path

    def test_scores_descend_and_stay_in_cosine_range(self):
        _, vector, _, _, _ = _sample_chunk()
        results = DenseRetriever(FixedVectorProvider(vector)).retrieve("ignored", k=10)

        scores = [chunk.score for chunk in results]
        assert scores == sorted(scores, reverse=True)
        assert all(-1.0 - 1e-6 <= score <= 1.0 + 1e-6 for score in scores)

    def test_returns_exactly_k_chunks(self):
        _, vector, _, _, _ = _sample_chunk()
        results = DenseRetriever(FixedVectorProvider(vector)).retrieve("ignored", k=3)
        assert len(results) == 3
        assert all(isinstance(chunk, RetrievedChunk) for chunk in results)

    def test_content_comes_back_populated(self):
        # Generation stuffs `content` into the prompt; an empty string here
        # would surface two milestones later as an unexplained answer failure.
        _, vector, _, _, content = _sample_chunk()
        results = DenseRetriever(FixedVectorProvider(vector)).retrieve("ignored", k=5)
        assert results[0].content == content
        assert all(chunk.content.strip() for chunk in results)

    def test_is_deterministic_across_instances(self):
        # `ORDER BY distance, c.id` is what makes this hold when two chunks tie;
        # without the id tiebreak Postgres may return either order and two eval
        # runs of the same config would disagree.
        _, vector, _, _, _ = _sample_chunk(chunk_id_offset=7)
        first = [c.chunk_id for c in DenseRetriever(FixedVectorProvider(vector)).retrieve("q", 10)]
        second = [c.chunk_id for c in DenseRetriever(FixedVectorProvider(vector)).retrieve("q", 10)]
        assert first == second

    def test_different_query_vectors_give_different_neighbourhoods(self):
        _, first_vector, _, _, _ = _sample_chunk(chunk_id_offset=0)
        _, second_vector, _, _, _ = _sample_chunk(chunk_id_offset=400)
        first = [c.chunk_id for c in DenseRetriever(FixedVectorProvider(first_vector)).retrieve("q", 5)]
        second = [c.chunk_id for c in DenseRetriever(FixedVectorProvider(second_vector)).retrieve("q", 5)]
        assert first != second
