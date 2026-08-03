"""Hybrid retrieval: wiring dense + sparse through RRF.

RRF itself is fully tested in test_fusion.py, so these tests are about the
wiring - candidate lists get fused, metadata survives the fusion, k is
respected - using fakes for both sides so nothing here touches the database.
"""

from __future__ import annotations

from src.retrieval.base import RetrievedChunk, Retriever
from src.retrieval.hybrid import HybridRetriever


class FakeRetriever:
    def __init__(self, name: str, chunks: list[RetrievedChunk]) -> None:
        self.name = name
        self._chunks = chunks
        self.calls: list[tuple[str, int]] = []

    @property
    def config(self) -> dict[str, object]:
        return {"fake": self.name}

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        self.calls.append((query, k))
        return self._chunks[:k]


def _chunk(chunk_id: int, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path=f"doc-{chunk_id}.md",
        heading_path=f"Heading {chunk_id}",
        content=f"content for {chunk_id}",
        score=score,
    )


class TestContract:
    def test_satisfies_the_retriever_protocol(self):
        assert isinstance(HybridRetriever(FakeRetriever("d", []), FakeRetriever("s", [])), Retriever)

    def test_name_matches_the_cli_flag(self):
        assert HybridRetriever(FakeRetriever("d", []), FakeRetriever("s", [])).name == "hybrid"

    def test_config_nests_both_sides(self):
        config = HybridRetriever(FakeRetriever("d", []), FakeRetriever("s", [])).config
        assert config["dense"] == {"fake": "d"}
        assert config["sparse"] == {"fake": "s"}
        assert config["candidate_k"] == 20
        assert config["rrf_k"] == 60


class TestWiring:
    def test_both_sides_are_queried_at_candidate_k_not_output_k(self):
        dense = FakeRetriever("d", [_chunk(1), _chunk(2)])
        sparse = FakeRetriever("s", [_chunk(3)])
        HybridRetriever(dense, sparse, candidate_k=20).retrieve("q", k=5)
        assert dense.calls == [("q", 20)]
        assert sparse.calls == [("q", 20)]

    def test_disjoint_results_are_all_returned(self):
        dense = FakeRetriever("d", [_chunk(1), _chunk(2)])
        sparse = FakeRetriever("s", [_chunk(3), _chunk(4)])
        results = HybridRetriever(dense, sparse).retrieve("q", k=10)
        assert {c.chunk_id for c in results} == {1, 2, 3, 4}

    def test_overlapping_chunk_appears_once(self):
        dense = FakeRetriever("d", [_chunk(1), _chunk(2)])
        sparse = FakeRetriever("s", [_chunk(2), _chunk(3)])
        results = HybridRetriever(dense, sparse).retrieve("q", k=10)
        ids = [c.chunk_id for c in results]
        assert ids.count(2) == 1

    def test_output_respects_k(self):
        dense = FakeRetriever("d", [_chunk(1), _chunk(2), _chunk(3)])
        sparse = FakeRetriever("s", [_chunk(4), _chunk(5), _chunk(6)])
        results = HybridRetriever(dense, sparse).retrieve("q", k=2)
        assert len(results) == 2

    def test_metadata_is_preserved_from_the_source_that_returned_the_chunk(self):
        dense = FakeRetriever("d", [_chunk(1)])
        sparse = FakeRetriever("s", [])
        results = HybridRetriever(dense, sparse).retrieve("q", k=5)
        assert results[0].source_path == "doc-1.md"
        assert results[0].heading_path == "Heading 1"
        assert results[0].content == "content for 1"

    def test_scores_are_rrf_scores_not_raw_source_scores(self):
        # The fake retrievers return score=1.0 for everything; if the raw
        # score leaked through, both entries would tie at 1.0 despite one
        # being ranked ahead of the other by RRF.
        dense = FakeRetriever("d", [_chunk(1, score=1.0), _chunk(2, score=1.0)])
        sparse = FakeRetriever("s", [])
        results = HybridRetriever(dense, sparse).retrieve("q", k=5)
        assert results[0].score > results[1].score

    def test_k_zero_returns_empty_without_querying_either_side(self):
        dense = FakeRetriever("d", [_chunk(1)])
        sparse = FakeRetriever("s", [_chunk(2)])
        assert HybridRetriever(dense, sparse).retrieve("q", k=0) == []
        assert dense.calls == []
        assert sparse.calls == []

    def test_a_chunk_ranked_moderately_in_both_lists_can_outrank_a_rank_one_single_source_hit(self):
        # Mirrors test_fusion.py's overlap case, end to end through the
        # retriever wiring rather than against raw ids.
        dense = FakeRetriever("d", [_chunk(1), _chunk(2)])
        sparse = FakeRetriever("s", [_chunk(3), _chunk(2)])
        results = HybridRetriever(dense, sparse).retrieve("q", k=5)
        assert results[0].chunk_id == 2

    def test_default_construction_uses_real_dense_and_sparse_retrievers(self):
        from src.retrieval.dense import DenseRetriever
        from src.retrieval.sparse import SparseRetriever

        retriever = HybridRetriever()
        assert isinstance(retriever._dense, DenseRetriever)
        assert isinstance(retriever._sparse, SparseRetriever)
