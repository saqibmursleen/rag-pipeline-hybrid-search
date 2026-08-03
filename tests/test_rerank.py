"""Reranking: rescoring wiring against a fake cross-encoder, no model download.

`rerank()` is tested as a pure function against a fake `CrossEncoderProvider`
that returns hand-picked scores, so the ranking logic is verified without ever
loading `bge-reranker-base`. `RerankedRetriever` is tested the same way
`test_hybrid.py` tests `HybridRetriever`: fakes on both sides, checking wiring
rather than model behaviour.
"""

from __future__ import annotations

from src.retrieval.base import RetrievedChunk, Retriever
from src.retrieval.rerank import BGECrossEncoderProvider, CrossEncoderProvider, RerankedRetriever, rerank


class FakeCrossEncoder:
    """Scores pairs by a preset lookup keyed on chunk content. Remembers what it saw."""

    def __init__(self, scores_by_content: dict[str, float]) -> None:
        self._scores = scores_by_content
        self.seen: list[tuple[str, str]] = []
        model_id = "fake-cross-encoder"
        self.model_id = model_id

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.seen.extend(pairs)
        return [self._scores[content] for _query, content in pairs]


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.calls: list[tuple[str, int]] = []

    @property
    def config(self) -> dict[str, object]:
        return {"fake": "base"}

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


class TestRerankFunction:
    def test_reorders_by_cross_encoder_score_not_input_order(self):
        candidates = [_chunk(1), _chunk(2), _chunk(3)]
        provider = FakeCrossEncoder(
            {"content for 1": 0.1, "content for 2": 0.9, "content for 3": 0.5}
        )
        results = rerank("q", candidates, provider, top_n=3)
        assert [c.chunk_id for c in results] == [2, 3, 1]

    def test_scores_replaced_with_cross_encoder_scores(self):
        candidates = [_chunk(1, score=1.0), _chunk(2, score=1.0)]
        provider = FakeCrossEncoder({"content for 1": 0.2, "content for 2": 0.8})
        results = rerank("q", candidates, provider, top_n=2)
        assert results[0].score == 0.8
        assert results[1].score == 0.2

    def test_top_n_truncates(self):
        candidates = [_chunk(1), _chunk(2), _chunk(3)]
        provider = FakeCrossEncoder(
            {"content for 1": 0.1, "content for 2": 0.9, "content for 3": 0.5}
        )
        results = rerank("q", candidates, provider, top_n=1)
        assert len(results) == 1
        assert results[0].chunk_id == 2

    def test_queries_every_candidate_paired_with_the_query(self):
        candidates = [_chunk(1), _chunk(2)]
        provider = FakeCrossEncoder({"content for 1": 0.1, "content for 2": 0.2})
        rerank("some question", candidates, provider, top_n=2)
        assert provider.seen == [
            ("some question", "content for 1"),
            ("some question", "content for 2"),
        ]

    def test_empty_candidates_returns_empty_without_calling_the_provider(self):
        provider = FakeCrossEncoder({})
        assert rerank("q", [], provider, top_n=5) == []
        assert provider.seen == []

    def test_top_n_zero_returns_empty(self):
        provider = FakeCrossEncoder({"content for 1": 0.5})
        assert rerank("q", [_chunk(1)], provider, top_n=0) == []


class TestRerankedRetriever:
    def test_satisfies_the_retriever_protocol(self):
        retriever = RerankedRetriever(FakeRetriever([]), FakeCrossEncoder({}))
        assert isinstance(retriever, Retriever)

    def test_name_matches_the_cli_flag(self):
        retriever = RerankedRetriever(FakeRetriever([]), FakeCrossEncoder({}))
        assert retriever.name == "hybrid+rerank"

    def test_base_is_queried_at_candidate_k_not_output_k(self):
        base = FakeRetriever([_chunk(1), _chunk(2)])
        provider = FakeCrossEncoder({"content for 1": 0.5, "content for 2": 0.5})
        RerankedRetriever(base, provider, candidate_k=20).retrieve("q", k=5)
        assert base.calls == [("q", 20)]

    def test_output_respects_k_even_when_base_returns_more(self):
        base = FakeRetriever([_chunk(1), _chunk(2), _chunk(3)])
        provider = FakeCrossEncoder(
            {"content for 1": 0.1, "content for 2": 0.9, "content for 3": 0.5}
        )
        results = RerankedRetriever(base, provider).retrieve("q", k=2)
        assert len(results) == 2
        assert results[0].chunk_id == 2

    def test_k_zero_returns_empty_without_querying_base_or_provider(self):
        base = FakeRetriever([_chunk(1)])
        provider = FakeCrossEncoder({"content for 1": 0.5})
        assert RerankedRetriever(base, provider).retrieve("q", k=0) == []
        assert base.calls == []
        assert provider.seen == []

    def test_config_reports_reranker_model_and_base_config(self):
        base = FakeRetriever([])
        provider = FakeCrossEncoder({})
        config = RerankedRetriever(base, provider).config
        assert config["reranker_model"] == "fake-cross-encoder"
        assert config["base"] == {"fake": "base"}
        assert config["candidate_k"] == 20

    def test_default_construction_uses_real_hybrid_and_bge_provider(self):
        from src.retrieval.hybrid import HybridRetriever

        retriever = RerankedRetriever()
        assert isinstance(retriever._base, HybridRetriever)
        assert isinstance(retriever._provider, BGECrossEncoderProvider)


class FakeCrossEncoderModel:
    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs):
        self.calls.append(list(pairs))
        return [float(index) for index, _ in enumerate(pairs)]


class TestBGECrossEncoderProvider:
    """Laziness contract, mirroring test_embeddings.py's BGEEmbeddingProvider tests."""

    def test_satisfies_the_cross_encoder_protocol(self):
        assert isinstance(BGECrossEncoderProvider(model_factory=FakeCrossEncoderModel), CrossEncoderProvider)

    def test_model_is_not_loaded_until_the_first_score_call(self):
        loads = []

        def factory():
            loads.append(1)
            return FakeCrossEncoderModel()

        provider = BGECrossEncoderProvider(model_factory=factory)
        assert loads == []

        provider.score_pairs([("q", "chunk")])
        assert loads == [1]

    def test_model_is_loaded_only_once(self):
        loads = []

        def factory():
            loads.append(1)
            return FakeCrossEncoderModel()

        provider = BGECrossEncoderProvider(model_factory=factory)
        provider.score_pairs([("q", "a")])
        provider.score_pairs([("q", "b")])

        assert loads == [1]

    def test_empty_pairs_returns_empty_without_loading_the_model(self):
        loads = []

        def factory():
            loads.append(1)
            return FakeCrossEncoderModel()

        provider = BGECrossEncoderProvider(model_factory=factory)
        assert provider.score_pairs([]) == []
        assert loads == []
