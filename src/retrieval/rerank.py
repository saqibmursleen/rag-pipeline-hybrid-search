"""Reranking: a cross-encoder rescoring pass over an already-narrowed candidate set.

`dense.py` and `hybrid.py` both explain the same trade from the bi-encoder side:
independence between query and chunk encoding is what makes retrieval over the
whole corpus cheap, at the cost of never letting either side attend to the
other. `CrossEncoderProvider` buys that attention back by scoring the query and
a chunk *together*, in one forward pass - which is exactly why it only ever
runs here, over ~20 candidates, and not over the ~1,200-chunk corpus (see
[[Bi-Encoder vs Cross-Encoder]] in the vault for the full argument).

`rerank()` is a pure function of (query, candidates, provider) so it can be
unit tested against a fake provider with no model weights involved. The
`RerankedRetriever` class is the thin wiring that makes that function conform
to the `Retriever` protocol for the eval harness's `--retriever hybrid+rerank`.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, runtime_checkable

from src.retrieval.base import RetrievedChunk
from src.retrieval.hybrid import HybridRetriever

MODEL_ID = "BAAI/bge-reranker-base"


@runtime_checkable
class CrossEncoderProvider(Protocol):
    """What reranking is allowed to assume about a cross-encoder."""

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score each (query, chunk_text) pair. Higher is more relevant."""
        ...


class BGECrossEncoderProvider:
    """`BAAI/bge-reranker-base` via sentence-transformers' `CrossEncoder`.

    Loaded lazily, same reason as `BGEEmbeddingProvider`: importing this module
    must stay cheap, and a test that only exercises `rerank()`'s ranking logic
    should never pull model weights.
    """

    def __init__(
        self,
        model_id: str = MODEL_ID,
        model_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.model_id = model_id
        self._model_factory = model_factory
        self._model: Any | None = None

    def _load(self) -> Any:
        if self._model is None:
            if self._model_factory is not None:
                self._model = self._model_factory()
            else:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_id)
        return self._model

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        scores = self._load().predict(list(pairs))
        return [float(score) for score in scores]


def rerank(
    query: str,
    candidates: list[RetrievedChunk],
    provider: CrossEncoderProvider,
    top_n: int = 5,
) -> list[RetrievedChunk]:
    """Score every candidate against the query, return the best `top_n`.

    Ties broken by the candidate's original position (stable sort), matching
    every other ranking step in this project's determinism convention. Scores
    are replaced with the cross-encoder's own output: carrying the fused RRF
    score through would violate `RetrievedChunk.score`'s "higher is better,
    whatever the underlying strategy measures" contract, since RRF scores and
    cross-encoder logits live on unrelated scales.
    """
    if not candidates or top_n <= 0:
        return []

    pairs = [(query, candidate.content) for candidate in candidates]
    scores = provider.score_pairs(pairs)

    scored = list(zip(candidates, scores))
    scored.sort(key=lambda pair: pair[1], reverse=True)

    return [
        candidate.model_copy(update={"score": score})
        for candidate, score in scored[:top_n]
    ]


class RerankedRetriever:
    """Hybrid top-20 -> cross-encoder rerank -> top-k. The `hybrid+rerank` strategy."""

    name = "hybrid+rerank"

    def __init__(
        self,
        base: HybridRetriever | None = None,
        provider: CrossEncoderProvider | None = None,
        *,
        candidate_k: int = 20,
    ) -> None:
        self._base = base if base is not None else HybridRetriever()
        self._provider = provider if provider is not None else BGECrossEncoderProvider()
        self.candidate_k = candidate_k

    @property
    def config(self) -> dict[str, object]:
        return {
            "candidate_k": self.candidate_k,
            "reranker_model": getattr(self._provider, "model_id", "unknown"),
            "base": getattr(self._base, "config", {}),
        }

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            return []

        candidates = self._base.retrieve(query, self.candidate_k)
        return rerank(query, candidates, self._provider, top_n=k)
