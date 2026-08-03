"""Hybrid retrieval: dense and sparse candidates fused by rank, not by score.

Each side runs independently (dense top-20, sparse top-20) exactly as it would
alone; fusion only ever sees rank position (`fusion.py` explains why). The
fused id order determines the output, but chunk metadata (source path, heading
path, content) is read from whichever side actually returned that chunk -
falling back to the other side if only one of them retrieved it, since a chunk
can be fused in from a list where it never appeared.
"""

from __future__ import annotations

from src.retrieval.base import RetrievedChunk
from src.retrieval.dense import DenseRetriever
from src.retrieval.fusion import rrf, rrf_scores
from src.retrieval.sparse import SparseRetriever

CANDIDATE_K = 20
RRF_K = 60


class HybridRetriever:
    """Dense top-20 + sparse top-20, fused by RRF, returning up to k."""

    name = "hybrid"

    def __init__(
        self,
        dense: DenseRetriever | None = None,
        sparse: SparseRetriever | None = None,
        *,
        candidate_k: int = CANDIDATE_K,
        rrf_k: int = RRF_K,
    ) -> None:
        self._dense = dense if dense is not None else DenseRetriever()
        self._sparse = sparse if sparse is not None else SparseRetriever()
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    @property
    def config(self) -> dict[str, object]:
        return {
            "candidate_k": self.candidate_k,
            "rrf_k": self.rrf_k,
            "dense": self._dense.config,
            "sparse": self._sparse.config,
        }

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            return []

        dense_results = self._dense.retrieve(query, self.candidate_k)
        sparse_results = self._sparse.retrieve(query, self.candidate_k)
        dense_ids = [chunk.chunk_id for chunk in dense_results]
        sparse_ids = [chunk.chunk_id for chunk in sparse_results]

        by_id: dict[int, RetrievedChunk] = {}
        for chunk in [*dense_results, *sparse_results]:
            by_id.setdefault(chunk.chunk_id, chunk)

        fused_ids = rrf([dense_ids, sparse_ids], k=self.rrf_k)

        # RRF scores, not the source retriever's raw score: a fused list mixes
        # chunks that came from cosine similarity and chunks that came from
        # ts_rank_cd, and those two scales are exactly what fusion exists to
        # avoid comparing (see fusion.py). Carrying either raw value through
        # would violate RetrievedChunk.score's "higher is better, always"
        # contract the moment two chunks from different sources sit side by
        # side in one list.
        scores = rrf_scores([dense_ids, sparse_ids], k=self.rrf_k)

        return [
            by_id[chunk_id].model_copy(update={"score": scores[chunk_id]})
            for chunk_id in fused_ids[:k]
        ]
