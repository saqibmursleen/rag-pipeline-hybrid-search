"""Reciprocal Rank Fusion: combine ranked lists without comparing their scores.

Dense cosine similarity and `ts_rank_cd` live on incomparable scales - clustered
tightly for one, long-tailed and query-dependent for the other - so averaging
or min-max-normalizing them would let whichever distribution happens to be
"spikier" for a given query dominate unpredictably. RRF sidesteps this by
discarding score magnitude entirely and fusing on rank position only, which is
already scale-free: rank 1 means the same thing regardless of what produced it.
"""

from __future__ import annotations


def rrf_scores(result_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    """score(id) = sum over lists of 1/(k + rank). Ranks are 1-based.

    Exposed separately from `rrf()` so a caller that wants to attach the fused
    score to its own output (hybrid.py does) doesn't have to recompute it with
    a second, potentially divergent implementation.
    """
    scores: dict[int, float] = {}
    for result_list in result_lists:
        for rank, chunk_id in enumerate(result_list, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def rrf(result_lists: list[list[int]], k: int = 60) -> list[int]:
    """Fuse ranked lists of chunk ids into one ordered list.

    Ties broken by chunk id for determinism.
    """
    scores = rrf_scores(result_lists, k=k)
    return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
