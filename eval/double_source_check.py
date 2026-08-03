"""Chunk-level trace for one eval question: which of the fused top-5 chunks
came from both dense and sparse (a "consensus" chunk), versus a single-source
hit, and where does the actual gold chunk end up?

Written to check a specific claim raised as feedback on the M4 follow-up:
unweighted RRF at k=60 is consensus voting, so it structurally favors a chunk
that appears (even moderately) in both lists over a chunk that is strongly
right in only one. This prints the exact evidence for one question rather
than asserting the mechanism from the aggregate numbers alone. See the
README's "Milestone 4" follow-up section for the write-up and eval/fusion_sweep.py
for the aggregate k/weight sweep this complements.

Usage:
    python -m eval.double_source_check q024
"""

from __future__ import annotations

import sys

from eval.metrics import first_gold_rank
from eval.schema import load_eval_set
from src.retrieval.base import RetrievedChunk
from src.retrieval.dense import DenseRetriever
from src.retrieval.fusion import rrf, rrf_scores
from src.retrieval.sparse import SparseRetriever

CANDIDATE_K = 20
RRF_K = 60


def run(question_id: str) -> None:
    questions = load_eval_set("eval/eval_set.json")
    watch = next((q for q in questions if q.id == question_id), None)
    if watch is None:
        print(f"no question with id {question_id!r} in eval/eval_set.json")
        return

    dense = DenseRetriever()
    sparse = SparseRetriever()
    dense_results = dense.retrieve(watch.question, CANDIDATE_K)
    sparse_results = sparse.retrieve(watch.question, CANDIDATE_K)

    dense_ids = [c.chunk_id for c in dense_results]
    sparse_ids = [c.chunk_id for c in sparse_results]
    dense_set = set(dense_ids)
    sparse_set = set(sparse_ids)

    by_id: dict[int, RetrievedChunk] = {}
    for chunk in [*dense_results, *sparse_results]:
        by_id.setdefault(chunk.chunk_id, chunk)

    scores = rrf_scores([dense_ids, sparse_ids], k=RRF_K)
    fused_ids = rrf([dense_ids, sparse_ids], k=RRF_K)

    print(f"{question_id}: {watch.question!r}")
    print(f"gold: {watch.gold_source_path} > {watch.gold_heading_path}\n")

    print(f"{'rank':>4}  {'chunk_id':>8}  {'score':>7}  {'in_dense':>8}  {'in_sparse':>9}  heading_path")
    for rank, cid in enumerate(fused_ids[:5], start=1):
        chunk = by_id[cid]
        in_dense = cid in dense_set
        in_sparse = cid in sparse_set
        both = "BOTH" if in_dense and in_sparse else ("dense-only" if in_dense else "sparse-only")
        print(f"{rank:>4}  {cid:>8}  {scores[cid]:>7.4f}  {str(in_dense):>8}  {str(in_sparse):>9}  [{both}] {chunk.heading_path}")

    gold_rank_dense = first_gold_rank(dense_results, watch.gold_source_path or "", watch.gold_heading_path or "")
    gold_rank_sparse = first_gold_rank(sparse_results, watch.gold_source_path or "", watch.gold_heading_path or "")
    print(f"\ngold chunk's own dense rank (top-{CANDIDATE_K}): {gold_rank_dense}")
    print(f"gold chunk's own sparse rank (top-{CANDIDATE_K}): {gold_rank_sparse}")
    if gold_rank_dense:
        gold_chunk = dense_results[gold_rank_dense - 1]
        fused_rank = fused_ids.index(gold_chunk.chunk_id) + 1 if gold_chunk.chunk_id in fused_ids else None
        print(f"gold chunk id: {gold_chunk.chunk_id}, heading: {gold_chunk.heading_path}")
        print(f"gold chunk's own rank in the full fused list: {fused_rank}")


if __name__ == "__main__":
    from src.db import close_pool

    if len(sys.argv) != 2:
        print("usage: python -m eval.double_source_check <question_id>")
        raise SystemExit(2)

    try:
        run(sys.argv[1])
    finally:
        close_pool()
