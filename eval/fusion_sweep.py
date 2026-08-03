"""Ad hoc experiment, not part of any milestone: does RRF's k, or a dense/sparse
weight, change M4's hybrid-search result?

Prompted by outside feedback pushing back on the M4 negative result: fusion
going backwards usually means the fusion step is untuned, not that BM25 is
bad, and asking whether k or a fusion weight was swept before the result was
kept. Answer at the time: no, `HybridRetriever` uses plain, unweighted,
un-swept RRF (k=60, the default from the original paper). This script
actually runs that sweep instead of just promising to. See the README's
"Milestone 4" follow-up section for the write-up.

Retrieval-only, so no OpenAI key needed. Dense and sparse candidates are
fetched once per question and cached; every k/weight variant re-fuses those
same two ranked lists rather than re-querying the DB or re-embedding, so the
sweep is cheap.
"""

from __future__ import annotations

from eval.metrics import build_retrieval_report, first_gold_rank, score_question
from eval.schema import load_eval_set
from src.retrieval.base import RetrievedChunk
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import SparseRetriever

CANDIDATE_K = 20
TOP_K = 5
K_VALUES = [1, 5, 10, 20, 40, 60, 100, 200]
DENSE_WEIGHTS = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0]  # sparse weight fixed at 1.0
WATCH_QUESTION = "q024"  # M4's one pass->fail flip vs dense-only


def weighted_rrf_scores(
    result_lists: list[list[int]], weights: list[float], k: int
) -> dict[int, float]:
    """score(id) = sum over lists of weight_i / (k + rank). Same shape as
    fusion.rrf_scores, with a per-list weight bolted on to test the reviewer's
    hypothesis. Not proposed as a replacement for fusion.py; this stays local
    to the experiment.
    """
    scores: dict[int, float] = {}
    for weight, result_list in zip(weights, result_lists):
        for rank, chunk_id in enumerate(result_list, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
    return scores


def fuse(
    dense_results: list[RetrievedChunk],
    sparse_results: list[RetrievedChunk],
    *,
    k: int,
    weights: list[float],
) -> list[RetrievedChunk]:
    dense_ids = [c.chunk_id for c in dense_results]
    sparse_ids = [c.chunk_id for c in sparse_results]
    by_id: dict[int, RetrievedChunk] = {}
    for chunk in [*dense_results, *sparse_results]:
        by_id.setdefault(chunk.chunk_id, chunk)

    scores = weighted_rrf_scores([dense_ids, sparse_ids], weights, k=k)
    fused_ids = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [by_id[cid].model_copy(update={"score": scores[cid]}) for cid in fused_ids[:TOP_K]]


def run() -> None:
    questions = [q for q in load_eval_set("eval/eval_set.json") if q.answerable]
    watch = next((q for q in questions if q.id == WATCH_QUESTION), None)

    dense = DenseRetriever()
    sparse = SparseRetriever()

    print(f"Fetching dense/sparse top-{CANDIDATE_K} once per question ({len(questions)} questions)...")
    candidates: dict[str, tuple[list[RetrievedChunk], list[RetrievedChunk]]] = {}
    for q in questions:
        candidates[q.id] = (
            dense.retrieve(q.question, CANDIDATE_K),
            sparse.retrieve(q.question, CANDIDATE_K),
        )

    def evaluate(k: int, weights: list[float]) -> tuple[float, float, float, float, int | None]:
        results = []
        exact_term_results = []
        watch_rank = None
        for q in questions:
            dense_results, sparse_results = candidates[q.id]
            fused = fuse(dense_results, sparse_results, k=k, weights=weights)
            result = score_question(q, fused, TOP_K)
            results.append(result)
            if q.category.value == "exact_term":
                exact_term_results.append(result)
            if q.id == WATCH_QUESTION:
                watch_rank = result.first_gold_rank
        report = build_retrieval_report(results, TOP_K)
        et = build_retrieval_report(exact_term_results, TOP_K)
        return (
            report.overall.hit_at_k,
            report.overall.mrr,
            et.overall.hit_at_k,
            et.overall.mrr,
            watch_rank,
        )

    # Baselines, for comparison against README's recorded numbers.
    print("\n--- baselines (should match README) ---")
    dense_only_results = [score_question(q, candidates[q.id][0], TOP_K) for q in questions]
    dense_report = build_retrieval_report(dense_only_results, TOP_K)
    print(f"dense-only:                    hit@5={dense_report.overall.hit_at_k:.3f}  MRR={dense_report.overall.mrr:.3f}")

    hit5, mrr, et_hit5, et_mrr, watch_rank = evaluate(k=60, weights=[1.0, 1.0])
    print(f"hybrid, unweighted RRF k=60:   hit@5={hit5:.3f}  MRR={mrr:.3f}  (exact_term hit@5={et_hit5:.3f} MRR={et_mrr:.3f})  {WATCH_QUESTION} rank={watch_rank}")

    print(f"\n--- k sweep, equal weights (dense_weight=1.0, sparse_weight=1.0) ---")
    print(f"  {'k':>5}  {'hit@5':>6}  {'MRR':>6}  {'exact_term hit@5':>17}  {'exact_term MRR':>15}  {WATCH_QUESTION + ' rank':>10}")
    for k in K_VALUES:
        hit5, mrr, et_hit5, et_mrr, watch_rank = evaluate(k=k, weights=[1.0, 1.0])
        print(f"  {k:>5}  {hit5:>6.3f}  {mrr:>6.3f}  {et_hit5:>17.3f}  {et_mrr:>15.3f}  {str(watch_rank):>10}")

    print(f"\n--- weighted RRF sweep, k=60, sparse_weight=1.0 fixed ---")
    print(f"  {'dense_weight':>12}  {'hit@5':>6}  {'MRR':>6}  {'exact_term hit@5':>17}  {'exact_term MRR':>15}  {WATCH_QUESTION + ' rank':>10}")
    for w in DENSE_WEIGHTS:
        hit5, mrr, et_hit5, et_mrr, watch_rank = evaluate(k=60, weights=[w, 1.0])
        print(f"  {w:>12.1f}  {hit5:>6.3f}  {mrr:>6.3f}  {et_hit5:>17.3f}  {et_mrr:>15.3f}  {str(watch_rank):>10}")

    if watch is not None:
        print(f"\n{WATCH_QUESTION}: {watch.question!r}")
        print(f"gold: {watch.gold_source_path} > {watch.gold_heading_path}")
        dense_results, sparse_results = candidates[watch.id]
        dense_rank = first_gold_rank(dense_results, watch.gold_source_path or "", watch.gold_heading_path or "")
        sparse_rank = first_gold_rank(sparse_results, watch.gold_source_path or "", watch.gold_heading_path or "")
        print(f"dense-only rank (top-{CANDIDATE_K}): {dense_rank}")
        print(f"sparse-only rank (top-{CANDIDATE_K}): {sparse_rank}")


if __name__ == "__main__":
    from src.db import close_pool

    try:
        run()
    finally:
        close_pool()
