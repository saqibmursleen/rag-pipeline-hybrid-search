"""`POST /query`: run the full pipeline and return every stage, not just the answer.

Every milestone from M3 onward earned its place by a measurement that only
shows up per-question or per-stage - M4's hybrid regression was invisible in
the aggregate number and only visible as a fail/pass flip list; M7's 0.000 drop
rate mattered because it was checked against per-sentence detail, not just a
rate. This endpoint is that same idea, live: sparse, dense, fused, and reranked
candidate lists, the generation/verification outcome, and per-stage latency, so
a reviewer (or a debugging session) can see which stage produced a given
answer instead of trusting the final text alone. See "Full-Trace API and UI"
in the Obsidian vault for the full argument.

Each pipeline component is injected via FastAPI `Depends`, the same
constructor-injection convention every retriever and generation module in this
project already uses - so tests can override every stage with a fake and never
touch the database, the embedding model, the cross-encoder, or the OpenAI API.
"""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.generation.generate import generate_grounded
from src.providers.llm import DEFAULT_JUDGE_MODEL, LLMProvider, OpenAIProvider
from src.retrieval.base import Retriever, RetrievedChunk
from src.retrieval.dense import DenseRetriever
from src.retrieval.fusion import rrf, rrf_scores
from src.retrieval.hybrid import CANDIDATE_K, RRF_K
from src.retrieval.rerank import BGECrossEncoderProvider, CrossEncoderProvider, rerank
from src.retrieval.sparse import SparseRetriever
from src.verification.entailment import DroppedSentence, verify_answer

TOP_K = 5
UI_PATH = Path(__file__).resolve().parents[2] / "ui" / "index.html"


# --- Dependencies ----------------------------------------------------------
#
# lru_cache rather than FastAPI's own dependency caching: the embedding model,
# the cross-encoder, and the OpenAI client are each lazily loaded once inside
# their provider on first use (see providers/embeddings.py, retrieval/rerank.py,
# providers/llm.py) - reusing the same instance across requests is what keeps
# that "loaded once" property true for the life of the process, not just one
# request.


@lru_cache
def get_dense_retriever() -> DenseRetriever:
    return DenseRetriever()


@lru_cache
def get_sparse_retriever() -> SparseRetriever:
    return SparseRetriever()


@lru_cache
def get_cross_encoder_provider() -> CrossEncoderProvider:
    return BGECrossEncoderProvider()


@lru_cache
def get_llm_provider() -> LLMProvider:
    return OpenAIProvider()


@lru_cache
def get_judge_provider() -> LLMProvider:
    # Same model id as generation today (see DEFAULT_JUDGE_MODEL's docstring),
    # kept as a separate instance/dependency so swapping in a distinct judge
    # model later is a config change here, not a rewrite of this module.
    return OpenAIProvider(model=DEFAULT_JUDGE_MODEL)


class QueryRequest(BaseModel):
    question: str
    k: int = TOP_K


class AnswerSentenceView(BaseModel):
    """A surviving sentence, as verify_answer left it - no verification status
    field beyond membership in this list, because that is genuinely all
    `verify_answer` decides per sentence (see entailment.py: a sentence is
    kept whole or dropped whole, never partially verified)."""

    text: str
    citations: list[int]
    is_transition: bool


class LatencyMs(BaseModel):
    dense: float
    sparse: float
    fusion: float
    rerank: float
    generation: float
    """Sufficiency + generation combined, because `generate_grounded` runs them
    as one call chain and does not expose a seam between them - splitting the
    timing here would mean calling the sufficiency check twice (once for the
    trace, once for real) at real dollar cost for a number this project's own
    conventions would then flag as unmeasured."""
    verification: float
    total: float


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int


class QueryResponse(BaseModel):
    question: str
    sparse: list[RetrievedChunk]
    dense: list[RetrievedChunk]
    fused: list[RetrievedChunk]
    reranked: list[RetrievedChunk]
    refused: bool
    sufficiency_reason: str
    sentences: list[AnswerSentenceView]
    dropped_sentences: list[DroppedSentence]
    model: str
    tokens: TokenUsage
    latency_ms: LatencyMs


def run_query(
    question: str,
    k: int,
    dense_retriever: Retriever,
    sparse_retriever: Retriever,
    cross_encoder: CrossEncoderProvider,
    llm_provider: LLMProvider,
    judge_provider: LLMProvider,
) -> QueryResponse:
    """The pipeline, timed stage by stage. A pure function of its providers,
    the same shape as every retriever/generation module here, so it is
    testable against fakes without importing FastAPI at all.
    """
    start = time.perf_counter()

    t = time.perf_counter()
    dense_results = dense_retriever.retrieve(question, CANDIDATE_K)
    dense_ms = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    sparse_results = sparse_retriever.retrieve(question, CANDIDATE_K)
    sparse_ms = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    dense_ids = [chunk.chunk_id for chunk in dense_results]
    sparse_ids = [chunk.chunk_id for chunk in sparse_results]
    by_id: dict[int, RetrievedChunk] = {}
    for chunk in [*dense_results, *sparse_results]:
        by_id.setdefault(chunk.chunk_id, chunk)
    fused_ids = rrf([dense_ids, sparse_ids], k=RRF_K)
    fused_scores = rrf_scores([dense_ids, sparse_ids], k=RRF_K)
    fused_results = [by_id[chunk_id].model_copy(update={"score": fused_scores[chunk_id]}) for chunk_id in fused_ids]
    fusion_ms = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    reranked_results = rerank(question, fused_results, cross_encoder, top_n=k)
    rerank_ms = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    result = generate_grounded(question, reranked_results, llm_provider, sufficiency_provider=judge_provider)
    generation_ms = (time.perf_counter() - t) * 1000

    verification_ms = 0.0
    sentences: list[AnswerSentenceView] = []
    dropped: list[DroppedSentence] = []
    input_tokens = result.input_tokens
    output_tokens = result.output_tokens

    if not result.refused:
        t = time.perf_counter()
        verification = verify_answer(result.answer, reranked_results, judge_provider)
        verification_ms = (time.perf_counter() - t) * 1000
        sentences = [
            AnswerSentenceView(text=s.text, citations=s.citations, is_transition=s.is_transition)
            for s in verification.sentences
        ]
        dropped = verification.dropped_sentences
        input_tokens += verification.input_tokens
        output_tokens += verification.output_tokens

    total_ms = (time.perf_counter() - start) * 1000

    return QueryResponse(
        question=question,
        sparse=sparse_results[:k],
        dense=dense_results[:k],
        fused=fused_results[:k],
        reranked=reranked_results,
        refused=result.refused,
        sufficiency_reason=result.sufficiency_reason,
        sentences=sentences,
        dropped_sentences=dropped,
        model=result.model,
        tokens=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        latency_ms=LatencyMs(
            dense=dense_ms,
            sparse=sparse_ms,
            fusion=fusion_ms,
            rerank=rerank_ms,
            generation=generation_ms,
            verification=verification_ms,
            total=total_ms,
        ),
    )


app = FastAPI(title="RAG Pipeline", description="Hybrid search + reranking + verified citations, full trace per query.")


@app.get("/")
def ui() -> FileResponse:
    return FileResponse(UI_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(
    request: QueryRequest,
    dense_retriever: DenseRetriever = Depends(get_dense_retriever),
    sparse_retriever: SparseRetriever = Depends(get_sparse_retriever),
    cross_encoder: CrossEncoderProvider = Depends(get_cross_encoder_provider),
    llm_provider: LLMProvider = Depends(get_llm_provider),
    judge_provider: LLMProvider = Depends(get_judge_provider),
) -> QueryResponse:
    return run_query(
        request.question,
        request.k,
        dense_retriever,
        sparse_retriever,
        cross_encoder,
        llm_provider,
        judge_provider,
    )
