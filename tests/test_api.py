"""`POST /query`: the full pipeline wired end to end, against fakes for every stage.

Same offline-and-free convention as every other test in this project (see
`test_generate_grounded.py`'s docstring): no database, no embedding model, no
cross-encoder weights, no OpenAI key. Every
dependency FastAPI injects in `src/api/main.py` is overridden with a fake here,
via `app.dependency_overrides` - the same seam the retrieval/generation modules
already use for their own unit tests, just wired through FastAPI's own
mechanism instead of a constructor argument.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from src.api.main import (
    app,
    get_cross_encoder_provider,
    get_dense_retriever,
    get_judge_provider,
    get_llm_provider,
    get_sparse_retriever,
)
from src.providers.llm import LLMResponse
from src.retrieval.base import RetrievedChunk


def chunk(chunk_id: int, content: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path="docs/corpus/tutorial/query-params.md",
        heading_path="Query Parameters",
        content=content,
        score=score,
    )


class FakeRetriever:
    name = "fake"

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        return self._chunks[:k]


class FakeCrossEncoder:
    """Scores by chunk id, descending - deterministic without a real model."""

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(-i) for i in range(len(pairs))]


class ScriptedProvider:
    """Same pattern as test_generate_grounded.py / test_entailment.py: returns
    each scripted JSON string in turn from `complete_json`, in call order."""

    def __init__(self, model: str, *texts: str) -> None:
        self.model = model
        self.texts = list(texts)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user, *, temperature=0.0):
        raise NotImplementedError("this pipeline only calls complete_json")

    def complete_json(self, system, user, json_schema, *, temperature=0.0):
        self.calls.append((system, user))
        text = self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]
        return LLMResponse(text=text, model=self.model, input_tokens=10, output_tokens=5)


def sufficient(reason: str = "the excerpts answer it") -> str:
    return json.dumps({"sufficient": True, "reason": reason})


def insufficient(reason: str = "off topic") -> str:
    return json.dumps({"sufficient": False, "reason": reason})


def grounded(sentences: list[dict]) -> str:
    return json.dumps({"insufficient_context": False, "sentences": sentences})


def supported(value: bool) -> str:
    return json.dumps({"supported": value})


CHUNKS = [
    chunk(11, "You can give a query parameter a default value by assigning one."),
    chunk(22, "Optional parameters use a default of None."),
]


def override(dense_chunks, sparse_chunks, judge, generator=None):
    app.dependency_overrides[get_dense_retriever] = lambda: FakeRetriever(dense_chunks)
    app.dependency_overrides[get_sparse_retriever] = lambda: FakeRetriever(sparse_chunks)
    app.dependency_overrides[get_cross_encoder_provider] = lambda: FakeCrossEncoder()
    app.dependency_overrides[get_llm_provider] = lambda: (generator or judge)
    app.dependency_overrides[get_judge_provider] = lambda: judge


def teardown_function() -> None:
    app.dependency_overrides.clear()


client = TestClient(app)


class TestAnsweredQuery:
    def test_returns_every_pipeline_stage(self):
        judge = ScriptedProvider(
            "gen-model",
            sufficient(),
            grounded([{"text": "Assign a default value.", "citations": [11], "is_transition": False}]),
            supported(True),
        )
        override(CHUNKS, CHUNKS, judge)

        response = client.post("/query", json={"question": "how do defaults work?", "k": 5})

        assert response.status_code == 200
        body = response.json()
        assert body["question"] == "how do defaults work?"
        assert [c["chunk_id"] for c in body["dense"]] == [11, 22]
        assert [c["chunk_id"] for c in body["sparse"]] == [11, 22]
        assert len(body["fused"]) == 2
        assert len(body["reranked"]) == 2
        assert body["refused"] is False
        assert body["sentences"] == [{"text": "Assign a default value.", "citations": [11], "is_transition": False}]
        assert body["dropped_sentences"] == []
        assert body["model"] == "gen-model"

    def test_latency_and_token_fields_are_present(self):
        judge = ScriptedProvider(
            "gen-model",
            sufficient(),
            grounded([{"text": "x", "citations": [11], "is_transition": False}]),
            supported(True),
        )
        override(CHUNKS, CHUNKS, judge)

        body = client.post("/query", json={"question": "q"}).json()

        latency = body["latency_ms"]
        for stage in ("dense", "sparse", "fusion", "rerank", "generation", "verification", "total"):
            assert latency[stage] >= 0
        assert latency["total"] >= latency["dense"]
        assert body["tokens"]["input_tokens"] > 0

    def test_dropped_sentence_is_surfaced(self):
        judge = ScriptedProvider(
            "gen-model",
            sufficient(),
            grounded([{"text": "FastAPI supports GraphQL natively.", "citations": [11], "is_transition": False}]),
            supported(False),
        )
        override(CHUNKS, CHUNKS, judge)

        body = client.post("/query", json={"question": "q"}).json()

        assert body["sentences"] == []
        assert len(body["dropped_sentences"]) == 1
        assert "entailment check failed" in body["dropped_sentences"][0]["reason"]


class TestRefusedQuery:
    def test_insufficient_context_skips_generation_and_verification(self):
        judge = ScriptedProvider("gen-model", insufficient("nothing relevant"))
        override(CHUNKS, CHUNKS, judge)

        body = client.post("/query", json={"question": "q"}).json()

        assert body["refused"] is True
        assert body["sufficiency_reason"] == "nothing relevant"
        assert body["sentences"] == []
        assert body["dropped_sentences"] == []
        assert body["latency_ms"]["verification"] == 0.0


def test_health_endpoint():
    assert client.get("/health").json() == {"status": "ok"}
