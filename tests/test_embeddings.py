"""Embedding provider tests.

A fake model is injected throughout: these tests must not download 130 MB of
weights, and what is worth testing here is the contract around the model
(laziness, batching, dimension guard), not sentence-transformers itself. The
real model is exercised by the ingestion run.
"""

import pytest

from src.providers.embeddings import (
    EMBEDDING_DIMENSIONS,
    BGEEmbeddingProvider,
    EmbeddingProvider,
)


class FakeModel:
    def __init__(self, dimensions: int = EMBEDDING_DIMENSIONS):
        self.dimensions = dimensions
        self.calls: list[dict] = []

    def get_embedding_dimension(self) -> int:
        return self.dimensions

    def encode(self, texts, **kwargs):
        self.calls.append({"texts": list(texts), **kwargs})
        return [[float(index)] * self.dimensions for index, _ in enumerate(texts)]


def test_provider_satisfies_the_embedding_protocol():
    assert isinstance(BGEEmbeddingProvider(model_factory=FakeModel), EmbeddingProvider)


def test_model_is_not_loaded_until_the_first_embed_call():
    loads = []

    def factory():
        loads.append(1)
        return FakeModel()

    provider = BGEEmbeddingProvider(model_factory=factory)
    assert loads == []

    provider.embed_batch(["text"])
    assert loads == [1]


def test_model_is_loaded_only_once():
    loads = []

    def factory():
        loads.append(1)
        return FakeModel()

    provider = BGEEmbeddingProvider(model_factory=factory)
    provider.embed_batch(["a"])
    provider.embed_batch(["b"])

    assert loads == [1]


def test_embed_batch_returns_one_vector_per_text_in_order():
    provider = BGEEmbeddingProvider(model_factory=FakeModel)

    vectors = provider.embed_batch(["a", "b", "c"])

    assert len(vectors) == 3
    assert all(len(v) == EMBEDDING_DIMENSIONS for v in vectors)
    assert [v[0] for v in vectors] == [0.0, 1.0, 2.0]


def test_embed_batch_requests_normalised_vectors_at_the_configured_batch_size():
    model = FakeModel()
    provider = BGEEmbeddingProvider(model_factory=lambda: model, batch_size=8)

    provider.embed_batch(["a"])

    assert model.calls[0]["normalize_embeddings"] is True
    assert model.calls[0]["batch_size"] == 8


def test_embed_batch_short_circuits_on_empty_input():
    loads = []
    provider = BGEEmbeddingProvider(model_factory=lambda: loads.append(1) or FakeModel())

    assert provider.embed_batch([]) == []
    assert loads == [], "an empty batch should not force a model load"


def test_a_model_of_the_wrong_width_fails_loudly():
    # vector(384) is written into the schema; a wider model is a migration, and
    # this should say so rather than surface as an opaque insert error.
    provider = BGEEmbeddingProvider(model_factory=lambda: FakeModel(dimensions=768))

    with pytest.raises(ValueError, match="migration"):
        provider.embed_batch(["a"])


def test_the_dimension_check_accepts_the_legacy_getter_name():
    # sentence-transformers renamed get_sentence_embedding_dimension; older
    # installs still expose only the old name.
    class LegacyModel(FakeModel):
        get_sentence_embedding_dimension = FakeModel.get_embedding_dimension
        get_embedding_dimension = None

    provider = BGEEmbeddingProvider(model_factory=LegacyModel)

    assert len(provider.embed_batch(["a"])[0]) == EMBEDDING_DIMENSIONS


def test_returned_vectors_are_plain_python_floats():
    # psycopg/pgvector adapt lists of floats; numpy scalars leaking through here
    # would only fail at insert time, one layer away from the cause.
    provider = BGEEmbeddingProvider(model_factory=FakeModel)

    vector = provider.embed_batch(["a"])[0]

    assert all(type(value) is float for value in vector)
