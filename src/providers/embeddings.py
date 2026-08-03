"""Embedding provider: text -> 384-dim vectors, behind a swappable interface.

The model runs locally and deliberately so. Ingestion embeds thousands of chunks
and every eval run re-embeds every question; an API-backed embedder would make
both cost money, need a network, and drift underneath the index when the vendor
silently updates the model. A local pinned model keeps the whole pipeline
reproducible offline.

The 384 dimensions are not a free parameter: `vector(384)` is written into
001_init.sql, so swapping in a model of another width is a migration, not a
config change. `_assert_dimensions` turns that from a confusing insert error
into an explicit one at startup.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any, Protocol, runtime_checkable

MODEL_ID = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384
BATCH_SIZE = 32

# bge-small is a BERT encoder with a hard 512-token limit; text past it is not
# degraded in the vector, it is absent from it. Special tokens ([CLS], [SEP])
# occupy two of those, and the chunker's cap has to account for them.
MODEL_MAX_TOKENS = 512
SPECIAL_TOKEN_COUNT = 2


@runtime_checkable
class EmbeddingProvider(Protocol):
    """What the rest of the pipeline is allowed to assume about an embedder."""

    dimensions: int

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in order. len(result) == len(texts)."""
        ...


class BGEEmbeddingProvider:
    """`BAAI/bge-small-en-v1.5` via sentence-transformers.

    Vectors are L2-normalised on the way out. pgvector's `<=>` computes cosine
    distance either way, but normalised vectors make cosine and inner product
    interchangeable and keep every stored magnitude comparable - which matters
    the moment a debugging session involves eyeballing raw scores.
    """

    dimensions: int = EMBEDDING_DIMENSIONS

    def __init__(
        self,
        model_id: str = MODEL_ID,
        batch_size: int = BATCH_SIZE,
        model_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self._model_factory = model_factory
        self._model: Any | None = None

    def _load(self) -> Any:
        """Load on first use, not at construction.

        Importing this module must stay cheap: the ingestion CLI parses and
        chunks the whole corpus before it needs a single vector, and a test that
        merely imports the module should never pull 130 MB of weights.
        """
        if self._model is None:
            if self._model_factory is not None:
                self._model = self._model_factory()
            else:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_id)
            self._assert_dimensions(self._model)
        return self._model

    def _assert_dimensions(self, model: Any) -> None:
        # sentence-transformers renamed this getter; accept either name so a
        # library upgrade doesn't turn the safety check into the failure.
        getter = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension"
        )
        actual = getter()
        if actual != self.dimensions:
            raise ValueError(
                f"{self.model_id} produces {actual}-dim vectors but the chunks table "
                f"declares vector({self.dimensions}). Changing embedding model means "
                f"writing a migration, not just editing config."
            )

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [list(map(float, vector)) for vector in vectors]


@lru_cache(maxsize=1)
def _tokenizer(model_id: str = MODEL_ID) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def count_tokens(text: str, model_id: str = MODEL_ID) -> int:
    """Count tokens the way the embedding model will count them.

    The chunker's cap only means something when measured with the tokenizer that
    actually performs the truncation - counting with tiktoken or with words would
    measure a different model's opinion and let real chunks past 512 unnoticed.

    `verbose=False` suppresses transformers' "sequence longer than
    model_max_length" warning, which would otherwise fire on exactly the
    oversized inputs this function exists to detect - the caller wants a number
    back, not a scolding, and the oversize case is already reported as data on
    the chunk itself.
    """
    encoded = _tokenizer(model_id)(text, add_special_tokens=True, verbose=False)
    return len(encoded["input_ids"])
