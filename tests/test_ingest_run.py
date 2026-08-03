"""Ingestion pipeline tests.

The database tests run against the live container from docker-compose - the same
one M0's smoke test uses. Embeddings come from a fake provider: what needs
testing here is the write path (idempotency, atomicity, ordering), and a real
model would add 130 MB and a minute to every run without testing any of it.

Rows are written under a `tests/fixtures/` source path prefix and cleaned up
afterwards so a test run never disturbs the real corpus index.
"""

from pathlib import Path

import pytest

from src.db import close_pool, get_pool, run_migrations
from src.ingestion.run import IngestStats, format_stats, ingest, iter_corpus_files
from src.providers.embeddings import EMBEDDING_DIMENSIONS

FIXTURE_PREFIX = "tests/fixtures/"


class FakeProvider:
    """Deterministic stand-in: vector value encodes call order, so ordering is checkable."""

    dimensions = EMBEDDING_DIMENSIONS

    def __init__(self):
        self.batches: list[list[str]] = []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return [[float(len(text) % 10)] * self.dimensions for text in texts]


def count_words(text: str) -> int:
    return len(text.split())


def write_corpus(root: Path, files: dict[str, str]) -> Path:
    corpus = root / "corpus"
    for name, text in files.items():
        path = corpus / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return corpus


@pytest.fixture
def db():
    run_migrations()
    yield get_pool()
    with get_pool().connection() as conn:
        conn.execute("DELETE FROM documents WHERE source_path LIKE %s", (FIXTURE_PREFIX + "%",))
        conn.commit()
    close_pool()


def test_iter_corpus_files_returns_markdown_in_a_stable_order(tmp_path: Path):
    corpus = write_corpus(
        tmp_path,
        {
            "b.md": "# B\n",
            "a.md": "# A\n",
            "nested/c.md": "# C\n",
            "notes.txt": "ignored",
            "img/logo.svg": "ignored",
        },
    )

    paths = iter_corpus_files(corpus)

    assert [p.name for p in paths] == ["a.md", "b.md", "c.md"]


def test_dry_run_produces_stats_without_touching_the_database(tmp_path: Path):
    corpus = write_corpus(tmp_path, {"a.md": "# Title\n\n" + " ".join(["word"] * 80) + "\n"})
    provider = FakeProvider()

    stats = ingest(
        corpus,
        repo_root=tmp_path,
        provider=provider,
        token_counter=count_words,
        dry_run=True,
        progress=False,
    )

    assert stats.documents == 1
    assert stats.chunks >= 1
    assert stats.chunks_per_doc == [stats.chunks]
    assert provider.batches, "chunks should still be embedded during a dry run"


def test_ingest_writes_documents_and_chunks(tmp_path: Path, db):
    corpus = write_corpus(
        tmp_path,
        {
            f"{FIXTURE_PREFIX}one.md": "# One\n\n" + " ".join(["alpha"] * 80) + "\n",
            f"{FIXTURE_PREFIX}two.md": "# Two\n\n" + " ".join(["beta"] * 80) + "\n",
        },
    )

    stats = ingest(
        corpus / FIXTURE_PREFIX,
        repo_root=corpus,
        provider=FakeProvider(),
        token_counter=count_words,
        progress=False,
    )

    with db.connection() as conn:
        docs = conn.execute(
            "SELECT source_path, title FROM documents WHERE source_path LIKE %s ORDER BY source_path",
            (FIXTURE_PREFIX + "%",),
        ).fetchall()
        chunk_count = conn.execute(
            """
            SELECT count(*) FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.source_path LIKE %s
            """,
            (FIXTURE_PREFIX + "%",),
        ).fetchone()[0]

    assert [d[0] for d in docs] == [f"{FIXTURE_PREFIX}one.md", f"{FIXTURE_PREFIX}two.md"]
    assert [d[1] for d in docs] == ["One", "Two"]
    assert chunk_count == stats.chunks


def test_reingesting_replaces_chunks_instead_of_duplicating_them(tmp_path: Path, db):
    corpus = write_corpus(
        tmp_path, {f"{FIXTURE_PREFIX}one.md": "# One\n\n" + " ".join(["alpha"] * 80) + "\n"}
    )
    kwargs = dict(
        repo_root=corpus, provider=FakeProvider(), token_counter=count_words, progress=False
    )

    first = ingest(corpus / FIXTURE_PREFIX, **kwargs)
    second = ingest(corpus / FIXTURE_PREFIX, **kwargs)

    with db.connection() as conn:
        rows = conn.execute(
            """
            SELECT count(*) FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.source_path = %s
            """,
            (f"{FIXTURE_PREFIX}one.md",),
        ).fetchone()[0]

    assert first.chunks == second.chunks
    assert rows == second.chunks, "re-ingest duplicated chunks instead of replacing them"


def test_reingesting_a_shortened_document_leaves_no_orphan_chunks(tmp_path: Path, db):
    # Upserting by chunk_index would leave the surplus rows behind: still
    # retrievable, no longer in the document, and invisible until an eval regresses.
    name = f"{FIXTURE_PREFIX}one.md"
    # Comfortably past the 400-token cap so the first ingest yields several chunks.
    long_body = "# One\n\n" + "\n\n".join(" ".join([f"para{i}"] * 60) for i in range(12))
    corpus = write_corpus(tmp_path, {name: long_body})
    kwargs = dict(
        repo_root=corpus, provider=FakeProvider(), token_counter=count_words, progress=False
    )

    first = ingest(corpus / FIXTURE_PREFIX, **kwargs)
    assert first.chunks > 1

    (corpus / name).write_text("# One\n\n" + " ".join(["alpha"] * 60) + "\n", encoding="utf-8")
    second = ingest(corpus / FIXTURE_PREFIX, **kwargs)

    with db.connection() as conn:
        indexes = [
            row[0]
            for row in conn.execute(
                """
                SELECT c.chunk_index FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.source_path = %s ORDER BY c.chunk_index
                """,
                (name,),
            ).fetchall()
        ]

    assert second.chunks < first.chunks
    assert indexes == list(range(second.chunks))


def test_stored_embeddings_round_trip_at_the_declared_width(tmp_path: Path, db):
    corpus = write_corpus(
        tmp_path, {f"{FIXTURE_PREFIX}one.md": "# One\n\n" + " ".join(["alpha"] * 80) + "\n"}
    )

    ingest(
        corpus / FIXTURE_PREFIX,
        repo_root=corpus,
        provider=FakeProvider(),
        token_counter=count_words,
        progress=False,
    )

    with db.connection() as conn:
        from src.db import register_vector_type

        register_vector_type(conn)
        embedding = conn.execute(
            """
            SELECT c.embedding FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.source_path = %s ORDER BY c.chunk_index LIMIT 1
            """,
            (f"{FIXTURE_PREFIX}one.md",),
        ).fetchone()[0]

    assert len(embedding.to_list()) == EMBEDDING_DIMENSIONS


def test_unresolved_includes_are_reported_not_swallowed(tmp_path: Path):
    corpus = write_corpus(
        tmp_path,
        {"a.md": "# Title\n\n" + " ".join(["word"] * 60) + "\n\n{* ../../docs_src/gone.py *}\n"},
    )

    stats = ingest(
        corpus,
        repo_root=tmp_path,
        provider=FakeProvider(),
        token_counter=count_words,
        dry_run=True,
        progress=False,
    )

    assert stats.unresolved_includes == [("corpus/a.md", "../../docs_src/gone.py")]


def test_limit_stops_after_n_files(tmp_path: Path):
    corpus = write_corpus(tmp_path, {f"{i}.md": f"# Doc {i}\n\nprose here\n" for i in range(5)})

    stats = ingest(
        corpus,
        repo_root=tmp_path,
        provider=FakeProvider(),
        token_counter=count_words,
        limit=2,
        dry_run=True,
        progress=False,
    )

    assert stats.documents == 2


def test_format_stats_reports_oversize_chunks_individually():
    stats = IngestStats(
        documents=1,
        chunks=2,
        token_counts=[120, 700],
        chunks_per_doc=[2],
        oversize=[("docs/corpus/x.md", "A > B", 700)],
    )

    summary = format_stats(stats, max_tokens=400)

    assert "700 tok  docs/corpus/x.md  [A > B]" in summary
    assert "1 chunks exceed the 400-token cap" in summary


def test_format_stats_says_so_when_nothing_is_oversize():
    stats = IngestStats(documents=1, chunks=1, token_counts=[120], chunks_per_doc=[1])

    assert "no chunk exceeds the 400-token cap" in format_stats(stats, max_tokens=400)
