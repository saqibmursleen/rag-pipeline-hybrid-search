"""Ingestion CLI: corpus on disk -> `documents` and `chunks` rows.

    python -m src.ingestion.run [--corpus docs/corpus] [--limit N] [--dry-run]

Re-running is safe. Each document is upserted and its chunks are deleted and
reinserted inside one transaction, so a re-ingest after a chunker change either
fully replaces a document's chunks or leaves the previous ones untouched - there
is no window where a document is indexed with half of each. Chunk ids do change
on re-ingest, which is why nothing downstream may persist them: an eval row that
stored chunk ids would silently start pointing at different text.

Documents deleted from the corpus are not pruned from the database. The corpus
is pinned to a commit hash, so this cannot happen without a deliberate corpus
change; if that day comes, a truncate-and-reingest is the honest fix.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

from pgvector import Vector
from psycopg import Connection
from pydantic import BaseModel

from src.db import close_pool, get_pool, register_vector_type, run_migrations
from src.ingestion.chunker import MAX_TOKENS, Chunk, TokenCounter, chunk
from src.ingestion.parser import ParsedDoc, parse_file
from src.providers.embeddings import BGEEmbeddingProvider, EmbeddingProvider, count_tokens

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = REPO_ROOT / "docs" / "corpus"


class IngestStats(BaseModel):
    """What the run produced, kept as data so the summary is derived, not narrated."""

    documents: int = 0
    chunks: int = 0
    token_counts: list[int] = []
    chunks_per_doc: list[int] = []
    oversize: list[tuple[str, str, int]] = []
    unresolved_includes: list[tuple[str, str]] = []


def iter_corpus_files(corpus_root: Path) -> list[Path]:
    """Every markdown file in the corpus, in a stable order.

    Sorted because ingestion order determines chunk ids, and reproducible ids
    make it possible to compare two eval runs by more than their totals.
    """
    return sorted(corpus_root.rglob("*.md"))


def upsert_document(conn: Connection, doc: ParsedDoc) -> int:
    row = conn.execute(
        """
        INSERT INTO documents (source_path, title)
        VALUES (%s, %s)
        ON CONFLICT (source_path)
        DO UPDATE SET title = EXCLUDED.title, ingested_at = now()
        RETURNING id
        """,
        (doc.source_path, doc.title),
    ).fetchone()
    assert row is not None
    return row[0]


def replace_chunks(
    conn: Connection, document_id: int, chunks: list[Chunk], vectors: list[list[float]]
) -> None:
    """Swap a document's chunks for a fresh set, atomically.

    Delete-then-insert rather than upsert-by-index: a re-chunk that produces
    *fewer* chunks than last time would otherwise leave the surplus rows behind,
    orphaned but still retrievable, and stale chunks that still answer queries
    are the worst kind of index rot - invisible until an eval mysteriously
    regresses.
    """
    conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks
                (document_id, chunk_index, heading_path, content, token_count, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            [
                (document_id, c.chunk_index, c.heading_path, c.content, c.token_count, Vector(v))
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )


def ingest(
    corpus_root: Path = DEFAULT_CORPUS,
    *,
    repo_root: Path = REPO_ROOT,
    include_root: Path | None = None,
    provider: EmbeddingProvider | None = None,
    token_counter: TokenCounter = count_tokens,
    limit: int | None = None,
    dry_run: bool = False,
    progress: bool = True,
) -> IngestStats:
    """Parse, chunk, embed and index the corpus. Returns what it did."""
    provider = provider or BGEEmbeddingProvider()
    include_root = include_root if include_root is not None else corpus_root.parent
    paths = iter_corpus_files(corpus_root)[:limit]
    stats = IngestStats()

    conn_ctx = None if dry_run else get_pool().connection()
    conn = None if conn_ctx is None else conn_ctx.__enter__()
    if conn is not None:
        register_vector_type(conn)

    try:
        for position, path in enumerate(paths, start=1):
            doc = parse_file(path, repo_root, include_root)
            chunks = chunk(doc, token_counter)
            vectors = provider.embed_batch([c.content for c in chunks])

            if conn is not None:
                with conn.transaction():
                    document_id = upsert_document(conn, doc)
                    replace_chunks(conn, document_id, chunks, vectors)

            stats.documents += 1
            stats.chunks += len(chunks)
            stats.chunks_per_doc.append(len(chunks))
            stats.token_counts.extend(c.token_count for c in chunks)
            stats.oversize.extend(
                (doc.source_path, c.heading_path, c.token_count) for c in chunks if c.is_oversize
            )
            stats.unresolved_includes.extend(
                (doc.source_path, target) for target in doc.unresolved_includes
            )

            if progress:
                print(
                    f"[{position:>3}/{len(paths)}] {doc.source_path} -> {len(chunks)} chunks",
                    flush=True,
                )
    finally:
        if conn_ctx is not None:
            conn_ctx.__exit__(None, None, None)

    return stats


def _distribution(values: list[int]) -> str:
    ordered = sorted(values)

    def quantile(fraction: float) -> int:
        return ordered[min(int(len(ordered) * fraction), len(ordered) - 1)]

    return (
        f"min {ordered[0]}  p25 {quantile(0.25)}  median {int(statistics.median(ordered))}  "
        f"p75 {quantile(0.75)}  p90 {quantile(0.90)}  max {ordered[-1]}"
    )


def format_stats(stats: IngestStats, max_tokens: int = MAX_TOKENS) -> str:
    """Render the run summary.

    The oversize list is printed in full rather than counted: each entry is a
    chunk whose tail the embedding model will never see, and the acceptance
    criteria call for them as warnings, not as a number to nod at.
    """
    lines = [
        "",
        "=" * 72,
        f"documents ingested : {stats.documents}",
        f"chunks created     : {stats.chunks}",
    ]
    if stats.chunks:
        lines += [
            f"tokens per chunk   : {_distribution(stats.token_counts)}",
            f"chunks per doc     : {_distribution(stats.chunks_per_doc)}",
            f"total tokens       : {sum(stats.token_counts):,}",
        ]

    lines.append("")
    if stats.oversize:
        lines.append(f"WARNING: {len(stats.oversize)} chunks exceed the {max_tokens}-token cap")
        lines.append("  (unsplittable code blocks or tables; bge-small sees only their first 512)")
        for source_path, heading_path, tokens in stats.oversize:
            lines.append(f"  {tokens:>5} tok  {source_path}  [{heading_path}]")
    else:
        lines.append(f"no chunk exceeds the {max_tokens}-token cap")

    if stats.unresolved_includes:
        lines.append("")
        lines.append(f"WARNING: {len(stats.unresolved_includes)} include targets not found")
        for source_path, target in stats.unresolved_includes:
            lines.append(f"  {source_path} -> {target}")

    lines.append("=" * 72)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse, chunk, embed and index the corpus.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--include-root",
        type=Path,
        default=None,
        help="Directory containing docs_src/ for {* ... *} includes (default: corpus parent).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Ingest only the first N files.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse, chunk and embed without writing to the database.",
    )
    args = parser.parse_args(argv)

    if not args.corpus.is_dir():
        print(f"corpus not found: {args.corpus} (see README for how to fetch it)", file=sys.stderr)
        return 1

    try:
        if not args.dry_run:
            run_migrations()
        stats = ingest(
            args.corpus,
            include_root=args.include_root,
            limit=args.limit,
            dry_run=args.dry_run,
        )
        print(format_stats(stats))
    finally:
        close_pool()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
