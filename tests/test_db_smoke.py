import random

import pytest
from pgvector import Vector

from src.db import get_pool, register_vector_type, run_migrations

EMBEDDING_DIM = 384


@pytest.fixture(scope="module", autouse=True)
def _migrated():
    run_migrations()


def test_insert_and_read_back_a_dummy_vector():
    embedding = [random.random() for _ in range(EMBEDDING_DIM)]

    with get_pool().connection() as conn:
        register_vector_type(conn)

        cur = conn.execute(
            """
            INSERT INTO documents (source_path, title)
            VALUES (%s, %s)
            ON CONFLICT (source_path) DO UPDATE SET title = EXCLUDED.title
            RETURNING id
            """,
            ("smoke-test.md", "Smoke Test Doc"),
        )
        doc_id = cur.fetchone()[0]

        conn.execute(
            """
            INSERT INTO chunks (document_id, chunk_index, heading_path, content, token_count, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (document_id, chunk_index)
            DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding
            """,
            (doc_id, 0, "Smoke > Test", "hello world", 2, Vector(embedding)),
        )
        conn.commit()

        row = conn.execute(
            "SELECT content, embedding FROM chunks WHERE document_id = %s AND chunk_index = 0",
            (doc_id,),
        ).fetchone()

        assert row[0] == "hello world"
        assert row[1].to_list() == pytest.approx(embedding, rel=1e-6)

        conn.execute("DELETE FROM documents WHERE source_path = %s", ("smoke-test.md",))
        conn.commit()
