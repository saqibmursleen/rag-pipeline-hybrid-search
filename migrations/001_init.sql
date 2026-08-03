CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id          BIGSERIAL PRIMARY KEY,
    source_path TEXT NOT NULL UNIQUE,
    title       TEXT NOT NULL,
    doc_type    TEXT NOT NULL DEFAULT 'markdown',
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    heading_path TEXT NOT NULL DEFAULT '',   -- e.g. "Deployment > Docker > Volumes"
    content      TEXT NOT NULL,
    token_count  INT NOT NULL,
    embedding    vector(384) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX chunks_tsv_idx ON chunks USING gin(tsv);
-- Corpus is small; exact vector search is fine. Add an HNSW index later only if needed:
-- CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
