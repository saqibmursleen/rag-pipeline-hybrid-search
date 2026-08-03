from pathlib import Path

from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg_pool import ConnectionPool

from src.config import get_settings

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"

# psycopg_pool defaults to 30s, which means a full 30s stall on every command
# when the DB simply isn't running (a common state locally: container down).
# 10s is still generous for a container that's mid-startup.
POOL_TIMEOUT_SECONDS = 10.0

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            get_settings().database_url, open=True, timeout=POOL_TIMEOUT_SECONDS
        )
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def register_vector_type(conn: Connection) -> None:
    """Register pgvector's Python adapter on a connection.

    Must be called only after the `vector` extension has been created (i.e.
    after migrations have run) - the type lookup fails against a database
    that doesn't have the extension yet, which is why this isn't wired into
    pool-wide connection setup: that would break bootstrapping a fresh DB.
    """
    register_vector(conn)


def run_migrations(migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply any *.sql files in migrations_dir not yet recorded as applied.

    Idempotent and safe to call on every startup: tracks applied filenames in
    a schema_migrations table so re-running is a no-op. Migrations run in
    filename order, each as a single multi-statement script.
    """
    applied: list[str] = []
    with get_pool().connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                filename    TEXT PRIMARY KEY,
                applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        already_applied = {
            row[0] for row in conn.execute("SELECT filename FROM schema_migrations").fetchall()
        }
        for path in sorted(migrations_dir.glob("*.sql")):
            if path.name in already_applied:
                continue
            conn.execute(path.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (filename) VALUES (%s)", (path.name,))
            applied.append(path.name)
        conn.commit()
    return applied


if __name__ == "__main__":
    try:
        applied = run_migrations()
        print(f"Applied: {', '.join(applied)}" if applied else "No new migrations to apply.")
    finally:
        # Without this the pool's worker threads outlive main() and psycopg_pool
        # prints "couldn't stop thread" warnings on interpreter shutdown.
        close_pool()
