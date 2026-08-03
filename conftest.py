"""Puts the repo root on `sys.path` for the test run, and guards index-backed tests.

`src` is importable because the project is pip-installed editable; `eval` is
not, and should not be - it is project tooling, not a distributable package.
pytest prepends the directory holding the topmost `conftest.py` to `sys.path`,
so this file existing at the root is what lets `tests/` import `eval.schema`
without adding a fake package to `pyproject.toml`.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def _requires_index():
    """Skip unless the corpus is actually indexed.

    A handful of tests exercise the real query path and therefore need rows,
    not just a reachable database - a fresh clone has the container up and the
    `chunks` table empty. Skipping with a message that says how to fix it beats
    a failure that looks like a bug in the code under test.
    """
    try:
        from src.db import get_pool

        with get_pool().connection() as conn:
            count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    except Exception as exc:  # noqa: BLE001 - any DB problem means "cannot run", not "failed"
        pytest.skip(f"database unavailable: {exc}")

    if not count:
        pytest.skip("chunks table is empty; run `python -m src.ingestion.run` first")
