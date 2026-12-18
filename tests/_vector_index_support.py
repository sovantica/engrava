"""Helpers shared by the tests of the sqlite-vec index currency counters.

The ``embedding`` table carries a change counter kept by triggers, and the
sqlite-vec backend keeps a second counter of the changes it mirrored. These
helpers open stores on files, read the two counters and the rowids each table
holds, and build the small corpus the tests use.
"""

from __future__ import annotations

import importlib.util
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

if TYPE_CHECKING:
    from pathlib import Path

DIM = 3
MODEL = "index-test-model"

#: Three orthogonal unit vectors: a search for one finds that one at similarity 1.0 and the
#: others at 0.0, so a positive threshold keeps exactly the match.
AXIS_X = [1.0, 0.0, 0.0]
AXIS_Y = [0.0, 1.0, 0.0]
AXIS_Z = [0.0, 0.0, 1.0]
THRESHOLD = 0.5

needs_sqlite_vec = pytest.mark.skipif(
    importlib.util.find_spec("sqlite_vec") is None,
    reason="sqlite-vec package not installed",
)


def thought(thought_id: str, **overrides: object) -> ThoughtRecord:
    """Return a minimal observation named *thought_id*."""
    fields: dict[str, object] = {
        "thought_id": thought_id,
        "thought_type": ThoughtType.OBSERVATION,
        "essence": f"essence {thought_id}",
        "content": f"content {thought_id}",
        "priority": Priority.P3,
        "lifecycle_status": LifecycleStatus.CREATED,
        "created_cycle": 0,
        "updated_cycle": 0,
        "source": "test",
    }
    fields.update(overrides)
    return ThoughtRecord(**fields)  # type: ignore[arg-type]


async def open_core(
    path: Path | str,
    *,
    backend: str = "sqlite-vec",
    dimension: int = DIM,
    store_class: type[SqliteEngravaCore] = SqliteEngravaCore,
    ensure_schema: bool = True,
    trace: list[str] | None = None,
    busy_timeout_ms: int | None = None,
    **store_kwargs: object,
) -> SqliteEngravaCore:
    """Open a store on a file the way the library does, with the backend configured.

    The caller closes it. ``ensure_schema=False`` opens a database exactly as it is stored,
    which is how a database the ladder has not reached is opened. ``trace`` collects every
    statement the open runs, in order. ``busy_timeout_ms`` replaces the connection's own busy
    wait, which a test that holds a lock for a moment makes much shorter than the default.
    """
    db = await aiosqlite.connect(str(path))
    try:
        db.row_factory = aiosqlite.Row
        if trace is not None:
            await db.set_trace_callback(trace.append)
        await db.execute("PRAGMA foreign_keys=ON")
        if busy_timeout_ms is not None:
            await db.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
        store = store_class(db, **store_kwargs)  # type: ignore[arg-type]
        store._owns_connection = True
        if ensure_schema:
            await store.ensure_schema()
        await store._configure_vector_backend(backend_name=backend, embedding_dimension=dimension)
    except BaseException:
        await db.close()  # a failed open must not leave a worker thread behind
        raise
    return store


async def generations(db: aiosqlite.Connection) -> tuple[int | None, int | None]:
    """Return the change count of ``embedding`` and the count the index mirrored.

    ``None`` stands for a key the database does not carry.
    """
    cursor = await db.execute(
        "SELECT "
        "(SELECT value FROM _metadata WHERE key = 'embedding_generation'), "
        "(SELECT value FROM _metadata WHERE key = 'vector_index_generation')"
    )
    row = await cursor.fetchone()
    assert row is not None
    return (
        None if row[0] is None else int(row[0]),
        None if row[1] is None else int(row[1]),
    )


async def embedding_rowids(db: aiosqlite.Connection) -> list[int]:
    """Return the rowid of every ``embedding`` row, ascending."""
    cursor = await db.execute("SELECT rowid FROM embedding ORDER BY rowid")
    return [int(row[0]) for row in await cursor.fetchall()]


async def vec_rowids(db: aiosqlite.Connection) -> list[int]:
    """Return the rowid of every ``embedding_vec`` row, ascending."""
    cursor = await db.execute("SELECT rowid FROM embedding_vec ORDER BY rowid")
    return [int(row[0]) for row in await cursor.fetchall()]


async def index_equals_table(db: aiosqlite.Connection) -> bool:
    """Return whether the index holds, at each rowid, the vector the ``embedding`` row holds."""
    cursor = await db.execute("SELECT rowid, vector_blob FROM embedding ORDER BY rowid")
    expected = {int(row[0]): bytes(row[1]) for row in await cursor.fetchall()}
    cursor = await db.execute("SELECT rowid, embedding FROM embedding_vec ORDER BY rowid")
    indexed = {int(row[0]): bytes(row[1]) for row in await cursor.fetchall()}
    return indexed == expected


async def vec_table_exists(db: aiosqlite.Connection) -> bool:
    """Return whether ``embedding_vec`` is declared in the database."""
    cursor = await db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'embedding_vec'"
    )
    return await cursor.fetchone() is not None


def stored_counters(path: Path) -> tuple[str | None, str | None]:
    """Return the two counters as the file holds them, read without sqlite-vec.

    A connection of its own reads them, so it sees what is committed and nothing a
    connection of the test still holds open. ``None`` stands for a key the file lacks.
    """
    conn = sqlite3.connect(path)
    try:
        rows = dict(
            conn.execute(
                "SELECT key, value FROM _metadata "
                "WHERE key IN ('embedding_generation', 'vector_index_generation')"
            ).fetchall()
        )
    finally:
        conn.close()
    return rows.get("embedding_generation"), rows.get("vector_index_generation")


async def stale_head(path: Path) -> None:
    """Create a head database whose index is behind: three embeddings are stored, none indexed."""
    store = await open_core(path, backend="numpy")
    try:
        await store_vectors(store, {"x": AXIS_X, "y": AXIS_Y, "z": AXIS_Z})
        assert await generations(store._db) == (3, -1)
    finally:
        await store.close()


async def store_vectors(store: SqliteEngravaCore, vectors: dict[str, list[float]]) -> None:
    """Create a thought per id and store one vector for it."""
    for thought_id, vector in vectors.items():
        await store.create_thought(thought(thought_id))
        await store.store_embedding(thought_id=thought_id, vector=vector, model_name=MODEL)
    await store._db.commit()
