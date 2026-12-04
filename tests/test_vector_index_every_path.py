"""Every engrava path that changes ``embedding`` ends level, at the latest at the next open.

The store's own writes mirror what they change into the sqlite-vec index and end level at
once (``test_vector_index_never_ahead.py`` runs them one after another). The command-line
paths below change ``embedding`` without mirroring it: a restore (a merge that replaces rows,
and a clear), ``gc`` and the re-embed helper. Their changes are counted when they are
attempted, so the store reads as not current, answers as NumPy does, and the next read-write
open rebuilds the index and leaves it level and equal to the table.
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava.cli.main import _reembed_thoughts, cli
from engrava.domain.enums import LifecycleStatus
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend, load_sqlite_vec
from tests._vector_index_support import (
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    MODEL,
    THRESHOLD,
    generations,
    index_equals_table,
    needs_sqlite_vec,
    open_core,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [pytest.mark.integration, needs_sqlite_vec]

_VECTORS = {"t1": AXIS_X, "t2": AXIS_Y, "t3": AXIS_Z}


class _Provider:
    """Embeds every text as the z axis."""

    dimension = 3
    model_name = MODEL

    async def embed(self, text: str) -> list[float]:
        del text
        return list(AXIS_Z)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [list(AXIS_Z) for _ in texts]


async def _build(path: Path) -> None:
    """A database written wholly through sqlite-vec: three thoughts, one of them archived."""
    store = await open_core(path)
    try:
        for thought_id, vector in _VECTORS.items():
            archived = thought_id == "t3"
            await store.create_thought(
                thought(
                    thought_id,
                    lifecycle_status=LifecycleStatus.ARCHIVED
                    if archived
                    else LifecycleStatus.ACTIVE,
                )
            )
            await store.store_embedding(thought_id, vector, model_name=MODEL)
        await store._db.commit()
        changes, mirrored = await generations(store._db)
        assert changes == mirrored
    finally:
        await store.close()


def _counts(path: Path) -> tuple[int, int]:
    connection = sqlite3.connect(path)
    try:
        row = connection.execute(
            "SELECT (SELECT CAST(value AS INTEGER) FROM _metadata "
            "WHERE key = 'embedding_generation'), "
            "(SELECT CAST(value AS INTEGER) FROM _metadata WHERE key = 'vector_index_generation')"
        ).fetchone()
    finally:
        connection.close()
    return int(row[0]), int(row[1])


async def _answers(path: Path, backend: str) -> dict[str, list[str]]:
    store = await open_core(path, backend=backend)
    try:
        answers: dict[str, list[str]] = {}
        for name, vector in (("x", AXIS_X), ("y", AXIS_Y), ("z", AXIS_Z)):
            found = await store.search_similar(vector, top_k=5, threshold=THRESHOLD)
            answers[name] = sorted(thought_id for thought_id, _ in found)
        return answers
    finally:
        await store.close()


async def _after_the_next_open(path: Path) -> None:
    """The next read-write sqlite-vec open: level, the index equals the table, results agree."""
    store = await open_core(path)
    try:
        changes, mirrored = await generations(store._db)
        assert changes == mirrored
        assert await index_equals_table(store._db)
    finally:
        await store.close()
    assert await _answers(path, "sqlite-vec") == await _answers(path, "numpy")


def _snapshot(path: Path, out: Path) -> None:
    result = CliRunner().invoke(cli, ["--db", str(path), "snapshot", "-o", str(out)])
    assert result.exit_code == 0, result.output


def _restore_merge(path: Path, out: Path) -> None:
    result = CliRunner().invoke(cli, ["--db", str(path), "restore", "-i", str(out)])
    assert result.exit_code == 0, result.output


def _restore_clear(path: Path, out: Path) -> None:
    result = CliRunner().invoke(cli, ["--db", str(path), "restore", "-i", str(out), "--clear"])
    assert result.exit_code == 0, result.output


def _gc(path: Path, out: Path) -> None:
    del out
    result = CliRunner().invoke(cli, ["--db", str(path), "gc"])
    assert result.exit_code == 0, result.output


def _reembed(path: Path, out: Path) -> None:
    del out

    async def run() -> None:
        connection = await aiosqlite.connect(str(path))
        connection.row_factory = aiosqlite.Row
        try:
            await connection.execute("PRAGMA foreign_keys=ON")
            assert await _reembed_thoughts(connection, ["t1", "t2"], _Provider()) == 2  # type: ignore[arg-type]
            await connection.commit()
        finally:
            await connection.close()

    asyncio.run(run())


_PATHS: dict[str, Callable[[Path, Path], None]] = {
    "restore-merge": _restore_merge,
    "restore-clear": _restore_clear,
    "gc": _gc,
    "re-embed-helper": _reembed,
}


@pytest.mark.parametrize("path_name", sorted(_PATHS))
def test_a_path_that_does_not_mirror_ends_level_at_the_next_open(
    tmp_path: Path, path_name: str
) -> None:
    path = tmp_path / "every.db"
    snapshot = tmp_path / "every.jsonl"
    asyncio.run(_build(path))
    _snapshot(path, snapshot)
    before = _counts(path)

    _PATHS[path_name](path, snapshot)

    changes, mirrored = _counts(path)
    assert mirrored <= changes
    assert changes > before[0], "the path must have attempted a change to the table"
    assert mirrored < changes, "an unmirrored path must leave the store not current"
    # Not current: sqlite-vec searches answer through NumPy until the next open.
    assert asyncio.run(_answers_without_open(path)) == asyncio.run(_answers(path, "numpy"))
    asyncio.run(_after_the_next_open(path))


async def _answers_without_open(path: Path) -> dict[str, list[str]]:
    """What a sqlite-vec store answers before anything repairs the index.

    The store is built with the backend bound by hand, so the open that would rebuild the
    index does not run.
    """
    db = await aiosqlite.connect(str(path))
    db.row_factory = aiosqlite.Row
    try:
        assert await load_sqlite_vec(db)
        store = SqliteEngravaCore(db)
        store._vector_backend = SqliteVecSearchBackend(3, tracked=True)
        answers: dict[str, list[str]] = {}
        for name, vector in (("x", AXIS_X), ("y", AXIS_Y), ("z", AXIS_Z)):
            found = await store.search_similar(vector, top_k=5, threshold=THRESHOLD)
            answers[name] = sorted(thought_id for thought_id, _ in found)
        return answers
    finally:
        await db.close()
