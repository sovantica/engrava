"""A store that cannot promise a current index keeps the sqlite-vec backend it always had.

Tracking the index (counting what the backend mirrors, rebuilding a stale index, binding
sqlite-vec on a read-only open) needs a store class whose write paths all keep the index current
and a database that carries both counters. Without either, the backend runs in legacy mode:
no counting, no rebuild beyond the incremental sync, NumPy on a read-only open, and searches
that are still right. Two databases are used: one whose ladder never reached the counters, and a
fresh one that has them, opened by a class that does not declare the capability, the way a
separate fork of the core opens it.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava.infrastructure.sqlite import vector_sqlite_vec
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend, load_sqlite_vec
from tests._vector_index_support import (
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    MODEL,
    THRESHOLD,
    embedding_rowids,
    generations,
    needs_sqlite_vec,
    open_core,
    store_vectors,
    thought,
    vec_rowids,
)
from tests.test_migration_upgrade_chains import _bootstrap_core_at_version, _seed_legacy_rows

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.integration, needs_sqlite_vec]


class ForkStore(SqliteEngravaCore):
    """A store class that has not declared that its write paths keep the index current."""

    _KEEPS_VECTOR_INDEX_CURRENT = False


async def _old_database(path: Path) -> None:
    """A core-21 database, whose ladder lacks the counters, with an index over one thought."""
    db = await aiosqlite.connect(str(path))
    db.row_factory = aiosqlite.Row
    try:
        await _bootstrap_core_at_version(db, 21)
        await db.execute(
            "INSERT INTO thought (thought_id, thought_type, essence, content, priority, "
            "lifecycle_status) VALUES ('old', 'OBSERVATION', 'e', 'c', 'P2', 'ACTIVE')"
        )
        await db.commit()
        assert await load_sqlite_vec(db)
        await db.execute(
            "CREATE VIRTUAL TABLE embedding_vec USING vec0(embedding float[3] "
            "distance_metric=cosine)"
        )
        await db.commit()
    finally:
        await db.close()


async def _fresh_database(path: Path) -> None:
    """A fresh database, created by this build, so it carries the triggers and both counters."""
    store = await open_core(path, backend="numpy")
    try:
        assert await generations(store._db) == (0, -1)
    finally:
        await store.close()


async def _open_old(path: Path, trace: list[str] | None = None) -> SqliteEngravaCore:
    """Open the core-21 database as it is stored: the ladder is not run."""
    return await open_core(path, ensure_schema=False, trace=trace)


async def _open_fork(path: Path, trace: list[str] | None = None) -> SqliteEngravaCore:
    return await open_core(path, store_class=ForkStore, trace=trace)


_OPENERS = {"old-ladder": (_old_database, _open_old), "fork-style": (_fresh_database, _open_fork)}


@pytest.fixture(params=sorted(_OPENERS))
async def legacy_path(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[Path, str]:
    create, _ = _OPENERS[request.param]
    path = tmp_path / f"{request.param}.db"
    await create(path)
    return path, request.param


class TestLegacyMode:
    async def test_the_backend_is_not_tracked(self, legacy_path: tuple[Path, str]) -> None:
        path, kind = legacy_path
        store = await _OPENERS[kind][1](path)
        try:
            assert store._vector_backend is not None
            assert store._vector_backend.tracked is False
        finally:
            await store.close()

    async def test_an_open_never_rebuilds_the_index(self, legacy_path: tuple[Path, str]) -> None:
        path, kind = legacy_path
        for _ in range(2):
            statements: list[str] = []
            store = await _OPENERS[kind][1](path, statements)
            try:
                assert "DELETE FROM embedding_vec" not in statements
                assert "BEGIN IMMEDIATE" not in statements
            finally:
                await store.close()

    async def test_the_backend_counts_nothing(self, legacy_path: tuple[Path, str]) -> None:
        path, kind = legacy_path
        store = await _OPENERS[kind][1](path)
        try:
            before = await generations(store._db)
            await store.create_thought(thought("t1"))
            await store.store_embedding("t1", AXIS_X, model_name=MODEL)
            await store.store_embedding("t1", AXIS_Y, model_name=MODEL)
            await store.delete_thought("t1")
            after = await generations(store._db)

            assert after[1] == before[1]
            if kind == "fork-style":
                # The triggers are in the schema, so the change count moves; the mirrored
                # count does not, and the index is never taken for current.
                assert before == (0, -1)
                assert after[0] == 3
        finally:
            await store.close()

    async def test_searches_are_right_after_a_multi_carrier_delete(
        self, legacy_path: tuple[Path, str]
    ) -> None:
        path, kind = legacy_path
        store = await _OPENERS[kind][1](path)
        try:
            await store_vectors(store, {"keep": AXIS_Z})
            await store.create_thought(thought("multi"))
            for embedding_id, vector in (("a", AXIS_X), ("b", AXIS_Y)):
                await store.store_embedding(
                    "multi", vector, model_name=MODEL, embedding_id=embedding_id
                )
            assert len(await vec_rowids(store._db)) == 3

            await store.delete_thought("multi")

            # Both vectors of the deleted thought are gone from the index at once.
            assert await vec_rowids(store._db) == await embedding_rowids(store._db)
            assert await store.search_similar(AXIS_X, top_k=5, threshold=THRESHOLD) == []
            assert await store.search_similar(AXIS_Y, top_k=5, threshold=THRESHOLD) == []
            found = await store.search_similar(AXIS_Z, top_k=5, threshold=THRESHOLD)
            assert [thought_id for thought_id, _ in found] == ["keep"]
        finally:
            await store.close()

    async def test_a_search_never_defers_to_numpy_on_the_counts(
        self, legacy_path: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The counts are not consulted: a behind index is still served, as before."""
        path, kind = legacy_path
        store = await _OPENERS[kind][1](path)
        try:
            await store_vectors(store, {"t1": AXIS_X})
            assert store._vector_backend is not None
            results = await store._vector_backend.search(store._db, AXIS_X, top_k=3)
            assert results is not None
            assert [owner for owner, _ in results] == ["t1"]
        finally:
            await store.close()


class TestTrackingNeedsBothConditions:
    async def test_the_class_declaration_alone_is_not_enough(self, tmp_path: Path) -> None:
        path = tmp_path / "old.db"
        await _old_database(path)
        store = await open_core(path, ensure_schema=False)  # SqliteEngravaCore declares it
        try:
            assert store._vector_backend is not None
            assert store._vector_backend.tracked is False
        finally:
            await store.close()

    async def test_the_counters_alone_are_not_enough(self, tmp_path: Path) -> None:
        path = tmp_path / "fresh.db"
        await _fresh_database(path)
        store = await open_core(path, store_class=ForkStore)
        try:
            assert store._vector_backend is not None
            assert store._vector_backend.tracked is False
        finally:
            await store.close()

    async def test_both_together_track(self, tmp_path: Path) -> None:
        path = tmp_path / "fresh.db"
        await _fresh_database(path)
        store = await open_core(path)
        try:
            assert store._vector_backend is not None
            assert store._vector_backend.tracked is True
        finally:
            await store.close()

    async def test_a_subclass_inherits_the_declaration(self, tmp_path: Path) -> None:
        class Inheriting(SqliteEngravaCore):
            pass

        path = tmp_path / "fresh.db"
        await _fresh_database(path)
        store = await open_core(path, store_class=Inheriting)
        try:
            assert store._vector_backend is not None
            assert store._vector_backend.tracked is True
        finally:
            await store.close()


class TestTheIncrementalSyncIsBatched:
    """The sync that legacy mode keeps adds the missing rows a batch at a time."""

    async def test_rows_missing_from_the_index_are_added_in_batches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "missing.db"
        numpy_store = await open_core(path, backend="numpy")
        try:
            await store_vectors(numpy_store, {f"t{i}": AXIS_X for i in range(5)})
        finally:
            await numpy_store.close()
        monkeypatch.setattr(vector_sqlite_vec, "_SYNC_BATCH_SIZE", 2)
        real_executemany = aiosqlite.Connection.executemany
        batch_sizes: list[int] = []

        async def counting(
            self: aiosqlite.Connection, sql: str, parameters: list[tuple[object, ...]]
        ) -> object:
            if "embedding_vec" in sql:
                batch_sizes.append(len(parameters))
            return await real_executemany(self, sql, parameters)

        monkeypatch.setattr(aiosqlite.Connection, "executemany", counting)

        store = await open_core(path, store_class=ForkStore)
        try:
            assert await vec_rowids(store._db) == await embedding_rowids(store._db)
            assert len(await vec_rowids(store._db)) == 5
        finally:
            await store.close()

        assert batch_sizes == [2, 2, 1]


class TestAnUntrackedSearchNeedsNoCounters:
    """The counters live in ``_metadata``, which schemas older than core-5 do not have."""

    @pytest.mark.parametrize("version", [3, 21])
    async def test_a_search_over_an_old_schema(self, tmp_path: Path, version: int) -> None:
        path = tmp_path / f"v{version}.db"
        db = await aiosqlite.connect(str(path))
        db.row_factory = aiosqlite.Row
        statements: list[str] = []
        try:
            await _bootstrap_core_at_version(db, version)
            await _seed_legacy_rows(db)  # thought t-1 owns the vector (0.1, 0.2, 0.3) at rowid 1
            cursor = await db.execute("SELECT 1 FROM sqlite_master WHERE name = '_metadata'")
            has_metadata = await cursor.fetchone() is not None
            assert has_metadata is (version >= 5)
            assert await load_sqlite_vec(db)
            await db.execute(
                "CREATE VIRTUAL TABLE embedding_vec USING vec0(embedding float[3] "
                "distance_metric=cosine)"
            )
            await db.execute(
                "INSERT INTO embedding_vec(rowid, embedding) VALUES (1, '[0.1,0.2,0.3]')"
            )
            await db.commit()
            await db.set_trace_callback(statements.append)

            results = await SqliteVecSearchBackend(3).search(db, [0.1, 0.2, 0.3], top_k=3)
        finally:
            await db.close()

        assert results is not None
        assert [owner for owner, _ in results] == ["t-1"]
        assert results[0][1] == pytest.approx(1.0)
        assert not [s for s in statements if "_metadata" in s]


class TestAnUntrackedSearchResolvesOnlyThroughALiveThought:
    """A vector whose ``embedding`` row outlived its thought is never returned."""

    @pytest.mark.parametrize("version", [3, 21])
    async def test_a_dangling_embedding_row_resolves_no_id(
        self, tmp_path: Path, version: int
    ) -> None:
        path = tmp_path / f"dangling-v{version}.db"
        db = await aiosqlite.connect(str(path))
        db.row_factory = aiosqlite.Row
        try:
            await _bootstrap_core_at_version(db, version)
            await _seed_legacy_rows(db)  # t-1 owns (0.1, 0.2, 0.3) at rowid 1; t-2 owns nothing
            await db.execute(
                "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, "
                "dimension, vector_blob, created_at) VALUES ('emb-2', 'THOUGHT', 't-2', 'probe', "
                "3, ?, '2026-01-01T00:00:00+00:00')",
                (struct.pack("3f", 0.1, 0.2, 0.31),),
            )
            assert await load_sqlite_vec(db)
            await db.execute(
                "CREATE VIRTUAL TABLE embedding_vec USING vec0(embedding float[3] "
                "distance_metric=cosine)"
            )
            await db.execute(
                "INSERT INTO embedding_vec(rowid, embedding) VALUES (1, '[0.1,0.2,0.3]')"
            )
            await db.execute(
                "INSERT INTO embedding_vec(rowid, embedding) VALUES (2, '[0.1,0.2,0.31]')"
            )
            await db.commit()
            backend = SqliteVecSearchBackend(3)
            before = await backend.search(db, [0.1, 0.2, 0.3], top_k=5)
            assert before is not None
            assert sorted(owner for owner, _ in before) == ["t-1", "t-2"]

            # Delete the thought alone, as a delete made without a cascade does: its
            # embedding row and its vector stay, and both still match the query.
            await db.execute("PRAGMA foreign_keys=OFF")
            await db.execute("DELETE FROM thought WHERE thought_id = 't-1'")
            await db.commit()
            cursor = await db.execute("SELECT COUNT(*) FROM embedding WHERE owner_id = 't-1'")
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == 1, "the dangling embedding row must survive"

            results = await backend.search(db, [0.1, 0.2, 0.3], top_k=5)
        finally:
            await db.close()

        assert results is not None
        assert [owner for owner, _ in results] == ["t-2"]
