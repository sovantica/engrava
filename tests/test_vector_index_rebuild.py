"""A read-write sqlite-vec open rebuilds a stale index, in batches, in one transaction.

The ``embedding`` table is the source of truth and the ``embedding_vec`` index mirrors it. A
write made without the sqlite-vec backend leaves the index behind, and a reused rowid then
makes the old vector read as the new thought's. The open repairs the index once, never
publishes a table as current before it is full, and leaves a current index alone.
"""

from __future__ import annotations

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
    DIM,
    MODEL,
    THRESHOLD,
    embedding_rowids,
    generations,
    index_equals_table,
    needs_sqlite_vec,
    open_core,
    store_vectors,
    thought,
    vec_rowids,
    vec_table_exists,
)
from tests.test_migration_upgrade_chains import _bootstrap_core_at_version, _seed_legacy_rows

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

pytestmark = [pytest.mark.integration, needs_sqlite_vec]


async def _numpy_session(path: Path, work: Callable[[SqliteEngravaCore], Awaitable[None]]) -> None:
    """Open the database with the NumPy backend, which never touches the index."""
    store = await open_core(path, backend="numpy")
    try:
        await work(store)
        await store._db.commit()
    finally:
        await store.close()


async def _hits(store: SqliteEngravaCore, vector: list[float]) -> list[str]:
    """Return the ids a search for *vector* finds above the threshold."""
    found = await store.search_similar(vector, top_k=5, threshold=THRESHOLD)
    return [thought_id for thought_id, _ in found]


class TestAReusedRowidNeverServesTheOldVector:
    """A write the index did not see leaves the index behind; the next open repairs it."""

    async def test_a_delete_and_a_create_that_reuse_the_rowid(self, tmp_path: Path) -> None:
        path = tmp_path / "reuse.db"
        first = await open_core(path)
        await store_vectors(first, {"t1": AXIS_X})
        old_rowid = (await embedding_rowids(first._db))[0]
        await first.close()

        async def replace(store: SqliteEngravaCore) -> None:
            await store.delete_thought("t1")
            await store.create_thought(thought("t2"))
            await store.store_embedding("t2", AXIS_Y, model_name=MODEL)

        await _numpy_session(path, replace)

        reopened = await open_core(path)
        try:
            # The fixture reuses the rowid, so a sync that only looks at rowids is fooled.
            assert await embedding_rowids(reopened._db) == [old_rowid]
            assert await _hits(reopened, AXIS_X) == []
            assert await _hits(reopened, AXIS_Y) == ["t2"]
            assert await vec_rowids(reopened._db) == [old_rowid]
            # The open repaired the index itself: the vector at the rowid is the new one.
            assert await index_equals_table(reopened._db)
        finally:
            await reopened.close()

    async def test_a_re_embed_in_place(self, tmp_path: Path) -> None:
        path = tmp_path / "reembed.db"
        first = await open_core(path)
        await store_vectors(first, {"t1": AXIS_X})
        await first.close()

        async def re_embed(store: SqliteEngravaCore) -> None:
            await store.store_embedding("t1", AXIS_Y, model_name=MODEL)

        await _numpy_session(path, re_embed)

        reopened = await open_core(path)
        try:
            assert await _hits(reopened, AXIS_X) == []
            assert await _hits(reopened, AXIS_Y) == ["t1"]
            assert await index_equals_table(reopened._db)
        finally:
            await reopened.close()

    async def test_a_write_from_outside_engrava(self, tmp_path: Path) -> None:
        """SQL that bypasses the library moves the change count as well."""
        path = tmp_path / "raw.db"
        first = await open_core(path)
        await store_vectors(first, {"t1": AXIS_X, "t2": AXIS_Y})
        await first.close()

        raw = await aiosqlite.connect(str(path))
        await raw.execute("PRAGMA foreign_keys=ON")
        await raw.execute(
            "UPDATE embedding SET vector_blob = ? WHERE owner_id = 't1'",
            (b"\x00\x00\x00\x00\x00\x00\x80\x3f\x00\x00\x00\x00",),  # AXIS_Y as float32
        )
        await raw.commit()
        await raw.close()

        reopened = await open_core(path)
        try:
            assert sorted(await _hits(reopened, AXIS_Y)) == ["t1", "t2"]
            assert await _hits(reopened, AXIS_X) == []
            assert await index_equals_table(reopened._db)
        finally:
            await reopened.close()


class TestAnOpenLeavesNoTransactionOpen:
    """An idle connection must not hold the write lock the next opener needs."""

    async def test_after_a_rebuild_and_after_a_current_open(self, tmp_path: Path) -> None:
        path = tmp_path / "idle.db"
        first = await open_core(path, backend="numpy")
        await store_vectors(first, {"t1": AXIS_X})
        await first.close()

        rebuilt = await open_core(path)
        try:
            assert not rebuilt._db.in_transaction
            current = await open_core(path)
            try:
                assert not current._db.in_transaction
            finally:
                await current.close()
        finally:
            await rebuilt.close()


class TestTheRebuildLeavesTheIndexAndTheCountsAgreeing:
    async def test_a_stale_index_is_rebuilt_once(self, tmp_path: Path) -> None:
        path = tmp_path / "stale.db"
        first = await open_core(path)
        await store_vectors(first, {"t1": AXIS_X, "t2": AXIS_Y})
        await first.close()

        async def change(store: SqliteEngravaCore) -> None:
            await store.create_thought(thought("t3"))
            await store.store_embedding("t3", AXIS_Z, model_name=MODEL)
            await store.store_embedding("t1", AXIS_Z, model_name=MODEL)  # in place

        await _numpy_session(path, change)

        second = await open_core(path)
        try:
            changes, mirrored = await generations(second._db)
            assert changes is not None
            assert changes == mirrored
            assert await vec_rowids(second._db) == await embedding_rowids(second._db)
            assert sorted(await _hits(second, AXIS_Z)) == ["t1", "t3"]
            assert await _hits(second, AXIS_X) == []
        finally:
            await second.close()

        # The next open finds the index current under its write lock and does not rebuild it:
        # it never empties the index (a whole-table DELETE) and fills nothing.
        statements: list[str] = []
        third = await open_core(path, trace=statements)
        try:
            assert "DELETE FROM embedding_vec" not in statements
            assert not [text for text in statements if text.startswith("INSERT INTO embedding_vec")]
            assert await generations(third._db) == (changes, mirrored)
        finally:
            await third.close()

    async def test_a_session_wholly_on_sqlite_vec_keeps_the_index_current(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "level.db"
        first = await open_core(path)
        await store_vectors(first, {"t1": AXIS_X, "t2": AXIS_Y})
        await first.store_embedding("t1", AXIS_Z, model_name=MODEL)
        await first.delete_thought("t2")
        changes, mirrored = await generations(first._db)
        assert changes is not None
        assert changes == mirrored
        await first.close()

        statements: list[str] = []
        second = await open_core(path, trace=statements)
        try:
            assert "DELETE FROM embedding_vec" not in statements
            assert await generations(second._db) == (changes, mirrored)
        finally:
            await second.close()

    async def test_the_rebuild_is_batched_and_commits_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "batches.db"
        first = await open_core(path, backend="numpy")
        await store_vectors(first, {f"t{index}": AXIS_X for index in range(5)})
        await first.close()
        monkeypatch.setattr(vector_sqlite_vec, "_SYNC_BATCH_SIZE", 2)
        real_executemany = aiosqlite.Connection.executemany
        batch_sizes: list[int] = []

        async def counting(
            self: aiosqlite.Connection, sql: str, parameters: list[tuple[object, ...]]
        ) -> object:
            if "INSERT INTO embedding_vec" in sql:
                batch_sizes.append(len(parameters))
            return await real_executemany(self, sql, parameters)

        monkeypatch.setattr(aiosqlite.Connection, "executemany", counting)

        statements: list[str] = []
        rebuilt = await open_core(path, trace=statements)
        try:
            assert await vec_rowids(rebuilt._db) == await embedding_rowids(rebuilt._db)
            changes, mirrored = await generations(rebuilt._db)
            assert changes == mirrored
        finally:
            await rebuilt.close()

        assert batch_sizes == [2, 2, 1]
        # The whole rebuild, the new counts included, sits between one BEGIN and one COMMIT.
        assert statements.count("COMMIT") == 1
        begin = statements.index("BEGIN IMMEDIATE")
        commit = statements.index("COMMIT")
        in_transaction = statements[begin:commit]
        assert "DELETE FROM embedding_vec" in in_transaction
        assert len([s for s in in_transaction if s.startswith("INSERT INTO embedding_vec")]) == 5
        assert any("SET value = (SELECT value FROM _metadata" in s for s in in_transaction)

    async def test_a_failure_part_way_rolls_back_and_the_next_open_retries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "fails.db"
        first = await open_core(path)
        await store_vectors(first, {f"t{index}": AXIS_X for index in range(5)})
        await first.close()

        async def add(store: SqliteEngravaCore) -> None:
            await store.create_thought(thought("late"))
            await store.store_embedding("late", AXIS_Y, model_name=MODEL)

        await _numpy_session(path, add)
        check = await aiosqlite.connect(str(path))
        before = await generations(check)
        await check.close()
        monkeypatch.setattr(vector_sqlite_vec, "_SYNC_BATCH_SIZE", 2)
        real_executemany = aiosqlite.Connection.executemany
        batches = 0

        async def failing(self: aiosqlite.Connection, *args: object, **kwargs: object) -> object:
            nonlocal batches
            batches += 1
            if batches == 2:
                msg = "disk full"
                raise aiosqlite.OperationalError(msg)
            return await real_executemany(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(aiosqlite.Connection, "executemany", failing)
        # The connection is kept, to see what the failed open left on it.
        db = await aiosqlite.connect(str(path))
        db.row_factory = aiosqlite.Row
        try:
            failed = SqliteEngravaCore(db)
            await failed.ensure_schema()
            with pytest.raises(aiosqlite.OperationalError, match="disk full"):
                await failed._configure_vector_backend(
                    backend_name="sqlite-vec", embedding_dimension=3
                )
            monkeypatch.setattr(aiosqlite.Connection, "executemany", real_executemany)

            assert not db.in_transaction  # rolled back, not left holding the write lock
            assert await generations(db) == before  # nothing the failed run did survived
        finally:
            await db.close()

        retried = await open_core(path)
        try:
            changes, mirrored = await generations(retried._db)
            assert changes == mirrored
            assert await vec_rowids(retried._db) == await embedding_rowids(retried._db)
            assert await _hits(retried, AXIS_Y) == ["late"]
        finally:
            await retried.close()

    async def test_a_rebuild_drops_a_vector_whose_thought_is_gone(self, tmp_path: Path) -> None:
        """A dangling ``embedding`` row (a delete made without a cascade) is not indexed."""
        path = tmp_path / "dangling.db"
        first = await open_core(path)
        await store_vectors(first, {"t1": AXIS_X, "t2": AXIS_Y})
        await first._db.execute("PRAGMA foreign_keys=OFF")
        await first._db.execute("DELETE FROM thought WHERE thought_id = 't2'")
        await first._db.commit()
        await first.close()

        reopened = await open_core(path)
        try:
            assert await _hits(reopened, AXIS_Y) == []
            assert len(await vec_rowids(reopened._db)) == 1
        finally:
            await reopened.close()


class _Boundary:
    """Run a probe on a second connection at the points a creator is paused."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.views: list[tuple[str, bool, bool]] = []
        self.searches: list[tuple[str, list[str]]] = []

    async def probe(self, where: str) -> None:
        """Look at the file from another connection and note what a reader would conclude."""
        reader = await aiosqlite.connect(str(self.path))
        reader.row_factory = aiosqlite.Row
        try:
            assert await load_sqlite_vec(reader)
            exists = await vec_table_exists(reader)
            changes, mirrored = await generations(reader)
            current = exists and changes is not None and changes == mirrored
            full = False
            if exists:
                full = await vec_rowids(reader) == await embedding_rowids(reader)
            self.views.append((where, current, full))
            # What a search on this connection answers: the index only while it is current.
            viewer = SqliteEngravaCore(reader)
            viewer._vector_backend = SqliteVecSearchBackend(DIM, tracked=True)
            found = await viewer.search_similar(AXIS_X, top_k=5, threshold=THRESHOLD)
            self.searches.append((where, [thought_id for thought_id, _ in found]))
        finally:
            await reader.close()


class TestNoPrematurePublication:
    """A reader never finds the table current before it holds every vector."""

    @staticmethod
    async def _creator(path: Path, boundary: _Boundary, *, pause_in_rebuild: bool) -> None:
        db = await aiosqlite.connect(str(path))
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA foreign_keys=ON")
        store = SqliteEngravaCore(db)
        store._owns_connection = True
        await store.ensure_schema()
        real_commit = db.commit
        real_executemany = db.executemany

        async def commit() -> None:
            await boundary.probe("before-commit")
            await real_commit()
            await boundary.probe("after-commit")

        async def executemany(*args: object, **kwargs: object) -> object:
            result = await real_executemany(*args, **kwargs)  # type: ignore[arg-type]
            if pause_in_rebuild:
                await boundary.probe("mid-rebuild")
            return result

        db.commit = commit  # type: ignore[method-assign]
        db.executemany = executemany  # type: ignore[method-assign]
        try:
            await store._configure_vector_backend(backend_name="sqlite-vec", embedding_dimension=3)
        finally:
            db.commit = real_commit  # type: ignore[method-assign]
            db.executemany = real_executemany  # type: ignore[method-assign]
            await store.close()

    @pytest.mark.parametrize("pause_in_rebuild", [False, True], ids=["at-commit", "mid-rebuild"])
    async def test_the_table_is_never_current_before_it_is_full(
        self, tmp_path: Path, pause_in_rebuild: bool
    ) -> None:
        path = tmp_path / "publish.db"
        first = await open_core(path, backend="numpy")
        await store_vectors(first, {"t1": AXIS_X, "t2": AXIS_Y, "t3": AXIS_Z})
        await first._db.execute("PRAGMA journal_mode=WAL")
        # The round-one failure state: the counts agree and the table is missing.
        await first._db.execute(
            "UPDATE _metadata SET value = (SELECT value FROM _metadata "
            "WHERE key = 'embedding_generation') WHERE key = 'vector_index_generation'"
        )
        await first._db.commit()
        assert not await vec_table_exists(first._db)
        changes, mirrored = await generations(first._db)
        assert changes == mirrored
        await first.close()

        boundary = _Boundary(path)
        await self._creator(path, boundary, pause_in_rebuild=pause_in_rebuild)

        assert boundary.views, "the creator never reached a commit"
        for where, current, full in boundary.views:
            assert full or not current, f"{where}: a current index that is not full"
        points = {where for where, _, _ in boundary.views}
        assert {"before-commit", "after-commit"} <= points
        if pause_in_rebuild:
            assert "mid-rebuild" in points
        # Wherever the creator is stopped, a search on another connection is right.
        assert [ids for _, ids in boundary.searches] == [["t1"]] * len(boundary.searches)
        # The last view is of the finished rebuild.
        assert boundary.views[-1][1:] == (True, True)


class TestADatabaseMigratedFromTheOldHeadRebuildsOnce:
    """A core-21 database with an index is migrated to core-22 and rebuilt by its first open."""

    async def test_the_first_read_write_open_rebuilds_and_the_next_does_not(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "old-head.db"
        legacy = await aiosqlite.connect(str(path))
        legacy.row_factory = aiosqlite.Row
        await _bootstrap_core_at_version(legacy, 21)
        await _seed_legacy_rows(legacy)  # thought t-1 owns a vector at (0.1, 0.2, 0.3)
        assert await load_sqlite_vec(legacy)
        # An index written by an older build: a vector at the carrier's rowid that is not the
        # carrier's own, which the old sync, comparing rowids only, would have kept.
        await legacy.execute(
            "CREATE VIRTUAL TABLE embedding_vec USING vec0(embedding float[3] "
            "distance_metric=cosine)"
        )
        await legacy.execute("INSERT INTO embedding_vec(rowid, embedding) VALUES (1, '[1,0,0]')")
        await legacy.commit()
        await legacy.close()

        statements: list[str] = []
        first = await open_core(path, trace=statements)
        try:
            assert "DELETE FROM embedding_vec" in statements
            assert await generations(first._db) == (0, 0)
            assert await _hits(first, [0.1, 0.2, 0.3]) == ["t-1"]
            assert await _hits(first, AXIS_X) == []
        finally:
            await first.close()

        statements.clear()
        second = await open_core(path, trace=statements)
        try:
            assert "DELETE FROM embedding_vec" not in statements
            assert await generations(second._db) == (0, 0)
        finally:
            await second.close()
