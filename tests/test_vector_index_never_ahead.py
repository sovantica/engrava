"""The mirrored count never runs ahead of the change count, so it never vouches for a wrong index.

``vector_index_generation`` is set only from ``embedding_generation`` itself, at the end of a
write unit that mirrored changes, and only when the index was current when the unit began and
the table took exactly the changes the unit mirrored. A trigger of the caller's can veto or add
changes, so these tests make it do both and check that the index never reads as current
unless it is.
"""

from __future__ import annotations

import asyncio
import struct
from typing import TYPE_CHECKING

import pytest

from engrava.config import HygienePolicyConfig
from engrava.domain.enums import LifecycleStatus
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
    store_vectors,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

pytestmark = [pytest.mark.integration, needs_sqlite_vec]

_RECURSIVE = pytest.mark.parametrize(
    "recursive", [False, True], ids=["recursive-off", "recursive-on"]
)
_PAST = "2020-01-01T00:00:00+00:00"


async def _ids(store: SqliteEngravaCore, vector: list[float]) -> list[str]:
    found = await store.search_similar(vector, top_k=5, threshold=THRESHOLD)
    return [thought_id for thought_id, _ in found]


async def _exact(path: Path, vector: list[float]) -> list[str]:
    """What the NumPy backend answers, from the table alone."""
    store = await open_core(path, backend="numpy")
    try:
        return await _ids(store, vector)
    finally:
        await store.close()


async def _blob_of(store: SqliteEngravaCore, thought_id: str) -> bytes:
    cursor = await store._db.execute(
        "SELECT vector_blob FROM embedding WHERE owner_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return bytes(row[0])


@_RECURSIVE
class TestAVetoedReEmbed:
    async def test_the_index_is_never_vouched_for_while_it_is_wrong(
        self, tmp_path: Path, recursive: bool
    ) -> None:
        path = tmp_path / "veto.db"
        store = await open_core(path)
        try:
            await store._db.execute(f"PRAGMA recursive_triggers={'ON' if recursive else 'OFF'}")
            await store_vectors(store, {"t1": AXIS_X, "t2": AXIS_Z})
            assert await generations(store._db) == (2, 2)
            x_blob = await _blob_of(store, "t1")
            await store._db.execute(
                "CREATE TRIGGER veto_t1 BEFORE UPDATE ON embedding WHEN OLD.owner_id = 't1' "
                "BEGIN SELECT RAISE(IGNORE); END"
            )
            await store._db.commit()

            # The re-embed of t1 is vetoed: its row keeps the old vector and the call returns.
            # The index took nothing. Whether the attempt was counted depends on which of
            # the two triggers on the row SQLite runs first, so the store may read as current
            # or not; if it does read as current, the index must still mirror the table.
            await store.store_embedding("t1", AXIS_Y, model_name=MODEL)

            assert await _blob_of(store, "t1") == x_blob
            changes, mirrored = await generations(store._db)
            assert changes is not None
            assert mirrored is not None
            assert mirrored <= changes
            assert await index_equals_table(store._db)
            assert await _ids(store, AXIS_X) == await _exact(path, AXIS_X) == ["t1"]
            assert await _ids(store, AXIS_Y) == await _exact(path, AXIS_Y) == []

            # A write from outside no-ops t2: the change count moves, nothing mirrored it,
            # and the store must not read as current whichever way the veto was counted.
            await store._db.execute(
                "UPDATE embedding SET model_name = model_name WHERE owner_id = 't2'"
            )
            await store._db.commit()

            changes, mirrored = await generations(store._db)
            assert changes is not None
            assert mirrored is not None
            assert mirrored <= changes
            assert mirrored != changes
            assert await _ids(store, AXIS_X) == await _exact(path, AXIS_X) == ["t1"]
            assert await _ids(store, AXIS_Y) == await _exact(path, AXIS_Y) == []
            assert await _ids(store, AXIS_Z) == ["t2"]
        finally:
            await store.close()

        reopened = await open_core(path)
        try:
            changes, mirrored = await generations(reopened._db)
            assert changes == mirrored
            assert await index_equals_table(reopened._db)
            assert await _ids(reopened, AXIS_X) == ["t1"]
            assert await _ids(reopened, AXIS_Y) == []
        finally:
            await reopened.close()


@_RECURSIVE
class TestAVetoedWriteWhoseTriggerAddsAnEvent:
    """The trigger's own event must not stand in for the change the veto refused."""

    async def test_the_store_does_not_read_as_current(
        self, tmp_path: Path, recursive: bool
    ) -> None:
        path = tmp_path / "compensated.db"
        store = await open_core(path)
        try:
            await store._db.execute(f"PRAGMA recursive_triggers={'ON' if recursive else 'OFF'}")
            await store_vectors(store, {"t1": AXIS_X, "t2": AXIS_Z})
            assert await generations(store._db) == (2, 2)
            x_blob = await _blob_of(store, "t1")
            await store._db.execute(
                "CREATE TRIGGER compensate BEFORE UPDATE ON embedding WHEN OLD.owner_id = 't1' "
                "BEGIN UPDATE embedding SET model_name = model_name WHERE owner_id = 't2'; "
                "SELECT RAISE(IGNORE); END"
            )
            await store._db.commit()

            await store.store_embedding("t1", AXIS_Y, model_name=MODEL)

            # The write was vetoed: the table keeps X, the index took nothing, and the one
            # event the trigger made is not a mirrored change, so the counts stay apart.
            assert await _blob_of(store, "t1") == x_blob
            changes, mirrored = await generations(store._db)
            assert changes is not None
            assert changes >= 3  # t2's event, and the attempt on t1 if it was counted
            assert mirrored == 2
            assert await index_equals_table(store._db)
            assert await _ids(store, AXIS_X) == await _exact(path, AXIS_X) == ["t1"]
            assert await _ids(store, AXIS_Y) == await _exact(path, AXIS_Y) == []
        finally:
            await store.close()

        reopened = await open_core(path)
        try:
            changes, mirrored = await generations(reopened._db)
            assert changes == mirrored
            assert await index_equals_table(reopened._db)
            assert await _ids(reopened, AXIS_X) == ["t1"]
            assert await _ids(reopened, AXIS_Y) == []
        finally:
            await reopened.close()


class _Observer:
    """Pauses a re-embed at the points between its writes and runs a search from another task."""

    def __init__(self, store: SqliteEngravaCore) -> None:
        self.store = store
        self.observations: list[tuple[str, int | None, int | None, list[str], list[str]]] = []
        real_execute = store._db.execute
        backend = store._vector_backend
        assert backend is not None
        real_upsert = backend.upsert_embedding

        async def execute(sql: str, *args: object, **kwargs: object) -> object:
            result = await real_execute(sql, *args, **kwargs)  # type: ignore[arg-type]
            if isinstance(sql, str) and sql.startswith("UPDATE embedding SET owner_type"):
                await self._probe("after the table write")
            return result

        async def upsert(*args: object, **kwargs: object) -> None:
            await real_upsert(*args, **kwargs)  # type: ignore[arg-type]
            await self._probe("after the vector write")

        store._db.execute = execute  # type: ignore[method-assign,assignment]
        backend.upsert_embedding = upsert  # type: ignore[method-assign,assignment]
        self._undo = (real_execute, real_upsert)

    async def _probe(self, where: str) -> None:
        async def look() -> tuple[int | None, int | None, list[str], list[str]]:
            changes, mirrored = await generations(self.store._db)
            return (
                changes,
                mirrored,
                await _ids(self.store, AXIS_X),
                await _ids(self.store, AXIS_Y),
            )

        changes, mirrored, x_hits, y_hits = await asyncio.create_task(look())
        self.observations.append((where, changes, mirrored, x_hits, y_hits))

    def release(self) -> None:
        backend = self.store._vector_backend
        assert backend is not None
        self.store._db.execute = self._undo[0]  # type: ignore[method-assign]
        backend.upsert_embedding = self._undo[1]  # type: ignore[method-assign]


@_RECURSIVE
class TestASearchWhileAReEmbedIsInFlight:
    """A second task on the same connection never sees an index that disagrees with the table."""

    async def _seeded(self, tmp_path: Path, recursive: bool, *, veto: bool) -> SqliteEngravaCore:
        store = await open_core(tmp_path / "inflight.db")
        await store._db.execute(f"PRAGMA recursive_triggers={'ON' if recursive else 'OFF'}")
        await store_vectors(store, {"t1": AXIS_X, "t2": AXIS_Z})
        if veto:
            await store._db.execute(
                "CREATE TRIGGER veto_t1 BEFORE UPDATE ON embedding WHEN OLD.owner_id = 't1' "
                "BEGIN SELECT RAISE(IGNORE); END"
            )
            await store._db.commit()
        return store

    async def test_a_pure_veto_never_shows_the_refused_vector(
        self, tmp_path: Path, recursive: bool
    ) -> None:
        store = await self._seeded(tmp_path, recursive, veto=True)
        try:
            observer = _Observer(store)
            await store.store_embedding("t1", AXIS_Y, model_name=MODEL)
            observer.release()

            assert observer.observations, "the pause point was never reached"
            for where, _, _, x_hits, y_hits in observer.observations:
                assert x_hits == ["t1"], where
                assert y_hits == [], where
        finally:
            await store.close()

    async def test_a_normal_re_embed_reads_as_not_current_until_it_settles(
        self, tmp_path: Path, recursive: bool
    ) -> None:
        store = await self._seeded(tmp_path, recursive, veto=False)
        try:
            observer = _Observer(store)
            await store.store_embedding("t1", AXIS_Y, model_name=MODEL)
            observer.release()

            assert [where for where, *_ in observer.observations] == [
                "after the table write",
                "after the vector write",
            ]
            for where, changes, mirrored, x_hits, y_hits in observer.observations:
                assert changes == 3, where
                assert mirrored == 2, where  # behind: the search answers through NumPy
                assert x_hits == [], where
                assert y_hits == ["t1"], where
            assert await generations(store._db) == (3, 3)  # settled once the write is whole
            assert await index_equals_table(store._db)
        finally:
            await store.close()


class TestTheWindowSettlesFromTheChangeCount:
    """The three outcomes of closing a mirror window, driven through the backend directly."""

    @staticmethod
    async def _run(
        store: SqliteEngravaCore, *, table_changes: int, mirrored: int, level: bool = True
    ) -> tuple[int | None, int | None, int | None]:
        """Open a window, make the changes, close it; return E before, E after and V after."""
        db = store._db
        backend = store._vector_backend
        assert backend is not None
        if level:
            await db.execute(
                "UPDATE _metadata SET value = (SELECT value FROM _metadata "
                "WHERE key = 'embedding_generation') WHERE key = 'vector_index_generation'"
            )
        else:
            await db.execute(
                "UPDATE _metadata SET value = '-1' WHERE key = 'vector_index_generation'"
            )
        await db.commit()
        before, _ = await generations(db)
        await db.execute("BEGIN IMMEDIATE")
        async with backend.mirror_window(db):
            for _ in range(table_changes):
                await db.execute("UPDATE embedding SET model_name = model_name WHERE rowid = 1")
            for _ in range(mirrored):
                await backend.upsert_embedding(db, rowid=1, vector=AXIS_X)
        await db.commit()
        changes, mirrored_after = await generations(db)
        return before, changes, mirrored_after

    async def test_every_outcome(self, tmp_path: Path) -> None:
        store = await open_core(tmp_path / "window.db")
        try:
            await store_vectors(store, {"t1": AXIS_X})

            # The table took exactly what was mirrored: level.
            before, changes, mirrored = await self._run(store, table_changes=1, mirrored=1)
            assert before is not None
            assert (changes, mirrored) == (before + 1, before + 1)

            # The table took more (another change mixed in): the mirrored count stays behind.
            before, changes, mirrored = await self._run(store, table_changes=2, mirrored=1)
            assert before is not None
            assert (changes, mirrored) == (before + 2, before)

            # The index changed and the table did not: nothing may read it as current.
            before, changes, mirrored = await self._run(store, table_changes=0, mirrored=1)
            assert before is not None
            assert (changes, mirrored) == (before, -1)

            # The index was already behind: a mirrored write does not bring it level.
            before, changes, mirrored = await self._run(
                store, table_changes=1, mirrored=1, level=False
            )
            assert before is not None
            assert (changes, mirrored) == (before + 1, -1)
        finally:
            await store.close()

    async def test_an_exception_leaves_the_counts_alone(self, tmp_path: Path) -> None:
        store = await open_core(tmp_path / "window-error.db")
        try:
            await store_vectors(store, {"t1": AXIS_X})
            backend = store._vector_backend
            assert backend is not None
            before = await generations(store._db)
            await store._db.execute("BEGIN IMMEDIATE")

            async def unit_that_fails() -> None:
                async with backend.mirror_window(store._db):
                    await store._db.execute("UPDATE embedding SET model_name = model_name")
                    await backend.upsert_embedding(store._db, rowid=1, vector=AXIS_X)
                    msg = "the unit is being undone"
                    raise RuntimeError(msg)

            with pytest.raises(RuntimeError, match="undone"):
                await unit_that_fails()
            changes, mirrored = await generations(store._db)
            assert mirrored == before[1]  # only the trigger's event moved
            assert changes == (before[0] or 0) + 1
            await store._db.rollback()
        finally:
            await store.close()


def _blob_literal(vector: list[float]) -> str:
    """The SQL blob literal of a float32 vector."""
    return "x'" + struct.pack(f"{len(vector)}f", *vector).hex() + "'"


@_RECURSIVE
class TestATriggerThatSwallowsTheCountingTrigger:
    """A trigger of someone else's runs after a change and stops the rest of the row's triggers.

    The change is counted before it is made, so the swallowed trigger cannot leave a change
    uncounted. Both cases must end with a store that reads as not current, answers as NumPy
    does, and is level and right after the next read-write open rebuilds the index.
    """

    @staticmethod
    async def _not_current(path: Path, store: SqliteEngravaCore, probes: list[list[float]]) -> None:
        changes, mirrored = await generations(store._db)
        assert changes is not None
        assert mirrored is not None
        assert mirrored < changes, "the store must not read as current"
        for vector in probes:
            assert await _ids(store, vector) == await _exact(path, vector)

    @staticmethod
    async def _level_after_the_next_open(path: Path, probes: list[list[float]]) -> None:
        reopened = await open_core(path)
        try:
            changes, mirrored = await generations(reopened._db)
            assert changes == mirrored
            assert await index_equals_table(reopened._db)
            for vector in probes:
                assert await _ids(reopened, vector) == await _exact(path, vector)
        finally:
            await reopened.close()

    async def test_a_direct_update_under_a_later_ignoring_trigger(
        self, tmp_path: Path, recursive: bool
    ) -> None:
        path = tmp_path / "swallowed.db"
        probes = [AXIS_X, AXIS_Y]
        store = await open_core(path)
        try:
            await store._db.execute(f"PRAGMA recursive_triggers={'ON' if recursive else 'OFF'}")
            await store_vectors(store, {"t1": AXIS_X})
            assert await generations(store._db) == (1, 1)
            await store._db.execute(
                "CREATE TRIGGER swallow AFTER UPDATE ON embedding BEGIN SELECT RAISE(IGNORE); END"
            )
            await store._db.execute(
                "UPDATE embedding SET vector_blob = ? WHERE owner_id = 't1'",
                (struct.pack("3f", *AXIS_Y),),
            )
            await store._db.commit()

            # The row changed (the trigger ignores only what comes after the update).
            assert await _blob_of(store, "t1") == struct.pack("3f", *AXIS_Y)
            assert await _ids(store, AXIS_Y) == ["t1"]
            assert await _ids(store, AXIS_X) == []
            await self._not_current(path, store, probes)
        finally:
            await store.close()
        await self._level_after_the_next_open(path, probes)

    async def test_a_store_write_that_a_later_trigger_rewrites_and_ignores(
        self, tmp_path: Path, recursive: bool
    ) -> None:
        path = tmp_path / "rewritten.db"
        probes = [AXIS_X, AXIS_Y, AXIS_Z]
        store = await open_core(path)
        try:
            await store._db.execute(f"PRAGMA recursive_triggers={'ON' if recursive else 'OFF'}")
            await store_vectors(store, {"t1": AXIS_X})
            z_literal = _blob_literal(AXIS_Z)
            await store._db.execute(
                "CREATE TRIGGER rewrite_and_ignore AFTER UPDATE ON embedding "  # noqa: S608
                f"WHEN NEW.vector_blob != {z_literal} BEGIN "
                f"UPDATE embedding SET vector_blob = {z_literal} WHERE rowid = NEW.rowid; "
                "SELECT RAISE(IGNORE); END"
            )
            await store._db.commit()

            # The write asks for Y; the trigger leaves Z in the row.
            await store.store_embedding("t1", AXIS_Y, model_name=MODEL)

            assert await _blob_of(store, "t1") == struct.pack("3f", *AXIS_Z)
            assert await _ids(store, AXIS_Z) == ["t1"]
            await self._not_current(path, store, probes)
        finally:
            await store.close()
        await self._level_after_the_next_open(path, probes)


class TestAMirroredWriteDoesNotCertifyAnIndexThatWasBehind:
    async def test_a_stale_index_stays_stale_through_a_mirrored_write(self, tmp_path: Path) -> None:
        path = tmp_path / "behind.db"
        store = await open_core(path)
        try:
            await store_vectors(store, {"t1": AXIS_X})
            # Another connection re-embeds t1 on the NumPy backend: this store's index is behind.
            other = await open_core(path, backend="numpy")
            try:
                await other.store_embedding("t1", AXIS_Y, model_name=MODEL)
                await other._db.commit()
            finally:
                await other.close()

            # A write this store does mirror must not bring the counts level.
            await store.create_thought(thought("t3"))
            await store.store_embedding("t3", AXIS_Z, model_name=MODEL)

            changes, mirrored = await generations(store._db)
            assert changes is not None
            assert mirrored is not None
            assert mirrored < changes
            assert await _ids(store, AXIS_X) == await _exact(path, AXIS_X) == []
            assert await _ids(store, AXIS_Y) == await _exact(path, AXIS_Y) == ["t1"]
            assert await _ids(store, AXIS_Z) == ["t3"]
        finally:
            await store.close()


_POLICY = HygienePolicyConfig(
    enabled=True,
    eviction_threshold=0.0,
    auto_gc_enabled=True,
    gc_min_archive_age_cycles=0,
    gc_restore_window_seconds=0,
)


async def _open_for_paths(path: Path, recursive: bool) -> SqliteEngravaCore:
    store = await open_core(path, ttl_strategy="delete", hygiene_policy=_POLICY)
    await store._db.execute(f"PRAGMA recursive_triggers={'ON' if recursive else 'OFF'}")
    return store


async def _embed(
    store: SqliteEngravaCore, thought_id: str, vector: list[float], embedding_id: str | None = None
) -> None:
    await store.store_embedding(thought_id, vector, model_name=MODEL, embedding_id=embedding_id)


async def _leave_residue(store: SqliteEngravaCore, thought_id: str) -> None:
    """Leave an embedding row and its vector behind a thought that is gone."""
    db = store._db
    await store.create_thought(thought(thought_id))
    await _embed(store, thought_id, AXIS_X)
    await db.commit()
    await db.execute("PRAGMA foreign_keys=OFF")
    await db.execute("DELETE FROM thought WHERE thought_id = ?", (thought_id,))
    await db.commit()
    await db.execute("PRAGMA foreign_keys=ON")


async def _archive_and_collect(store: SqliteEngravaCore) -> None:
    await store.create_thought(thought("old", lifecycle_status=LifecycleStatus.ACTIVE))
    await _embed(store, "old", AXIS_Y)
    await store.update_thought(
        "old", lifecycle_status=LifecycleStatus.ARCHIVED, archived_at_cycle=0
    )
    await store.run_hygiene(current_cycle=1000)


async def _move_a_carrier_away(store: SqliteEngravaCore) -> None:
    db = store._db
    await store.create_thought(thought("mover"))
    await _embed(store, "mover", AXIS_Z, "mover-0")
    await _embed(store, "mover", AXIS_X, "mover-1")
    await db.execute(
        "CREATE TRIGGER move_carrier BEFORE DELETE ON thought WHEN OLD.thought_id = 'mover' "
        "BEGIN UPDATE embedding SET owner_id = 'b' WHERE embedding_id = 'mover-1'; END"
    )
    await db.commit()
    await store.delete_thought("mover")


async def _veto_a_re_embed(store: SqliteEngravaCore) -> None:
    db = store._db
    await store.create_thought(thought("vetoed"))
    await _embed(store, "vetoed", AXIS_Z, "veto-0")
    await db.execute(
        "CREATE TRIGGER veto_re_embed BEFORE UPDATE ON embedding WHEN OLD.embedding_id = 'veto-0' "
        "BEGIN SELECT RAISE(IGNORE); END"
    )
    await db.commit()
    await _embed(store, "vetoed", AXIS_Y, "veto-0")


async def _seed_corpus(store: SqliteEngravaCore) -> None:
    for thought_id in ("a", "b", "c"):
        await store.create_thought(thought(thought_id))
    await _embed(store, "b", AXIS_Z, "b-0")


@_RECURSIVE
class TestTheMirroredCountNeverPassesTheChangeCount:
    """After every operation of the write paths, and the index is right whenever it is level."""

    async def test_paths_that_mirror_everything_keep_the_store_level(
        self, tmp_path: Path, recursive: bool
    ) -> None:
        store = await _open_for_paths(tmp_path / "level.db", recursive)
        db = store._db
        operations: list[tuple[str, Callable[[], Awaitable[object]]]] = [
            ("create a, b, c", lambda: _seed_corpus(store)),
            ("store a", lambda: _embed(store, "a", AXIS_X)),
            ("re-embed a", lambda: _embed(store, "a", AXIS_Y)),
            ("second carrier of a", lambda: _embed(store, "a", AXIS_Z, "a-second")),
            ("store c", lambda: _embed(store, "c", AXIS_Y, "c-0")),
            ("delete c", lambda: store.delete_thought("c")),
            (
                "residue then create",
                lambda: _then(_leave_residue(store, "res"), store.create_thought(thought("res"))),
            ),
            (
                "residue then bulk_store",
                lambda: _then(_leave_residue(store, "bulk"), store.bulk_store([thought("bulk")])),
            ),
            (
                "ttl cleanup",
                lambda: _then(_expired_with_embedding(store, "ttl"), store.cleanup_expired()),
            ),
            ("hygiene gc", lambda: _archive_and_collect(store)),
            ("delete a with two carriers", lambda: store.delete_thought("a")),
        ]
        try:
            for name, operation in operations:
                await operation()
                await db.commit()
                changes, mirrored = await generations(db)
                assert changes is not None, name
                assert mirrored == changes, f"{name}: the store must read as current"
                assert await index_equals_table(db), f"{name}: the index differs from the table"
        finally:
            await store.close()

    @pytest.mark.parametrize(
        "step", [_veto_a_re_embed, _move_a_carrier_away], ids=["vetoed-re-embed", "moved-carrier"]
    )
    async def test_a_trigger_that_interferes_never_leaves_a_wrong_index_level(
        self, tmp_path: Path, recursive: bool, step: Callable[[SqliteEngravaCore], Awaitable[None]]
    ) -> None:
        path = tmp_path / "interfered.db"
        store = await _open_for_paths(path, recursive)
        db = store._db
        try:
            await _seed_corpus(store)
            await db.commit()
            changes_before, mirrored_before = await generations(db)
            assert mirrored_before == changes_before

            await step(store)
            await db.commit()

            for _ in range(2):  # then an unmirrored write
                changes, mirrored = await generations(db)
                assert changes is not None
                assert mirrored is not None
                assert mirrored <= changes
                if mirrored == changes:
                    assert await index_equals_table(db)
                await db.execute(
                    "UPDATE embedding SET model_name = model_name WHERE owner_id = 'b'"
                )
                await db.commit()
        finally:
            await store.close()


async def _all(*awaitables: Awaitable[object]) -> None:
    for awaitable in awaitables:
        await awaitable


async def _then(first: Awaitable[object], second: Awaitable[object]) -> None:
    await first
    await second


async def _expired_with_embedding(store: SqliteEngravaCore, thought_id: str) -> None:
    await store.create_thought(thought(thought_id, expires_at=_PAST))
    await store.store_embedding(thought_id, AXIS_X, model_name=MODEL)
