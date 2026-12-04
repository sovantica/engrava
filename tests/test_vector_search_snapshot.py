"""Every sqlite-vec search decides and reads in one statement, in one operation.

A search must serve vectors only while the index is current, and must resolve each nearest
rowid to the owner its distance belongs to. Reading the counts, the nearest rowids and their
owners in separate statements lets a write land between them; these tests put a write exactly
there (barrier-controlled, from another connection and from another task on the same one) and
pin the shape of the statement and of the worker operation that runs it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, NamedTuple

import aiosqlite
import pytest

from engrava.infrastructure.sqlite.vector_sqlite_vec import load_sqlite_vec
from tests._async_support import gather_structured
from tests._vector_index_support import (
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    MODEL,
    THRESHOLD,
    embedding_rowids,
    needs_sqlite_vec,
    open_core,
    store_vectors,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

pytestmark = [pytest.mark.integration, needs_sqlite_vec]

#: aiosqlite's worker-thread queue: runs ``function(*args)`` on the connection's thread.
_Execute = Callable[..., Awaitable[object]]

#: Three vectors near the x axis: a search for the x axis finds all three.
NEAR_X = {"old-a": [1.0, 0.0, 0.0], "old-b": [0.9, 0.1, 0.0], "old-c": [0.8, 0.2, 0.0]}
#: The vectors that replace them: orthogonal to the x axis.
REPLACEMENTS = {"new-a": [0.0, 1.0, 0.0], "new-b": [0.0, 0.9, 0.1], "new-c": [0.0, 0.8, 0.2]}


def _is_search(sql: object) -> bool:
    """Whether *sql* is the statement of a sqlite-vec nearest-neighbour search."""
    return isinstance(sql, str) and "embedding_vec" in sql and "MATCH" in sql


async def _replace_carriers(store: SqliteEngravaCore) -> None:
    """Delete the three ``o`` thoughts and store three new ones under the freed rowids."""
    before = await embedding_rowids(store._db)
    for thought_id in NEAR_X:
        await store.delete_thought(thought_id)
    for thought_id, vector in REPLACEMENTS.items():
        await store.create_thought(thought(thought_id))
        await store.store_embedding(thought_id, vector, model_name=MODEL)
    assert await embedding_rowids(store._db) == before, "the fixture must reuse the rowids"


class _Barrier:
    """Pause a connection right after the worker operation that runs the search."""

    def __init__(self, db: aiosqlite.Connection, action: Callable[[], Awaitable[None]]) -> None:
        self._db = db
        self._action = action
        self._real_execute: _Execute = db._execute
        self.fired = False
        db._execute = self._hooked  # type: ignore[method-assign]

    async def _hooked(self, function: object, *args: object, **kwargs: object) -> object:
        result = await self._real_execute(function, *args, **kwargs)
        if not self.fired and any(_is_search(arg) for arg in args):
            self.fired = True
            await self._action()
        return result

    def lift(self) -> None:
        self._db._execute = self._real_execute  # type: ignore[method-assign]


class _Pair(NamedTuple):
    reader: SqliteEngravaCore
    writer: SqliteEngravaCore
    path: Path


@pytest.fixture
async def pair(tmp_path: Path) -> AsyncIterator[_Pair]:
    """Two sqlite-vec stores on one file in WAL mode: a reader and a fully mirrored writer."""
    path = tmp_path / "pair.db"
    seed = await open_core(path)
    try:
        await seed._db.commit()  # the journal mode cannot change inside a transaction
        await seed._db.execute("PRAGMA journal_mode=WAL")
        await store_vectors(seed, NEAR_X)
    finally:
        await seed.close()
    # An untracked open can leave the write lock of an idle connection held; end any
    # transaction at once so that the next connection can write whichever way the stores
    # were opened.
    reader = await open_core(path)
    try:
        await reader._db.commit()
        writer = await open_core(path)
    except BaseException:
        await reader.close()
        raise
    await writer._db.commit()
    try:
        yield _Pair(reader, writer, path)
    finally:
        await reader.close()
        await writer.close()


class TestAWriterBetweenTheStepsOfASearch:
    async def test_a_mirrored_writer_never_gives_an_old_distance_a_new_owner(
        self, pair: _Pair
    ) -> None:
        reader, writer, _ = pair
        assert reader._vector_backend is not None
        barrier = _Barrier(reader._db, lambda: _replace_carriers(writer))

        results = await reader._vector_backend.search(reader._db, AXIS_X, top_k=5)
        barrier.lift()

        assert barrier.fired
        assert results is not None
        assert {owner for owner, _ in results} <= set(NEAR_X), results
        assert not {owner for owner, _ in results} & set(REPLACEMENTS)

    async def test_the_store_search_returns_the_old_owners_or_nothing(self, pair: _Pair) -> None:
        reader, writer, _ = pair
        barrier = _Barrier(reader._db, lambda: _replace_carriers(writer))

        found = await reader.search_similar(AXIS_X, top_k=5, threshold=THRESHOLD)
        barrier.lift()

        assert barrier.fired
        assert not {owner for owner, _ in found} & set(REPLACEMENTS)

    async def test_an_unmirrored_writer_between_two_searches_is_seen_by_the_second(
        self, pair: _Pair, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reader, _, path = pair
        numpy_searches = 0
        real_numpy = reader._retrieval._search_similar_numpy

        async def counting(*args: object, **kwargs: object) -> object:
            nonlocal numpy_searches
            numpy_searches += 1
            return await real_numpy(*args, **kwargs)

        monkeypatch.setattr(reader._retrieval, "_search_similar_numpy", counting)
        first = await reader.search_similar(AXIS_X, top_k=5, threshold=THRESHOLD)
        assert {owner for owner, _ in first} == set(NEAR_X)
        assert numpy_searches == 0, "a current index is searched through sqlite-vec"

        # A writer on the NumPy backend replaces the thoughts under the same rowids.
        unmirrored = await open_core(path, backend="numpy")
        try:
            await _replace_carriers(unmirrored)
            await unmirrored._db.commit()
        finally:
            await unmirrored.close()

        old = await reader.search_similar(AXIS_X, top_k=5, threshold=THRESHOLD)
        new = await reader.search_similar(AXIS_Y, top_k=5, threshold=THRESHOLD)

        assert numpy_searches == 2
        assert old == []
        assert {owner for owner, _ in new} == set(REPLACEMENTS)


class TestTheShapeOfTheSearch:
    async def test_one_statement_reads_the_counts_and_the_index(self, pair: _Pair) -> None:
        reader, _, _ = pair
        statements: list[str] = []
        await reader._db.set_trace_callback(statements.append)
        try:
            await reader.search_similar(AXIS_X, top_k=3, threshold=THRESHOLD)
        finally:
            await reader._db.set_trace_callback(None)

        # The engine's own statements are the ones not nested in a virtual table.
        top_level = [s for s in statements if not s.startswith("--")]
        reading_index = [s for s in top_level if "embedding_vec" in s]
        reading_counts = [s for s in top_level if "_metadata" in s]
        assert len(reading_index) == 1
        assert reading_counts == reading_index, "the counts are read by the same statement"
        assert "MATCH" in reading_index[0]
        assert top_level.index(reading_index[0]) == min(
            i for i, s in enumerate(top_level) if "embedding" in s
        ), "nothing reads the embedding table before the search statement"

    async def test_the_statement_runs_in_one_worker_operation(self, pair: _Pair) -> None:
        reader, _, _ = pair
        assert reader._vector_backend is not None
        operations: list[tuple[str, tuple[object, ...]]] = []
        real_execute: _Execute = reader._db._execute

        async def spy(function: object, *args: object, **kwargs: object) -> object:
            operations.append((getattr(function, "__name__", repr(function)), args))
            return await real_execute(function, *args, **kwargs)

        reader._db._execute = spy  # type: ignore[method-assign]
        try:
            results = await reader._vector_backend.search(reader._db, AXIS_X, top_k=3)
        finally:
            reader._db._execute = real_execute  # type: ignore[method-assign]

        assert results
        # Executing the statement and consuming all of its rows is one queued operation:
        # no separate execute, fetch or transaction control for it.
        assert len(operations) == 1, [name for name, _ in operations]
        assert _is_search(operations[0][1][0])


class TestTwoTasksOnOneConnection:
    async def test_a_write_in_another_task_between_the_steps_changes_no_owner(
        self, tmp_path: Path
    ) -> None:
        store = await open_core(tmp_path / "one.db")
        try:
            await store_vectors(store, NEAR_X)
            assert store._vector_backend is not None
            backend = store._vector_backend
            gate = asyncio.Event()
            release = asyncio.Event()
            real_execute: _Execute = store._db._execute

            async def paused(function: object, *args: object, **kwargs: object) -> object:
                result = await real_execute(function, *args, **kwargs)
                if not gate.is_set() and any(_is_search(arg) for arg in args):
                    gate.set()
                    await release.wait()
                return result

            store._db._execute = paused  # type: ignore[method-assign]
            search = asyncio.create_task(backend.search(store._db, AXIS_X, top_k=5))
            await gate.wait()
            # The search sits at the worker boundary; a mirrored write in another task
            # replaces every carrier, freeing and reusing the rowids.
            await _replace_carriers(store)
            release.set()
            results = await search
            store._db._execute = real_execute  # type: ignore[method-assign]

            assert results is not None
            assert not {owner for owner, _ in results} & set(REPLACEMENTS), results
            assert not store._db.in_transaction
        finally:
            await store.close()

    async def test_overlapping_searches_leave_no_transaction_open(self, tmp_path: Path) -> None:
        store = await open_core(tmp_path / "overlap.db")
        try:
            await store_vectors(store, {**NEAR_X, "z": AXIS_Z})
            assert store._vector_backend is not None
            backend = store._vector_backend

            batches = await gather_structured(
                *(backend.search(store._db, AXIS_X, top_k=5) for _ in range(8)),
                *(backend.search(store._db, AXIS_Z, top_k=5) for _ in range(8)),
            )

            assert all(batch for batch in batches)
            assert not store._db.in_transaction
        finally:
            await store.close()


class TestEveryOtherStoreKeepsSearching:
    async def test_the_search_that_sees_a_missing_table_falls_back_to_numpy(
        self, tmp_path: Path
    ) -> None:
        """An index dropped under a running reader is not an error: NumPy answers."""
        path = tmp_path / "dropped.db"
        reader = await open_core(path)
        try:
            await store_vectors(reader, NEAR_X)
            other = await aiosqlite.connect(str(path))
            await other.execute("PRAGMA journal_mode=WAL")
            assert await load_sqlite_vec(other)
            await other.execute("DROP TABLE embedding_vec")
            await other.commit()
            await other.close()

            found = await reader.search_similar(AXIS_X, top_k=5, threshold=THRESHOLD)

            assert {owner for owner, _ in found} == set(NEAR_X)
        finally:
            await reader.close()
