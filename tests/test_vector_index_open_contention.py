"""Contention on an open never picks a mode that can serve a stale index, and never escapes raw.

A read-write open of a sqlite-vec store does three things that meet a busy database: it reads
whether the database counts index currency, it ends a transaction its caller left open, and it
takes the write lock to make the index current (rebuilding a stale one, or adding the rows a
current one lacks and dropping its orphans). All three wait under the open's budget. A busy
database is never read as "no counters", which would leave the store in the mode that cannot tell
a stale index from a current one for its whole life; a budget that runs out raises
``WriteContentionError`` naming the step, with no transaction left open.

A read-only open has no budget to wait under and writes nothing. It uses NumPy, which is right
whatever the index holds, when the database is busy while it looks for the index, and logs that.

Busy is injected as a ``database is locked`` error with its result code at the statement under
test; where a real lock is cheap (a rollback-journal file, a peer holding a lock or a read
transaction) the same case is run against it.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import open_read_only
from engrava.domain.exceptions import WriteContentionError
from engrava.infrastructure.sqlite import contention
from engrava.infrastructure.sqlite.contention import (
    VECTOR_INDEX_REBUILD_STEP,
    VECTOR_INDEX_SETUP_STEP,
    ContentionBudget,
)
from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend, load_sqlite_vec
from tests._vector_index_support import (
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    DIM,
    MODEL,
    embedding_rowids,
    generations,
    index_equals_table,
    needs_sqlite_vec,
    open_core,
    stale_head,
    store_vectors,
    stored_counters,
    vec_rowids,
)
from tests.test_migration_upgrade_chains import _bootstrap_core_at_version, _seed_legacy_rows
from tests.test_read_only_vector_index import _config, _snapshot

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.integration, needs_sqlite_vec]

CORPUS = {"t1": AXIS_X, "t2": AXIS_Y, "t3": AXIS_Z}

#: The opener's own busy wait, far shorter than the time a peer keeps its lock for.
_BUSY_MS = 50

#: How long a peer keeps its lock: many busy waits, far inside the budget.
_PEER_HOLD_SECONDS = 0.4

#: The budget of an open that is meant to run out of it.
_SPENT_BUDGET_SECONDS = 0.3

#: Bound on every wait the test makes on the code under test.
_BOUND_SECONDS = 60.0

#: The statements of the read that tells whether the database counts index currency.
_CAPABILITY_READ = (
    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = '_metadata'",
    "SELECT COUNT(*) FROM _metadata WHERE key IN",
)

_PRESENCE_READ = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'embedding_vec'"
_GENERATION_READ = "SELECT (SELECT value FROM _metadata WHERE key = ?), (SELECT value FROM _meta"
_REBUILD_DELETE = "DELETE FROM embedding_vec"
_ORPHAN_PRUNE = "DELETE FROM embedding_vec WHERE rowid NOT IN"


def _busy_error() -> sqlite3.OperationalError:
    """Return the error SQLite raises for a database held by another connection."""
    error = sqlite3.OperationalError("database is locked")
    error.sqlite_errorcode = sqlite3.SQLITE_BUSY  # type: ignore[attr-defined]
    return error


def _inject_busy(
    monkeypatch: pytest.MonkeyPatch, *prefixes: str, times: int | None = None
) -> list[str]:
    """Make the statements that start with a prefix fail as busy, the first *times* of them.

    Returns the list the failed statements are appended to; ``times=None`` fails every one.
    """
    fired: list[str] = []
    real = aiosqlite.Connection._execute  # type: ignore[attr-defined]

    async def _execute(
        self: aiosqlite.Connection, fn: object, *args: object, **kwargs: object
    ) -> object:
        statement = args[0].strip() if args and isinstance(args[0], str) else ""
        if statement.startswith(prefixes) and (times is None or len(fired) < times):
            fired.append(statement)
            raise _busy_error()
        return await real(self, fn, *args, **kwargs)

    monkeypatch.setattr(aiosqlite.Connection, "_execute", _execute)
    return fired


def _hold(path: Path, *statements: str) -> sqlite3.Connection:
    """Return a connection that runs *statements* and keeps what they took until it is released."""
    peer = sqlite3.connect(path, timeout=0, isolation_level=None)
    for statement in statements:
        peer.execute(statement).fetchall()
    return peer


def _release_later(peer: sqlite3.Connection, seconds: float = _PEER_HOLD_SECONDS) -> None:
    """End the peer's transaction and close it after *seconds*, on the running loop."""

    def _release() -> None:
        try:
            peer.execute("ROLLBACK")
        finally:
            peer.close()

    asyncio.get_running_loop().call_later(seconds, _release)


async def _stale_index(path: Path) -> None:
    """A database whose index table exists and is behind: a NumPy session re-embedded t1."""
    store = await open_core(path)
    try:
        await store_vectors(store, CORPUS)
    finally:
        await store.close()
    store = await open_core(path, backend="numpy")
    try:
        await store.store_embedding("t1", AXIS_Z, model_name=MODEL)
        await store._db.commit()
    finally:
        await store.close()
    changes, mirrored = stored_counters(path)
    assert changes != mirrored


async def _current_index_with_an_orphan(path: Path) -> None:
    """A database whose index is current but holds a vector that no ``embedding`` row owns."""
    store = await open_core(path)
    try:
        await store_vectors(store, CORPUS)
        await store._db.execute(
            "INSERT INTO embedding_vec(rowid, embedding) VALUES (99, '[0.5,0.5,0.5]')"
        )
        await store._db.commit()
        changes, mirrored = await generations(store._db)
        assert changes == mirrored
        assert 99 in await vec_rowids(store._db)
    finally:
        await store.close()


async def _vec_rowids_of(path: Path) -> list[int]:
    """Return the rowids the index holds, read on a connection of its own."""
    db = await aiosqlite.connect(str(path))
    try:
        assert await load_sqlite_vec(db)
        return await vec_rowids(db)
    finally:
        await db.close()


async def _bare_backend(path: Path) -> tuple[aiosqlite.Connection, SqliteVecSearchBackend]:
    """Open a connection with sqlite-vec loaded and a tracked backend, nothing prepared."""
    db = await aiosqlite.connect(str(path))
    db.row_factory = aiosqlite.Row
    await db.execute(f"PRAGMA busy_timeout={_BUSY_MS}")
    assert await load_sqlite_vec(db)
    return db, SqliteVecSearchBackend(DIM, tracked=True)


class TestContentionNeverSelectsTheModeThatCannotTellStaleFromCurrent:
    async def test_a_busy_read_of_the_counters_is_issued_again_and_the_store_ends_tracked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "service.db"
        await stale_head(path)
        fired = _inject_busy(monkeypatch, *_CAPABILITY_READ, times=2)

        store = await asyncio.wait_for(open_core(path), _BOUND_SECONDS)
        try:
            assert len(fired) == 2
            assert store._vector_backend is not None
            assert store._vector_backend.tracked is True
            assert await generations(store._db) == (3, 3)
            assert await index_equals_table(store._db)
        finally:
            await store.close()

    async def test_a_peer_that_holds_the_file_exclusively_is_waited_out_and_the_store_ends_tracked(
        self, tmp_path: Path
    ) -> None:
        """A rollback-journal reader is refused while a peer holds the file exclusively."""
        path = tmp_path / "service.db"
        await stale_head(path)
        peer = _hold(path, "BEGIN EXCLUSIVE")
        _release_later(peer)

        store = await asyncio.wait_for(
            open_core(path, ensure_schema=False, busy_timeout_ms=_BUSY_MS), _BOUND_SECONDS
        )
        try:
            assert store._vector_backend is not None
            assert store._vector_backend.tracked is True
            assert await generations(store._db) == (3, 3)
        finally:
            await store.close()

    @pytest.mark.parametrize("injected", [True, False], ids=["injected", "peer-lock"])
    async def test_a_spent_budget_raises_instead_of_opening_in_the_other_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: bool
    ) -> None:
        path = tmp_path / "service.db"
        await stale_head(path)
        monkeypatch.setattr(
            contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", _SPENT_BUDGET_SECONDS
        )
        peer: sqlite3.Connection | None = None
        if injected:
            _inject_busy(monkeypatch, *_CAPABILITY_READ)
        else:
            peer = _hold(path, "BEGIN EXCLUSIVE")
        try:
            with pytest.raises(WriteContentionError) as spent:
                await asyncio.wait_for(
                    open_core(path, ensure_schema=False, busy_timeout_ms=_BUSY_MS),
                    _BOUND_SECONDS,
                )
        finally:
            if peer is not None:
                peer.execute("ROLLBACK")
                peer.close()

        assert spent.value.operation == VECTOR_INDEX_SETUP_STEP == "sqlite-vec index setup"
        assert stored_counters(path) == ("3", "-1")

    @pytest.mark.parametrize("version", [3, 21])
    async def test_counters_that_are_truly_absent_still_select_the_earlier_mode(
        self, tmp_path: Path, version: int
    ) -> None:
        """Core-3 has no ``_metadata`` table at all; core-21 has it without the two keys."""
        path = tmp_path / f"v{version}.db"
        db = await aiosqlite.connect(str(path))
        db.row_factory = aiosqlite.Row
        try:
            await _bootstrap_core_at_version(db, version)
            await _seed_legacy_rows(db)
        finally:
            await db.close()

        store = await open_core(path, ensure_schema=False)
        try:
            assert store._vector_backend is not None
            assert store._vector_backend.tracked is False
            assert await vec_rowids(store._db) == await embedding_rowids(store._db)
        finally:
            await store.close()


class TestEveryInteractionOfThePreparationIsUnderTheBudget:
    async def test_a_transaction_the_caller_left_open_is_committed_when_the_peer_lets_go(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "service.db"
        await stale_head(path)
        db, backend = await _bare_backend(path)
        try:
            await db.execute(
                "INSERT INTO thought (thought_id, thought_type, essence, content, priority, "
                "lifecycle_status) VALUES ('pending', 'OBSERVATION', 'e', 'c', 'P3', 'CREATED')"
            )
            assert db.in_transaction
            # A reader's snapshot keeps the commit from taking the file until it ends.
            peer = _hold(path, "BEGIN", "SELECT COUNT(*) FROM thought")
            _release_later(peer)

            await asyncio.wait_for(backend.prepare_index(db, ContentionBudget()), _BOUND_SECONDS)

            assert db.in_transaction is False
            assert await generations(db) == (3, 3)
            cursor = await db.execute("SELECT 1 FROM thought WHERE thought_id = 'pending'")
            assert await cursor.fetchone() is not None
        finally:
            await db.close()

    async def test_a_commit_that_stays_busy_is_rolled_back_and_typed(self, tmp_path: Path) -> None:
        path = tmp_path / "service.db"
        await stale_head(path)
        db, backend = await _bare_backend(path)
        peer = _hold(path, "BEGIN", "SELECT COUNT(*) FROM thought")
        try:
            await db.execute(
                "INSERT INTO thought (thought_id, thought_type, essence, content, priority, "
                "lifecycle_status) VALUES ('pending', 'OBSERVATION', 'e', 'c', 'P3', 'CREATED')"
            )
            assert db.in_transaction

            with pytest.raises(WriteContentionError) as spent:
                await asyncio.wait_for(
                    backend.prepare_index(db, ContentionBudget(seconds=_SPENT_BUDGET_SECONDS)),
                    _BOUND_SECONDS,
                )

            assert spent.value.operation == VECTOR_INDEX_SETUP_STEP
            assert db.in_transaction is False
        finally:
            peer.execute("ROLLBACK")
            peer.close()
            try:
                cursor = await db.execute("SELECT 1 FROM thought WHERE thought_id = 'pending'")
                assert await cursor.fetchone() is None
            finally:
                await db.close()
        assert stored_counters(path) == ("3", "-1")

    async def test_the_prune_of_a_current_index_types_the_failure_when_the_budget_is_spent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The write a current index needs (its orphan is dropped) is no raw exit."""
        path = tmp_path / "service.db"
        await _current_index_with_an_orphan(path)
        monkeypatch.setattr(
            contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", _SPENT_BUDGET_SECONDS
        )
        peer = _hold(path, "BEGIN IMMEDIATE")
        try:
            with pytest.raises(WriteContentionError) as spent:
                await asyncio.wait_for(open_core(path, busy_timeout_ms=_BUSY_MS), _BOUND_SECONDS)
        finally:
            peer.execute("ROLLBACK")
            peer.close()
            monkeypatch.undo()

        assert spent.value.operation == VECTOR_INDEX_REBUILD_STEP
        # Nothing was begun, so the orphan is still there for the next open to drop.
        assert 99 in await _vec_rowids_of(path)
        store = await open_core(path)
        try:
            assert await vec_rowids(store._db) == await embedding_rowids(store._db)
        finally:
            await store.close()

    async def test_the_prune_of_a_current_index_is_retried_while_a_peer_holds_the_lock(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "service.db"
        await _current_index_with_an_orphan(path)
        peer = _hold(path, "BEGIN IMMEDIATE")
        _release_later(peer)

        store = await asyncio.wait_for(open_core(path, busy_timeout_ms=_BUSY_MS), _BOUND_SECONDS)
        try:
            assert 99 not in await vec_rowids(store._db)
            assert await vec_rowids(store._db) == await embedding_rowids(store._db)
            assert await generations(store._db) == (3, 3)
            assert store._db.in_transaction is False
        finally:
            await store.close()

    @pytest.mark.parametrize(
        ("prefix", "database"),
        [
            (_PRESENCE_READ, "stale"),
            (_GENERATION_READ, "stale"),
            (_REBUILD_DELETE, "stale"),
            (_ORPHAN_PRUNE, "orphan"),
        ],
        ids=["presence-read", "generation-read", "rebuild-delete", "orphan-prune"],
    )
    async def test_a_busy_error_inside_the_unit_rolls_it_back_and_is_typed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str, database: str
    ) -> None:
        """A step of the unit that meets a busy file (a spill of the page cache) is no raw exit."""
        path = tmp_path / "service.db"
        if database == "stale":
            await _stale_index(path)
        else:
            await _current_index_with_an_orphan(path)
        before = stored_counters(path)
        db, backend = await _bare_backend(path)
        try:
            _inject_busy(monkeypatch, prefix)

            with pytest.raises(WriteContentionError) as busy:
                await backend.prepare_index(db, ContentionBudget())

            assert busy.value.operation == VECTOR_INDEX_REBUILD_STEP
            assert busy.value.attempts == 1
            assert isinstance(busy.value.__cause__, sqlite3.OperationalError)
            assert db.in_transaction is False
        finally:
            await db.close()
        assert stored_counters(path) == before


class TestAReadOnlyOpenThatMeetsABusyDatabase:
    @pytest.mark.parametrize("prefix", [*_CAPABILITY_READ, "SELECT sql"])
    async def test_it_uses_numpy_says_why_and_writes_nothing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        prefix: str,
    ) -> None:
        path = tmp_path / "current.db"
        store = await open_core(path)
        try:
            await store_vectors(store, CORPUS)
        finally:
            await store.close()
        before = _snapshot(path)
        _inject_busy(monkeypatch, prefix)

        with caplog.at_level(logging.INFO):
            async with open_read_only(path, config=_config(path)) as view:
                assert view._inner._vector_backend is None
                hits = await view.search_similar(AXIS_X, top_k=1, threshold=0.5)
                assert [thought_id for thought_id, _ in hits] == ["t1"]
        monkeypatch.undo()

        assert any("busy" in record.getMessage() for record in caplog.records)
        assert _snapshot(path) == before
