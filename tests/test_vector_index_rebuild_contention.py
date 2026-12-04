"""An open that rebuilds the sqlite-vec index waits out a peer's write lock under its budget.

Workers that start together after an upgrade all find the index behind. The first to take the
write lock rebuilds it; the others have to wait for that lock, and the wait is the open's, the
same budgeted retry the schema upgrade uses, not a single busy wait that gives up. A waiter
finds the index current once it has the lock and rebuilds nothing. When the budget is spent the
open raises ``WriteContentionError`` naming the rebuild, leaves no transaction open and closes
its connection, and the index and its counters are as they were.
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.exceptions import WriteContentionError
from engrava.infrastructure.service_manager import EngravaManager
from engrava.infrastructure.sqlite import contention
from engrava.infrastructure.sqlite.contention import VECTOR_INDEX_REBUILD_STEP, ContentionBudget
from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend, load_sqlite_vec
from tests._aiosqlite_worker import wait_for_worker_exit
from tests._migration_race_support import record_statements
from tests._vector_index_support import (
    DIM,
    generations,
    index_equals_table,
    needs_sqlite_vec,
    open_core,
    stale_head,
    stored_counters,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.integration, needs_sqlite_vec]

#: The waiter's own busy wait, much shorter than the time the peer keeps the lock for.
_BUSY_MS = 100

#: How long the peer keeps the lock while it rebuilds: many busy waits, far inside the budget.
_PEER_HOLD_SECONDS = 1.0

#: The budget of a waiter that is meant to run out of it.
_SPENT_BUDGET_SECONDS = 0.4

#: Bound on every wait the test makes on the code under test.
_BOUND_SECONDS = 60.0


def _take_write_lock(path: Path) -> sqlite3.Connection:
    """Return a connection that holds the write lock until it rolls back."""
    peer = sqlite3.connect(path, timeout=0, isolation_level=None)
    peer.execute("BEGIN IMMEDIATE")
    return peer


class _Closes:
    """Every connection closed while the test ran, with whether it was in a transaction then."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.connections: list[aiosqlite.Connection] = []
        self.in_transaction: list[bool] = []
        real = aiosqlite.Connection.close
        closes = self

        async def _close(self: aiosqlite.Connection) -> None:
            closes.connections.append(self)
            closes.in_transaction.append(self.in_transaction)
            await real(self)

        monkeypatch.setattr(aiosqlite.Connection, "close", _close)


class TestAWaiterThatFindsTheIndexRebuilt:
    async def test_it_waits_out_the_rebuild_and_does_not_rebuild_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "waiting.db"
        await stale_head(path)
        rebuilds: list[int] = []
        rebuilding = asyncio.Event()
        real = SqliteVecSearchBackend._rebuild

        async def _slow_rebuild(self: SqliteVecSearchBackend, db: aiosqlite.Connection) -> None:
            rebuilds.append(1)
            await real(self, db)
            rebuilding.set()
            # The write lock is held and the rebuilt index is not committed yet, for much
            # longer than the waiter's own busy wait.
            await asyncio.sleep(_PEER_HOLD_SECONDS)

        monkeypatch.setattr(SqliteVecSearchBackend, "_rebuild", _slow_rebuild)

        stores: list[SqliteEngravaCore] = []
        first = asyncio.create_task(open_core(path))
        try:
            await asyncio.wait_for(rebuilding.wait(), _BOUND_SECONDS)
            waiter = await asyncio.wait_for(
                open_core(path, busy_timeout_ms=_BUSY_MS), _BOUND_SECONDS
            )
            stores.append(waiter)
            stores.append(await asyncio.wait_for(first, _BOUND_SECONDS))

            assert rebuilds == [1]
            assert waiter._db.in_transaction is False
            for store in stores:
                assert await generations(store._db) == (3, 3)
                assert await index_equals_table(store._db)
            # The wait cut the connection's busy wait to what was left of the budget; the
            # open put its own back.
            cursor = await waiter._db.execute("PRAGMA busy_timeout")
            assert (await cursor.fetchone())[0] == _BUSY_MS  # type: ignore[index]
        finally:
            if not first.done():
                first.cancel()
            for store in stores:
                await store.close()
            await asyncio.gather(first, return_exceptions=True)


async def _open_with_store(path: Path, tmp_path: Path) -> SqliteEngravaCore:
    del tmp_path
    return await open_core(path, busy_timeout_ms=_BUSY_MS)


async def _open_with_factory(path: Path, tmp_path: Path) -> SqliteEngravaCore:
    config = tmp_path / "engrava.yaml"
    config.write_text(
        f"database:\n  path: {path}\n  wal_mode: false\n"
        f"extensions:\n  vector:\n    backend: sqlite-vec\n    dimension: {DIM}\n",
        encoding="utf-8",
    )
    return await SqliteEngravaCore.from_config(config)


async def _open_with_manager(path: Path, tmp_path: Path) -> SqliteEngravaCore:
    del tmp_path
    manager = EngravaManager(
        path.parent, wal_mode=False, vector_backend="sqlite-vec", embedding_dimension=DIM
    )
    return await manager.get_store(path.stem)


_OPENERS = {
    "store": _open_with_store,
    "factory": _open_with_factory,
    "manager": _open_with_manager,
}


class TestAnOpenWhoseBudgetIsSpent:
    @pytest.mark.parametrize("opener", sorted(_OPENERS))
    async def test_it_names_the_rebuild_and_leaves_nothing_open(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opener: str
    ) -> None:
        path = tmp_path / "service.db"
        await stale_head(path)
        monkeypatch.setattr(
            contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", _SPENT_BUDGET_SECONDS
        )
        closes = _Closes(monkeypatch)
        before = stored_counters(path)
        peer = _take_write_lock(path)
        try:
            with pytest.raises(WriteContentionError) as spent:
                await asyncio.wait_for(_OPENERS[opener](path, tmp_path), _BOUND_SECONDS)
        finally:
            peer.execute("ROLLBACK")
            peer.close()

        assert spent.value.operation == VECTOR_INDEX_REBUILD_STEP == "sqlite-vec index rebuild"
        assert VECTOR_INDEX_REBUILD_STEP in str(spent.value)
        # The one connection the open made was closed, with no transaction on it.
        assert closes.in_transaction == [False]
        assert await wait_for_worker_exit(closes.connections[0])
        assert stored_counters(path) == before == ("3", "-1")

        # Nothing was left half done: the next open, with the lock free, brings the index up.
        monkeypatch.undo()
        store = await open_core(path)
        try:
            assert await generations(store._db) == (3, 3)
            assert await index_equals_table(store._db)
        finally:
            await store.close()


class TestTheRebuildSharesTheOpensBudget:
    @pytest.mark.parametrize("opener", ["factory", "manager"])
    async def test_it_waits_under_the_budget_the_upgrade_used(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opener: str
    ) -> None:
        path = tmp_path / "service.db"
        await stale_head(path)
        created: list[ContentionBudget] = []
        real_init = ContentionBudget.__init__

        def _recording_init(self: ContentionBudget, seconds: float | None = None) -> None:
            created.append(self)
            real_init(self, seconds)

        monkeypatch.setattr(ContentionBudget, "__init__", _recording_init)
        handed: list[object] = []
        real_prepare = SqliteVecSearchBackend.prepare_index

        async def _recording_prepare(
            self: SqliteVecSearchBackend,
            db: aiosqlite.Connection,
            *args: object,
            **kwargs: object,
        ) -> None:
            handed.append(args[0] if args else kwargs.get("budget"))
            await real_prepare(self, db, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(SqliteVecSearchBackend, "prepare_index", _recording_prepare)

        store = await _OPENERS[opener](path, tmp_path)
        try:
            assert len(handed) == 1
            # One budget for the whole open, and the rebuild was handed that one.
            assert len(created) == 1
            assert handed[0] is created[0]
            assert await generations(store._db) == (3, 3)
        finally:
            await store.close()


class TestTheBusyWaitTheBudgetCut:
    @pytest.mark.parametrize("opener", sorted(_OPENERS))
    async def test_it_is_put_back_when_the_open_ends(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opener: str
    ) -> None:
        """The wait is bounded by what is left of the budget; the store keeps its own after."""
        path = tmp_path / "service.db"
        await stale_head(path)
        # A budget below the 5 s busy wait, so the wait for the lock has to be cut to it.
        monkeypatch.setattr(contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", 1.0)
        statements = record_statements(monkeypatch)
        peer = _take_write_lock(path)
        asyncio.get_running_loop().call_later(0.4, peer.execute, "ROLLBACK")
        try:
            if opener == "store":
                store = await asyncio.wait_for(open_core(path), _BOUND_SECONDS)
            else:
                store = await asyncio.wait_for(_OPENERS[opener](path, tmp_path), _BOUND_SECONDS)
        finally:
            peer.close()
        try:
            cuts = [
                text
                for text in statements
                if text.startswith("PRAGMA busy_timeout=") and text != "PRAGMA busy_timeout=5000"
            ]
            assert cuts, "the wait for the lock was not bounded by the budget"
            cursor = await store._db.execute("PRAGMA busy_timeout")
            assert (await cursor.fetchone())[0] == 5000  # type: ignore[index]
            assert await generations(store._db) == (3, 3)
        finally:
            await store.close()

    async def test_it_is_put_back_when_the_backend_waits_under_a_budget_of_its_own(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A backend handed no budget waits under one of its own, and undoes the cut of the wait."""
        path = tmp_path / "service.db"
        await stale_head(path)
        monkeypatch.setattr(contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", 1.0)
        peer = _take_write_lock(path)
        asyncio.get_running_loop().call_later(0.4, peer.execute, "ROLLBACK")
        db = await aiosqlite.connect(str(path))
        try:
            assert await load_sqlite_vec(db)
            await SqliteVecSearchBackend(DIM, tracked=True).prepare_index(db)

            cursor = await db.execute("PRAGMA busy_timeout")
            assert (await cursor.fetchone())[0] == 5000  # type: ignore[index]
            assert await generations(db) == (3, 3)
            assert db.in_transaction is False
        finally:
            peer.close()
            await db.close()
