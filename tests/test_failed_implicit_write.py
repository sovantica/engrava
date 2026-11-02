"""An implicit write that fails closes the transaction its statement opened.

``record_access``, ``flush_access_buffer`` and the first-call embedding identity write have no
``BEGIN`` of their own: the driver opens a write transaction when the ``UPDATE`` or ``INSERT``
runs. When the call then fails with no cancellation involved (``record_access`` on an id that does
not exist raises after its ``UPDATE`` matched nothing; a batch whose second update a trigger aborts
raises with the first already applied), that transaction used to stay open on the connection. It
held the write reservation until the store's next commit, which also published the part of the
batch that had been applied.

A transaction the call owns (none was open before it, and no caller window is) is rolled back
before the error propagates. Inside a caller's window it is the window's, and is left to it.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import ThoughtNotFoundError
from tests._cancel_unit_support import (
    another_connection_can_take_the_write_lock,
    durable_rows,
    store_on_file,
    thought,
)

if TYPE_CHECKING:
    from pathlib import Path

    from engrava import SqliteEngravaCore

_ACCESS = "SELECT thought_id, access_count FROM thought ORDER BY thought_id"
_METADATA = (
    "SELECT key FROM _metadata "
    "WHERE key IN ('embedding_model_name', 'embedding_dimension') ORDER BY key"
)
_ACCESS_TRACKING = {"access_tracking_enabled": True}


class _Provider:
    """The smallest embedding provider a store accepts for ``verify_embedding_model``."""

    model_name = "test-model"
    dimension = 4
    query_prefix = ""
    document_prefix = ""

    async def embed(self, text: str) -> list[float]:
        del text
        return [0.0] * self.dimension


async def _seed_two(store: SqliteEngravaCore) -> None:
    await store.create_thought(thought("t-1"))
    await store.create_thought(thought("t-2"))


async def _seed_two_buffered(store: SqliteEngravaCore) -> None:
    await _seed_two(store)
    store._access_buffer.record("t-1", now="2026-01-01T00:00:00+00:00")
    store._access_buffer.record("t-2", now="2026-01-01T00:00:00+00:00")


def _create_trigger(path: Path, sql: str) -> None:
    setup = sqlite3.connect(str(path), timeout=0)
    try:
        setup.execute(sql)
        setup.commit()
    finally:
        setup.close()


def _veto_the_second_update(path: Path) -> None:
    """Abort the access update of ``t-2``, so a two-entry batch fails after its first update."""
    _create_trigger(
        path,
        "CREATE TRIGGER veto_second BEFORE UPDATE OF access_count ON thought "
        "WHEN NEW.thought_id = 't-2' BEGIN SELECT RAISE(ABORT, 'vetoed'); END",
    )


async def _verify_embedding_model(store: SqliteEngravaCore) -> None:
    store._embedding_provider = _Provider()  # type: ignore[assignment]
    await store.verify_embedding_model()


class TestOutsideAWindow:
    """The call owns the transaction its statement opened, so it ends it."""

    async def test_record_access_on_a_missing_id_leaves_no_transaction_open(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "store.db"
        async with store_on_file(path) as (conn, store):
            await _seed_two(store)
            before = durable_rows(path, _ACCESS)

            with pytest.raises(ThoughtNotFoundError):
                await store.record_access("missing")

            # State first: no transaction, no write reservation, the store usable.
            assert conn.in_transaction is False
            assert another_connection_can_take_the_write_lock(path)
            assert not store._connection_quarantined
            await store.create_thought(thought("t-next"))
            assert durable_rows(path, _ACCESS) == [*before, ("t-next", 0)]

    async def test_a_flush_cut_short_by_a_trigger_keeps_nothing_of_the_batch(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "store.db"
        async with store_on_file(path, **_ACCESS_TRACKING) as (conn, store):
            await _seed_two_buffered(store)
            _veto_the_second_update(path)
            before = durable_rows(path, _ACCESS)

            with pytest.raises(aiosqlite.IntegrityError, match="vetoed"):
                await store.flush_access_buffer()

            assert conn.in_transaction is False
            assert another_connection_can_take_the_write_lock(path)
            assert not store._connection_quarantined
            assert durable_rows(path, _ACCESS) == before
            # The next commit publishes only its own row, not half of the batch.
            await store.create_thought(thought("t-next"))
            assert durable_rows(path, _ACCESS) == [*before, ("t-next", 0)]

    async def test_a_first_embedding_identity_cut_short_by_a_trigger_keeps_nothing(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "store.db"
        async with store_on_file(path) as (conn, store):
            await _seed_two(store)
            _create_trigger(
                path,
                "CREATE TRIGGER veto_dimension BEFORE INSERT ON _metadata "
                "WHEN NEW.key = 'embedding_dimension' BEGIN SELECT RAISE(ABORT, 'vetoed'); END",
            )

            with pytest.raises(aiosqlite.IntegrityError, match="vetoed"):
                await _verify_embedding_model(store)

            assert conn.in_transaction is False
            assert another_connection_can_take_the_write_lock(path)
            assert not store._connection_quarantined
            assert durable_rows(path, _METADATA) == []
            await store.create_thought(thought("t-next"))
            assert durable_rows(path, _METADATA) == []

    @pytest.mark.parametrize("call", ["record_access", "flush_access_buffer"])
    async def test_a_rollback_that_fails_quarantines_and_the_error_is_chained_from_it(
        self, call: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "store.db"
        unwind = OSError("the rollback failed")
        async with store_on_file(path, **_ACCESS_TRACKING) as (conn, store):
            await _seed_two_buffered(store)
            _veto_the_second_update(path)

            async def failing_rollback() -> None:
                raise unwind

            monkeypatch.setattr(conn, "rollback", failing_rollback)
            failing = (
                store.record_access("missing")
                if call == "record_access"
                else store.flush_access_buffer()
            )
            with pytest.raises((ThoughtNotFoundError, aiosqlite.IntegrityError)) as caught:
                await failing
            monkeypatch.undo()

            assert store._connection_quarantined
            assert store._quarantine_reason == f"{call} could not roll back its write"
            assert caught.value.__cause__ is unwind
            await conn.rollback()


class TestInsideAWindow:
    """The transaction is the window's, so the failed call leaves it alone."""

    @pytest.mark.parametrize("earlier_write", [True, False], ids=["window-holds-a-write", "empty"])
    async def test_record_access_on_a_missing_id_leaves_the_windows_transaction(
        self, earlier_write: bool, tmp_path: Path
    ) -> None:
        path = tmp_path / "store.db"
        async with store_on_file(path) as (conn, store):
            await _seed_two(store)
            async with store.suspend_auto_commit():
                if earlier_write:
                    await store.create_thought(thought("w-1"))
                with pytest.raises(ThoughtNotFoundError):
                    await store.record_access("missing")

                # Untouched: a transaction is open, and a write already in it is still pending.
                assert conn.in_transaction is True
                if earlier_write:
                    cursor = await conn.execute("SELECT 1 FROM thought WHERE thought_id = 'w-1'")
                    assert await cursor.fetchone() is not None

            assert conn.in_transaction is False
            expected = [("t-1", 0), ("t-2", 0)] + ([("w-1", 0)] if earlier_write else [])
            assert durable_rows(path, _ACCESS) == expected

    @pytest.mark.parametrize("earlier_write", [True, False], ids=["window-holds-a-write", "empty"])
    async def test_a_flush_cut_short_inside_a_window_leaves_the_windows_transaction(
        self, earlier_write: bool, tmp_path: Path
    ) -> None:
        path = tmp_path / "store.db"
        async with store_on_file(path, **_ACCESS_TRACKING) as (conn, store):
            await _seed_two_buffered(store)
            _veto_the_second_update(path)
            async with store.suspend_auto_commit():
                if earlier_write:
                    await store.create_thought(thought("w-1"))
                with pytest.raises(aiosqlite.IntegrityError, match="vetoed"):
                    await store.flush_access_buffer()

                # Untouched: the window's transaction is open, holding its write (if it has
                # one) and the part of the batch that was applied; the window decides.
                assert conn.in_transaction is True
                cursor = await conn.execute(
                    "SELECT thought_id, access_count FROM thought ORDER BY thought_id"
                )
                seen = [tuple(row) for row in await cursor.fetchall()]

            expected = [("t-1", 1), ("t-2", 0)] + ([("w-1", 0)] if earlier_write else [])
            assert seen == expected
            assert conn.in_transaction is False
            assert durable_rows(path, _ACCESS) == expected

    async def test_a_window_that_rolls_back_discards_what_the_failed_flush_applied(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "store.db"
        async with store_on_file(path, **_ACCESS_TRACKING) as (conn, store):
            await _seed_two_buffered(store)
            _veto_the_second_update(path)
            before = durable_rows(path, _ACCESS)

            async def window_that_gives_up() -> None:
                async with store.suspend_auto_commit():
                    with pytest.raises(aiosqlite.IntegrityError):
                        await store.flush_access_buffer()
                    msg = "the window gives up"
                    raise RuntimeError(msg)

            with pytest.raises(RuntimeError, match="the window gives up"):
                await window_that_gives_up()

            assert conn.in_transaction is False
            assert durable_rows(path, _ACCESS) == before
