"""A write that opens its transaction implicitly is settled the same way as an explicit unit.

``record_access``, ``flush_access_buffer`` and the first-call embedding identity write have no
``BEGIN`` of their own: the driver opens a transaction when the ``UPDATE`` or ``INSERT`` runs. A
task cancelled while that statement is still queued stops waiting at once, but the worker runs the
statement afterwards and leaves a write transaction open, holding the write reservation, for the
next unrelated write to commit.

The call waits, bounded, for the statement to finish. Then a transaction it owns (none was open
before it, and no caller window is) is rolled back, so a partial batch does not survive, whether
the statement completed or failed. Inside a caller's window the transaction is left to the
window: a caller that catches the cancellation and commits publishes what completed.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import sqlite3
import time
from typing import TYPE_CHECKING, Any

import pytest

from engrava import ConnectionQuarantinedError
from tests._cancel_unit_support import (
    GUARD_SECONDS,
    another_connection_can_take_the_write_lock,
    cancel_while_queued,
    drain,
    durable_rows,
    finished,
    outcome_of,
    parked,
    run_in_task,
    starts,
    store_on_file,
    thought,
    waited,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from engrava import SqliteEngravaCore

_ACCESS = "SELECT thought_id, access_count FROM thought ORDER BY thought_id"
_METADATA = "SELECT key FROM _metadata WHERE key LIKE 'embedding%' ORDER BY key"
_SINGLE_UPDATE = "UPDATE thought SET access_count = access_count + 1"
_BATCH_UPDATE = "UPDATE thought SET access_count = access_count + ?"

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


async def _verify_embedding_model(store: SqliteEngravaCore) -> None:
    store._embedding_provider = _Provider()  # type: ignore[assignment]
    await store.verify_embedding_model()


@dataclasses.dataclass(frozen=True)
class _Case:
    """One implicit write, the statement to hold back, and the table it must leave alone."""

    name: str
    call: Callable[[SqliteEngravaCore], Awaitable[object]]
    match: str
    seed: Callable[[SqliteEngravaCore], Awaitable[None]]
    table: str
    options: dict[str, Any] = dataclasses.field(default_factory=dict)


_CASES = [
    _Case(
        "record_access",
        lambda s: s.record_access("t-1"),
        _SINGLE_UPDATE,
        _seed_two,
        _ACCESS,
    ),
    _Case(
        "flush_access_buffer",
        lambda s: s.flush_access_buffer(),
        _BATCH_UPDATE,
        _seed_two_buffered,
        _ACCESS,
        _ACCESS_TRACKING,
    ),
    _Case(
        "verify_embedding_model",
        _verify_embedding_model,
        "INSERT OR REPLACE INTO _metadata",
        _seed_two,
        _METADATA,
    ),
]


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
async def test_an_implicit_write_cancelled_on_its_queued_statement_leaves_nothing_open(
    case: _Case, tmp_path: Path
) -> None:
    path = tmp_path / "store.db"
    async with store_on_file(path, **case.options) as (conn, store):
        await case.seed(store)
        before = durable_rows(path, case.table)
        async with parked(conn, starts(case.match)) as watch:
            task = run_in_task(case.call(store))
            await cancel_while_queued(task, watch)
            outcome = await outcome_of(task)
            await drain(conn)

            # State first: no transaction, no write reservation, nothing of the call kept.
            assert conn.in_transaction is False
            assert not store._connection_quarantined, store._quarantine_reason
            assert another_connection_can_take_the_write_lock(path)
            assert durable_rows(path, case.table) == before
            assert isinstance(outcome, asyncio.CancelledError)

        await store.create_thought(thought("t-next"))
        assert conn.in_transaction is False
        assert durable_rows(path, case.table) == [
            *before,
            *([("t-next", 0)] if case.table == _ACCESS else []),
        ]


async def test_a_batch_cut_short_by_a_trigger_is_not_kept_in_part(tmp_path: Path) -> None:
    """The second update of a flush is vetoed; the first must not survive a cancelled call."""
    path = tmp_path / "store.db"
    async with store_on_file(path, **_ACCESS_TRACKING) as (conn, store):
        await _seed_two_buffered(store)
        setup = sqlite3.connect(str(path), timeout=0)
        try:
            setup.execute(
                "CREATE TRIGGER veto_second BEFORE UPDATE OF access_count ON thought "
                "WHEN NEW.thought_id = 't-2' BEGIN SELECT RAISE(ABORT, 'vetoed'); END"
            )
            setup.commit()
        finally:
            setup.close()
        before = durable_rows(path, _ACCESS)
        async with parked(conn, starts(_BATCH_UPDATE)) as watch:
            task = run_in_task(store.flush_access_buffer())
            await cancel_while_queued(task, watch)
            outcome = await outcome_of(task)
            await drain(conn)

            assert conn.in_transaction is False
            assert not store._connection_quarantined, store._quarantine_reason
            assert durable_rows(path, _ACCESS) == before
            assert isinstance(outcome, asyncio.CancelledError)

        await store.create_thought(thought("t-next"))
        assert durable_rows(path, _ACCESS) == [*before, ("t-next", 0)]


@pytest.mark.parametrize(
    "earlier_write", [True, False], ids=["window-holds-a-write", "empty-window"]
)
async def test_inside_a_window_that_catches_the_cancellation_the_completed_write_is_kept(
    earlier_write: bool, tmp_path: Path
) -> None:
    """The transaction is the window's, the first write's too; a caller that commits keeps it."""
    path = tmp_path / "store.db"
    async with store_on_file(path) as (conn, store):
        await _seed_two(store)

        async def window() -> None:
            async with store.suspend_auto_commit():
                if earlier_write:
                    await store.create_thought(thought("w-1"))
                with contextlib.suppress(asyncio.CancelledError):
                    await store.record_access("t-1")

        async with parked(conn, starts(_SINGLE_UPDATE)) as watch:
            task = run_in_task(window())
            await cancel_while_queued(task, watch)
            outcome = await outcome_of(task)
            await drain(conn)

            assert not store._connection_quarantined, store._quarantine_reason
            assert conn.in_transaction is False
            assert outcome is None

        expected = [("t-1", 1), ("t-2", 0)] + ([("w-1", 0)] if earlier_write else [])
        assert durable_rows(path, _ACCESS) == expected


async def test_inside_a_window_that_lets_the_cancellation_propagate_nothing_is_kept(
    tmp_path: Path,
) -> None:
    path = tmp_path / "store.db"
    async with store_on_file(path) as (conn, store):
        await _seed_two(store)
        before = durable_rows(path, _ACCESS)

        async def window() -> None:
            async with store.suspend_auto_commit():
                await store.create_thought(thought("w-1"))
                await store.record_access("t-1")

        async with parked(conn, starts(_SINGLE_UPDATE)) as watch:
            task = run_in_task(window())
            await cancel_while_queued(task, watch)
            outcome = await outcome_of(task)
            await drain(conn)

            assert not store._connection_quarantined, store._quarantine_reason
            assert conn.in_transaction is False
            assert durable_rows(path, _ACCESS) == before
            assert isinstance(outcome, asyncio.CancelledError)


@pytest.mark.parametrize("interrupt_type", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("rollback_fails", [False, True], ids=["rollback-works", "rollback-fails"])
async def test_an_interrupt_raised_by_the_statement_outranks_the_cancellation(
    interrupt_type: type[BaseException], rollback_fails: bool, tmp_path: Path
) -> None:
    """The caller is cancelled while the update runs, and the update raises an interrupt.

    The interrupt propagates as itself. When the rollback of the transaction the update opened
    fails too, the store is quarantined and the interrupt is chained from that failure: neither the
    caller's cancellation nor an ordinary rollback error takes its place.

    The call runs in the test's own task, which a controller task cancels: an interrupt that
    escaped a task of its own would end the event loop instead of reaching the caller.
    """
    path = tmp_path / "store.db"
    async with store_on_file(path) as (conn, store):
        await _seed_two(store)
        entered = asyncio.Event()
        release = asyncio.Event()
        real_execute = conn.execute
        real_rollback = conn.rollback
        interrupt = interrupt_type()
        unwind = OSError("the rollback failed")
        test_task = asyncio.current_task()
        assert test_task is not None

        async def execute(sql: str, *args: object) -> object:
            if sql.startswith(_SINGLE_UPDATE):
                # Run for real, so a transaction is open when the interrupt surfaces.
                await real_execute(sql, *args)  # type: ignore[arg-type]
                entered.set()
                await waited(release)
                raise interrupt
            return await real_execute(sql, *args)  # type: ignore[arg-type]

        async def failing_rollback() -> None:
            raise unwind

        async def controller() -> None:
            await waited(entered)
            test_task.cancel()
            await asyncio.sleep(0)
            release.set()

        conn.execute = execute  # type: ignore[method-assign, assignment]
        if rollback_fails:
            conn.rollback = failing_rollback  # type: ignore[method-assign, assignment]
        controller_task = asyncio.ensure_future(controller())
        try:
            with pytest.raises(interrupt_type) as caught:
                async with asyncio.timeout(GUARD_SECONDS):
                    await store.record_access("t-1")
        finally:
            conn.execute = real_execute  # type: ignore[method-assign]
            conn.rollback = real_rollback  # type: ignore[method-assign]
            test_task.uncancel()
            await finished(controller_task)

        assert caught.value is interrupt
        assert store._connection_quarantined is rollback_fails
        if rollback_fails:
            assert store._quarantine_reason == "record_access could not roll back its write"
            assert caught.value.__cause__ is unwind
        else:
            assert conn.in_transaction is False
            assert caught.value.__cause__ is None
            assert durable_rows(path, _ACCESS) == [("t-1", 0), ("t-2", 0)]


async def test_a_close_with_a_silent_worker_gives_the_cancelled_flush_one_more_bound(
    tmp_path: Path,
) -> None:
    """``close()`` cancels a flush at its bound, and the flush then waits one bound for its UPDATE.

    The worker never answers here. The flush quarantines the store when its recovery deadline
    passes, so ``close()`` takes up to three bounds: the flush, the cancelled flush's wait for its
    queued statement, and the physical close that the quarantine started.
    """
    bound = 0.3
    path = tmp_path / "store.db"
    async with store_on_file(path, close_timeout_seconds=bound, **_ACCESS_TRACKING) as (
        conn,
        store,
    ):
        store._owns_connection = True
        await _seed_two_buffered(store)
        async with parked(conn, starts(_BATCH_UPDATE)) as watch:
            closing = run_in_task(store.close())
            await watch.wait_queued(closing)
            started = time.monotonic()
            outcome = await outcome_of(closing)
            elapsed = time.monotonic() - started

            assert store._connection_quarantined
            assert store._quarantine_reason == "flush_access_buffer could not settle its UPDATE"
            assert isinstance(outcome, ConnectionQuarantinedError)
            assert 2 * bound * 0.9 <= elapsed <= 3 * bound + 0.5
