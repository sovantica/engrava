"""A cancellation that lands while ``BEGIN``/``SAVEPOINT`` is queued leaves nothing open.

``delete_thought`` and ``delete_edge`` each open their own ``BEGIN
IMMEDIATE`` before reading the row their delete depends on.
``_write_readback_savepoint`` opens its own transaction (when one is not
already open) and then a ``SAVEPOINT``, for every guarded write in this
module. All three statements are awaited individually, and a cancellation
can be delivered to the awaiting coroutine while the statement is still queued
on aiosqlite's worker thread: the awaiting task stops waiting at once, but the
worker thread is a real OS thread, unaffected by asyncio cancelling the
``Future`` wrapping it, and runs the statement afterwards. A unit that read the
connection's state at the moment of the cancellation concluded that nothing had
run, and the statement then opened a transaction nobody owned.

Each test below holds the worker with a gate so that the specific statement under
test is queued behind it, cancels the calling task, and only then lets the worker
run (see ``tests/_cancel_unit_support.py``). Every test then asserts the same three
things: the ``CancelledError`` propagates, a transaction this call opened is not
left open (``in_transaction`` is ``False``), and the connection was never
quarantined -- a plain rollback was enough, because nothing had written anything yet.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import aiosqlite

from engrava import SqliteEngravaCore
from tests._cancel_unit_support import (
    cancel_while_queued,
    drain,
    outcome_of,
    parked,
    run_in_task,
    starts,
)
from tests.test_partial_field_updates import _edge, _thought

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


async def _in_memory_store() -> SqliteEngravaCore:
    """A schema-bootstrapped store over its own ``:memory:`` connection.

    Mirrors ``tests/test_failed_commit_recovery.py``'s own helper of the
    same name and the same caller obligation: a test that does not
    quarantine the connection must close ``store._db`` itself, or
    aiosqlite's non-daemon worker thread outlives the test.
    """
    db = await aiosqlite.connect(":memory:")
    db.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(db, embedding_provider=None, auto_embed=False)
    await store.ensure_schema()
    return store


async def _cancel_while_queued(
    store: SqliteEngravaCore, match_sql: str, call: Callable[[], Awaitable[object]]
) -> BaseException | None:
    """Run *call* with the statement starting *match_sql* queued, cancel it, then run the worker.

    Args:
        store: The store whose connection runs the call.
        match_sql: The text the statement under test starts with.
        call: The call to cancel.

    Returns:
        What the call raised, or ``None``. The worker has run everything queued when
        this returns.

    """
    conn = store._db
    async with parked(conn, starts(match_sql)) as watch:
        task = run_in_task(call())
        await cancel_while_queued(task, watch)
        outcome = await outcome_of(task)
        await drain(conn)
    return outcome


class TestDeleteThoughtCancelledDuringItsOwnBegin:
    """``delete_thought`` opens ``BEGIN IMMEDIATE`` itself, before reading anything."""

    async def test_cancelled_after_begin_executes_rolls_back(self) -> None:
        store = await _in_memory_store()
        await store.create_thought(_thought("t-1"))

        try:
            outcome = await _cancel_while_queued(
                store, "BEGIN IMMEDIATE", lambda: store.delete_thought("t-1")
            )

            assert store._db.in_transaction is False, (
                "a transaction this call opened was left open after cancellation"
            )
            assert store._connection_quarantined is False
            assert isinstance(outcome, asyncio.CancelledError)
        finally:
            await store._db.close()


class TestDeleteEdgeCancelledDuringItsOwnBegin:
    """``delete_edge`` opens ``BEGIN IMMEDIATE`` itself, before reading the before-image."""

    async def test_cancelled_after_begin_executes_rolls_back(self) -> None:
        store = await _in_memory_store()
        await store.create_thought(_thought("t-1"))
        await store.create_thought(_thought("t-2"))
        await store.create_edge(_edge("e-1"))

        try:
            outcome = await _cancel_while_queued(
                store, "BEGIN IMMEDIATE", lambda: store.delete_edge("e-1")
            )

            assert store._db.in_transaction is False, (
                "a transaction this call opened was left open after cancellation"
            )
            assert store._connection_quarantined is False
            assert isinstance(outcome, asyncio.CancelledError)
        finally:
            await store._db.close()


class TestWriteReadbackSavepointCancelledDuringItsOwnEntry:
    """``_write_readback_savepoint`` opens its own transaction, then a ``SAVEPOINT``.

    ``update_thought`` is the vehicle here (rather than ``delete_thought`` /
    ``delete_edge``) specifically because it never opens a transaction of
    its own before calling ``_write_readback_savepoint`` — a fresh,
    in-memory store guarantees ``_write_readback_savepoint`` itself is the
    one sampling ``opened_transaction`` as ``True`` and issuing the ``BEGIN``
    under test, isolating this shared helper's own entry-cancellation
    handling from either delete path's separate one above.
    """

    async def test_cancelled_after_begin_executes_rolls_back(self) -> None:
        store = await _in_memory_store()
        await store.create_thought(_thought("t-1"))

        try:
            outcome = await _cancel_while_queued(
                store,
                "BEGIN DEFERRED",
                lambda: store.update_thought("t-1", essence="new essence"),
            )

            assert store._db.in_transaction is False, (
                "a transaction this call opened was left open after cancellation"
            )
            assert store._connection_quarantined is False
            assert isinstance(outcome, asyncio.CancelledError)
        finally:
            await store._db.close()

    async def test_cancelled_after_savepoint_executes_rolls_back(self) -> None:
        store = await _in_memory_store()
        await store.create_thought(_thought("t-1"))

        try:
            outcome = await _cancel_while_queued(
                store,
                "SAVEPOINT update_thought_readback",
                lambda: store.update_thought("t-1", essence="new essence"),
            )

            assert store._db.in_transaction is False, (
                "a transaction this call opened was left open after cancellation, even "
                "though the SAVEPOINT was still queued when the call was cancelled"
            )
            assert store._connection_quarantined is False
            assert isinstance(outcome, asyncio.CancelledError)
        finally:
            await store._db.close()
