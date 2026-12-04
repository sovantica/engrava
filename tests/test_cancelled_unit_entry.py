"""A write call cancelled while its entry statement is queued leaves the connection as it found it.

aiosqlite runs a statement on a worker thread from a FIFO queue. A task cancelled while its
``BEGIN`` or ``SAVEPOINT`` is still queued stops waiting at once, but the worker runs the
statement afterwards. A unit that decided how to unwind from the connection's state at the
moment of the cancellation concluded there was nothing to roll back, and the statement then
opened a transaction nobody owned (with ``BEGIN IMMEDIATE`` it holds the database's write lock
until some later write commits it), or left a savepoint on a transaction the caller held.

Every case here holds the worker with a gate, queues the call's entry statement behind it,
cancels the calling task, and only then lets the worker run. The unit has to wait for the
statement and unwind from what it did.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import sqlite3
from typing import TYPE_CHECKING, Any

import pytest

from engrava.config import HygienePolicyConfig
from tests._cancel_unit_support import (
    another_connection_can_take_the_write_lock,
    cancel_while_queued,
    drain,
    durable_rows,
    edge,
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

_THOUGHTS = "SELECT thought_id, content, confirmation_count FROM thought ORDER BY thought_id"
_EDGES = "SELECT edge_id FROM edge ORDER BY edge_id"


async def _seed_one(store: SqliteEngravaCore) -> None:
    await store.create_thought(thought("t-1"))


async def _seed_two(store: SqliteEngravaCore) -> None:
    await store.create_thought(thought("t-1"))
    await store.create_thought(thought("t-2"))


async def _seed_edge(store: SqliteEngravaCore) -> None:
    await _seed_two(store)
    await store.create_edge(edge())


async def _nothing(store: SqliteEngravaCore) -> None:
    del store


@dataclasses.dataclass(frozen=True)
class _Case:
    """One call, the entry statement to hold back, and what the database must keep."""

    name: str
    call: Callable[[SqliteEngravaCore], Awaitable[object]]
    match: Callable[[str], bool]
    seed: Callable[[SqliteEngravaCore], Awaitable[None]] = _nothing
    #: ``BEGIN IMMEDIATE`` and a first write take the write lock, so another connection is
    #: refused while one is leaked. An empty deferred transaction holds no reservation, and
    #: its evidence is the transaction state alone.
    takes_the_lock: bool = True
    options: dict[str, Any] = dataclasses.field(default_factory=dict)
    table: str = _THOUGHTS


_CASES = [
    _Case("create_thought", lambda s: s.create_thought(thought("t-new")), starts("BEGIN")),
    _Case(
        "create_thought-deduplicating",
        lambda s: s.create_thought(thought("t-new"), deduplicate=True),
        starts("BEGIN"),
    ),
    _Case(
        "update_thought",
        lambda s: s.update_thought("t-1", content="changed"),
        starts("BEGIN DEFERRED"),
        seed=_seed_one,
        takes_the_lock=False,
    ),
    _Case("delete_thought", lambda s: s.delete_thought("t-1"), starts("BEGIN"), seed=_seed_one),
    _Case(
        "create_edge",
        lambda s: s.create_edge(edge()),
        starts("BEGIN"),
        seed=_seed_two,
        table=_EDGES,
    ),
    _Case(
        "delete_edge",
        lambda s: s.delete_edge("e-1"),
        starts("BEGIN"),
        seed=_seed_edge,
        table=_EDGES,
    ),
    _Case("confirm_thought", lambda s: s.confirm_thought("t-1"), starts("BEGIN"), seed=_seed_one),
    _Case("get_or_create", lambda s: s.get_or_create(thought("t-new")), starts("BEGIN")),
    _Case("upsert_by_hash", lambda s: s.upsert_by_hash(thought("t-new")), starts("BEGIN")),
    _Case("cleanup_expired", lambda s: s.cleanup_expired(), starts("BEGIN"), seed=_seed_one),
    _Case(
        "run_hygiene",
        lambda s: s.run_hygiene(current_cycle=1),
        starts("BEGIN"),
        seed=_seed_one,
        options={"hygiene_policy": HygienePolicyConfig(enabled=True)},
    ),
]


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
async def test_a_call_cancelled_on_its_queued_entry_leaves_nothing_open(
    case: _Case, tmp_path: Path
) -> None:
    path = tmp_path / "store.db"
    async with store_on_file(path, **case.options) as (conn, store):
        await case.seed(store)
        before = durable_rows(path, case.table)
        async with parked(conn, case.match) as watch:
            task = run_in_task(case.call(store))
            await cancel_while_queued(task, watch)
            outcome = await outcome_of(task)
            await drain(conn)

            # State first: nothing the call opened is left on the connection.
            assert conn.in_transaction is False
            assert not store._connection_quarantined
            if case.takes_the_lock:
                assert another_connection_can_take_the_write_lock(path)
            assert isinstance(outcome, asyncio.CancelledError)

        # The store is usable, and its next write commits only its own row.
        await store.create_thought(thought("t-next"))
        assert conn.in_transaction is False
        after = durable_rows(path, _THOUGHTS)
        assert [row[0] for row in after if row[0] == "t-next"] == ["t-next"]
        if case.table == _THOUGHTS:
            assert [row for row in after if row[0] != "t-next"] == before
        else:
            assert durable_rows(path, case.table) == before


_DEDUP_CALLS = (
    "create_thought-deduplicating",
    "confirm_thought",
    "get_or_create",
    "upsert_by_hash",
)


@pytest.mark.parametrize(
    "case", [case for case in _CASES if case.name in _DEDUP_CALLS], ids=lambda case: case.name
)
async def test_a_deduplicating_call_cancelled_on_its_queued_entry_in_an_empty_window_leaves_nothing(
    case: _Case, tmp_path: Path
) -> None:
    """The window holds no write yet, so the transaction the cancelled entry opened is the call's.

    The window's own block catches the cancellation, and the transaction must already be gone
    inside the still-open window: nothing is left to hold the write lock until the window exits.
    """
    path = tmp_path / "store.db"
    async with store_on_file(path, **case.options) as (conn, store):
        await case.seed(store)
        before = durable_rows(path, case.table)
        released = asyncio.Event()
        observed: dict[str, bool] = {}

        async def window() -> None:
            async with store.suspend_auto_commit():
                with contextlib.suppress(asyncio.CancelledError):
                    await case.call(store)
                await waited(released)
                await drain(conn)
                observed["in_transaction"] = conn.in_transaction
                observed["lock_is_free"] = another_connection_can_take_the_write_lock(path)

        async with parked(conn, case.match) as watch:
            task = run_in_task(window())
            await cancel_while_queued(task, watch)
            released.set()
            outcome = await outcome_of(task)

        # Inside the still-open window, before it exited.
        assert observed == {"in_transaction": False, "lock_is_free": True}
        assert outcome is None
        assert not store._connection_quarantined
        assert conn.in_transaction is False
        assert durable_rows(path, case.table) == before


async def test_a_savepoint_queued_inside_a_callers_transaction_is_not_left_behind(
    tmp_path: Path,
) -> None:
    """The window catches the cancellation; the cancelled write's savepoint must be gone."""
    path = tmp_path / "store.db"
    async with store_on_file(path) as (conn, store):
        observed: dict[str, Any] = {}
        gate_open = asyncio.Event()

        async def window() -> None:
            async with store.suspend_auto_commit():
                await store.create_thought(thought("w-1"))
                try:
                    await store.create_thought(thought("w-2"))
                except asyncio.CancelledError:
                    observed["caught"] = True
                await waited(gate_open)
                await drain(conn)
                observed["in_transaction"] = conn.in_transaction
                try:
                    await conn.execute("RELEASE insert_new_thought_row")
                except sqlite3.OperationalError as error:
                    observed["probe"] = str(error)

        async with parked(conn, starts("SAVEPOINT"), nth=2) as watch:
            task = run_in_task(window())
            await cancel_while_queued(task, watch)
            gate_open.set()
            outcome = await outcome_of(task)

        # Inside the still-open window, before it committed.
        assert observed.get("probe") == "no such savepoint: insert_new_thought_row"
        assert observed["in_transaction"] is True
        assert observed["caught"] is True
        assert outcome is None
        assert not store._connection_quarantined
        # The window committed: the earlier write is durable and the cancelled one is not.
        assert conn.in_transaction is False
        assert [row[0] for row in durable_rows(path, _THOUGHTS)] == ["w-1"]
