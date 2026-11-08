"""A write call cancelled while its ``RELEASE`` is queued does not quarantine the store.

The write unit ends with ``RELEASE <savepoint>``. A task cancelled while that statement is
still queued stops waiting at once, but the worker runs it afterwards, so the savepoint is gone
by the time the unit unwinds. The unwind's ``ROLLBACK TO`` then failed on a savepoint that no
longer existed, the unit quarantined the store, and one cancelled request at the wrong moment
ended it.

A ``RELEASE`` that ran means the write is part of the enclosing transaction. A transaction the
call opened is rolled back, so the cancelled call leaves nothing. Inside a caller's
``suspend_auto_commit`` window the write stays in the window: the window's rollback removes it
unless the caller catches the cancellation and commits, which publishes it.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import TYPE_CHECKING

import pytest

from tests._cancel_unit_support import (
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
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from engrava import SqliteEngravaCore

_THOUGHTS = "SELECT thought_id, content FROM thought ORDER BY thought_id"
_EDGES = "SELECT edge_id FROM edge ORDER BY edge_id"


async def _seed_one(store: SqliteEngravaCore) -> None:
    await store.create_thought(thought("t-1"))


async def _seed_edge(store: SqliteEngravaCore) -> None:
    await store.create_thought(thought("t-1"))
    await store.create_thought(thought("t-2"))
    await store.create_edge(edge())


async def _seed_edge_endpoints(store: SqliteEngravaCore) -> None:
    await store.create_thought(thought("t-1"))
    await store.create_thought(thought("t-2"))


async def _nothing(store: SqliteEngravaCore) -> None:
    del store


@dataclasses.dataclass(frozen=True)
class _Case:
    """One call and the ``RELEASE`` to hold back, with the rows it must not change."""

    name: str
    call: Callable[[SqliteEngravaCore], Awaitable[object]]
    release: str
    seed: Callable[[SqliteEngravaCore], Awaitable[None]] = _nothing
    table: str = _THOUGHTS


_CASES = [
    _Case(
        "create_thought",
        lambda s: s.create_thought(thought("t-new")),
        "RELEASE insert_new_thought_row",
    ),
    _Case(
        "create_thought-deduplicating",
        lambda s: s.create_thought(thought("t-new"), deduplicate=True),
        "RELEASE insert_new_thought_row",
    ),
    _Case(
        "update_thought",
        lambda s: s.update_thought("t-1", content="changed"),
        "RELEASE update_thought_readback",
        seed=_seed_one,
    ),
    _Case(
        "delete_thought-children-savepoint",
        lambda s: s.delete_thought("t-1"),
        "RELEASE delete_thought_children",
        seed=_seed_one,
    ),
    _Case(
        "delete_thought-atomic-savepoint",
        lambda s: s.delete_thought("t-1"),
        "RELEASE delete_thought_atomic",
        seed=_seed_one,
    ),
    _Case(
        "delete_thought-unit",
        lambda s: s.delete_thought("t-1"),
        "RELEASE delete_thought",
        seed=_seed_one,
    ),
    _Case(
        "create_edge",
        lambda s: s.create_edge(edge()),
        "RELEASE create_edge",
        seed=_seed_edge_endpoints,
        table=_EDGES,
    ),
    _Case(
        "delete_edge",
        lambda s: s.delete_edge("e-1"),
        "RELEASE delete_edge",
        seed=_seed_edge,
        table=_EDGES,
    ),
]


def _nth_release(case: _Case) -> int:
    """The unit's own ``RELEASE`` is the last of those that start with its name."""
    return 3 if case.name == "delete_thought-unit" else 1


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
async def test_a_call_cancelled_on_its_queued_release_leaves_nothing_and_keeps_the_store(
    case: _Case, tmp_path: Path
) -> None:
    path = tmp_path / "store.db"
    async with store_on_file(path) as (conn, store):
        await case.seed(store)
        before = durable_rows(path, case.table)
        async with parked(conn, starts(case.release), nth=_nth_release(case)) as watch:
            task = run_in_task(case.call(store))
            await cancel_while_queued(task, watch)
            outcome = await outcome_of(task)
            await drain(conn)

            # State first.
            assert not store._connection_quarantined, store._quarantine_reason
            assert conn.in_transaction is False
            assert durable_rows(path, case.table) == before
            assert isinstance(outcome, asyncio.CancelledError)

        await store.create_thought(thought("t-next"))
        assert conn.in_transaction is False
        after = durable_rows(path, _THOUGHTS)
        assert "t-next" in [row[0] for row in after]
        if case.table == _THOUGHTS:
            assert [row for row in after if row[0] != "t-next"] == before
        else:
            assert durable_rows(path, case.table) == before


#: The window tests cancel the unit's own ``RELEASE``: which statement that is, and its place
#: among the ones that start the same way.
_WINDOW_RELEASES = {
    "create_thought": ("RELEASE insert_new_thought_row", 2),
    "update_thought": ("RELEASE update_thought_readback", 1),
    "delete_thought": ("RELEASE delete_thought", 3),
}


@pytest.mark.parametrize("operation", sorted(_WINDOW_RELEASES))
async def test_inside_a_window_that_lets_the_cancellation_propagate_the_window_rolls_back(
    operation: str, tmp_path: Path
) -> None:
    path = tmp_path / "store.db"
    async with store_on_file(path) as (conn, store):
        await store.create_thought(thought("t-1"))
        before = durable_rows(path, _THOUGHTS)

        async def window() -> None:
            async with store.suspend_auto_commit():
                await store.create_thought(thought("w-1"))
                if operation == "create_thought":
                    await store.create_thought(thought("w-2"))
                elif operation == "update_thought":
                    await store.update_thought("t-1", content="changed")
                else:
                    await store.delete_thought("t-1")

        release, nth = _WINDOW_RELEASES[operation]
        async with parked(conn, starts(release), nth=nth) as watch:
            task = run_in_task(window())
            await cancel_while_queued(task, watch)
            outcome = await outcome_of(task)
            await drain(conn)

            assert not store._connection_quarantined, store._quarantine_reason
            assert conn.in_transaction is False
            assert durable_rows(path, _THOUGHTS) == before
            assert isinstance(outcome, asyncio.CancelledError)

        await store.create_thought(thought("t-next"))
        assert [row[0] for row in durable_rows(path, _THOUGHTS)] == ["t-1", "t-next"]


@pytest.mark.parametrize("operation", sorted(_WINDOW_RELEASES))
async def test_inside_a_window_that_catches_the_cancellation_and_commits_the_write_is_durable(
    operation: str, tmp_path: Path
) -> None:
    """The released write joined the window's transaction; a caller that commits publishes it."""
    path = tmp_path / "store.db"
    async with store_on_file(path) as (conn, store):
        await store.create_thought(thought("t-1"))

        async def window() -> None:
            async with store.suspend_auto_commit():
                await store.create_thought(thought("w-1"))
                try:
                    if operation == "create_thought":
                        await store.create_thought(thought("w-2"))
                    elif operation == "update_thought":
                        await store.update_thought("t-1", content="changed")
                    else:
                        await store.delete_thought("t-1")
                except asyncio.CancelledError:
                    pass

        release, nth = _WINDOW_RELEASES[operation]
        async with parked(conn, starts(release), nth=nth) as watch:
            task = run_in_task(window())
            await cancel_while_queued(task, watch)
            outcome = await outcome_of(task)
            await drain(conn)

            assert not store._connection_quarantined, store._quarantine_reason
            assert conn.in_transaction is False
            assert outcome is None

        rows = durable_rows(path, _THOUGHTS)
        expected = {
            "create_thought": [
                ("t-1", "content of t-1"),
                ("w-1", "content of w-1"),
                ("w-2", "content of w-2"),
            ],
            "update_thought": [("t-1", "changed"), ("w-1", "content of w-1")],
            "delete_thought": [("w-1", "content of w-1")],
        }[operation]
        assert rows == expected
        await store.create_thought(thought("t-next"))
