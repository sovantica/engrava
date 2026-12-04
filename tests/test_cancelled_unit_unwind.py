"""How a unit's unwind ends: a cancellation that settles, a second interrupt, an ordinary failure.

When a write unit fails it unwinds with ``ROLLBACK TO``, ``RELEASE`` and a final ``rollback()``, and
each statement is settled (see ``tests/test_cleanup_settle_helper.py``), so the unwind knows what
each one did.

* A statement that completes while the caller is cancelled is not a failure. The remaining
  statements run, and the cancellation propagates without a quarantine.
* A statement that fails quarantines the store. A ``KeyboardInterrupt``, a ``SystemExit`` or a
  ``CancelledError`` the statement raised itself is then raised as itself, ahead of the error being
  unwound: a second Ctrl-C must not be demoted to the cause of the first error. Any other failure
  leaves the original error raised, chained from it.

The seven handlers that unwind are driven one by one: the outermost ``suspend_auto_commit`` window,
the unit's entry, the guarded write's savepoint, the self-opened transaction, the failed commit, and
the two delete units.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from tests._aiosqlite_worker import settle_quarantined_connection
from tests._cancel_unit_support import (
    GUARD_SECONDS,
    cancel_while_queued,
    drain,
    durable_rows,
    is_job,
    outcome_of,
    parked,
    run_in_task,
    starts,
    store_on_file,
    thought,
    waited,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

_THOUGHTS = "SELECT thought_id, content FROM thought ORDER BY thought_id"


@pytest.mark.parametrize(
    ("unwind_statement", "match"),
    [
        ("ROLLBACK TO", starts("ROLLBACK TO")),
        ("RELEASE", starts("RELEASE")),
        ("rollback", is_job("rollback")),
    ],
    ids=["rollback-to", "release", "rollback"],
)
async def test_a_cancellation_that_settles_during_the_unwind_is_not_a_failure(
    unwind_statement: str, match: Callable[[str], bool], tmp_path: Path
) -> None:
    """The body failed; the caller is cancelled while an unwind statement runs, and it completes."""
    path = tmp_path / "store.db"
    async with store_on_file(path) as (conn, store):
        await store.create_thought(thought("t-1"))
        before = durable_rows(path, _THOUGHTS)

        async def body_fails(*args: object, **kwargs: object) -> None:
            msg = "the body failed"
            raise RuntimeError(msg)

        store._read_back_thought = body_fails  # type: ignore[method-assign, assignment]
        async with parked(conn, match) as watch:
            task = run_in_task(store.update_thought("t-1", content="changed"))
            await cancel_while_queued(task, watch)
            outcome = await outcome_of(task)
            await drain(conn)

            # State first: the rest of the unwind ran, and nothing was quarantined.
            assert not store._connection_quarantined, (
                f"{unwind_statement}: {store._quarantine_reason}"
            )
            assert conn.in_transaction is False
            assert durable_rows(path, _THOUGHTS) == before
            # The cancellation outranks the error being unwound.
            assert isinstance(outcome, asyncio.CancelledError)

        await store.create_thought(thought("t-next"))
        assert [row[0] for row in durable_rows(path, _THOUGHTS)] == ["t-1", "t-next"]


# ---------------------------------------------------------------------------
# The seven handlers
# ---------------------------------------------------------------------------


@pytest.fixture
async def store_and_connection() -> AsyncIterator[tuple[SqliteEngravaCore, aiosqlite.Connection]]:
    """A store over an in-memory database that is always settled, quarantined or not."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    store._owns_connection = True
    await store.ensure_schema()
    await store.create_thought(thought("t1"))
    try:
        yield store, conn
    finally:
        if store._connection_quarantined:
            await settle_quarantined_connection(store, conn)
        else:
            await store.close()


def _fail_statements(
    monkeypatch: pytest.MonkeyPatch, conn: aiosqlite.Connection, failures: dict[str, BaseException]
) -> None:
    """Make every statement that starts with one of the keys raise its exception."""
    real_execute = conn.execute

    async def execute(sql: str, *args: object) -> object:
        for prefix, error in failures.items():
            if sql.startswith(prefix):
                raise error
        return await real_execute(sql, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(conn, "execute", execute)


def _fail_method(
    monkeypatch: pytest.MonkeyPatch, conn: object, name: str, error: BaseException
) -> None:
    async def fail() -> None:
        raise error

    monkeypatch.setattr(conn, name, fail)


@dataclasses.dataclass(frozen=True)
class _Handler:
    """One handler that unwinds: how to make it fail, and a fragment its reason must contain."""

    name: str
    fragment: str
    drive: Callable[..., Awaitable[None]]


async def _window(
    store: SqliteEngravaCore,
    conn: aiosqlite.Connection,
    patch: pytest.MonkeyPatch,
    error: BaseException,
    unwind: BaseException,
) -> None:
    _fail_method(patch, conn, "rollback", unwind)
    async with store.suspend_auto_commit():
        await conn.execute("BEGIN IMMEDIATE")
        raise error


async def _open_write_unit(
    store: SqliteEngravaCore,
    conn: aiosqlite.Connection,
    patch: pytest.MonkeyPatch,
    error: BaseException,
    unwind: BaseException,
) -> None:
    _fail_statements(patch, conn, {"SAVEPOINT": error})
    _fail_method(patch, conn, "rollback", unwind)
    await store._open_write_unit("unit_a", begin="IMMEDIATE", opened_transaction=True)


async def _write_readback_savepoint(
    store: SqliteEngravaCore,
    conn: aiosqlite.Connection,
    patch: pytest.MonkeyPatch,
    error: BaseException,
    unwind: BaseException,
) -> None:
    _fail_statements(patch, conn, {"ROLLBACK TO": unwind})
    async with store._write_readback_savepoint("unit_b", begin="IMMEDIATE"):
        raise error


async def _rollback_self_opened_transaction(
    store: SqliteEngravaCore,
    conn: aiosqlite.Connection,
    patch: pytest.MonkeyPatch,
    error: BaseException,
    unwind: BaseException,
) -> None:
    await conn.execute("BEGIN IMMEDIATE")
    _fail_method(patch, conn, "rollback", unwind)
    await store._rollback_self_opened_transaction(opened_transaction=True, exc=error)
    raise error


async def _commit_or_recover(
    store: SqliteEngravaCore,
    conn: aiosqlite.Connection,
    patch: pytest.MonkeyPatch,
    error: BaseException,
    unwind: BaseException,
) -> None:
    await conn.execute("BEGIN IMMEDIATE")
    _fail_method(patch, conn, "commit", error)
    _fail_method(patch, conn, "rollback", unwind)
    await store._commit_or_recover()


async def _delete_children(
    store: SqliteEngravaCore,
    conn: aiosqlite.Connection,
    patch: pytest.MonkeyPatch,
    error: BaseException,
    unwind: BaseException,
) -> None:
    _fail_statements(patch, conn, {"DELETE FROM edge": error, "ROLLBACK TO": unwind})
    await store._delete_thought_children_explicit("t1")


async def _delete_atomic(
    store: SqliteEngravaCore,
    conn: aiosqlite.Connection,
    patch: pytest.MonkeyPatch,
    error: BaseException,
    unwind: BaseException,
) -> None:
    _fail_statements(patch, conn, {"DELETE FROM thought": error, "ROLLBACK TO": unwind})
    await store._delete_thought_atomic("t1")


_HANDLERS = [
    _Handler("suspend-auto-commit", "outer transaction rollback failed", _window),
    _Handler("open-write-unit", "unit_a could not roll back", _open_write_unit),
    _Handler(
        "write-readback-savepoint",
        "unit_b could not unwind its savepoint",
        _write_readback_savepoint,
    ),
    _Handler("rollback-self-opened-transaction", "rollback", _rollback_self_opened_transaction),
    _Handler(
        "commit-or-recover", "commit failed and the compensating rollback", _commit_or_recover
    ),
    _Handler("delete-children", "delete_thought_children could not unwind", _delete_children),
    _Handler("delete-atomic", "delete_thought_atomic could not unwind", _delete_atomic),
]


@pytest.mark.parametrize("handler", _HANDLERS, ids=lambda handler: handler.name)
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit], ids=["keyboard", "exit"])
async def test_a_second_interrupt_during_the_unwind_propagates_as_itself(
    handler: _Handler,
    interrupt: type[BaseException],
    store_and_connection: tuple[SqliteEngravaCore, aiosqlite.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, conn = store_and_connection
    error = RuntimeError("the original failure")
    second = interrupt()

    with pytest.raises(interrupt) as caught:
        await handler.drive(store, conn, monkeypatch, error, second)

    # State first: the store is quarantined, with a reason that names what failed.
    assert store._connection_quarantined
    assert handler.fragment in (store._quarantine_reason or "")
    assert caught.value is second


@pytest.mark.parametrize("handler", _HANDLERS, ids=lambda handler: handler.name)
async def test_an_ordinary_unwind_failure_leaves_the_original_error_chained_from_it(
    handler: _Handler,
    store_and_connection: tuple[SqliteEngravaCore, aiosqlite.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, conn = store_and_connection
    error = RuntimeError("the original failure")
    unwind = OSError("the unwind failed")

    with pytest.raises(RuntimeError) as caught:
        await handler.drive(store, conn, monkeypatch, error, unwind)

    assert store._connection_quarantined
    assert handler.fragment in (store._quarantine_reason or "")
    assert caught.value is error
    assert caught.value.__cause__ is unwind


@pytest.mark.parametrize("handler", _HANDLERS, ids=lambda handler: handler.name)
async def test_a_cancellation_the_unwind_statement_raised_itself_outranks_the_error(
    handler: _Handler,
    store_and_connection: tuple[SqliteEngravaCore, aiosqlite.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, conn = store_and_connection
    error = RuntimeError("the original failure")
    cancellation = asyncio.CancelledError("the statement's own")

    with pytest.raises(asyncio.CancelledError) as caught:
        await handler.drive(store, conn, monkeypatch, error, cancellation)

    assert store._connection_quarantined
    assert caught.value is cancellation


async def test_a_cancellation_outranks_an_ordinary_failure_of_the_unwind_statement(
    tmp_path: Path,
) -> None:
    """The unwind statement fails while the caller is cancelled: the store is retired, and the
    cancellation wins."""
    path = tmp_path / "store.db"
    async with store_on_file(path) as (conn, store):
        await store.create_thought(thought("t-1"))
        entered = asyncio.Event()
        release = asyncio.Event()
        real_execute = conn.execute

        async def execute(sql: str, *args: object) -> object:
            if sql.startswith("ROLLBACK TO"):
                entered.set()
                await waited(release)
                msg = "the unwind statement failed"
                raise OSError(msg)
            return await real_execute(sql, *args)  # type: ignore[arg-type]

        async def body_fails(*args: object, **kwargs: object) -> None:
            msg = "the body failed"
            raise RuntimeError(msg)

        store._read_back_thought = body_fails  # type: ignore[method-assign, assignment]
        conn.execute = execute  # type: ignore[method-assign, assignment]
        try:
            task = run_in_task(store.update_thought("t-1", content="changed"))
            async with asyncio.timeout(GUARD_SECONDS):
                await waited(entered)
            task.cancel()
            await asyncio.sleep(0)
            release.set()
            outcome = await outcome_of(task)
        finally:
            conn.execute = real_execute  # type: ignore[method-assign]

        # The failed statement retires the store; the caller's cancellation outranks its error.
        assert store._connection_quarantined
        assert store._quarantine_reason == "update_thought_readback could not unwind its savepoint"
        assert isinstance(outcome, asyncio.CancelledError)
        assert outcome.__cause__ is None
