"""A quarantine reason is constant text: it never formats the exceptions that caused it.

Six unwind paths used to build their quarantine reason with ``{exc!r}`` and ``{unwind_exc!r}``
before they quarantined. An exception whose ``__repr__`` raises made that f-string raise, so the
quarantine was skipped and a ``repr`` error escaped in place of the real failure. Each reason now
names its site and what failed, built from literals (and the savepoint name, itself a literal at
every call site). The exceptions still propagate exactly as before: the original error, chained
from the unwind failure, or a cancellation that outranks it.

Every path is driven through its own handler, by making the statement that fails the unit fail
and then the statement that unwinds it fail too.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    ConnectionQuarantinedError,
    CoreThoughtRecord,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
)
from tests._aiosqlite_worker import settle_quarantined_connection

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

_ORIGINAL_TEXT = "ORIGINAL-FAILURE-TEXT"
_UNWIND_TEXT = "UNWIND-FAILURE-TEXT"


class _ReprRaises(Exception):  # noqa: N818 -- a deliberately hostile test double
    """An exception whose own ``__repr__`` raises."""

    def __repr__(self) -> str:
        msg = "repr() exploded"
        raise RuntimeError(msg)


class _PlainError(Exception):
    """An exception with the default ``__repr__``."""


def _thought() -> CoreThoughtRecord:
    return CoreThoughtRecord(
        thought_id="t1",
        thought_type=ThoughtType.NOTE,
        essence="essence",
        content="Body.",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.CREATED,
        created_cycle=0,
        updated_cycle=0,
        source="test-suite",
    )


@pytest.fixture
async def store_and_connection() -> AsyncIterator[tuple[SqliteEngravaCore, aiosqlite.Connection]]:
    """A store over an in-memory database that is always settled, quarantined or not."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    store._owns_connection = True
    await store.ensure_schema()
    await store.create_thought(_thought())
    try:
        yield store, conn
    finally:
        if store._connection_quarantined:
            await settle_quarantined_connection(store, conn)
        else:
            await store.close()


def _fail_statements(
    monkeypatch: pytest.MonkeyPatch,
    conn: aiosqlite.Connection,
    failures: dict[str, BaseException],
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


@dataclass(frozen=True)
class _Site:
    """One unwind path: how to make it fail, and a fragment its reason must contain."""

    name: str
    fragment: str
    drive: Callable[
        [SqliteEngravaCore, aiosqlite.Connection, pytest.MonkeyPatch, BaseException, BaseException],
        Awaitable[None],
    ]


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


_SITES = [
    _Site("open-write-unit", "unit_a could not roll back", _open_write_unit),
    _Site(
        "write-readback-savepoint",
        "unit_b could not unwind its savepoint",
        _write_readback_savepoint,
    ),
    _Site("rollback-self-opened-transaction", "rollback", _rollback_self_opened_transaction),
    _Site("commit-or-recover", "commit failed and the compensating rollback", _commit_or_recover),
    _Site("delete-children", "delete_thought_children could not unwind", _delete_children),
    _Site("delete-atomic", "delete_thought_atomic could not unwind", _delete_atomic),
]


def _exceptions(error_type: type[Exception]) -> tuple[Exception, Exception]:
    return error_type(_ORIGINAL_TEXT), error_type(_UNWIND_TEXT)


@pytest.mark.parametrize("site", _SITES, ids=lambda site: site.name)
@pytest.mark.parametrize("error_type", [_ReprRaises, _PlainError], ids=["hostile-repr", "plain"])
async def test_a_failed_unwind_quarantines_with_a_constant_reason(
    site: _Site,
    error_type: type[Exception],
    store_and_connection: tuple[SqliteEngravaCore, aiosqlite.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, conn = store_and_connection
    error, unwind = _exceptions(error_type)

    with pytest.raises(error_type) as caught:
        await site.drive(store, conn, monkeypatch, error, unwind)

    # State first: the quarantine, then what the call raised.
    assert store._connection_quarantined
    reason = store._quarantine_reason
    assert reason is not None
    assert site.fragment in reason
    for forbidden in (_ORIGINAL_TEXT, _UNWIND_TEXT, error_type.__name__, "repr() exploded"):
        assert forbidden not in reason
    assert caught.value is error
    assert caught.value.__cause__ is unwind
    with pytest.raises(ConnectionQuarantinedError) as refused:
        await store.get_thought("t1")
    assert reason in str(refused.value)


@pytest.mark.parametrize("site", _SITES, ids=lambda site: site.name)
@pytest.mark.parametrize("error_type", [_ReprRaises, _PlainError], ids=["hostile-repr", "plain"])
async def test_a_cancellation_during_the_unwind_still_wins_over_the_failure(
    site: _Site,
    error_type: type[Exception],
    store_and_connection: tuple[SqliteEngravaCore, aiosqlite.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, conn = store_and_connection
    error = error_type(_ORIGINAL_TEXT)
    cancellation = asyncio.CancelledError(_UNWIND_TEXT)

    with pytest.raises(asyncio.CancelledError) as caught:
        await site.drive(store, conn, monkeypatch, error, cancellation)

    assert store._connection_quarantined
    reason = store._quarantine_reason
    assert reason is not None
    assert site.fragment in reason
    for forbidden in (_ORIGINAL_TEXT, _UNWIND_TEXT, error_type.__name__, "repr() exploded"):
        assert forbidden not in reason
    assert caught.value is cancellation
