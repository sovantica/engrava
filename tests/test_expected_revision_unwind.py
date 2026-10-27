"""What a refused ``expected_revision`` leaves behind: no transaction open, no caller write lost.

Three stages, matching where a refusal can happen:

* (a) an early-check refusal, before any write unit opens. In ``update_thought``,
  ``restore_thought`` and ``invalidate_thought`` the read runs outside a
  transaction, so nothing is open and nothing is rolled back, and a caller's
  open window keeps its pending writes. In ``upsert_by_hash`` the refusal
  happens inside the content-hash probe's own ``BEGIN IMMEDIATE`` and must end
  it before raising, also inside an otherwise empty caller window, where the
  probe's exception handler does not;
* (b) a refusal by the guarded write itself is covered next to the epoch cases
  in ``test_expected_revision_epoch.py``;
* (c) an exception escaping a ``suspend_auto_commit()`` window rolls the window
  back as it always did, and one the caller catches keeps its earlier writes.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

import pytest

from engrava import InvalidRevisionTokenError, SqliteEngravaCore, StaleDataError
from tests._token_support import (
    METHODS,
    call,
    move_the_row,
    row_of,
    seed,
    thought,
    token_for,
)
from tests._token_support import connect as open_connection

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

Refusal = Callable[[SqliteEngravaCore], Awaitable[object]]


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection()
    await SqliteEngravaCore(conn).ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    return SqliteEngravaCore(db, journal_enabled=True)


def count_rollbacks(db: aiosqlite.Connection) -> list[int]:
    """Record every ``rollback()`` the connection receives and pass it through."""
    original = db.rollback
    seen: list[int] = []

    async def rollback() -> None:
        seen.append(1)
        await original()

    db.rollback = rollback  # type: ignore[method-assign]
    return seen


async def stale_refusal(store: SqliteEngravaCore, method: str) -> Refusal:
    """Seed ``t-1``, make a token for it stale, and return the call that will be refused."""
    await seed(store, method)
    stale = await token_for(store)
    await move_the_row(store)

    async def refused(target: SqliteEngravaCore) -> object:
        return await call(target, method, stale)

    return refused


async def upsert_refusals(store: SqliteEngravaCore) -> dict[str, Refusal]:
    """The three early refusals of ``upsert_by_hash``: a miss, another row, a stale token."""
    await store.create_thought(thought("t-1"))
    await store.create_thought(thought("t-2"))
    token_1 = await token_for(store, "t-1")
    token_2 = await token_for(store, "t-2")
    stale = token_1
    await store.update_thought("t-1", priority="P1")

    async def miss(target: SqliteEngravaCore) -> object:
        return await target.upsert_by_hash(
            thought("new", content="content nobody stored"),
            expected_revision=token_2,
        )

    async def another_row(target: SqliteEngravaCore) -> object:
        return await target.upsert_by_hash(
            thought("c", content="content of t-1", essence="x"),
            expected_revision=token_2,
        )

    async def stale_token(target: SqliteEngravaCore) -> object:
        return await target.upsert_by_hash(
            thought("c", content="content of t-1", essence="x"),
            expected_revision=stale,
        )

    return {"miss": miss, "another-row": another_row, "stale-token": stale_token}


UPSERT_ERRORS = {
    "miss": StaleDataError,
    "another-row": InvalidRevisionTokenError,
    "stale-token": StaleDataError,
}


class TestStageA:
    """An early-check refusal, with no caller window."""

    @pytest.mark.parametrize("method", ["update_thought", "restore_thought", "invalidate_thought"])
    async def test_nothing_is_open_and_nothing_is_rolled_back(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        refused = await stale_refusal(store, method)
        rollbacks = count_rollbacks(db)

        with pytest.raises(StaleDataError):
            await refused(store)

        assert not db.in_transaction
        assert rollbacks == []

    @pytest.mark.parametrize("kind", sorted(UPSERT_ERRORS))
    async def test_the_upsert_probe_transaction_is_closed(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, kind: str
    ) -> None:
        refusal = (await upsert_refusals(store))[kind]

        with pytest.raises(UPSERT_ERRORS[kind]):
            await refusal(store)

        assert not db.in_transaction

    @pytest.mark.parametrize("kind", sorted(UPSERT_ERRORS))
    async def test_the_upsert_refusal_inside_an_empty_window_closes_the_probe_before_the_exit(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, kind: str
    ) -> None:
        """The probe's own handler skips the rollback in a window; the refusal can't rely on it."""
        refusal = (await upsert_refusals(store))[kind]

        async with store.suspend_auto_commit():
            assert not db.in_transaction
            with pytest.raises(UPSERT_ERRORS[kind]):
                await refusal(store)
            assert not db.in_transaction

    @pytest.mark.parametrize("kind", sorted(UPSERT_ERRORS))
    async def test_the_upsert_refusal_leaves_a_callers_pending_write_alone(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, kind: str
    ) -> None:
        refusal = (await upsert_refusals(store))[kind]

        async with store.suspend_auto_commit():
            await store.create_thought(thought("pending"))
            assert db.in_transaction
            with pytest.raises(UPSERT_ERRORS[kind]):
                await refusal(store)
            assert db.in_transaction
            assert await row_of(db, "pending") is not None

        assert not db.in_transaction
        assert await row_of(db, "pending") is not None


class TestInsideACallerWindow:
    """The early read opens nothing, so a refusal cannot disturb a window's transaction."""

    @pytest.mark.parametrize("method", ["update_thought", "restore_thought", "invalidate_thought"])
    async def test_the_windows_transaction_is_still_open_and_holds_its_write(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        refused = await stale_refusal(store, method)
        rollbacks = count_rollbacks(db)

        async with store.suspend_auto_commit():
            await store.create_thought(thought("pending"))
            with pytest.raises(StaleDataError):
                await refused(store)
            assert db.in_transaction
            assert await row_of(db, "pending") is not None
            assert rollbacks == []

        assert not db.in_transaction
        assert await row_of(db, "pending") is not None


class TestStageC:
    """An exception escaping the window rolls it back; a caught one keeps earlier writes."""

    @pytest.mark.parametrize("method", METHODS)
    async def test_an_uncaught_stale_error_rolls_the_window_back(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        refused = await stale_refusal(store, method)

        async def window() -> None:
            async with store.suspend_auto_commit():
                await store.create_thought(thought("pending"))
                await refused(store)

        with pytest.raises(StaleDataError):
            await window()

        assert not db.in_transaction
        assert await row_of(db, "pending") is None

    @pytest.mark.parametrize("method", METHODS)
    async def test_a_caught_stale_error_keeps_the_earlier_writes(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        refused = await stale_refusal(store, method)

        async with store.suspend_auto_commit():
            await store.create_thought(thought("pending"))
            with pytest.raises(StaleDataError):
                await refused(store)

        assert not db.in_transaction
        assert await row_of(db, "pending") is not None
