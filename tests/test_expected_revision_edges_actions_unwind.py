"""What a refused ``expected_revision`` leaves behind: no transaction open, no caller write lost.

Three stages, matching where a refusal can happen, for an edge and an action:

* (a) an early-check refusal, before any write unit opens. The read runs
  outside a transaction, so nothing is open and nothing is rolled back, and a
  caller's open window keeps its pending writes;
* (b) a refusal by the guarded write itself is covered next to the epoch cases
  in ``test_expected_revision_edges_actions_epoch.py``; here, the part only an
  action has: a refusal recomputes nothing;
* (c) an exception escaping a ``suspend_auto_commit()`` window rolls the window
  back as it always did, and one the caller catches keeps its earlier writes.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

import pytest

from engrava import ActionStatus, SqliteEngravaCore, StaleDataError, VerificationStatus
from engrava.domain.models._revision_token import decode_revision_token
from tests._token_entity_support import (
    ENTITY_METHODS,
    action_token,
    call_change,
    entity_row,
    move_the_row,
    seed_graph,
    token_for_method,
)
from tests._token_support import connect as open_connection
from tests._token_support import intrude_before, row_of, spy_on, thought

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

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
    store = SqliteEngravaCore(db, journal_enabled=True)
    await seed_graph(store)
    return store


def count_rollbacks(db: aiosqlite.Connection) -> list[int]:
    """Record every ``rollback()`` the connection receives and pass it through."""
    original = db.rollback
    seen: list[int] = []

    async def rollback() -> None:
        seen.append(1)
        await original()

    db.rollback = rollback  # type: ignore[method-assign]  # the spy wraps this connection's own method
    return seen


async def stale_refusal(store: SqliteEngravaCore, method: str) -> Refusal:
    """Make a token for the target of ``method`` stale, and return the call that is refused."""
    stale = await token_for_method(store, method)
    await move_the_row(store, method)

    async def refused(target: SqliteEngravaCore) -> object:
        return await call_change(target, method, stale)

    return refused


class TestStageA:
    """An early-check refusal, with no caller window."""

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_nothing_is_open_and_nothing_is_rolled_back(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        refused = await stale_refusal(store, method)
        rollbacks = count_rollbacks(db)

        with pytest.raises(StaleDataError):
            await refused(store)

        assert not db.in_transaction
        assert rollbacks == []

    @pytest.mark.parametrize("method", ENTITY_METHODS)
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

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_an_empty_window_stays_closed_to_the_refusal(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        """No probe transaction is opened by the early read, so an empty window stays empty."""
        refused = await stale_refusal(store, method)

        async with store.suspend_auto_commit():
            assert not db.in_transaction
            with pytest.raises(StaleDataError):
                await refused(store)
            assert not db.in_transaction


class TestARefusalRecomputesNothing:
    """``update_action``'s outcome recompute runs only after a successful guarded write."""

    async def _executing(self, store: SqliteEngravaCore) -> None:
        await store.update_action("a-1", status=ActionStatus.EXECUTING)

    async def test_control_a_change_without_a_token_recomputes_when_the_status_lands_terminal(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._executing(store)
        recomputes = spy_on(store, "_recompute_action_outcome")

        await store.update_action("a-1", status=ActionStatus.CONFIRMED)

        assert len(recomputes) == 1

    async def test_a_current_token_recomputes_when_the_status_lands_terminal(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._executing(store)
        token = await action_token(store)
        recomputes = spy_on(store, "_recompute_action_outcome")

        await store.update_action("a-1", status=ActionStatus.CONFIRMED, expected_revision=token)

        assert len(recomputes) == 1

    async def test_a_stale_token_refused_early_recomputes_nothing(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await self._executing(store)
        stale = await action_token(store)
        await store.update_action("a-1", verification_status=VerificationStatus.PARTIAL)
        before = await entity_row(db, "action", "a-1")
        thought_before = await row_of(db, "t-1")
        recomputes = spy_on(store, "_recompute_action_outcome")

        with pytest.raises(StaleDataError):
            await store.update_action("a-1", status=ActionStatus.CONFIRMED, expected_revision=stale)

        assert recomputes == []
        assert await entity_row(db, "action", "a-1") == before
        assert await row_of(db, "t-1") == thought_before

    async def test_a_guard_refusal_recomputes_nothing_either(self, tmp_path: Path) -> None:
        """A competing write between the early check and the write: refused, nothing recomputed."""
        path = str(tmp_path / "recompute.db")
        first = await open_connection(path, wal=True)
        other = await open_connection(path, wal=True)
        try:
            await SqliteEngravaCore(first).ensure_schema()
            store = SqliteEngravaCore(first, journal_enabled=True)
            await seed_graph(store)
            await self._executing(store)
            await first.commit()
            token = await action_token(store)

            async def compete() -> None:
                await other.execute(
                    "UPDATE action SET verification_status = 'FAILED', revision = revision + 1 "
                    "WHERE action_id = 'a-1'"
                )
                await other.commit()

            fired = intrude_before(store, "_execute_revision_guarded_write", compete)
            recomputes = spy_on(store, "_recompute_action_outcome")
            thought_before = await row_of(first, "t-1")

            with pytest.raises(StaleDataError):
                await store.update_action(
                    "a-1", status=ActionStatus.CONFIRMED, expected_revision=token
                )

            assert fired
            assert recomputes == []
            assert await row_of(first, "t-1") == thought_before
            stored = await entity_row(first, "action", "a-1")
            assert stored is not None
            assert stored["status"] == "EXECUTING"
            assert stored["revision"] == decode_revision_token(token).revision + 1
            assert not first.in_transaction
        finally:
            await first.close()
            await other.close()


class TestStageC:
    """An exception escaping the window rolls it back; a caught one keeps earlier writes."""

    @pytest.mark.parametrize("method", ENTITY_METHODS)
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

    @pytest.mark.parametrize("method", ENTITY_METHODS)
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
