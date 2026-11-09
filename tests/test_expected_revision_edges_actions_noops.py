"""A call that changes nothing, under a token: refused when stale, side-effect free when current.

``update_edge`` and ``update_action`` return the stored record untouched when the
change they are given equals what is stored. Without a token such a call cannot
go stale, because it issues no ``UPDATE``. With one, the early check runs
before the no-op short-circuit, so a stale token is refused rather than met with
a silent success; a current token lets the call return the stored record untouched.

``invalidate_edge`` that repeats the stored ``valid_until`` (in any spelling
that normalizes to it) is such a no-op too: it leaves a held token valid.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from engrava import SqliteEngravaCore, StaleDataError
from tests._token_entity_support import (
    OMITTED,
    TARGETS,
    action_token,
    call_change,
    call_noop,
    edge_token,
    entity_revision,
    entity_row,
    move_the_row,
    seed_graph,
    token_for_method,
)
from tests._token_support import connect as open_connection
from tests._token_support import count, spy_on

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

NOOP_METHODS = ["update_edge", "update_action"]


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


def count_commits(db: aiosqlite.Connection) -> list[int]:
    """Record every ``commit()`` the connection receives and pass it through."""
    original = db.commit
    seen: list[int] = []

    async def commit() -> None:
        seen.append(1)
        await original()

    db.commit = commit  # type: ignore[method-assign]  # the spy wraps this connection's own method
    return seen


class TestAStaleTokenOnANoOp:
    """The early check runs before the no-op short-circuit."""

    @pytest.mark.parametrize("method", NOOP_METHODS)
    async def test_it_is_refused_not_returned(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        table, entity_id = TARGETS[method]
        stale = await token_for_method(store, method)
        await move_the_row(store, method)
        before = await entity_row(db, table, entity_id)
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError) as caught:
            await call_noop(store, method, stale)

        assert await entity_row(db, table, entity_id) == before
        assert await count(db, "journal_entry") == journal_before
        assert caught.value.entity_id == entity_id

    @pytest.mark.parametrize("method", NOOP_METHODS)
    async def test_control_without_a_token_the_same_call_returns_the_stored_record(
        self, store: SqliteEngravaCore, method: str
    ) -> None:
        """Control: on that same state, the call with the keyword omitted is the silent success."""
        await move_the_row(store, method)

        returned = await call_noop(store, method, OMITTED)

        assert returned is not None


class TestACurrentTokenOnANoOp:
    """The stored record comes back, and the row and its revision stay as they were."""

    @pytest.mark.parametrize("method", NOOP_METHODS)
    async def test_it_returns_the_record_and_bumps_no_revision(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        table, entity_id = TARGETS[method]
        token = await token_for_method(store, method)
        before = await entity_row(db, table, entity_id)

        returned = await call_noop(store, method, token)

        assert await entity_row(db, table, entity_id) == before
        assert await entity_revision(db, table, entity_id) == 0
        read = await (
            store.get_edge_versioned(entity_id)
            if table == "edge"
            else store.get_action_versioned(entity_id)
        )
        assert read is not None
        assert returned == read.record

    @pytest.mark.parametrize("method", NOOP_METHODS)
    async def test_the_token_is_still_valid_afterwards(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        table, entity_id = TARGETS[method]
        token = await token_for_method(store, method)
        await call_noop(store, method, token)

        await call_change(store, method, token)

        assert await entity_revision(db, table, entity_id) == 1

    async def test_update_edge_journals_a_before_equals_after_entry(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await edge_token(store)
        journal_before = await count(db, "journal_entry")

        await call_noop(store, "update_edge", token)

        assert await count(db, "journal_entry") == journal_before + 1
        cursor = await db.execute(
            "SELECT mutation_type, target_id, delta FROM journal_entry "
            "ORDER BY sequence_number DESC LIMIT 1"
        )
        last = await cursor.fetchone()
        assert last is not None
        assert (last["mutation_type"], last["target_id"]) == ("UPDATE_EDGE", "e-1")
        stored = await store.get_edge_versioned("e-1")
        assert stored is not None
        delta = json.loads(last["delta"])
        assert delta["before"] == stored.record.model_dump(mode="json")
        assert delta["after"] == stored.record.model_dump(mode="json")

    async def test_update_edge_without_a_journal_writes_nothing(
        self, db: aiosqlite.Connection
    ) -> None:
        plain = SqliteEngravaCore(db)
        await seed_graph(plain)
        token = await edge_token(plain)
        commits = count_commits(db)

        await call_noop(plain, "update_edge", token)

        assert commits == []
        assert not db.in_transaction
        assert await count(db, "journal_entry") == 0


class TestAFreshActionNoOpIsFullySideEffectFree:
    """No journal entry, no recompute, and no commit of unrelated pending work."""

    async def test_no_journal_entry_and_no_outcome_recompute(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await action_token(store)
        journal_before = await count(db, "journal_entry")
        recomputes = spy_on(store, "_recompute_action_outcome")

        await call_noop(store, "update_action", token)

        assert await count(db, "journal_entry") == journal_before
        assert recomputes == []

    async def test_pending_work_outside_any_window_is_neither_committed_nor_closed(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await action_token(store)
        await db.commit()
        await db.execute("INSERT INTO _metadata (key, value) VALUES ('pending', '1')")
        assert db.in_transaction
        commits = count_commits(db)

        await call_noop(store, "update_action", token)

        assert commits == []
        assert db.in_transaction
        await db.rollback()
        cursor = await db.execute("SELECT value FROM _metadata WHERE key = 'pending'")
        assert await cursor.fetchone() is None

    async def _real_change_with_pending_work(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, token: object
    ) -> None:
        """Run a real ``update_action`` change over pending work, and assert it was flushed."""
        await db.commit()
        await db.execute("INSERT INTO _metadata (key, value) VALUES ('pending', '1')")
        commits = count_commits(db)

        await call_change(store, "update_action", token)

        assert commits
        assert not db.in_transaction
        cursor = await db.execute("SELECT value FROM _metadata WHERE key = 'pending'")
        assert await cursor.fetchone() is not None

    async def test_control_a_real_change_without_a_token_does_commit(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """The commit spy sees commits, and a write that wrote flushes the pending work."""
        await self._real_change_with_pending_work(store, db, OMITTED)

    async def test_a_real_change_under_a_current_token_does_commit(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await self._real_change_with_pending_work(store, db, await action_token(store))


class TestInvalidateEdgeRepeatingTheStoredInstant:
    """It changes no column, so a held token stays valid."""

    @pytest.mark.parametrize(
        "spelling",
        [
            "2030-01-01T00:00:00Z",
            "2030-01-01T00:00:00+00:00",
            "2030-01-01T01:00:00+01:00",
            "2030-01-01",
        ],
    )
    async def test_the_token_survives_and_no_update_runs(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, spelling: str
    ) -> None:
        token = await edge_token(store)
        before = await entity_row(db, "edge", "e-1")
        journal_before = await count(db, "journal_entry")
        updates = spy_on(store, "_execute_revision_guarded_write")

        returned = await store.invalidate_edge("e-1", spelling)
        again = await store.invalidate_edge("e-1", spelling, expected_revision=token)

        assert updates == []
        assert await entity_row(db, "edge", "e-1") == before
        assert returned == again
        # The journal still records each call, as for any edge edit that changes nothing.
        assert await count(db, "journal_entry") == journal_before + 2
        # The token is still current: a real change with it is accepted.
        await store.update_edge("e-1", weight=0.9, expected_revision=token)
        assert await entity_revision(db, "edge", "e-1") == 1

    async def test_a_changed_instant_does_make_the_token_stale(
        self, store: SqliteEngravaCore
    ) -> None:
        """Contrast: the same call with another instant is a write and spends the token."""
        token = await edge_token(store)

        await store.invalidate_edge("e-1", "2031-01-01T00:00:00Z")

        with pytest.raises(StaleDataError):
            await store.update_edge("e-1", weight=0.9, expected_revision=token)
