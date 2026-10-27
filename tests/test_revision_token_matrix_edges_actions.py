"""The edge and action rows of the token matrix: which paths spend a held token, which do not.

A caller reads an edge or an action, something else runs, and the caller writes
with the token it holds. Whether that write is accepted is the contract:

* an actual ``update_action`` change, an actual ``update_edge`` change and an
  ``invalidate_edge`` that changes ``valid_until`` make the token stale;
* a ``update_action`` that changes nothing, an ``update_edge`` that changes
  nothing, and an ``invalidate_edge`` that repeats the stored ``valid_until``
  (in any accepted spelling) leave it valid: no ``UPDATE`` runs, though the
  edge calls still append a journal entry when journaling is on;
* deleting the thought an edge or action hangs on (a cascade) removes the row,
  so the next write raises today's not-found error, or ``StaleDataError`` if
  the delete lands after the write's own read;
* ``engrava restore`` into the same database makes the token stale through the
  epoch. That row is pinned in ``test_expected_revision_edges_actions_epoch.py``,
  next to the epoch cases.

Each case first proves the path really ran (an effect only that path produces,
or for a no-op, the call's own spy), so "still valid" cannot be the result of a
path that did nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import (
    ActionNotFoundError,
    ActionStatus,
    RevisionToken,
    SqliteEngravaCore,
    StaleDataError,
    VerificationStatus,
)
from tests._token_entity_support import (
    NEW_VALID_UNTIL,
    action_token,
    edge_token,
    entity_row,
    seed_graph,
)
from tests._token_support import connect as open_connection
from tests._token_support import count, intrude_after, spy_on

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import aiosqlite


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection(str(tmp_path / "matrix.db"), wal=True)
    await SqliteEngravaCore(conn).ensure_schema()
    await conn.commit()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    store = SqliteEngravaCore(db, journal_enabled=True)
    await seed_graph(store)
    await db.commit()
    return store


async def _write_action(store: SqliteEngravaCore, token: RevisionToken) -> None:
    await store.update_action(
        "a-1",
        verification_status=VerificationStatus.PARTIAL,
        expected_revision=token,
    )


async def _write_edge(store: SqliteEngravaCore, token: RevisionToken) -> None:
    await store.update_edge("e-1", decay_multiplier=0.5, expected_revision=token)


class TestPathsThatSpendTheToken:
    """A real change to the row makes the held token stale."""

    async def test_an_actual_update_action_change(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await action_token(store)

        await store.update_action("a-1", status=ActionStatus.EXECUTING)

        stored = await entity_row(db, "action", "a-1")
        assert stored is not None
        assert (stored["status"], stored["revision"]) == ("EXECUTING", 1)
        with pytest.raises(StaleDataError):
            await _write_action(store, token)

    async def test_an_actual_update_edge_change(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await edge_token(store)

        await store.update_edge("e-1", weight=0.9)

        stored = await entity_row(db, "edge", "e-1")
        assert stored is not None
        assert (stored["weight"], stored["revision"]) == (0.9, 1)
        with pytest.raises(StaleDataError):
            await _write_edge(store, token)

    async def test_an_invalidate_edge_that_changes_valid_until(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await edge_token(store)

        await store.invalidate_edge("e-1", NEW_VALID_UNTIL)

        stored = await entity_row(db, "edge", "e-1")
        assert stored is not None
        assert (stored["valid_until"], stored["revision"]) == ("2031-01-01T00:00:00+00:00", 1)
        with pytest.raises(StaleDataError):
            await _write_edge(store, token)


class TestPathsThatLeaveTheTokenValid:
    """A call that changes nothing runs no ``UPDATE``, so the token still names the row."""

    async def test_a_no_op_update_action(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await action_token(store)
        reads = spy_on(store, "_read_action_row_for_write")
        updates = spy_on(store, "_execute_revision_guarded_write")
        journal_before = await count(db, "journal_entry")

        await store.update_action("a-1", status=ActionStatus.PLANNED)

        assert len(reads) == 1
        assert updates == []
        assert await count(db, "journal_entry") == journal_before
        await _write_action(store, token)

    async def test_a_no_op_update_edge(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await edge_token(store)
        reads = spy_on(store, "_read_edge_row_for_write")
        updates = spy_on(store, "_execute_revision_guarded_write")
        journal_before = await count(db, "journal_entry")

        await store.update_edge("e-1", weight=0.5)

        assert len(reads) == 1
        assert updates == []
        assert await count(db, "journal_entry") == journal_before + 1
        await _write_edge(store, token)

    @pytest.mark.parametrize(
        "spelling",
        ["2030-01-01T00:00:00Z", "2030-01-01T00:00:00+00:00", "2030-01-01T01:00:00+01:00"],
    )
    async def test_an_invalidate_edge_that_repeats_the_stored_valid_until(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, spelling: str
    ) -> None:
        token = await edge_token(store)
        updates = spy_on(store, "_execute_revision_guarded_write")
        journal_before = await count(db, "journal_entry")

        await store.invalidate_edge("e-1", spelling)

        assert updates == []
        assert await count(db, "journal_entry") == journal_before + 1
        await _write_edge(store, token)


class TestDeletingTheThought:
    """A cascade removes the edge and the action; the token has nothing left to name."""

    async def test_the_next_edge_write_reports_the_not_found_error(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await edge_token(store)

        await store.delete_thought("t-1")

        assert await entity_row(db, "edge", "e-1") is None
        with pytest.raises(ValueError, match="Edge not found"):
            await _write_edge(store, token)

    async def test_the_next_action_write_reports_the_not_found_error(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await action_token(store)

        await store.delete_thought("t-1")

        assert await entity_row(db, "action", "a-1") is None
        with pytest.raises(ActionNotFoundError):
            await _write_action(store, token)

    async def test_a_delete_landing_after_the_edge_read_is_a_stale_write(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await edge_token(store)
        other = await open_connection(await _path_of(db), wal=True)
        try:

            async def delete_the_thought() -> None:
                await other.execute("DELETE FROM thought WHERE thought_id = 't-1'")
                await other.commit()

            fired = intrude_after(store, "_read_edge_row_for_write", delete_the_thought)

            with pytest.raises(StaleDataError):
                await _write_edge(store, token)

            assert fired
            assert await entity_row(db, "edge", "e-1") is None
        finally:
            await other.close()

    async def test_a_delete_landing_after_the_action_read_is_a_stale_write(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await action_token(store)
        other = await open_connection(await _path_of(db), wal=True)
        try:

            async def delete_the_thought() -> None:
                await other.execute("DELETE FROM thought WHERE thought_id = 't-1'")
                await other.commit()

            fired = intrude_after(store, "_read_action_row_for_write", delete_the_thought)

            with pytest.raises(StaleDataError):
                await _write_action(store, token)

            assert fired
            assert await entity_row(db, "action", "a-1") is None
        finally:
            await other.close()


async def _path_of(db: aiosqlite.Connection) -> str:
    cursor = await db.execute("PRAGMA database_list")
    rows = list(await cursor.fetchall())
    return str(rows[0]["file"])
