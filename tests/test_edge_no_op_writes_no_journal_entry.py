"""An edge edit that changes nothing writes no journal entry.

``update_edge`` appends its ``UPDATE_EDGE`` entry only when the call writes a column. A call whose
values equal the stored ones writes nothing, appends nothing and commits nothing, as
``update_action``'s no-op does; so does a repeated ``invalidate_edge``, which delegates to it, and
``UPDATE EDGE`` through MindQL. A real change, and a repair that replaces a damaged column, are
journaled as before.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from engrava import SqliteEngravaCore, StaleDataError
from engrava.mindql.parser import parse
from tests._corrupt_record_support import EDGE_DAMAGES, damage_edge
from tests._token_entity_support import (
    edge_token,
    entity_revision,
    entity_row,
    seed_graph,
)
from tests._token_support import connect as open_connection
from tests._token_support import count

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

_SPELLINGS_OF_THE_STORED_INSTANT = [
    "2030-01-01T00:00:00Z",
    "2030-01-01T00:00:00+00:00",
    "2030-01-01T01:00:00+01:00",
    "2030-01-01",
]


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection()
    await SqliteEngravaCore(conn).ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    """A journaled store holding the edge ``e-1`` (weight 0.5, valid until 2030-01-01)."""
    store = SqliteEngravaCore(db, journal_enabled=True)
    await seed_graph(store)
    return store


async def _edge_entries(db: aiosqlite.Connection) -> list[dict[str, object]]:
    """The delta of every ``UPDATE_EDGE`` entry, oldest first."""
    cursor = await db.execute(
        "SELECT delta FROM journal_entry WHERE mutation_type = 'UPDATE_EDGE' "
        "ORDER BY sequence_number"
    )
    return [json.loads(row[0]) for row in await cursor.fetchall()]


class TestANoOpUpdateEdge:
    @pytest.mark.parametrize(
        "changes",
        [{}, {"weight": 0.5}, {"metadata": {}}, {"weight": 0.5, "edge_type": "ASSOCIATED"}],
        ids=["no-field", "stored-weight", "stored-metadata", "two-stored-fields"],
    )
    async def test_it_appends_no_entry_bumps_no_revision_and_leaves_the_journal_valid(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, changes: dict[str, object]
    ) -> None:
        before_row = await entity_row(db, "edge", "e-1")
        journal_before = await count(db, "journal_entry")
        verified_before = await store.verify_journal()
        changes_before = db.total_changes

        returned = await store.update_edge("e-1", **changes)

        assert returned.weight == 0.5
        assert await count(db, "journal_entry") == journal_before
        assert await _edge_entries(db) == []
        assert await entity_revision(db, "edge", "e-1") == 0
        assert await entity_row(db, "edge", "e-1") == before_row
        assert db.total_changes == changes_before
        assert not db.in_transaction
        verified = await store.verify_journal()
        assert verified.valid
        assert verified.entries_checked == verified_before.entries_checked

    async def test_inside_a_callers_transaction_it_commits_nothing_of_the_callers(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await db.commit()
        journal_before = await count(db, "journal_entry")
        await db.execute("BEGIN")
        await db.execute("INSERT INTO _metadata (key, value) VALUES ('pending', '1')")
        assert db.in_transaction
        commits: list[int] = []
        original = db.commit

        async def commit() -> None:
            commits.append(1)
            await original()

        db.commit = commit  # type: ignore[method-assign]  # a spy on this connection's own method
        changes_before = db.total_changes

        await store.update_edge("e-1", weight=0.5)

        assert commits == []
        assert db.in_transaction
        assert db.total_changes == changes_before
        assert await count(db, "journal_entry") == journal_before
        await db.rollback()
        cursor = await db.execute("SELECT COUNT(*) FROM _metadata WHERE key = 'pending'")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 0, "the caller's rollback must undo the caller's own write"


class TestARepeatedInvalidateEdge:
    @pytest.mark.parametrize("spelling", _SPELLINGS_OF_THE_STORED_INSTANT)
    async def test_it_appends_no_entry_in_any_spelling_of_the_stored_instant(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, spelling: str
    ) -> None:
        journal_before = await count(db, "journal_entry")
        before_row = await entity_row(db, "edge", "e-1")

        await store.invalidate_edge("e-1", spelling)
        await store.invalidate_edge("e-1", spelling)

        assert await count(db, "journal_entry") == journal_before
        assert await entity_row(db, "edge", "e-1") == before_row
        assert await entity_revision(db, "edge", "e-1") == 0

    async def test_another_instant_is_journaled_once_and_repeating_it_is_not_journaled_again(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.invalidate_edge("e-1", "2031-01-01T00:00:00Z")
        await store.invalidate_edge("e-1", "2031-01-01T00:00:00Z")

        [entry] = await _edge_entries(db)
        assert entry["before"]["valid_until"] != entry["after"]["valid_until"]  # type: ignore[index]
        assert await entity_revision(db, "edge", "e-1") == 1


class TestANoOpUnderAToken:
    async def test_a_current_token_writes_and_appends_nothing_and_stays_valid(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await edge_token(store)
        journal_before = await count(db, "journal_entry")

        await store.update_edge("e-1", weight=0.5, expected_revision=token)

        assert await count(db, "journal_entry") == journal_before
        assert await entity_revision(db, "edge", "e-1") == 0
        await store.update_edge("e-1", weight=0.9, expected_revision=token)
        assert await entity_revision(db, "edge", "e-1") == 1

    async def test_a_stale_token_is_refused_and_appends_nothing(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        stale = await edge_token(store)
        await store.update_edge("e-1", weight=0.9)
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError):
            await store.update_edge("e-1", weight=0.9, expected_revision=stale)

        assert await count(db, "journal_entry") == journal_before


class TestANoOpThroughMindQL:
    async def test_update_edge_appends_nothing_and_the_outcome_row_is_unchanged(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await edge_token(store)
        journal_before = await count(db, "journal_entry")

        result = await store.execute_mindql(parse("UPDATE EDGE 'e-1' SET weight = 0.5"))

        assert result.rows == [
            {"command": "UPDATE", "entity": "edge", "id": "e-1", "revision": str(token)}
        ]
        assert await count(db, "journal_entry") == journal_before


class TestARealEdgeEditIsStillJournaled:
    async def test_one_changed_field_appends_one_entry(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.update_edge("e-1", weight=0.9)

        [entry] = await _edge_entries(db)
        assert entry["before"]["weight"] == 0.5  # type: ignore[index]
        assert entry["after"]["weight"] == 0.9  # type: ignore[index]
        assert "damaged_columns" not in entry
        assert await entity_revision(db, "edge", "e-1") == 1
        assert (await store.verify_journal()).valid

    async def test_a_stored_field_beside_a_changed_one_is_still_one_entry(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.update_edge("e-1", weight=0.5, decay_multiplier=2.0)

        [entry] = await _edge_entries(db)
        assert entry["after"]["decay_multiplier"] == 2.0  # type: ignore[index]

    @pytest.mark.parametrize("replacement", [{}, {"w": 3}], ids=["empty", "filled"])
    @pytest.mark.parametrize("damage", EDGE_DAMAGES, ids=repr)
    async def test_replacing_a_damaged_metadata_appends_one_entry_with_the_damaged_column(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        damage: object,
        replacement: dict[str, object],
    ) -> None:
        await damage_edge(db, "e-1", damage)  # type: ignore[arg-type]

        repaired = await store.update_edge("e-1", metadata=replacement)

        assert repaired.metadata == replacement
        [entry] = await _edge_entries(db)
        assert entry["damaged_columns"] == ["metadata_json"]
