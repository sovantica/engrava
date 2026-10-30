"""A damaged record stays repairable: replace the damage, or delete the record.

``update_thought(id, metadata=...)``, ``update_thought(id, provenance=...)``, both
together, ``update_edge(id, metadata=...)``, ``delete_thought`` and ``delete_edge`` work on
a damaged row and write what the caller gives. Every damaged column the caller supplies is
written, never compared, so ``metadata={}`` and ``provenance=None`` (equal to the emptied
old value) still land. Where a journal before-image is kept, each damaged column appears
empty and the delta lists it under ``damaged_columns``; no journal entry holds stored text.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from engrava import (
    CorruptRecordError,
    ProvenanceContext,
    SqliteEngravaCore,
)
from tests._corrupt_record_support import (
    EDGE_DAMAGES,
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    damage_edge,
    damage_thought,
    edge,
    new_store,
    open_connection,
    raw_cells,
    thought,
)
from tests._corrupt_record_writes_support import world

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

_METADATA_ONLY = [d for d in THOUGHT_DAMAGES if d.columns == ("metadata_json",)]
_PROVENANCE_ONLY = [d for d in THOUGHT_DAMAGES if d.columns == ("provenance",)]
_BOTH = [d for d in THOUGHT_DAMAGES if len(d.columns) == 2]
_REPAIRED_COLUMNS = {"metadata_json", "provenance", "revision", "updated_at"}


@pytest.fixture(params=[False, True], ids=["journal-off", "journal-on"])
def journaling(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


@pytest.fixture
async def store(conn: aiosqlite.Connection, journaling: bool) -> SqliteEngravaCore:
    s = await new_store(conn, journaling=journaling)
    await s.create_thought(thought("damaged", provenance=ProvenanceContext(actor_id="actor")))
    await s.create_thought(thought("healthy"))
    return s


async def _journal(conn: aiosqlite.Connection, mutation: str) -> list[dict[str, object]]:
    cursor = await conn.execute(
        "SELECT delta FROM journal_entry WHERE mutation_type = ? ORDER BY sequence_number",
        (mutation,),
    )
    return [json.loads(row[0]) for row in await cursor.fetchall()]


async def _journal_text(conn: aiosqlite.Connection) -> str:
    cursor = await conn.execute("SELECT mutation_type, target_id, delta FROM journal_entry")
    return " ".join(" ".join(str(c) for c in row) for row in await cursor.fetchall())


def _only_the_repaired_columns_moved(
    before: tuple[object, ...], after: tuple[object, ...], names: list[str]
) -> None:
    moved = {name for name, a, b in zip(names, before, after, strict=True) if a != b}
    assert moved <= _REPAIRED_COLUMNS


async def _column_names(conn: aiosqlite.Connection, table: str) -> list[str]:
    cursor = await conn.execute(f"PRAGMA table_info({table})")
    return [row[1] for row in await cursor.fetchall()]


class TestRepairingAThought:
    @pytest.mark.parametrize(
        "replacement", [{}, {"k": "v", "n": {"x": 1}}], ids=["empty", "filled"]
    )
    @pytest.mark.parametrize("damage", _METADATA_ONLY, ids=repr)
    async def test_replacing_the_metadata_repairs_the_row(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        journaling: bool,
        damage: Damage,
        replacement: dict[str, object],
    ) -> None:
        await damage_thought(conn, "damaged", damage)
        before = await raw_cells(conn, "thought", "damaged")

        repaired = await store.update_thought("damaged", metadata=replacement)

        assert repaired.metadata == replacement
        read_back = await store.get_thought("damaged")
        assert read_back is not None
        assert read_back.metadata == replacement
        assert read_back.provenance == ProvenanceContext(actor_id="actor")
        after = await raw_cells(conn, "thought", "damaged")
        _only_the_repaired_columns_moved(before, after, await _column_names(conn, "thought"))
        if journaling:
            entry = (await _journal(conn, "UPDATE_THOUGHT"))[-1]
            assert entry["before"]["metadata"] == {}  # type: ignore[index]
            assert entry["damaged_columns"] == ["metadata_json"]
            assert SENTINEL not in await _journal_text(conn)

    @pytest.mark.parametrize("replacement", [None, ProvenanceContext(actor_id="new")])
    @pytest.mark.parametrize("damage", _PROVENANCE_ONLY, ids=repr)
    async def test_replacing_the_provenance_repairs_the_row(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        journaling: bool,
        damage: Damage,
        replacement: ProvenanceContext | None,
    ) -> None:
        await damage_thought(conn, "damaged", damage)

        repaired = await store.update_thought("damaged", provenance=replacement)

        assert repaired.provenance == replacement
        read_back = await store.get_thought("damaged")
        assert read_back is not None
        assert read_back.provenance == replacement
        if journaling:
            entries = await _journal(conn, "UPDATE_THOUGHT")
            entry = entries[-1]
            assert entry["before"]["provenance"] is None  # type: ignore[index]
            assert entry["damaged_columns"] == ["provenance"]
            assert SENTINEL not in await _journal_text(conn)

    @pytest.mark.parametrize("damage", _BOTH, ids=repr)
    async def test_both_columns_are_replaced_together(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        journaling: bool,
        damage: Damage,
    ) -> None:
        await damage_thought(conn, "damaged", damage)

        repaired = await store.update_thought("damaged", metadata={}, provenance=None)

        assert (repaired.metadata, repaired.provenance) == ({}, None)
        assert (await store.get_thought("damaged")) is not None
        if journaling:
            entry = (await _journal(conn, "UPDATE_THOUGHT"))[-1]
            assert entry["damaged_columns"] == ["metadata_json", "provenance"]
            assert SENTINEL not in await _journal_text(conn)

    async def test_a_repair_may_change_other_fields_too(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await damage_thought(conn, "damaged", _METADATA_ONLY[0])

        repaired = await store.update_thought("damaged", metadata={}, essence="new essence")

        assert repaired.essence == "new essence"

    async def test_an_undamaged_column_that_is_supplied_is_compared_as_before(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """Control: on a healthy row an equal replacement is still no change to that column."""
        before = await raw_cells(conn, "thought", "healthy")

        await store.update_thought("healthy", metadata={})
        after = await raw_cells(conn, "thought", "healthy")

        names = await _column_names(conn, "thought")
        moved = {n for n, a, b in zip(names, before, after, strict=True) if a != b}
        assert "metadata_json" not in moved

    async def test_a_repair_that_leaves_the_other_column_damaged_raises_and_writes_nothing(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await damage_thought(conn, "damaged", _BOTH[0])
        before = await world(conn)

        with pytest.raises(CorruptRecordError):
            await store.update_thought("damaged", metadata={})

        assert await world(conn) == before

    async def test_delete_removes_a_damaged_thought(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, journaling: bool
    ) -> None:
        await damage_thought(conn, "damaged", _BOTH[0])

        assert await store.delete_thought("damaged") is True

        cursor = await conn.execute("SELECT COUNT(*) FROM thought WHERE thought_id='damaged'")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 0
        if journaling:
            entry = (await _journal(conn, "DELETE_THOUGHT"))[-1]
            assert entry["before"]["metadata"] == {}  # type: ignore[index]
            assert entry["before"]["provenance"] is None  # type: ignore[index]
            assert entry["damaged_columns"] == ["metadata_json", "provenance"]
            assert entry["after"] is None
            assert SENTINEL not in await _journal_text(conn)
            assert (await store.verify_journal()).valid

    @pytest.mark.parametrize("damage", THOUGHT_DAMAGES, ids=repr)
    async def test_delete_removes_every_kind_of_damage(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, journaling: bool, damage: Damage
    ) -> None:
        await damage_thought(conn, "damaged", damage)

        assert await store.delete_thought("damaged") is True

        assert await store.get_thought("damaged") is None
        if journaling:
            entry = (await _journal(conn, "DELETE_THOUGHT"))[-1]
            assert entry["damaged_columns"] == list(damage.columns)
            assert SENTINEL not in await _journal_text(conn)

    async def test_a_conditional_delete_with_a_token_taken_before_the_damage(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, journaling: bool
    ) -> None:
        versioned = await store.get_thought_versioned("damaged")
        assert versioned is not None
        await conn.execute("UPDATE thought SET revision = revision WHERE thought_id = 'damaged'")
        await damage_thought(conn, "damaged", _METADATA_ONLY[0])

        assert await store.delete_thought("damaged", expected_revision=versioned.token) is True

        if journaling:
            entry = (await _journal(conn, "DELETE_THOUGHT"))[-1]
            assert entry["damaged_columns"] == ["metadata_json"]
            assert SENTINEL not in await _journal_text(conn)


class TestRepairingAnEdge:
    @pytest.fixture
    async def edge_store(self, store: SqliteEngravaCore) -> SqliteEngravaCore:
        await store.create_edge(edge("damaged-edge", "damaged", "healthy"))
        return store

    @pytest.mark.parametrize("replacement", [{}, {"w": 3}], ids=["empty", "filled"])
    @pytest.mark.parametrize("damage", EDGE_DAMAGES, ids=repr)
    async def test_replacing_the_metadata_repairs_the_edge(
        self,
        edge_store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        journaling: bool,
        damage: Damage,
        replacement: dict[str, object],
    ) -> None:
        await damage_edge(conn, "damaged-edge", damage)

        repaired = await edge_store.update_edge("damaged-edge", metadata=replacement)

        assert repaired.metadata == replacement
        [read_back] = [
            e for e in await edge_store.get_edges("healthy") if e.edge_id == "damaged-edge"
        ]
        assert read_back.metadata == replacement
        if journaling:
            entry = (await _journal(conn, "UPDATE_EDGE"))[-1]
            assert entry["before"]["metadata"] == {}  # type: ignore[index]
            assert entry["damaged_columns"] == ["metadata_json"]
            assert SENTINEL not in await _journal_text(conn)

    @pytest.mark.parametrize("damage", EDGE_DAMAGES, ids=repr)
    async def test_delete_edge_removes_a_damaged_edge(
        self,
        edge_store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        journaling: bool,
        damage: Damage,
    ) -> None:
        await damage_edge(conn, "damaged-edge", damage)

        assert await edge_store.delete_edge("damaged-edge") is True

        assert await edge_store.get_edges("healthy") == []
        if journaling:
            entry = (await _journal(conn, "DELETE_EDGE"))[-1]
            assert entry["before"]["metadata_json"] == "{}"  # type: ignore[index]
            assert entry["damaged_columns"] == ["metadata_json"]
            assert entry["before"]["edge_id"] == "damaged-edge"  # type: ignore[index]
            assert SENTINEL not in await _journal_text(conn)

    async def test_a_healthy_edge_deletion_journals_its_raw_row_as_before(
        self,
        edge_store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        journaling: bool,
    ) -> None:
        """Control: the image of a decodable edge is the raw row, metadata as text, no extra key."""
        await edge_store.create_edge(edge("ok-edge", "healthy", "damaged", metadata={"k": "v"}))

        await edge_store.delete_edge("ok-edge")

        if journaling:
            entry = (await _journal(conn, "DELETE_EDGE"))[-1]
            assert entry["before"]["metadata_json"] == '{"k": "v"}'  # type: ignore[index]
            assert "damaged_columns" not in entry
