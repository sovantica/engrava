"""Every read that hydrates a damaged thought or edge raises ``CorruptRecordError``.

The stored payload of a hand-damaged row (invalid UTF-8 as TEXT, JSON that is not an
object, a nested array, a provenance that is not a provenance object, both columns at
once) is named by the row's kind, id, columns and cause types. The error, its traceback
and every log record carry none of the stored text, and the original failure is attached
neither as cause nor as context. ``get_thought`` and ``get_thought_versioned`` stage no
access for a record they refuse. Decodable rows read as before, in each database encoding.
"""

from __future__ import annotations

import logging
import traceback
from typing import TYPE_CHECKING

import pytest

from engrava import CorruptRecordError, SqliteEngravaCore
from tests._corrupt_record_support import (
    EDGE_DAMAGES,
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    RecordingHandler,
    damage_edge,
    damage_thought,
    edge,
    new_store,
    open_connection,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    import aiosqlite


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


@pytest.fixture
async def store(conn: aiosqlite.Connection) -> SqliteEngravaCore:
    return await new_store(conn, access_tracking_enabled=True)


@pytest.fixture
def log() -> RecordingHandler:
    """Every record any engrava logger emits, at DEBUG, formatted as a deployment would."""
    handler = RecordingHandler()
    logger = logging.getLogger("engrava")
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(previous)


def _assert_named(
    error: CorruptRecordError, kind: str, record_id: str, damage: Damage, log: RecordingHandler
) -> None:
    assert (error.record_kind, error.record_id) == (kind, record_id)
    assert error.columns == damage.columns
    assert error.cause_types == damage.cause_types
    assert error.repair_blocked is False
    assert SENTINEL not in str(error)
    assert SENTINEL not in "".join(traceback.format_exception(error))
    assert error.__cause__ is None
    assert error.__context__ is None
    assert all(SENTINEL not in line for line in log.formatted())


# The seven reads of the thought table that hydrate a row, each as a callable.
_THOUGHT_READS: dict[str, Callable[[SqliteEngravaCore], Awaitable[object]]] = {
    "get_thought": lambda s: s.get_thought("damaged"),
    "get_thought_versioned": lambda s: s.get_thought_versioned("damaged"),
    "get_thoughts": lambda s: s.get_thoughts(["z-3", "damaged", "z-1"]),
    "list_thoughts": lambda s: s.list_thoughts(limit=50),
    "list_thoughts_filtered": lambda s: s.list_thoughts(thought_type="NOTE", limit=50),
    "list_thoughts_page_two": lambda s: s.list_thoughts(limit=2, offset=2),
    "_read_back_thought": lambda s: s._read_back_thought("damaged"),
}


async def _seed_thoughts(
    store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
) -> None:
    """Three healthy rows that sort ahead of the damaged one, and the damaged one last."""
    for name in ("z-3", "z-2", "z-1"):
        await store.create_thought(thought(name))
    await store.create_thought(thought("damaged"))
    await damage_thought(conn, "damaged", damage)


class TestThoughtReads:
    @pytest.mark.parametrize("read", sorted(_THOUGHT_READS))
    @pytest.mark.parametrize("damage", THOUGHT_DAMAGES, ids=repr)
    async def test_a_read_that_hydrates_the_row_names_it(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        log: RecordingHandler,
        read: str,
        damage: Damage,
    ) -> None:
        await _seed_thoughts(store, conn, damage)

        with pytest.raises(CorruptRecordError) as caught:
            await _THOUGHT_READS[read](store)

        _assert_named(caught.value, "thought", "damaged", damage, log)

    async def test_a_page_that_does_not_hold_the_row_reads_normally(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await _seed_thoughts(store, conn, THOUGHT_DAMAGES[1])

        first_page = await store.list_thoughts(limit=2, offset=0)

        assert [t.thought_id for t in first_page] == ["z-3", "z-2"]

    @pytest.mark.parametrize("read", ["get_thought", "get_thought_versioned"])
    @pytest.mark.parametrize("damage", THOUGHT_DAMAGES[:4], ids=repr)
    async def test_a_refused_record_stages_no_access(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        read: str,
        damage: Damage,
    ) -> None:
        await store.create_thought(thought("healthy"))
        await store.create_thought(thought("damaged"))
        await damage_thought(conn, "damaged", damage)

        with pytest.raises(CorruptRecordError):
            await _THOUGHT_READS[read](store)
        flushed = await store.flush_access_buffer()

        cursor = await conn.execute("SELECT access_count FROM thought WHERE thought_id='damaged'")
        row = await cursor.fetchone()
        assert row is not None
        assert (flushed, row[0]) == (0, 0)

    @pytest.mark.parametrize("read", ["get_thought", "get_thought_versioned"])
    async def test_control_a_healthy_record_stages_its_access(
        self, store: SqliteEngravaCore, read: str
    ) -> None:
        await store.create_thought(thought("damaged"))

        await _THOUGHT_READS[read](store)

        assert await store.flush_access_buffer() == 1

    async def test_the_error_names_both_columns_of_a_doubly_damaged_row(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        both = next(d for d in THOUGHT_DAMAGES if d.name == "both-columns")
        await store.create_thought(thought("damaged"))
        await damage_thought(conn, "damaged", both)

        with pytest.raises(CorruptRecordError) as caught:
            await store.get_thought("damaged")

        assert caught.value.columns == ("metadata_json", "provenance")


_EDGE_READS: dict[str, Callable[[SqliteEngravaCore], Awaitable[object]]] = {
    "get_edges_both": lambda s: s.get_edges("a"),
    "get_edges_out": lambda s: s.get_edges("a", direction="OUT"),
    "get_edges_in": lambda s: s.get_edges("b", direction="IN"),
    "get_edges_limited": lambda s: s.get_edges("a", limit=5),
    "list_edges": lambda s: s.list_edges(limit=50),
    "get_edge_versioned": lambda s: s.get_edge_versioned("damaged"),
    "_read_back_edge": lambda s: s._read_back_edge("damaged"),
}


class TestEdgeReads:
    @pytest.mark.parametrize("read", sorted(_EDGE_READS))
    @pytest.mark.parametrize("damage", EDGE_DAMAGES, ids=repr)
    async def test_a_read_that_hydrates_the_edge_names_it(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        log: RecordingHandler,
        read: str,
        damage: Damage,
    ) -> None:
        await store.create_thought(thought("a"))
        await store.create_thought(thought("b"))
        await store.create_edge(edge("damaged", "a", "b"))
        await damage_edge(conn, "damaged", damage)

        with pytest.raises(CorruptRecordError) as caught:
            await _EDGE_READS[read](store)

        _assert_named(caught.value, "edge", "damaged", damage, log)

    async def test_an_edge_listing_names_the_damaged_edge_among_healthy_ones(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await store.create_thought(thought("a"))
        await store.create_thought(thought("b"))
        await store.create_thought(thought("c"))
        await store.create_edge(edge("ok-1", "a", "b"))
        await store.create_edge(edge("damaged", "a", "c"))
        await damage_edge(conn, "damaged", EDGE_DAMAGES[0])

        with pytest.raises(CorruptRecordError) as caught:
            await store.get_edges("a")

        assert caught.value.record_id == "damaged"
        assert [e.edge_id for e in await store.get_edges("b")] == ["ok-1"]


@pytest.mark.parametrize("pragma", ["UTF-8", "UTF-16le", "UTF-16be"])
class TestEveryDatabaseEncoding:
    """A decodable row reads as before, and a damaged one is named, whatever the encoding."""

    async def _store(self, pragma: str) -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
        connection = await open_connection()
        await connection.execute(f'PRAGMA encoding = "{pragma}"')
        return connection, await new_store(connection)

    async def test_a_healthy_thought_and_edge_read_as_before(self, pragma: str) -> None:
        connection, store = await self._store(pragma)
        try:
            await store.create_thought(thought("a", metadata={"k": "v"}))
            await store.create_thought(thought("b"))
            await store.create_edge(edge("e", "a", "b", metadata={"w": 1}))

            assert (await store.get_thought("a")) is not None
            assert [t.thought_id for t in await store.list_thoughts(limit=5)] == ["b", "a"]
            assert (await store.get_edges("a"))[0].metadata == {"w": 1}
        finally:
            await connection.close()

    async def test_a_damaged_edge_is_named(self, pragma: str) -> None:
        connection, store = await self._store(pragma)
        try:
            await store.create_thought(thought("a"))
            await store.create_thought(thought("b"))
            await store.create_edge(edge("damaged", "a", "b"))
            await damage_edge(connection, "damaged", EDGE_DAMAGES[1])

            with pytest.raises(CorruptRecordError) as caught:
                await store.get_edges("a")

            assert (caught.value.record_kind, caught.value.record_id) == ("edge", "damaged")
            assert caught.value.cause_types == ("ValidationError",)
            assert SENTINEL not in str(caught.value)
        finally:
            await connection.close()

    async def test_a_blob_payload_in_the_database_encoding_is_read_in_it(self, pragma: str) -> None:
        connection, store = await self._store(pragma)
        codec = {"UTF-8": "utf-8", "UTF-16le": "utf-16-le", "UTF-16be": "utf-16-be"}[pragma]
        try:
            await store.create_thought(thought("a"))
            await store.create_thought(thought("b"))
            await store.create_edge(edge("blobbed", "a", "b"))
            await connection.execute(
                "UPDATE edge SET metadata_json = ? WHERE edge_id = 'blobbed'",
                ('{"k": "v"}'.encode(codec),),
            )
            await connection.commit()
            assert (await store.get_edges("a"))[0].metadata == {"k": "v"}

            lone_surrogate = "\ud800".encode(codec, "surrogatepass")
            await connection.execute(
                "UPDATE edge SET metadata_json = ? WHERE edge_id = 'blobbed'", (lone_surrogate,)
            )
            await connection.commit()

            with pytest.raises(CorruptRecordError) as caught:
                await store.get_edges("a")
            assert caught.value.cause_types == ("UnicodeDecodeError",)
        finally:
            await connection.close()
