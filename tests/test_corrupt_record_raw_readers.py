"""Readers that return stored values without hydrating a record name the damage too.

Two read a payload column's value in SQL: search's collapse-key projection (a metadata
value extracted with ``json_extract``) and MindQL (which returns what SQLite holds). A
TEXT value that is not valid UTF-8 fails the sqlite3 driver's fetch with a message that
quotes it; both readers translate that failure into ``CorruptRecordError`` without the
stored text, the driver's label or the original error.
"""

from __future__ import annotations

import traceback
from typing import TYPE_CHECKING

import pytest

from engrava import CorruptRecordError, SqliteEngravaCore
from engrava.mindql.parser import MindQLQuery, parse
from tests._corrupt_record_support import (
    COLLAPSE_DAMAGE,
    EDGE_DAMAGES,
    SENTINEL,
    THOUGHT_DAMAGES,
    damage_edge,
    damage_thought,
    edge,
    new_store,
    open_connection,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


@pytest.fixture
async def store(conn: aiosqlite.Connection) -> SqliteEngravaCore:
    return await new_store(conn)


def _assert_clean(error: BaseException, *, forbidden: tuple[str, ...] = ()) -> None:
    rendered = str(error) + "".join(traceback.format_exception(error)) + repr(error)
    assert SENTINEL not in rendered
    for word in forbidden:
        assert word not in rendered
    assert error.__cause__ is None
    assert error.__context__ is None


async def _collapse_store(store: SqliteEngravaCore, conn: aiosqlite.Connection) -> None:
    for name, unit in (("one", "A"), ("two", "A"), ("three", "B"), ("damaged", "C")):
        await store.create_thought(
            thought(name, content=f"alpha bravo {name}", metadata={"unit": unit})
        )
    await conn.execute(
        "UPDATE thought SET metadata_json = CAST(? AS TEXT) WHERE thought_id = 'damaged'",
        (f'{{"unit": "{SENTINEL} '.encode() + b'\xff"}',),
    )
    await conn.commit()


class TestCollapseKeyProjection:
    async def test_search_hybrid_names_the_thought_whose_unit_key_cannot_be_read(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await _collapse_store(store, conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.search_hybrid("alpha", collapse_key="$.unit")

        error = caught.value
        assert (error.record_kind, error.record_id) == ("thought", "damaged")
        assert error.columns == ("metadata_json",)
        assert error.cause_types == ("UnicodeDecodeError",)
        _assert_clean(error)

    async def test_recall_names_it_too(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await _collapse_store(store, conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.recall("alpha", collapse_key="$.unit")

        assert caught.value.record_id == "damaged"
        _assert_clean(caught.value)

    async def test_a_composite_key_is_read_the_same_way(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await _collapse_store(store, conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.search_hybrid("alpha", collapse_key=["$.unit", "$.other"])

        assert caught.value.record_id == "damaged"

    async def test_without_a_collapse_key_the_same_search_is_unaffected(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await _collapse_store(store, conn)

        result = await store.search_hybrid("alpha")

        assert {tid for tid, _ in result.results} >= {"one", "two", "three", "damaged"}

    async def test_a_key_that_is_not_the_damaged_value_is_read_normally(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """Only the extracted value matters: another key of the same row is not touched."""
        await _collapse_store(store, conn)

        result = await store.search_hybrid("alpha", collapse_key="$.absent")

        assert result.results

    async def test_control_typed_components_keep_their_type(self, store: SqliteEngravaCore) -> None:
        """An integer unit and a text unit that look alike are still different units."""
        await store.create_thought(thought("n", content="alpha n", metadata={"unit": 5}))
        await store.create_thought(thought("s", content="alpha s", metadata={"unit": "5"}))

        result = await store.search_hybrid("alpha", collapse_key="$.unit")

        assert {tid for tid, _ in result.results} == {"n", "s"}

    async def test_the_fixture_is_the_one_the_support_module_declares(self) -> None:
        assert COLLAPSE_DAMAGE.columns == ("metadata_json",)


async def _run(store: SqliteEngravaCore, text: str) -> object:
    return await store.execute_mindql(parse(text))


class TestMindQL:
    async def _damaged(self, store: SqliteEngravaCore, conn: aiosqlite.Connection) -> None:
        await store.create_thought(thought("a"))
        await store.create_thought(thought("b"))
        await store.create_edge(edge("e", "a", "b"))
        await damage_thought(conn, "a", THOUGHT_DAMAGES[3])
        await damage_edge(conn, "e", EDGE_DAMAGES[2])

    async def test_a_find_on_thought_names_the_kind_and_the_column(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await self._damaged(store, conn)

        with pytest.raises(CorruptRecordError) as caught:
            await _run(store, "FIND thought LIMIT 5")

        error = caught.value
        assert (error.record_kind, error.record_id) == ("thought", None)
        assert error.columns == ("metadata_json",)
        assert error.cause_types == ("UnicodeDecodeError",)
        _assert_clean(error)

    async def test_a_find_on_edge_names_the_kind_and_the_column(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await self._damaged(store, conn)

        with pytest.raises(CorruptRecordError) as caught:
            await _run(store, "FIND edge")

        assert (caught.value.record_kind, caught.value.columns) == ("edge", ("metadata_json",))
        _assert_clean(caught.value)

    @pytest.mark.parametrize(
        "text",
        [
            "SELECT metadata_json AS payload FROM edge",
            "SELECT payload FROM (SELECT metadata_json AS payload FROM thought)",
            "SELECT t.metadata_json FROM thought t JOIN edge e ON e.from_thought_id = t.thought_id",
            "SELECT substr(metadata_json, 1) FROM edge",
            "SELECT metadata_json FROM thought UNION ALL SELECT metadata_json FROM edge",
            "SELECT metadata_json FROM edge",
        ],
        ids=["alias", "subquery-alias", "join", "expression", "union", "plain-select"],
    )
    async def test_a_passthrough_select_leaves_the_source_unknown(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, text: str
    ) -> None:
        await self._damaged(store, conn)

        with pytest.raises(CorruptRecordError) as caught:
            await _run(store, text)

        error = caught.value
        assert (error.record_kind, error.record_id, error.columns) == (None, None, ())
        assert error.cause_types == ("UnicodeDecodeError",)
        _assert_clean(error, forbidden=("payload", "metadata_json", "substr"))

    async def test_a_find_whose_failing_label_is_not_a_payload_column_is_unknown(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await store.create_thought(thought("a"))
        await conn.execute(
            "UPDATE thought SET essence = CAST(? AS TEXT) WHERE thought_id = 'a'",
            (f"{SENTINEL} ".encode() + b"\xff",),
        )
        await conn.commit()

        with pytest.raises(CorruptRecordError) as caught:
            await _run(store, "FIND thought")

        assert (caught.value.record_kind, caught.value.columns) == (None, ())
        _assert_clean(caught.value, forbidden=("essence",))

    async def test_a_query_over_decodable_rows_is_unchanged(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(thought("a", metadata={"k": "v"}))
        await store.create_thought(thought("b"))

        found = await _run(store, "FIND thought")
        counted = await _run(store, "COUNT thought")
        selected = await _run(store, "SELECT thought_id, metadata_json FROM thought ORDER BY 1")

        assert {row["thought_id"] for row in found.rows} == {"a", "b"}  # type: ignore[attr-defined]
        assert counted.count == 2  # type: ignore[attr-defined]
        assert selected.rows == [  # type: ignore[attr-defined]
            {"thought_id": "a", "metadata_json": '{"k": "v"}'},
            {"thought_id": "b", "metadata_json": "{}"},
        ]

    async def test_another_driver_error_is_left_alone(self, store: SqliteEngravaCore) -> None:
        import sqlite3

        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            await _run(store, "SELECT * FROM no_such_table")

    async def test_a_directly_built_query_is_translated_the_same_way(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await self._damaged(store, conn)
        query = MindQLQuery(command=parse("FIND thought").command, table="thought")

        with pytest.raises(CorruptRecordError) as caught:
            await store.execute_mindql(query)

        assert caught.value.columns == ("metadata_json",)
