"""MindQL ``FIND`` ordering: the id tiebreak and the wall-time columns.

A ``FIND`` without ``ORDER BY`` used to return rows in whatever order SQLite
chose, and a ``FIND`` over rows tied on its sort key could not be paged
deterministically. This module pins, for every table MindQL can read:

* a ``FIND`` with no ``ORDER BY`` returns its rows by id, descending;
* a ``FIND`` over rows tied on its ``ORDER BY`` key pages with ``LIMIT`` and
  ``OFFSET`` into a partition of the set, ties in id-descending order;
* a ``FIND`` that orders by the table's own id column keeps the direction it
  asked for, and nothing is appended after it;

and, for ``thought``, that ``updated_at`` and ``created_at`` can be sorted on
and compared as text.

Every expected sequence is spelled out as literal ids.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    VerificationStatus,
)
from engrava.mindql.parser import parse

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from engrava.domain.models.thought import MetadataValue

# Insertion order of the six rows in every table: neither ascending nor
# descending, so neither the rowid order nor its reverse is the id order.
_INSERTION = (3, 0, 5, 1, 4, 2)
_DESC = [5, 4, 3, 2, 1, 0]
_ASC = [0, 1, 2, 3, 4, 5]

# table -> (query noun, id column, id prefix, a column every row ties on)
_TABLES = {
    "thought": ("thoughts", "thought_id", "m-", "priority"),
    "edge": ("edges", "edge_id", "e-", "edge_type"),
    "embedding": ("embeddings", "embedding_id", "emb-", "model_name"),
    "action": ("actions", "action_id", "act-", "action_type"),
}


def _thought(
    thought_id: str,
    *,
    updated_cycle: int = 0,
    created_at: str | None = None,
    updated_at: str | None = None,
    metadata: dict[str, MetadataValue] | None = None,
) -> ThoughtRecord:
    """Build a minimal thought; every row ties on priority and type."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=updated_cycle,
        source="test",
        created_at=created_at,
        updated_at=updated_at,
        metadata=metadata or {},
    )


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store with the core schema."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await conn.close()


async def _seed_every_table(store: SqliteEngravaCore) -> None:
    """Six rows per table, in a scrambled insertion order, tied on the sort columns."""
    await store.create_thought(_thought("hub"))
    for n in _INSERTION:
        await store.create_thought(_thought(f"m-{n}", updated_cycle=1))
    for n in _INSERTION:
        await store.create_edge(
            EdgeRecord(
                edge_id=f"e-{n}",
                from_thought_id="hub",
                to_thought_id=f"m-{n}",
                edge_type=EdgeType.ASSOCIATED,
                weight=0.5,
                created_cycle=0,
            )
        )
    for n in _INSERTION:
        await store.store_embedding(
            f"m-{n}", [0.1, 0.2, 0.3], model_name="test-model", embedding_id=f"emb-{n}"
        )
    for n in _INSERTION:
        await store.create_action(
            ActionRecord(
                action_id=f"act-{n}",
                source_thought_id="hub",
                action_type=ActionType.TOOL_CALL,
                intent="do the thing",
                status=ActionStatus.PLANNED,
                verification_status=VerificationStatus.PENDING,
            )
        )


async def _find_ids(store: SqliteEngravaCore, query: str, id_column: str) -> list[str]:
    """Run a MindQL query and return the ordered values of ``id_column``."""
    result = await store.execute_mindql(parse(query))
    return [str(row[id_column]) for row in result.rows]


async def _explain_sql(store: SqliteEngravaCore, query: str) -> str:
    """Return the SQL an ``EXPLAIN`` of ``query`` reports."""
    result = await store.execute_mindql(parse(f"EXPLAIN {query}"))
    return str(result.rows[0]["sql"])


def _names(prefix: str, numbers: list[int]) -> list[str]:
    return [f"{prefix}{n}" for n in numbers]


def _scope(table: str) -> str:
    """A ``WHERE`` clause that leaves out the seeded ``hub`` thought, or nothing."""
    return "WHERE thought_id != 'hub'" if table == "thought" else ""


@pytest.mark.parametrize("table", sorted(_TABLES))
class TestFindIdTiebreak:
    """The id column, descending, closes every ``FIND`` order."""

    async def test_a_find_without_order_by_returns_ids_descending(
        self, store: SqliteEngravaCore, table: str
    ) -> None:
        noun, id_column, prefix, _ = _TABLES[table]
        await _seed_every_table(store)

        ids = await _find_ids(store, f"FIND {noun}", id_column)

        # The seeded ``hub`` thought sorts below every ``m-`` id.
        expected = _names(prefix, _DESC) + (["hub"] if table == "thought" else [])
        assert ids == expected

    async def test_rows_tied_on_the_sort_key_page_into_a_partition(
        self, store: SqliteEngravaCore, table: str
    ) -> None:
        noun, id_column, prefix, tied_column = _TABLES[table]
        await _seed_every_table(store)
        query = f"FIND {noun} {_scope(table)} ORDER BY {tied_column}"

        first = await _find_ids(store, f"{query} LIMIT 4", id_column)
        second = await _find_ids(store, f"{query} LIMIT 4 OFFSET 4", id_column)
        third = await _find_ids(store, f"{query} LIMIT 4 OFFSET 8", id_column)

        assert first == _names(prefix, [5, 4, 3, 2])
        assert second == _names(prefix, [1, 0])
        assert third == []

    async def test_ordering_by_the_id_column_keeps_its_direction(
        self, store: SqliteEngravaCore, table: str
    ) -> None:
        noun, id_column, prefix, tied_column = _TABLES[table]
        await _seed_every_table(store)
        where = _scope(table)

        ascending = await _find_ids(
            store, f"FIND {noun} {where} ORDER BY {id_column} ASC", id_column
        )
        descending = await _find_ids(
            store, f"FIND {noun} {where} ORDER BY {id_column} DESC", id_column
        )
        later = await _find_ids(
            store,
            f"FIND {noun} {where} ORDER BY {id_column} ASC, {tied_column} DESC",
            id_column,
        )

        assert ascending == _names(prefix, _ASC)
        assert descending == _names(prefix, _DESC)
        assert later == _names(prefix, _ASC)

    async def test_nothing_is_appended_after_an_explicit_id_order(
        self, store: SqliteEngravaCore, table: str
    ) -> None:
        noun, id_column, _, tied_column = _TABLES[table]

        explicit = await _explain_sql(store, f"FIND {noun} ORDER BY {id_column} ASC")
        other_key = await _explain_sql(store, f"FIND {noun} ORDER BY {tied_column} ASC")
        bare = await _explain_sql(store, f"FIND {noun}")

        assert explicit == f"SELECT * FROM {table} ORDER BY {id_column} ASC LIMIT 100"  # noqa: S608 -- expectation
        assert other_key == (
            f"SELECT * FROM {table} ORDER BY {tied_column} ASC, {id_column} DESC LIMIT 100"  # noqa: S608 -- expectation
        )
        assert bare == f"SELECT * FROM {table} ORDER BY {id_column} DESC LIMIT 100"  # noqa: S608 -- expectation


# ---------------------------------------------------------------------------
# updated_at and created_at on thought
# ---------------------------------------------------------------------------


async def _seed_wall_times(store: SqliteEngravaCore) -> None:
    """Four thoughts whose ids, creation times and update times rank differently."""
    for thought_id, created_day, updated_day in (
        ("w-b", 3, 4),
        ("w-d", 1, 2),
        ("w-a", 4, 3),
        ("w-c", 2, 1),
    ):
        await store.create_thought(
            _thought(
                thought_id,
                created_at=f"2026-04-0{created_day}T08:00:00+00:00",
                updated_at=f"2026-05-0{updated_day}T08:00:00+00:00",
            )
        )


class TestWallTimeColumns:
    """``updated_at`` and ``created_at`` sort and filter as canonical UTC text."""

    async def test_order_by_updated_at_descending(self, store: SqliteEngravaCore) -> None:
        await _seed_wall_times(store)

        ids = await _find_ids(store, "FIND thoughts ORDER BY updated_at DESC", "thought_id")

        assert ids == ["w-b", "w-a", "w-d", "w-c"]

    async def test_order_by_created_at_both_directions(self, store: SqliteEngravaCore) -> None:
        await _seed_wall_times(store)

        newest = await _find_ids(store, "FIND thoughts ORDER BY created_at DESC", "thought_id")
        oldest = await _find_ids(store, "FIND thoughts ORDER BY created_at ASC", "thought_id")

        assert newest == ["w-a", "w-b", "w-c", "w-d"]
        assert oldest == ["w-d", "w-c", "w-b", "w-a"]

    async def test_a_comparison_filters_on_the_wall_time_text(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed_wall_times(store)

        updated = await _find_ids(
            store,
            "FIND thoughts WHERE updated_at > '2026-05-01T12:00:00+00:00' ORDER BY updated_at DESC",
            "thought_id",
        )
        created = await _find_ids(
            store,
            "FIND thoughts WHERE created_at >= '2026-04-03T00:00:00+00:00' ORDER BY created_at ASC",
            "thought_id",
        )

        assert updated == ["w-b", "w-a", "w-d"]
        assert created == ["w-b", "w-a"]

    async def test_rows_tied_on_a_wall_time_page_by_id(self, store: SqliteEngravaCore) -> None:
        for thought_id in ("w-q", "w-x", "w-m", "w-z", "w-a"):
            await store.create_thought(_thought(thought_id, updated_at="2026-06-01T00:00:00+00:00"))
        query = "FIND thoughts ORDER BY updated_at DESC"

        first = await _find_ids(store, f"{query} LIMIT 2", "thought_id")
        second = await _find_ids(store, f"{query} LIMIT 2 OFFSET 2", "thought_id")
        third = await _find_ids(store, f"{query} LIMIT 2 OFFSET 4", "thought_id")

        assert first == ["w-z", "w-x"]
        assert second == ["w-q", "w-m"]
        assert third == ["w-a"]

    async def test_a_count_over_the_new_columns_runs(self, store: SqliteEngravaCore) -> None:
        await _seed_wall_times(store)

        result = await store.execute_mindql(
            parse("COUNT thoughts WHERE updated_at < '2026-05-02T00:00:00+00:00'")
        )

        assert result.count == 1
