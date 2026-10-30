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
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
) -> ThoughtRecord:
    """Build a minimal thought; unless told otherwise every row ties on priority and type."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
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
# The id tiebreak follows an updated_cycle sort on thought
# ---------------------------------------------------------------------------


class TestCycleTiebreak:
    """The id after a last ``updated_cycle`` key takes that key's direction, on ``thought`` only."""

    @pytest.mark.parametrize(
        ("query", "order_by"),
        [
            pytest.param(
                "FIND thoughts ORDER BY updated_cycle ASC",
                "updated_cycle ASC, thought_id ASC",
                id="ascending",
            ),
            pytest.param(
                "FIND thoughts ORDER BY updated_cycle",
                "updated_cycle ASC, thought_id ASC",
                id="no-direction-is-ascending",
            ),
            pytest.param(
                "FIND thoughts ORDER BY updated_cycle DESC",
                "updated_cycle DESC, thought_id DESC",
                id="descending",
            ),
            pytest.param(
                "FIND thoughts WHERE thought_type = 'REFLECTION' ORDER BY updated_cycle ASC",
                "updated_cycle ASC, thought_id ASC",
                id="type-filtered-ascending",
            ),
            pytest.param(
                "FIND thoughts ORDER BY priority DESC, updated_cycle ASC",
                "priority DESC, updated_cycle ASC, thought_id ASC",
                id="last-of-two-keys",
            ),
            pytest.param(
                "FIND thoughts ORDER BY updated_cycle ASC, priority ASC",
                "updated_cycle ASC, priority ASC, thought_id DESC",
                id="not-the-last-key",
            ),
            pytest.param(
                "FIND thoughts ORDER BY priority ASC",
                "priority ASC, thought_id DESC",
                id="another-column",
            ),
            pytest.param(
                "FIND thoughts ORDER BY updated_at ASC",
                "updated_at ASC, thought_id DESC",
                id="a-wall-time-column",
            ),
            pytest.param("FIND thoughts", "thought_id DESC", id="no-sort-key"),
            pytest.param(
                "FIND thoughts ORDER BY updated_cycle ASC, thought_id DESC",
                "updated_cycle ASC, thought_id DESC",
                id="an-explicit-id-key-stands",
            ),
            pytest.param(
                "FIND thoughts ORDER BY thought_id ASC",
                "thought_id ASC",
                id="an-id-key-alone",
            ),
            pytest.param(
                "FIND edges ORDER BY created_cycle ASC",
                "created_cycle ASC, edge_id DESC",
                id="another-table",
            ),
        ],
    )
    async def test_the_appended_id_direction(
        self, store: SqliteEngravaCore, query: str, order_by: str
    ) -> None:
        sql = await _explain_sql(store, query)

        assert f" ORDER BY {order_by} LIMIT 100" in sql

    @pytest.mark.parametrize(
        ("direction", "expected"),
        [
            pytest.param(
                "ASC",
                ["t-b", "t-c", "t-e", "t-a", "t-d", "t-f", "t-g"],
                id="ascending",
            ),
            pytest.param(
                "DESC",
                ["t-g", "t-f", "t-d", "t-a", "t-e", "t-c", "t-b"],
                id="descending",
            ),
        ],
    )
    async def test_tied_cycles_come_back_in_the_direction_of_the_cycle(
        self, store: SqliteEngravaCore, direction: str, expected: list[str]
    ) -> None:
        # Cycle 1 holds b, c, e; cycle 2 holds a, d; cycle 3 holds f, g. Ids are
        # inserted out of order, so neither insertion order nor rowid order is a
        # tie order.
        for thought_id, cycle in (
            ("t-e", 1),
            ("t-g", 3),
            ("t-a", 2),
            ("t-c", 1),
            ("t-f", 3),
            ("t-d", 2),
            ("t-b", 1),
        ):
            await store.create_thought(_thought(thought_id, updated_cycle=cycle))
        query = f"FIND thoughts ORDER BY updated_cycle {direction}"

        whole = await _find_ids(store, query, "thought_id")
        pages = [
            await _find_ids(store, f"{query} LIMIT 3 OFFSET {offset}", "thought_id")
            for offset in (0, 3, 6)
        ]

        assert whole == expected
        assert pages == [expected[0:3], expected[3:6], expected[6:]]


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


# ---------------------------------------------------------------------------
# A type filter changes which rows a FIND returns, never their order
# ---------------------------------------------------------------------------

# (thought_id, type, updated_cycle, created minute, updated minute), in INSERTION
# order, which is neither id order nor any time order. Inside each type the cycle,
# the creation time and the update time each tie across several rows, and the
# orders differ; a tied run crosses a page of three.
_TYPED = (
    ("t-o3", ThoughtType.OBSERVATION, 4, 5, 30),
    ("t-r4", ThoughtType.REFLECTION, 2, 5, 10),
    ("t-r1", ThoughtType.REFLECTION, 4, 20, 0),
    ("t-o7", ThoughtType.OBSERVATION, 9, 20, 10),
    ("t-r6", ThoughtType.REFLECTION, 9, 40, 20),
    ("t-o1", ThoughtType.OBSERVATION, 9, 20, 30),
    ("t-r3", ThoughtType.REFLECTION, 4, 5, 30),
    ("t-o5", ThoughtType.OBSERVATION, 4, 40, 0),
    ("t-r2", ThoughtType.REFLECTION, 4, 20, 30),
    ("t-o2", ThoughtType.OBSERVATION, 5, 40, 0),
    ("t-r7", ThoughtType.REFLECTION, 2, 20, 30),
    ("t-o6", ThoughtType.OBSERVATION, 1, 5, 30),
    ("t-r5", ThoughtType.REFLECTION, 2, 40, 10),
    ("t-o4", ThoughtType.OBSERVATION, 3, 20, 10),
)

_REFLECTIONS = "thought_type = 'REFLECTION'"
_BOTH_TYPES = "thought_type IN ('REFLECTION', 'OBSERVATION')"
_ONE_TYPE_AND_A_MISSING_ONE = "thought_type IN ('REFLECTION', 'NO_SUCH_TYPE')"
_REFLECTIONS_BY_CYCLE = ["t-r6", "t-r3", "t-r2", "t-r1", "t-r7", "t-r5", "t-r4"]

# (where, order by or '' for none, the ids that must come back)
_TYPED_CASES = {
    "equality-cycle-desc": (_REFLECTIONS, "updated_cycle DESC", _REFLECTIONS_BY_CYCLE),
    "equality-cycle-asc": (
        _REFLECTIONS,
        "updated_cycle ASC",
        ["t-r4", "t-r5", "t-r7", "t-r1", "t-r2", "t-r3", "t-r6"],
    ),
    "equality-created-at": (
        _REFLECTIONS,
        "created_at DESC",
        ["t-r6", "t-r5", "t-r7", "t-r2", "t-r1", "t-r4", "t-r3"],
    ),
    "equality-updated-at": (
        _REFLECTIONS,
        "updated_at DESC",
        ["t-r7", "t-r3", "t-r2", "t-r6", "t-r5", "t-r4", "t-r1"],
    ),
    "equality-and-range": (
        f"{_REFLECTIONS} AND updated_cycle >= 3",
        "updated_cycle DESC",
        ["t-r6", "t-r3", "t-r2", "t-r1"],
    ),
    "in-both-types": (
        _BOTH_TYPES,
        "updated_cycle DESC",
        [
            *["t-r6", "t-o7", "t-o1", "t-o2", "t-r3", "t-r2", "t-r1"],
            *["t-o5", "t-o3", "t-o4", "t-r7", "t-r5", "t-r4", "t-o6"],
        ],
    ),
    "in-one-type": (_ONE_TYPE_AND_A_MISSING_ONE, "updated_cycle DESC", _REFLECTIONS_BY_CYCLE),
    "equality-default-order": (
        _REFLECTIONS,
        "",
        ["t-r7", "t-r6", "t-r5", "t-r4", "t-r3", "t-r2", "t-r1"],
    ),
    "equality-id-asc": (
        _REFLECTIONS,
        "thought_id ASC",
        ["t-r1", "t-r2", "t-r3", "t-r4", "t-r5", "t-r6", "t-r7"],
    ),
    "equality-cycle-bounded-above": (
        f"{_REFLECTIONS} AND updated_cycle < 9",
        "updated_cycle ASC",
        ["t-r4", "t-r5", "t-r7", "t-r1", "t-r2", "t-r3"],
    ),
    "equality-id-bounded-default-order": (
        f"{_REFLECTIONS} AND thought_id >= 't-r3'",
        "",
        ["t-r7", "t-r6", "t-r5", "t-r4", "t-r3"],
    ),
    "in-cycle-bounded": (
        f"{_BOTH_TYPES} AND updated_cycle >= 5",
        "updated_cycle DESC",
        ["t-r6", "t-o7", "t-o1", "t-o2"],
    ),
    "in-id-desc": (
        _BOTH_TYPES,
        "thought_id DESC",
        [
            *["t-r7", "t-r6", "t-r5", "t-r4", "t-r3", "t-r2", "t-r1"],
            *["t-o7", "t-o6", "t-o5", "t-o4", "t-o3", "t-o2", "t-o1"],
        ],
    ),
}


class TestFindTypeFilterResults:
    """A type filter changes which rows a ``FIND`` returns, never their order."""

    async def _seed(self, store: SqliteEngravaCore) -> None:
        for thought_id, thought_type, cycle, created_minute, updated_minute in _TYPED:
            await store.create_thought(
                _thought(
                    thought_id,
                    thought_type=thought_type,
                    updated_cycle=cycle,
                    created_at=f"2026-05-01T10:{created_minute:02d}:00+00:00",
                    updated_at=f"2026-05-02T10:{updated_minute:02d}:00+00:00",
                )
            )

    @pytest.mark.parametrize("case", sorted(_TYPED_CASES))
    async def test_the_filtered_set_comes_back_in_order_page_by_page(
        self, store: SqliteEngravaCore, case: str
    ) -> None:
        await self._seed(store)
        where, order_by, expected = _TYPED_CASES[case]
        query = f"FIND thoughts WHERE {where}" + (f" ORDER BY {order_by}" if order_by else "")

        whole = await _find_ids(store, f"{query} LIMIT 100", "thought_id")
        pages = [
            await _find_ids(store, f"{query} LIMIT 3 OFFSET {offset}", "thought_id")
            for offset in range(0, len(expected), 3)
        ]

        assert whole == expected
        assert pages == [expected[i : i + 3] for i in range(0, len(expected), 3)]
