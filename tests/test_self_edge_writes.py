"""A thought cannot be linked to itself: ``create_edge`` and ``update_edge`` refuse it.

The graph boost reads an edge from both ends, so a self-edge counted twice for the
one thought it touches. Writes now refuse equal endpoints with a ``ValueError``
that names both columns. A self-edge already stored (an older database, or raw
SQL) stays readable and editable; the retrieval side ignores it, see
``test_graph_boost_edge_rules.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.enums import (
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
)
from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.thought import ThoughtRecord

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _thought(thought_id: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


def _edge(edge_id: str, from_id: str, to_id: str, *, weight: float = 0.5) -> EdgeRecord:
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=from_id,
        to_thought_id=to_id,
        edge_type=EdgeType.ASSOCIATED,
        weight=weight,
        created_cycle=0,
        source=KnowledgeSource.EXPERIENCE,
    )


async def _insert_raw_edge(
    store: SqliteEngravaCore, edge_id: str, from_id: str, to_id: str, weight: float
) -> None:
    """Write an edge row directly, the way an older database or a raw script would."""
    await store._db.execute(
        "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type, weight, "
        "created_cycle, source, decay_multiplier, valid_from, valid_until, metadata_json) "
        "VALUES (?, ?, ?, 'ASSOCIATED', ?, 0, 'EXPERIENCE', 1.0, NULL, NULL, '{}')",
        (edge_id, from_id, to_id, weight),
    )
    await store._db.commit()


async def _edge_rows(store: SqliteEngravaCore) -> list[tuple[str, str, str, float]]:
    cursor = await store._db.execute(
        "SELECT edge_id, from_thought_id, to_thought_id, weight FROM edge ORDER BY edge_id"
    )
    return [
        (str(r["edge_id"]), str(r["from_thought_id"]), str(r["to_thought_id"]), float(r["weight"]))
        for r in await cursor.fetchall()
    ]


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    await s.create_thought(_thought("a"))
    await s.create_thought(_thought("b"))
    yield s
    await conn.close()


class TestCreateEdge:
    async def test_equal_endpoints_are_refused_and_nothing_is_written(
        self, store: SqliteEngravaCore
    ) -> None:
        with pytest.raises(ValueError, match="from_thought_id") as excinfo:
            await store.create_edge(_edge("loop", "a", "a"))

        assert "to_thought_id" in str(excinfo.value)
        assert "'a'" in str(excinfo.value)
        assert await _edge_rows(store) == []

    async def test_the_refusal_comes_before_the_referential_check(
        self, store: SqliteEngravaCore
    ) -> None:
        """Equal endpoints that do not exist are a self-edge refusal, not a missing thought."""
        with pytest.raises(ValueError, match="to_thought_id") as excinfo:
            await store.create_edge(_edge("loop", "ghost", "ghost"))

        assert type(excinfo.value) is ValueError
        assert await _edge_rows(store) == []

    async def test_distinct_endpoints_are_still_accepted(self, store: SqliteEngravaCore) -> None:
        created = await store.create_edge(_edge("e1", "a", "b"))

        assert created.edge_id == "e1"
        assert await _edge_rows(store) == [("e1", "a", "b", 0.5)]


class TestUpdateEdge:
    async def test_an_endpoint_change_that_makes_a_self_edge_is_refused(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_edge(_edge("e1", "a", "b"))

        with pytest.raises(ValueError, match="to_thought_id") as excinfo:
            await store.update_edge("e1", to_thought_id="a")

        assert "'a'" in str(excinfo.value)
        assert await _edge_rows(store) == [("e1", "a", "b", 0.5)]

    async def test_moving_the_origin_onto_the_target_is_refused_too(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_edge(_edge("e1", "a", "b"))

        with pytest.raises(ValueError, match="from_thought_id"):
            await store.update_edge("e1", from_thought_id="b")

        assert await _edge_rows(store) == [("e1", "a", "b", 0.5)]

    async def test_a_field_edit_that_leaves_the_endpoints_apart_is_accepted(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_edge(_edge("e1", "a", "b"))

        updated = await store.update_edge("e1", weight=0.9)

        assert updated.weight == pytest.approx(0.9)
        assert await _edge_rows(store) == [("e1", "a", "b", 0.9)]

    async def test_a_stored_self_edge_stays_readable_and_editable(
        self, store: SqliteEngravaCore
    ) -> None:
        await _insert_raw_edge(store, "old-loop", "a", "a", 0.5)

        read_back = await store.get_edges("a")
        updated = await store.update_edge("old-loop", weight=0.4)
        closed = await store.invalidate_edge("old-loop", "2020-01-01T00:00:00+00:00")

        assert [e.edge_id for e in read_back] == ["old-loop"]
        assert updated.weight == pytest.approx(0.4)
        assert closed.valid_until == "2020-01-01T00:00:00+00:00"
        assert await store.delete_edge("old-loop") is True
