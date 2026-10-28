"""A positive ``reflection_topk_cap`` always leaves one REFLECTION slot.

``int(top_k * cap)`` is zero for ``top_k <= 3`` at the default cap of ``0.3``, so
the best-matching REFLECTION used to be evicted from every small window. A cap
above ``0.0`` now keeps at least one slot; a cap of exactly ``0.0`` still means
no slot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SearchConfig, SqliteEngravaCore
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    MakeStore = Callable[[float], Awaitable[SqliteEngravaCore]]


def _thought(thought_id: str, thought_type: ThoughtType, essence: str) -> ThoughtRecord:
    """A minimal ACTIVE thought of the given type."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=essence,
        content="body",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


@pytest.fixture
async def make_store() -> AsyncIterator[MakeStore]:
    """Build in-memory stores with a chosen ``reflection_topk_cap``; close them after."""
    connections: list[aiosqlite.Connection] = []

    async def _make(cap: float) -> SqliteEngravaCore:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        connections.append(conn)
        store = SqliteEngravaCore(
            conn,
            search_config=SearchConfig(
                graph_expansion_enabled=False,
                default_graph_weight=0.0,
                reflection_topk_cap=cap,
            ),
        )
        await store.ensure_schema()
        return store

    yield _make
    for conn in connections:
        await conn.close()


async def _populate(store: SqliteEngravaCore, *, reflections: int) -> None:
    """Write ``reflections`` REFLECTIONs that match best, then five weaker OBSERVATIONs."""
    for index in range(reflections):
        # Fewer repeats of the query term for later reflections: R0 matches best.
        await store.create_thought(
            _thought(f"R{index}", ThoughtType.REFLECTION, "alpha " * (4 - index))
        )
    for index in range(5):
        await store.create_thought(
            _thought(f"O{index}", ThoughtType.OBSERVATION, f"beta alpha {index}")
        )


class TestTheSlotFloor:
    """Criterion: the best REFLECTION is kept at ``top_k`` 1, 2 and 3 with the default cap."""

    @pytest.mark.parametrize("top_k", [1, 2, 3])
    async def test_the_best_reflection_is_kept_at_the_default_cap(
        self, make_store: MakeStore, top_k: int
    ) -> None:
        store = await make_store(0.3)
        await _populate(store, reflections=1)

        result = await store.search_hybrid("alpha", top_k=top_k)

        assert result.reflections_evicted == 0
        assert result.results[0][0] == "R0"
        assert len(result.results) == top_k

    @pytest.mark.parametrize("top_k", [1, 2, 3])
    async def test_a_cap_of_zero_still_leaves_no_slot(
        self, make_store: MakeStore, top_k: int
    ) -> None:
        store = await make_store(0.0)
        await _populate(store, reflections=1)

        result = await store.search_hybrid("alpha", top_k=top_k)

        assert result.reflections_evicted == 1
        assert "R0" not in [thought_id for thought_id, _ in result.results]
        assert len(result.results) == top_k

    @pytest.mark.parametrize("top_k", [1, 2, 3])
    async def test_the_floor_is_one_slot_not_more(self, make_store: MakeStore, top_k: int) -> None:
        """Two matching REFLECTIONs: the better one stays, the other is evicted."""
        store = await make_store(0.3)
        await _populate(store, reflections=2)

        result = await store.search_hybrid("alpha", top_k=top_k)

        returned = [thought_id for thought_id, _ in result.results]
        # At ``top_k`` 1 the second REFLECTION never enters the window, so
        # nothing is evicted; at 2 and 3 it enters it and is evicted.
        assert result.reflections_evicted == (0 if top_k == 1 else 1)
        assert returned.count("R0") == 1
        assert "R1" not in returned
        assert len(returned) == top_k

    async def test_a_cap_that_already_allows_one_slot_is_unchanged(
        self, make_store: MakeStore
    ) -> None:
        """At ``top_k`` 4 the cap gives ``int(1.2) == 1`` slot with or without the floor."""
        store = await make_store(0.3)
        await _populate(store, reflections=2)

        result = await store.search_hybrid("alpha", top_k=4)

        returned = [thought_id for thought_id, _ in result.results]
        assert result.reflections_evicted == 1
        assert returned.count("R0") == 1
        assert "R1" not in returned

    async def test_a_cap_of_one_is_not_enforced(self, make_store: MakeStore) -> None:
        store = await make_store(1.0)
        await _populate(store, reflections=2)

        result = await store.search_hybrid("alpha", top_k=2)

        assert result.reflections_evicted == 0
        assert [thought_id for thought_id, _ in result.results] == ["R0", "R1"]
