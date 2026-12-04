"""A store that holds only the default scope keeps its dream-edge neighbour search.

A scope filter on ``search_similar`` forces the exhaustive scan, so on a store with a
``vec0`` index it changes how a promoted thought finds its neighbours: ``vec0`` fetches a
bounded multiple of ``top_k`` and drops the expired rows afterwards, and when expired rows
fill that window the search is answered by the exact scan instead, which never sees them.
Dreaming therefore passes the filter only once the store holds a second scope. With one
default scope nothing needs excluding, and the search is the ``vec0`` one; the case below
is a promoted thought whose nearest rows are all expired, and it links to the live row
behind them, as it does once a second scope exists.
"""

from __future__ import annotations

import importlib.util
import math
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SearchConfig, SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import EdgeType, LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import MetadataValue, ThoughtRecord
from engrava.extensions.dreaming import DreamingExtension

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("sqlite_vec") is None,
    reason="sqlite-vec package not installed",
)

_DIM = 4
_PAST = "2001-01-01T00:00:00+00:00"


def _unit(angle_degrees: float) -> list[float]:
    radians = math.radians(angle_degrees)
    return [math.cos(radians), math.sin(radians), 0.0, 0.0]


def _thought(
    thought_id: str,
    *,
    scope: str | None = None,
    priority: Priority = Priority.P2,
    status: LifecycleStatus = LifecycleStatus.ACTIVE,
    expires_at: str | None = None,
) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="note",
        content=f"content {thought_id}",
        priority=priority,
        lifecycle_status=status,
        created_cycle=0,
        updated_cycle=3,
        source="test",
        confirmation_count=4,
        confidence=0.9,
        expires_at=expires_at,
        metadata=metadata,
    )


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    """A store with a live sqlite-vec backend (mirrors ``from_config``)."""
    db = await aiosqlite.connect(str(tmp_path / "vec.db"))
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA foreign_keys=ON")
    s = SqliteEngravaCore(db, search_config=SearchConfig())
    s._owns_connection = True
    await s.ensure_schema()
    await s._configure_vector_backend(backend_name="sqlite-vec", embedding_dimension=_DIM)
    assert s._vector_backend is not None
    try:
        yield s
    finally:
        await s.close()


async def _crowd(store: SqliteEngravaCore) -> None:
    """``q`` is promotable; its nine nearest rows are expired; a live P1 target lies behind them."""
    await store.create_thought(_thought("q"))
    await store.store_embedding("q", _unit(0.0))
    for index in range(9):
        thought_id = f"expired-{index}"
        await store.create_thought(_thought(thought_id, expires_at=_PAST))
        await store.store_embedding(thought_id, _unit(1.0 + index))
    await store.create_thought(_thought("target", priority=Priority.P1))
    await store.store_embedding("target", _unit(35.0))


async def _add_scope(
    store: SqliteEngravaCore, scope: str, status: LifecycleStatus = LifecycleStatus.ACTIVE
) -> None:
    await store.create_thought(_thought("elsewhere", scope=scope, status=status))
    await store.store_embedding("elsewhere", _unit(170.0))


def _extension() -> DreamingExtension:
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=0.0,
            max_p1_fraction=1.0,
            gates=DreamingGates(
                min_age_cycles=0, allow_zero_confirmation=True, enable_reflections=False
            ),
            edges=EdgeCreationConfig(enabled=True, top_k=1, min_similarity=0.5),
        )
    )


async def _links(store: SqliteEngravaCore) -> set[frozenset[str]]:
    edges = await store.list_edges(edge_type=EdgeType.ASSOCIATED, limit=100)
    return {frozenset({e.from_thought_id, e.to_thought_id}) for e in edges}


class TestDefaultOnlyStoreKeepsItsNeighbourPath:
    async def test_expired_nearest_rows_do_not_hide_the_target(
        self, store: SqliteEngravaCore
    ) -> None:
        """The vec0 window is spent on the expired rows, so the exact scan finds ``target``."""
        await _crowd(store)

        result = await _extension().run_consolidation(store, current_cycle=10)

        assert result.promoted_ids == ["q"]
        assert result.edges_created == 1
        assert await _links(store) == {frozenset({"q", "target"})}

    async def test_an_archived_thought_of_another_scope_does_not_end_it(
        self, store: SqliteEngravaCore
    ) -> None:
        """A search never reaches an archived row, so it cannot make the store scoped."""
        await _crowd(store)
        await _add_scope(store, "b", LifecycleStatus.ARCHIVED)

        result = await _extension().run_consolidation(store, current_cycle=10)

        assert result.edges_created == 1
        assert await _links(store) == {frozenset({"q", "target"})}


class TestOnceASecondScopeExistsEveryPartitionIsFiltered:
    async def test_an_active_thought_of_another_scope_filters_the_default_partition(
        self, store: SqliteEngravaCore
    ) -> None:
        """The exact scan skips the expired rows, so ``q`` links to the target."""
        await _crowd(store)
        await _add_scope(store, "b")

        result = await _extension().run_consolidation(store, current_cycle=10)

        assert "q" in result.promoted_ids
        assert frozenset({"q", "target"}) in await _links(store)

    @pytest.mark.parametrize("status", [LifecycleStatus.CREATED, LifecycleStatus.DONE])
    async def test_so_does_a_created_or_done_one_that_a_search_can_reach(
        self, store: SqliteEngravaCore, status: LifecycleStatus
    ) -> None:
        await _crowd(store)
        await _add_scope(store, "b", status)

        result = await _extension().run_consolidation(store, current_cycle=10)

        assert result.promoted_ids == ["q"]
        assert frozenset({"q", "target"}) in await _links(store)
