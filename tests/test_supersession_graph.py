"""A ``SUPERSEDES`` edge gives no graph boost, and takes no neighbour slot.

The edge records that one thought replaced another; it does not say the two are
associated. A boost across it would lift the replaced thought whenever its
successor matches a query. The exclusion sits in both arms of the adjacency query,
before the per-candidate neighbour cut, next to the self-edge and invalidated-edge
exclusions, so a thought with many lineage edges still gets its associated
neighbours. A superseded thought stays searchable: nothing else in search changes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    EdgeType,
    LifecycleStatus,
    Priority,
    SearchConfig,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from tests._supersession_support import AT

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    MakeStore = Callable[..., Awaitable[SqliteEngravaCore]]

_GRAPH_WEIGHT = 0.3


def _thought(thought_id: str) -> ThoughtRecord:
    """Candidates share one essence, so their FTS scores are identical."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="graph boost candidate",
        content="graph boost candidate",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


async def _insert_edge(
    store: SqliteEngravaCore,
    edge_id: str,
    from_id: str,
    to_id: str,
    edge_type: EdgeType,
    *,
    weight: float = 1.0,
) -> None:
    """Write an edge row directly, so a thought can carry more lineage edges than the verb makes."""
    await store._db.execute(
        "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type, weight, "
        "created_cycle, source, decay_multiplier, valid_from, valid_until, metadata_json) "
        "VALUES (?, ?, ?, ?, ?, 0, 'EXPERIENCE', 1.0, NULL, NULL, '{}')",
        (edge_id, from_id, to_id, edge_type.value, weight),
    )
    await store._db.commit()


@pytest.fixture
async def make_store() -> AsyncIterator[MakeStore]:
    """Build stores of identical candidates; close them after."""
    connections: list[aiosqlite.Connection] = []

    async def _make(*ids: str, max_neighbors: int = 5) -> SqliteEngravaCore:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        connections.append(conn)
        store = SqliteEngravaCore(
            conn,
            search_config=SearchConfig(
                graph_expansion_enabled=False,
                max_neighbors_per_candidate=max_neighbors,
            ),
        )
        await store.ensure_schema()
        for thought_id in ids or ("x", "y", "z"):
            await store.create_thought(_thought(thought_id))
        return store

    yield _make
    for conn in connections:
        await conn.close()


async def _scores(store: SqliteEngravaCore) -> dict[str, float]:
    result = await store.search_hybrid(
        "graph boost candidate", top_k=10, graph_weight=_GRAPH_WEIGHT, current_cycle=1
    )
    return dict(result.results)


class TestALineageEdgeGivesNoBoost:
    """Neither end of a supersession is lifted by the other."""

    async def test_a_supersession_leaves_every_score_as_it_was(self, make_store: MakeStore) -> None:
        control = await _scores(await make_store())
        store = await make_store("x", "z")
        await store.supersede_thought("x", _thought("y"), at=AT)

        scores = await _scores(store)

        assert set(scores) == {"x", "y", "z"}
        assert scores["x"] == pytest.approx(control["x"])
        assert scores["y"] == pytest.approx(control["y"])
        assert scores["z"] == pytest.approx(control["z"])

    async def test_the_adjacency_of_the_pair_is_empty_in_both_directions(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store("x", "z")
        await store.supersede_thought("x", _thought("y"), at=AT)

        assert await store._retrieval._fetch_candidate_adjacency(["x"], max_neighbors=5) == {}
        assert await store._retrieval._fetch_candidate_adjacency(["y"], max_neighbors=5) == {}

    async def test_the_same_pair_linked_by_an_association_is_boosted(
        self, make_store: MakeStore
    ) -> None:
        control = await _scores(await make_store())
        store = await make_store()
        await _insert_edge(store, "assoc", "y", "x", EdgeType.ASSOCIATED)

        scores = await _scores(store)

        assert scores["x"] > control["x"]
        assert scores["y"] > control["y"]
        assert scores["z"] == pytest.approx(control["z"])

    async def test_a_superseded_thought_stays_searchable(self, make_store: MakeStore) -> None:
        store = await make_store("x", "z")
        await store.supersede_thought("x", _thought("y"), at=AT)

        assert "x" in await _scores(store)


class TestALineageEdgeTakesNoNeighbourSlot:
    """A thought keeps its ``max_neighbors`` best *eligible* neighbours.

    ``x`` carries three lineage edges, heavier than its one association, and has two
    neighbour slots. Applied after the cut, the exclusion would find both slots taken
    by lineage and the associated neighbour gone.
    """

    async def _crowded(self, make_store: MakeStore) -> SqliteEngravaCore:
        store = await make_store("x", "y", "z", "u", "v", max_neighbors=2)
        # x is the successor in one lineage edge (the "from" arm) and the predecessor in two
        # (the "to" arm), so the exclusion has to hold in both arms of the query.
        await _insert_edge(store, "l1", "x", "y", EdgeType.SUPERSEDES, weight=1.0)
        await _insert_edge(store, "l2", "u", "x", EdgeType.SUPERSEDES, weight=0.9)
        await _insert_edge(store, "l3", "v", "x", EdgeType.SUPERSEDES, weight=0.8)
        await _insert_edge(store, "assoc", "x", "z", EdgeType.ASSOCIATED, weight=0.2)
        return store

    async def test_the_adjacency_lists_only_the_associated_neighbour(
        self, make_store: MakeStore
    ) -> None:
        store = await self._crowded(make_store)

        adjacency = await store._retrieval._fetch_candidate_adjacency(
            ["x", "y", "z", "u", "v"], max_neighbors=2
        )

        assert adjacency == {"x": [("z", 0.2)], "z": [("x", 0.2)]}

    async def test_the_associated_neighbour_still_gives_its_boost(
        self, make_store: MakeStore
    ) -> None:
        reference = await make_store("x", "y", "z", "u", "v", max_neighbors=2)
        await _insert_edge(reference, "assoc", "x", "z", EdgeType.ASSOCIATED, weight=0.2)
        expected = await _scores(reference)
        store = await self._crowded(make_store)

        scores = await _scores(store)

        assert scores == pytest.approx(expected)
        assert scores["x"] > scores["y"]
