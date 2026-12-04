"""A filtered search lets a row the filter excludes shape nothing.

A row a metadata filter excludes is never selected, never displaces a result,
never takes a slot in a bounded window and adds no score term through its own
membership. Two windows must not count such a row before the filter is applied:

* the graph signal's neighbour fetch, which must not keep each candidate's best
  ``max_neighbors`` edges and drop the excluded neighbours afterwards, since a
  neighbour in another scope would then take a slot from an included one;
* the REFLECTION seed ceiling, which must not count every ``CONSOLIDATED_FROM`` edge of
  a REFLECTION, members the filter excludes included.

The remaining windows of a ranked search (the FTS and vector arms, the query-less
fallback and the expansion's per-REFLECTION cap) already filter first; the last
class pins that for the one of them no other test reaches.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SearchConfig, SqliteEngravaCore
from engrava.domain.enums import (
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
)
from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.filters import (
    FieldOp,
    FieldPredicate,
    MetadataFilter,
    compile_effective_predicate,
)
from engrava.domain.models.thought import MetadataValue, ThoughtRecord

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    MakeStore = Callable[..., Awaitable[SqliteEngravaCore]]

_GRAPH_WEIGHT = 0.3
_TEXT = "graph boost candidate"


def _only(scope: str) -> MetadataFilter:
    return MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, scope)])


def _thought(
    thought_id: str,
    scope: str | None,
    *,
    text: str = _TEXT,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=text,
        content=text,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        source_type=KnowledgeSource.DREAMING
        if thought_type is ThoughtType.REFLECTION
        else KnowledgeSource.EXPERIENCE,
        metadata=metadata,
    )


def _edge(
    from_id: str,
    to_id: str,
    *,
    weight: float = 1.0,
    edge_type: EdgeType = EdgeType.ASSOCIATED,
) -> EdgeRecord:
    return EdgeRecord(
        edge_id=str(uuid.uuid4()),
        from_thought_id=from_id,
        to_thought_id=to_id,
        edge_type=edge_type,
        weight=weight,
        created_cycle=0,
        source=KnowledgeSource.EXPERIENCE,
    )


@pytest.fixture
async def make_store() -> AsyncIterator[MakeStore]:
    """Build stores with the given search config; close them after."""
    connections: list[aiosqlite.Connection] = []

    async def _make(search_config: SearchConfig) -> SqliteEngravaCore:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        connections.append(conn)
        store = SqliteEngravaCore(conn, search_config=search_config)
        await store.ensure_schema()
        return store

    yield _make
    for conn in connections:
        await conn.close()


async def _scores(store: SqliteEngravaCore, scope: str) -> dict[str, float]:
    result = await store.search_hybrid(
        _TEXT,
        top_k=10,
        graph_weight=_GRAPH_WEIGHT,
        current_cycle=1,
        filters=_only(scope),
    )
    return dict(result.results)


async def _graph_store(make_store: MakeStore, *, max_neighbors: int = 1) -> SqliteEngravaCore:
    """Two scope-``a`` rows tied on text, one scope-``b`` row, one A-to-A edge."""
    store = await make_store(
        SearchConfig(graph_expansion_enabled=False, max_neighbors_per_candidate=max_neighbors)
    )
    for thought_id, scope in (("a1", "a"), ("a2", "a"), ("b1", "b")):
        await store.create_thought(_thought(thought_id, scope))
    await store.create_edge(_edge("a1", "a2", weight=0.5))
    return store


class TestNeighbourFetchIgnoresExcludedNeighbours:
    """An edge to a row of another scope cannot change an A-only search."""

    @pytest.mark.parametrize("direction", ["a_to_b", "b_to_a"])
    async def test_a_heavier_edge_to_another_scope_changes_no_score(
        self, make_store: MakeStore, direction: str
    ) -> None:
        control = await _scores(await _graph_store(make_store), "a")
        store = await _graph_store(make_store)
        foreign = (
            _edge("a1", "b1", weight=0.9)
            if direction == "a_to_b"
            else _edge("b1", "a1", weight=0.9)
        )
        await store.create_edge(foreign)

        scores = await _scores(store, "a")

        assert set(scores) == {"a1", "a2"}
        assert scores == pytest.approx(control)

    async def test_the_included_neighbour_still_boosts(self, make_store: MakeStore) -> None:
        """Guard against a fix that drops every neighbour: the A-to-A edge still counts."""
        store = await _graph_store(make_store)
        await store.create_edge(_edge("a1", "b1", weight=0.9))
        unlinked = await make_store(
            SearchConfig(graph_expansion_enabled=False, max_neighbors_per_candidate=1)
        )
        for thought_id, scope in (("a1", "a"), ("a2", "a"), ("b1", "b")):
            await unlinked.create_thought(_thought(thought_id, scope))

        scores = await _scores(store, "a")
        bare = await _scores(unlinked, "a")

        assert scores["a1"] > bare["a1"]
        assert scores["a2"] > bare["a2"]

    async def test_without_a_filter_the_foreign_edge_still_takes_the_slot(
        self, make_store: MakeStore
    ) -> None:
        """No filter, no change: the heavier edge to b1 wins a1's single slot."""
        store = await _graph_store(make_store)
        before = await store.search_hybrid(
            _TEXT, top_k=10, graph_weight=_GRAPH_WEIGHT, current_cycle=1
        )
        await store.create_edge(_edge("a1", "b1", weight=0.9))
        after = await store.search_hybrid(
            _TEXT, top_k=10, graph_weight=_GRAPH_WEIGHT, current_cycle=1
        )

        assert dict(after.results)["a1"] != pytest.approx(dict(before.results)["a1"])


class TestAdjacencyFetch:
    """The fetch itself, so the cut is observed and not only its effect on a score."""

    async def test_the_filter_is_applied_before_the_per_candidate_cut(
        self, make_store: MakeStore
    ) -> None:
        store = await _graph_store(make_store)
        await store.create_edge(_edge("a1", "b1", weight=0.9))
        clause = compile_effective_predicate(_only("a"), None, column="metadata_json")

        adjacency = await store._retrieval._fetch_candidate_adjacency(
            ["a1", "a2"], max_neighbors=1, _filter_clause=clause
        )
        unfiltered = await store._retrieval._fetch_candidate_adjacency(
            ["a1", "a2"], max_neighbors=1
        )

        assert adjacency == {"a1": [("a2", 0.5)], "a2": [("a1", 0.5)]}
        assert unfiltered["a1"] == [("b1", 0.9)]

    async def test_a_filter_that_matches_no_neighbour_leaves_the_candidate_without_one(
        self, make_store: MakeStore
    ) -> None:
        store = await _graph_store(make_store)
        clause = compile_effective_predicate(_only("c"), None, column="metadata_json")

        adjacency = await store._retrieval._fetch_candidate_adjacency(
            ["a1"], max_neighbors=5, _filter_clause=clause
        )

        assert adjacency == {}


async def _reflection_store(
    make_store: MakeStore, *, ceiling: int, max_sources: int = 20
) -> SqliteEngravaCore:
    """A scope-``a`` REFLECTION over one scope-``a`` and one scope-``b`` member.

    Only the REFLECTION's text matches the query, so the observations reach a
    result only through the expansion.
    """
    store = await make_store(
        SearchConfig(
            graph_expansion_enabled=True,
            graph_expansion_reflection_source_ceiling=ceiling,
            graph_expansion_max_sources_per_reflection=max_sources,
        )
    )
    await store.create_thought(
        _thought("r_a", "a", text="seed summary", thought_type=ThoughtType.REFLECTION)
    )
    await store.create_thought(_thought("m_a", "a", text="unrelated alpha"))
    await store.create_thought(_thought("m_b", "b", text="unrelated beta"))
    for member in ("m_a", "m_b"):
        await store.create_edge(
            _edge("r_a", member, edge_type=EdgeType.CONSOLIDATED_FROM),
        )
    return store


class TestSeedCeilingCountsOnlyIncludedMembers:
    async def test_a_foreign_member_does_not_make_the_reflection_ineligible(
        self, make_store: MakeStore
    ) -> None:
        store = await _reflection_store(make_store, ceiling=1)
        clause = compile_effective_predicate(_only("a"), None, column="metadata_json")

        filtered = await store._retrieval._find_healthy_reflection_seeds(
            combined={"r_a": 1.0},
            expansion_top_n=5,
            reflection_source_ceiling=1,
            _filter_clause=clause,
        )
        unfiltered = await store._retrieval._find_healthy_reflection_seeds(
            combined={"r_a": 1.0},
            expansion_top_n=5,
            reflection_source_ceiling=1,
        )

        assert filtered == ["r_a"]
        assert unfiltered == []

    async def test_included_members_over_the_ceiling_still_exclude_it(
        self, make_store: MakeStore
    ) -> None:
        store = await _reflection_store(make_store, ceiling=1)
        await store.create_thought(_thought("m_a2", "a", text="unrelated gamma"))
        await store.create_edge(_edge("r_a", "m_a2", edge_type=EdgeType.CONSOLIDATED_FROM))
        clause = compile_effective_predicate(_only("a"), None, column="metadata_json")

        healthy = await store._retrieval._find_healthy_reflection_seeds(
            combined={"r_a": 1.0},
            expansion_top_n=5,
            reflection_source_ceiling=1,
            _filter_clause=clause,
        )

        assert healthy == []

    async def test_an_a_search_expands_through_the_reflection(self, make_store: MakeStore) -> None:
        store = await _reflection_store(make_store, ceiling=1)

        result = await store.search_hybrid(
            "seed summary", top_k=10, current_cycle=1, filters=_only("a")
        )

        ids = [thought_id for thought_id, _ in result.results]
        assert ids[0] == "r_a"
        assert "m_a" in ids
        assert "m_b" not in ids
        assert "graph_expansion" in result.backends_used


class TestExpansionCapCountsOnlyIncludedMembers:
    """The per-REFLECTION source cap runs after the filter, so it counts only included members."""

    async def test_foreign_heavier_members_do_not_use_the_cap(self, make_store: MakeStore) -> None:
        store = await make_store(
            SearchConfig(
                graph_expansion_enabled=True,
                graph_expansion_max_sources_per_reflection=1,
            )
        )
        await store.create_thought(
            _thought("r_a", "a", text="seed summary", thought_type=ThoughtType.REFLECTION)
        )
        await store.create_thought(_thought("m_a", "a", text="unrelated alpha"))
        await store.create_thought(_thought("m_b1", "b", text="unrelated beta"))
        await store.create_thought(_thought("m_b2", "b", text="unrelated gamma"))
        await store.create_edge(
            _edge("r_a", "m_b1", weight=1.0, edge_type=EdgeType.CONSOLIDATED_FROM)
        )
        await store.create_edge(
            _edge("r_a", "m_b2", weight=0.9, edge_type=EdgeType.CONSOLIDATED_FROM)
        )
        await store.create_edge(
            _edge("r_a", "m_a", weight=0.2, edge_type=EdgeType.CONSOLIDATED_FROM)
        )

        result = await store.search_hybrid(
            "seed summary", top_k=10, current_cycle=1, filters=_only("a")
        )

        assert [thought_id for thought_id, _ in result.results] == ["r_a", "m_a"]
