"""Valid-time and visibility predicates reach the ``CONSOLIDATED_FROM`` expansion and graph signal.

A matched REFLECTION pulls in its source OBSERVATIONs. Each source has to pass the
predicates too, and eligibility is judged before the two limits the expansion has:

* the per-reflection source cap: the sources are cut to the strongest few edges
  among the *eligible* sources, never among all of them (a cap of 1 with stronger
  edges on the excluded sources is the discriminating case);
* the reflection source ceiling: a reflection with more sources than the ceiling is
  skipped, but only the sources that pass the predicates count toward it.

The graph signal's neighbour fetch follows the same rule: a neighbour a predicate
excludes does not take one of a candidate's ``max_neighbors`` slots.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    SearchConfig,
    SqliteEngravaCore,
    ThoughtType,
    ThoughtVisibility,
    ValidTime,
)
from engrava.infrastructure.sqlite.core.retrieval import _compile_scoped_search_predicate
from tests._valid_time_support import MID, T1, T3, T4, thought

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from engrava import HybridSearchResult

    MakeStore = Callable[[SearchConfig], Awaitable[SqliteEngravaCore]]

QUERY = "epsilon"
IN_WINDOW = {"valid_from": T1, "valid_until": T3}
OUT_OF_WINDOW = {"valid_from": T3, "valid_until": T4}
PUBLIC = {"visibility": ThoughtVisibility.PUBLIC}
PRIVATE = {"visibility": ThoughtVisibility.PRIVATE}

#: The valid-time and visibility predicates together, and each alone.
VALID_ONLY: dict[str, Any] = {"valid_time": ValidTime.at(MID)}
PUBLIC_ONLY: dict[str, Any] = {"thought_visibility": "public"}
NOT_PRIVATE_ONLY: dict[str, Any] = {"exclude_thought_visibility": ThoughtVisibility.PRIVATE}
BOTH: dict[str, Any] = {"valid_time": ValidTime.at(MID), "thought_visibility": "public"}


@pytest.fixture
async def make_store() -> AsyncIterator[MakeStore]:
    """Build in-memory stores with a search config; close them afterwards."""
    connections: list[aiosqlite.Connection] = []

    async def _make(config: SearchConfig) -> SqliteEngravaCore:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        connections.append(conn)
        store = SqliteEngravaCore(conn, search_config=config)
        await store.ensure_schema()
        return store

    yield _make
    for conn in connections:
        await conn.close()


async def _add_reflection(store: SqliteEngravaCore) -> None:
    """A REFLECTION the query matches; it passes every predicate used below."""
    await store.create_thought(
        thought(
            "refl",
            thought_type=ThoughtType.REFLECTION,
            content="epsilon summary cluster",
            essence="epsilon summary cluster",
            **IN_WINDOW,
            **PUBLIC,
        )
    )


async def _add_source(
    store: SqliteEngravaCore, thought_id: str, weight: float, **fields: object
) -> None:
    """A source OBSERVATION the query does not match, linked from ``refl``."""
    await store.create_thought(
        thought(
            thought_id,
            content=f"unrelated {thought_id}",
            essence=f"unrelated {thought_id}",
            **fields,
        )
    )
    await store.create_edge(
        EdgeRecord(
            edge_id=str(uuid.uuid4()),
            from_thought_id="refl",
            to_thought_id=thought_id,
            edge_type=EdgeType.CONSOLIDATED_FROM,
            weight=weight,
            created_cycle=0,
            source=KnowledgeSource.DREAMING,
        )
    )


def _expanded(result: HybridSearchResult) -> set[str]:
    """The ids the result holds beyond the reflection the query matched."""
    return {thought_id for thought_id, _ in result.results} - {"refl"}


class TestPerReflectionCap:
    """Eligibility is judged before the per-reflection cap (a cap of 1)."""

    async def _world(self, make_store: MakeStore) -> SqliteEngravaCore:
        store = await make_store(SearchConfig(graph_expansion_max_sources_per_reflection=1))
        await _add_reflection(store)
        # The eligible source has the weakest edge; each excluded one has a stronger edge.
        await _add_source(store, "src_ok", 0.3, **IN_WINDOW, **PUBLIC)
        await _add_source(store, "src_outside", 0.9, **OUT_OF_WINDOW, **PUBLIC)
        await _add_source(store, "src_private", 0.8, **IN_WINDOW, **PRIVATE)
        return store

    async def test_without_a_predicate_the_strongest_edge_takes_the_one_slot(
        self, make_store: MakeStore
    ) -> None:
        store = await self._world(make_store)

        result = await store.search_hybrid(QUERY, top_k=10)

        assert _expanded(result) == {"src_outside"}
        assert "graph_expansion" in result.backends_used

    async def test_only_the_eligible_source_is_added(self, make_store: MakeStore) -> None:
        store = await self._world(make_store)

        result = await store.search_hybrid(QUERY, top_k=10, **BOTH)

        assert _expanded(result) == {"src_ok"}
        assert "graph_expansion" in result.backends_used

    @pytest.mark.parametrize(
        ("call", "expected"),
        [
            # Out of the window is dropped; the private one has the strongest edge left.
            (VALID_ONLY, {"src_private"}),
            # The private one is dropped; the out-of-window one has the strongest edge left.
            (PUBLIC_ONLY, {"src_outside"}),
            (NOT_PRIVATE_ONLY, {"src_outside"}),
        ],
        ids=["valid_time", "thought_visibility", "exclude_thought_visibility"],
    )
    async def test_each_predicate_alone(
        self, make_store: MakeStore, call: dict[str, Any], expected: set[str]
    ) -> None:
        store = await self._world(make_store)

        result = await store.search_hybrid(QUERY, top_k=10, **call)

        assert _expanded(result) == expected

    async def test_recall_expands_the_same_way(self, make_store: MakeStore) -> None:
        store = await self._world(make_store)

        result = await store.recall(QUERY, top_k=10, **BOTH)

        assert _expanded(result) == {"src_ok"}


class TestReflectionSourceCeiling:
    """Only the sources that pass count toward the ceiling."""

    async def _world(self, make_store: MakeStore, ceiling: int) -> SqliteEngravaCore:
        store = await make_store(SearchConfig(graph_expansion_reflection_source_ceiling=ceiling))
        await _add_reflection(store)
        await _add_source(store, "ok1", 0.5, **IN_WINDOW, **PUBLIC)
        await _add_source(store, "ok2", 0.5, **IN_WINDOW, **PUBLIC)
        await _add_source(store, "out1", 0.5, **OUT_OF_WINDOW, **PUBLIC)
        await _add_source(store, "out2", 0.5, **OUT_OF_WINDOW, **PUBLIC)
        await _add_source(store, "vis1", 0.5, **IN_WINDOW, **PRIVATE)
        await _add_source(store, "vis2", 0.5, **IN_WINDOW, **PRIVATE)
        return store

    async def test_six_sources_exceed_a_ceiling_of_two_without_a_predicate(
        self, make_store: MakeStore
    ) -> None:
        store = await self._world(make_store, ceiling=2)

        result = await store.search_hybrid(QUERY, top_k=10)

        assert _expanded(result) == set()
        assert "graph_expansion" not in result.backends_used

    @pytest.mark.parametrize(
        ("call", "ceiling", "expected"),
        [
            (BOTH, 2, {"ok1", "ok2"}),
            (VALID_ONLY, 4, {"ok1", "ok2", "vis1", "vis2"}),
            (PUBLIC_ONLY, 4, {"ok1", "ok2", "out1", "out2"}),
            (NOT_PRIVATE_ONLY, 4, {"ok1", "ok2", "out1", "out2"}),
        ],
        ids=["both", "valid_time", "thought_visibility", "exclude_thought_visibility"],
    )
    async def test_a_reflection_over_the_ceiling_only_with_excluded_sources_is_expanded(
        self, make_store: MakeStore, call: dict[str, Any], ceiling: int, expected: set[str]
    ) -> None:
        store = await self._world(make_store, ceiling=ceiling)

        result = await store.search_hybrid(QUERY, top_k=10, **call)

        assert _expanded(result) == expected
        assert "graph_expansion" in result.backends_used

    async def test_included_sources_over_the_ceiling_still_exclude_the_reflection(
        self, make_store: MakeStore
    ) -> None:
        store = await self._world(make_store, ceiling=1)

        result = await store.search_hybrid(QUERY, top_k=10, **BOTH)

        assert _expanded(result) == set()


class TestGraphSignalNeighbourSlots:
    """An excluded neighbour does not take one of a candidate's neighbour slots."""

    @pytest.mark.parametrize(
        ("call", "bad_fields", "ok_fields"),
        [
            ({"valid_time": ValidTime.at(MID)}, OUT_OF_WINDOW, IN_WINDOW),
            ({"thought_visibility": "public"}, PRIVATE, PUBLIC),
            ({"exclude_thought_visibility": "private"}, PRIVATE, PUBLIC),
        ],
        ids=["valid_time", "thought_visibility", "exclude_thought_visibility"],
    )
    async def test_the_included_neighbour_keeps_its_slot(
        self,
        make_store: MakeStore,
        call: dict[str, Any],
        bad_fields: dict[str, Any],
        ok_fields: dict[str, Any],
    ) -> None:
        store = await make_store(SearchConfig())
        base = {**IN_WINDOW, **PUBLIC}
        await store.create_thought(thought("hub", **base))
        await store.create_thought(thought("n_bad", **{**base, **bad_fields}))
        await store.create_thought(thought("n_ok", **{**base, **ok_fields}))
        for neighbour, weight in (("n_bad", 1.0), ("n_ok", 0.4)):
            await store.create_edge(
                EdgeRecord(
                    edge_id=str(uuid.uuid4()),
                    from_thought_id="hub",
                    to_thought_id=neighbour,
                    edge_type=EdgeType.ASSOCIATED,
                    weight=weight,
                    created_cycle=0,
                    source=KnowledgeSource.EXPERIENCE,
                )
            )
        clause = _compile_scoped_search_predicate(
            None,
            None,
            thought_type=None,
            lifecycle_status=None,
            priority=None,
            metadata_column="metadata_json",
            enum_column_prefix="",
            thought_visibility=call.get("thought_visibility"),
            exclude_thought_visibility=call.get("exclude_thought_visibility"),
            valid_time=call.get("valid_time"),
        )

        unfiltered = await store._retrieval._fetch_candidate_adjacency(["hub"], max_neighbors=1)
        filtered = await store._retrieval._fetch_candidate_adjacency(
            ["hub"], max_neighbors=1, _filter_clause=clause
        )

        assert unfiltered == {"hub": [("n_bad", 1.0)]}
        assert filtered == {"hub": [("n_ok", 0.4)]}


class TestAnExcludedNeighbourShapesNoScore:
    """End to end: the same search scores alike with or without an edge to an excluded row.

    The two stores hold the same thoughts, so the keyword statistics are alike; the second
    has one edge fewer, from the candidate to a thought the predicate excludes. With a
    single neighbour slot, that edge would take the slot of the included neighbour.
    """

    @staticmethod
    async def _scores(
        make_store: MakeStore, call: dict[str, Any], bad_fields: dict[str, Any], *, edge: bool
    ) -> dict[str, float]:
        store = await make_store(SearchConfig(max_neighbors_per_candidate=1))
        base = {**IN_WINDOW, **PUBLIC}
        await store.create_thought(thought("hub", content="zeta hub", essence="zeta hub", **base))
        await store.create_thought(
            thought("n_ok", content="zeta neighbour", essence="zeta neighbour", **base)
        )
        await store.create_thought(
            thought("n_bad", content="other words", essence="other words", **{**base, **bad_fields})
        )
        edges = [("n_ok", 0.4)] + ([("n_bad", 1.0)] if edge else [])
        for neighbour, weight in edges:
            await store.create_edge(
                EdgeRecord(
                    edge_id=str(uuid.uuid4()),
                    from_thought_id="hub",
                    to_thought_id=neighbour,
                    edge_type=EdgeType.ASSOCIATED,
                    weight=weight,
                    created_cycle=0,
                    source=KnowledgeSource.EXPERIENCE,
                )
            )
        result = await store.search_hybrid("zeta", top_k=10, graph_weight=0.3, **call)
        assert "graph" in result.backends_used
        return dict(result.results)

    @pytest.mark.parametrize(
        ("call", "bad_fields"),
        [
            ({"valid_time": ValidTime.at(MID)}, OUT_OF_WINDOW),
            ({"thought_visibility": "public"}, PRIVATE),
            ({"exclude_thought_visibility": "private"}, PRIVATE),
        ],
        ids=["valid_time", "thought_visibility", "exclude_thought_visibility"],
    )
    async def test_the_scores_do_not_move(
        self, make_store: MakeStore, call: dict[str, Any], bad_fields: dict[str, Any]
    ) -> None:
        with_edge = await self._scores(make_store, call, bad_fields, edge=True)
        without_edge = await self._scores(make_store, call, bad_fields, edge=False)

        assert set(with_edge) == {"hub", "n_ok"}
        assert with_edge == without_edge
