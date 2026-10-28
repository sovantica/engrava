"""Which edges feed the graph boost.

The boost is read from a candidate's neighbours through the edge table. Two kinds
of edge must not contribute:

* a self-edge, which the adjacency query returned twice (once per direction), so
  one thought boosted itself double what a real neighbour gave;
* an invalidated edge (``valid_until`` at or before now), which still boosted as if
  it held.

Both exclusions sit inside both arms of the adjacency query, before the per-candidate
neighbour cut, so an excluded edge never takes a neighbour slot.
"""

from __future__ import annotations

import datetime
import types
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
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.core import retrieval as retrieval_module

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    MakeStore = Callable[..., Awaitable[SqliteEngravaCore]]

_GRAPH_WEIGHT = 0.3
_PAST = "2020-01-01T00:00:00+00:00"
_FAR_FUTURE = "2999-01-01T00:00:00+00:00"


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
    *,
    weight: float = 1.0,
    valid_until: str | None = None,
    edge_type: EdgeType = EdgeType.ASSOCIATED,
) -> None:
    """Write an edge row directly: raw SQL is the only way to store a self-edge."""
    await store._db.execute(
        "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type, weight, "
        "created_cycle, source, decay_multiplier, valid_from, valid_until, metadata_json) "
        "VALUES (?, ?, ?, ?, ?, 0, 'EXPERIENCE', 1.0, NULL, ?, '{}')",
        (edge_id, from_id, to_id, edge_type.value, weight, valid_until),
    )
    await store._db.commit()


@pytest.fixture
async def make_store() -> AsyncIterator[MakeStore]:
    """Build stores of identical candidates ``x``, ``y`` and ``z``; close them after."""
    connections: list[aiosqlite.Connection] = []

    async def _make(*, max_neighbors: int = 5) -> SqliteEngravaCore:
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
        for thought_id in ("x", "y", "z"):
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


class TestSelfEdgesGiveNoBoost:
    async def test_a_self_edge_inserted_by_raw_sql_adds_nothing(
        self, make_store: MakeStore
    ) -> None:
        control = await _scores(await make_store())
        store = await make_store()
        await _insert_edge(store, "loop", "x", "x")

        scores = await _scores(store)

        assert scores == pytest.approx(control)

    async def test_a_real_neighbour_outranks_a_self_edge(self, make_store: MakeStore) -> None:
        """``x`` has only a self-edge; ``y`` and ``z`` are linked to each other.

        The three candidates tie on text, and ``x`` sorts first on the id tiebreak.
        With the doubled self-boost ``x`` led; now the linked pair leads it.
        """
        store = await make_store()
        await _insert_edge(store, "loop", "x", "x")
        await _insert_edge(store, "real", "y", "z")

        scores = await _scores(store)

        assert scores["y"] == pytest.approx(scores["z"])
        assert scores["y"] > scores["x"]

    async def test_a_self_edge_beside_a_real_edge_does_not_change_the_real_boost(
        self, make_store: MakeStore
    ) -> None:
        control_store = await make_store()
        await _insert_edge(control_store, "real", "x", "y")
        control = await _scores(control_store)
        store = await make_store()
        await _insert_edge(store, "real", "x", "y")
        await _insert_edge(store, "loop", "x", "x")

        scores = await _scores(store)

        assert scores == pytest.approx(control)


class TestInvalidatedEdgesGiveNoBoost:
    async def test_an_edge_invalidated_in_the_past_adds_nothing(
        self, make_store: MakeStore
    ) -> None:
        control = await _scores(await make_store())
        store = await make_store()
        await _insert_edge(store, "old", "x", "y", valid_until=_PAST)

        assert await _scores(store) == pytest.approx(control)

    async def test_an_edge_valid_until_the_future_still_boosts(self, make_store: MakeStore) -> None:
        control = await _scores(await make_store())
        store = await make_store()
        await _insert_edge(store, "live", "x", "y", valid_until=_FAR_FUTURE)

        scores = await _scores(store)

        assert scores["x"] > control["x"]
        assert scores["y"] > control["y"]
        assert scores["z"] == pytest.approx(control["z"])

    async def test_an_edge_with_no_end_still_boosts(self, make_store: MakeStore) -> None:
        control = await _scores(await make_store())
        store = await make_store()
        await _insert_edge(store, "open", "x", "y")

        scores = await _scores(store)

        assert scores["x"] > control["x"]

    async def test_the_boost_follows_the_instant_the_edge_ends(self, make_store: MakeStore) -> None:
        now = datetime.datetime.now(datetime.UTC)
        an_hour_ago = (now - datetime.timedelta(hours=1)).isoformat()
        in_an_hour = (now + datetime.timedelta(hours=1)).isoformat()
        control = await _scores(await make_store())
        store = await make_store()
        await _insert_edge(store, "ended", "x", "y", valid_until=an_hour_ago)
        await _insert_edge(store, "ends-later", "y", "z", valid_until=in_an_hour)

        scores = await _scores(store)

        assert scores["x"] == pytest.approx(control["x"])
        assert scores["y"] > control["y"]
        assert scores["z"] > control["z"]

    async def test_invalidating_an_edge_removes_its_boost(self, make_store: MakeStore) -> None:
        store = await make_store()
        await store.create_edge(
            EdgeRecord(
                edge_id="e1",
                from_thought_id="x",
                to_thought_id="y",
                edge_type=EdgeType.ASSOCIATED,
                weight=1.0,
                created_cycle=0,
                source=KnowledgeSource.EXPERIENCE,
            )
        )
        before = await _scores(store)

        await store.invalidate_edge("e1", _PAST)
        after = await _scores(store)

        control = await _scores(await make_store())
        assert before["x"] > control["x"]
        assert after == pytest.approx(control)


class TestExcludedEdgesTakeNoNeighbourSlot:
    """A candidate keeps its ``max_neighbors`` best *eligible* neighbours.

    ``x`` has a self-edge (two rows in the old query) and an invalidated edge, both
    heavier than its one valid edge, and only two neighbour slots. If the exclusion
    ran after the per-candidate cut, the excluded edges would fill both slots and the
    valid neighbour would be cut.
    """

    async def _crowded(self, make_store: MakeStore) -> SqliteEngravaCore:
        store = await make_store(max_neighbors=2)
        await _insert_edge(store, "loop", "x", "x", weight=1.0)
        await _insert_edge(store, "ended", "x", "y", weight=0.9, valid_until=_PAST)
        await _insert_edge(store, "valid", "x", "z", weight=0.2)
        return store

    async def test_the_adjacency_lists_only_the_eligible_neighbour(
        self, make_store: MakeStore
    ) -> None:
        store = await self._crowded(make_store)

        adjacency = await store._retrieval._fetch_candidate_adjacency(
            ["x", "y", "z"], max_neighbors=2
        )

        assert adjacency == {"x": [("z", 0.2)], "z": [("x", 0.2)]}

    async def test_the_valid_neighbour_still_gives_its_boost(self, make_store: MakeStore) -> None:
        reference = await make_store(max_neighbors=2)
        await _insert_edge(reference, "valid", "x", "z", weight=0.2)
        expected = await _scores(reference)
        store = await self._crowded(make_store)

        scores = await _scores(store)

        assert scores == pytest.approx(expected)
        assert scores["x"] > scores["y"]


class TestAnEdgeEndingExactlyNowIsInvalidated:
    """``valid_until`` at the instant of the read is already over: only a later one holds."""

    @staticmethod
    def _freeze_clock(monkeypatch: pytest.MonkeyPatch, instant: datetime.datetime) -> None:
        class _Frozen(datetime.datetime):
            @classmethod
            def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
                return instant if tz is None else instant.astimezone(tz)

        # The adjacency read takes its instant from this module's ``datetime``.
        monkeypatch.setattr(
            retrieval_module, "datetime", types.SimpleNamespace(datetime=_Frozen, UTC=datetime.UTC)
        )

    async def test_the_edge_is_excluded_at_its_own_instant(
        self, make_store: MakeStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ends = datetime.datetime(2030, 1, 1, tzinfo=datetime.UTC)
        store = await make_store()
        await _insert_edge(store, "ends", "x", "y", valid_until=ends.isoformat())
        self._freeze_clock(monkeypatch, ends)

        adjacency = await store._retrieval._fetch_candidate_adjacency(["x", "y"], max_neighbors=5)

        assert adjacency == {}

    async def test_the_edge_holds_one_microsecond_before_its_instant(
        self, make_store: MakeStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ends = datetime.datetime(2030, 1, 1, tzinfo=datetime.UTC)
        store = await make_store()
        await _insert_edge(store, "ends", "x", "y", valid_until=ends.isoformat())
        self._freeze_clock(monkeypatch, ends - datetime.timedelta(microseconds=1))

        adjacency = await store._retrieval._fetch_candidate_adjacency(["x", "y"], max_neighbors=5)

        assert adjacency == {"x": [("y", 1.0)], "y": [("x", 1.0)]}
