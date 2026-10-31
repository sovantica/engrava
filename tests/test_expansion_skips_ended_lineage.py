"""The reflection-source expansion follows only lineage edges that still hold.

An edge whose ``valid_until`` is at or before now no longer gives a graph boost.
The ``CONSOLIDATED_FROM`` expansion in the same search used to keep following it,
so a reflection pulled in a source its lineage no longer claimed, and counted that
source toward the giant-cluster ceiling. Both expansion queries now keep only the
edges with ``valid_until IS NULL OR valid_until > now``, and they bind the very
instant the graph boost binds in the same search.
"""

from __future__ import annotations

import datetime
import types
import uuid
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import HybridSearchResult, SearchConfig, SqliteEngravaCore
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
from engrava.infrastructure.sqlite.core import retrieval as retrieval_module
from tests import test_graph_boost_edge_rules as boost_rules

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    MakeStore = Callable[..., Awaitable[SqliteEngravaCore]]

_QUERY = "zebra"
_LONG_AGO = "2020-01-01T00:00:00+00:00"
_FAR_FUTURE = "2999-01-01T00:00:00+00:00"
_ENDS = datetime.datetime(2030, 1, 1, tzinfo=datetime.UTC)
_WEAK_MATCH = "zebra source with many many other words around it to weaken the match"


def _thought(
    thought_id: str,
    text: str,
    *,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    scope: str | None = None,
) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=text,
        content=text,
        priority=Priority.P2 if thought_type is ThoughtType.REFLECTION else Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        source_type=KnowledgeSource.DREAMING
        if thought_type is ThoughtType.REFLECTION
        else KnowledgeSource.EXPERIENCE,
        metadata=metadata,
    )


async def _add_reflection(
    store: SqliteEngravaCore,
    thought_id: str = "R",
    text: str = "zebra reflection",
    *,
    scope: str | None = None,
) -> None:
    await store.create_thought(
        _thought(thought_id, text, thought_type=ThoughtType.REFLECTION, scope=scope)
    )


async def _link(
    store: SqliteEngravaCore,
    reflection_id: str,
    source_id: str,
    *,
    weight: float = 1.0,
    valid_until: str | None = None,
    edge_type: EdgeType = EdgeType.CONSOLIDATED_FROM,
) -> None:
    """Add an edge (a ``CONSOLIDATED_FROM`` one by default) between thoughts that exist."""
    await store.create_edge(
        EdgeRecord(
            edge_id=str(uuid.uuid4()),
            from_thought_id=reflection_id,
            to_thought_id=source_id,
            edge_type=edge_type,
            weight=weight,
            created_cycle=0,
            source=KnowledgeSource.DREAMING,
            valid_until=valid_until,
        )
    )


async def _add_source(
    store: SqliteEngravaCore,
    source_id: str,
    *,
    reflection_id: str = "R",
    text: str | None = None,
    valid_until: str | None = None,
    weight: float = 1.0,
    scope: str | None = None,
) -> None:
    """Add an observation and a ``CONSOLIDATED_FROM`` edge to it from a reflection."""
    await store.create_thought(_thought(source_id, text or f"unrelated {source_id}", scope=scope))
    await _link(store, reflection_id, source_id, weight=weight, valid_until=valid_until)


def _only(scope: str) -> MetadataFilter:
    return MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, scope)])


def _a_day_ago() -> str:
    return (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)).isoformat()


@pytest.fixture
async def make_store() -> AsyncIterator[MakeStore]:
    """Build stores with the given giant-cluster ceiling and seed count; close them after."""
    connections: list[aiosqlite.Connection] = []

    async def _make(*, ceiling: int = 50, top_n: int = 5) -> SqliteEngravaCore:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        connections.append(conn)
        store = SqliteEngravaCore(
            conn,
            search_config=SearchConfig(
                graph_expansion_enabled=True,
                graph_expansion_reflection_source_ceiling=ceiling,
                graph_expansion_top_n=top_n,
            ),
        )
        await store.ensure_schema()
        return store

    yield _make
    for conn in connections:
        await conn.close()


async def _search(
    store: SqliteEngravaCore,
    *,
    graph_weight: float | None = None,
    filters: MetadataFilter | None = None,
) -> HybridSearchResult:
    return await store.search_hybrid(_QUERY, top_k=20, graph_weight=graph_weight, filters=filters)


def _ids(result: HybridSearchResult) -> list[str]:
    return [thought_id for thought_id, _ in result.results]


class TestAnEndedLineageEdgeIsNotFollowed:
    async def test_a_source_behind_an_ended_edge_is_not_pulled_in(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store()
        await _add_reflection(store)
        await _add_source(store, "S1")
        await _add_source(store, "S2", valid_until=_a_day_ago())

        result = await _search(store)

        assert "S2" not in _ids(result)
        assert "S1" in _ids(result)
        assert "graph_expansion" in result.backends_used

    async def test_the_same_source_is_pulled_in_while_its_edge_is_open(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store()
        await _add_reflection(store)
        await _add_source(store, "S1")
        await _add_source(store, "S2", valid_until=_FAR_FUTURE)

        assert {"S1", "S2"} <= set(_ids(await _search(store)))

    async def test_a_source_of_only_ended_edges_leaves_the_search_unexpanded(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store()
        await _add_reflection(store)
        await _add_source(store, "S1", valid_until=_LONG_AGO)
        await _add_source(store, "S2", valid_until=_a_day_ago())

        result = await _search(store)

        assert _ids(result) == ["R"]
        assert "graph_expansion" not in result.backends_used


class TestAnEndedLineageEdgeIsNotCounted:
    """A reflection is skipped as a giant cluster only for the sources its lineage still claims."""

    async def test_one_ended_edge_keeps_a_reflection_at_the_ceiling(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store(ceiling=3)
        await _add_reflection(store)
        for number in range(3):
            await _add_source(store, f"live{number}")
        await _add_source(store, "ended", valid_until=_a_day_ago())

        result = await _search(store)

        assert {"live0", "live1", "live2"} <= set(_ids(result))
        assert "ended" not in _ids(result)
        assert "graph_expansion" in result.backends_used

    async def test_the_same_reflection_with_every_edge_open_is_skipped(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store(ceiling=3)
        await _add_reflection(store)
        for number in range(3):
            await _add_source(store, f"live{number}")
        await _add_source(store, "open", valid_until=_FAR_FUTURE)

        result = await _search(store)

        assert _ids(result) == ["R"]
        assert "graph_expansion" not in result.backends_used

    async def test_the_seed_check_counts_only_the_edges_still_open(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store(ceiling=3)
        await _add_reflection(store)
        for number in range(3):
            await _add_source(store, f"live{number}")
        await _add_source(store, "ended", valid_until=_LONG_AGO)

        seeds = await store._retrieval._find_healthy_reflection_seeds(
            combined={"R": 1.0}, expansion_top_n=5, reflection_source_ceiling=3
        )
        over = await store._retrieval._find_healthy_reflection_seeds(
            combined={"R": 1.0}, expansion_top_n=5, reflection_source_ceiling=2
        )

        assert seeds == ["R"]
        assert over == []


class TestTheMetadataFilterStillApplies:
    """An excluded source stays out whether its lineage edge is open or ended."""

    async def _store(self, make_store: MakeStore, *, ceiling: int = 50) -> SqliteEngravaCore:
        store = await make_store(ceiling=ceiling)
        await _add_reflection(store, scope="a")
        await _add_source(store, "in_open", scope="a")
        await _add_source(store, "in_ended", scope="a", valid_until=_a_day_ago())
        await _add_source(store, "out_open", scope="b")
        await _add_source(store, "out_ended", scope="b", valid_until=_a_day_ago())
        return store

    async def test_only_the_open_in_scope_source_is_pulled_in(self, make_store: MakeStore) -> None:
        store = await self._store(make_store)

        result = await _search(store, filters=_only("a"))

        assert sorted(_ids(result)) == ["R", "in_open"]
        assert "graph_expansion" in result.backends_used

    async def test_without_a_filter_every_source_behind_an_open_edge_is_pulled_in(
        self, make_store: MakeStore
    ) -> None:
        store = await self._store(make_store)

        result = await _search(store)

        assert sorted(_ids(result)) == ["R", "in_open", "out_open"]

    async def test_neither_a_foreign_nor_an_ended_source_counts_toward_the_ceiling(
        self, make_store: MakeStore
    ) -> None:
        store = await self._store(make_store, ceiling=1)
        clause = compile_effective_predicate(_only("a"), None, column="metadata_json")

        healthy = await store._retrieval._find_healthy_reflection_seeds(
            combined={"R": 1.0},
            expansion_top_n=5,
            reflection_source_ceiling=1,
            _filter_clause=clause,
        )
        await _add_source(store, "in_open2", scope="a")
        over = await store._retrieval._find_healthy_reflection_seeds(
            combined={"R": 1.0},
            expansion_top_n=5,
            reflection_source_ceiling=1,
            _filter_clause=clause,
        )

        assert healthy == ["R"]
        assert over == []


class TestUnrelatedEdgesEndingLaterAreLeftAlone:
    """An edge that is no lineage edge of a seed stays out of both queries, whatever its end.

    ``R`` matches the query, has one open lineage source ``S1`` and the ceiling is 1. Two
    other edges end in the far future: an ``ASSOCIATED`` edge from ``R`` to ``X``, and a
    lineage edge from ``R2`` to ``Y``. ``R2`` matches the query more weakly and
    ``graph_expansion_top_n`` is 1, so ``R2`` scores but does not seed the expansion (an
    edge from a reflection that scores nothing would add nothing to the result either way).
    A validity test written without its parentheses would let both edges through in both
    queries, because any edge ending in the future would pass, whatever its type or origin.
    """

    async def _store(self, make_store: MakeStore) -> SqliteEngravaCore:
        store = await make_store(ceiling=1, top_n=1)
        await _add_reflection(store)
        await _add_source(store, "S1")
        await _add_reflection(store, "R2", _WEAK_MATCH)
        await store.create_thought(_thought("X", "unrelated X"))
        await store.create_thought(_thought("Y", "unrelated Y"))
        await _link(store, "R", "X", valid_until=_FAR_FUTURE, edge_type=EdgeType.ASSOCIATED)
        await _link(store, "R2", "Y", valid_until=_FAR_FUTURE)
        return store

    async def test_a_search_pulls_in_only_the_seeds_open_lineage_source(
        self, make_store: MakeStore
    ) -> None:
        store = await self._store(make_store)

        result = await _search(store)

        assert sorted(_ids(result)) == ["R", "R2", "S1"]
        assert "graph_expansion" in result.backends_used

    async def test_the_traversal_follows_only_the_seeds_lineage_edges(
        self, make_store: MakeStore
    ) -> None:
        store = await self._store(make_store)
        combined = {"R": 1.0, "R2": 0.5}

        await store._retrieval._expand_via_consolidated_from(
            combined=combined,
            expansion_top_n=1,
            propagation_factor=0.7,
            max_sources_per_reflection=20,
            reflection_source_ceiling=1,
        )

        assert sorted(combined) == ["R", "R2", "S1"]

    async def test_the_ceiling_count_leaves_out_an_unrelated_edge(
        self, make_store: MakeStore
    ) -> None:
        store = await self._store(make_store)

        seeds = await store._retrieval._find_healthy_reflection_seeds(
            combined={"R": 1.0, "R2": 0.5}, expansion_top_n=2, reflection_source_ceiling=1
        )

        assert seeds == ["R", "R2"]


class TestAnEdgeEndingExactlyNowIsOver:
    """``valid_until`` at the instant of the read is already over, in each expansion query.

    Every fixture is a reflection with exactly ``ceiling`` live sources plus one more
    whose edge ends at ``_ENDS``; the clock is frozen at ``_ENDS`` (or a microsecond
    before it) through the seam the graph-boost tests use.
    """

    _CEILING = 3

    @staticmethod
    def _freeze_clock(monkeypatch: pytest.MonkeyPatch, instant: datetime.datetime) -> None:
        boost_rules.TestAnEdgeEndingExactlyNowIsInvalidated._freeze_clock(monkeypatch, instant)

    async def _store(self, make_store: MakeStore) -> SqliteEngravaCore:
        store = await make_store(ceiling=self._CEILING)
        await _add_reflection(store)
        for number in range(self._CEILING):
            await _add_source(store, f"live{number}")
        await _add_source(store, "ends", valid_until=_ENDS.isoformat())
        cursor = await store._db.execute(
            "SELECT valid_until FROM edge WHERE to_thought_id = 'ends'"
        )
        row = await cursor.fetchone()
        assert row is not None
        assert row["valid_until"] == _ENDS.isoformat()
        return store

    async def test_the_ceiling_count_leaves_out_the_edge_ending_now(
        self, make_store: MakeStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await self._store(make_store)
        self._freeze_clock(monkeypatch, _ENDS)

        seeds = await store._retrieval._find_healthy_reflection_seeds(
            combined={"R": 1.0},
            expansion_top_n=5,
            reflection_source_ceiling=self._CEILING,
        )

        assert seeds == ["R"]

    async def test_the_ceiling_count_keeps_an_edge_ending_a_microsecond_later(
        self, make_store: MakeStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await self._store(make_store)
        self._freeze_clock(monkeypatch, _ENDS - datetime.timedelta(microseconds=1))

        seeds = await store._retrieval._find_healthy_reflection_seeds(
            combined={"R": 1.0},
            expansion_top_n=5,
            reflection_source_ceiling=self._CEILING,
        )

        assert seeds == []

    async def test_the_traversal_does_not_follow_the_edge_ending_now(
        self, make_store: MakeStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await self._store(make_store)
        self._freeze_clock(monkeypatch, _ENDS)
        combined = {"R": 1.0}

        await store._retrieval._expand_via_consolidated_from(
            combined=combined,
            expansion_top_n=5,
            propagation_factor=0.7,
            max_sources_per_reflection=20,
            reflection_source_ceiling=50,
        )

        assert sorted(combined) == ["R", "live0", "live1", "live2"]

    async def test_the_traversal_follows_an_edge_ending_a_microsecond_later(
        self, make_store: MakeStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await self._store(make_store)
        self._freeze_clock(monkeypatch, _ENDS - datetime.timedelta(microseconds=1))
        combined = {"R": 1.0}

        await store._retrieval._expand_via_consolidated_from(
            combined=combined,
            expansion_top_n=5,
            propagation_factor=0.7,
            max_sources_per_reflection=20,
            reflection_source_ceiling=50,
        )

        assert sorted(combined) == ["R", "ends", "live0", "live1", "live2"]

    async def test_a_search_expands_the_reflection_and_leaves_that_source_out(
        self, make_store: MakeStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await self._store(make_store)
        self._freeze_clock(monkeypatch, _ENDS)

        result = await _search(store)

        assert sorted(_ids(result)) == ["R", "live0", "live1", "live2"]
        assert "graph_expansion" in result.backends_used


_STEP = datetime.timedelta(hours=1)
_FIRST_READING = datetime.datetime(2030, 6, 1, tzinfo=datetime.UTC)
_BOOST = "WITH matched AS"
_CEILING_COUNT = "COUNT(*) AS n FROM edge"
_TRAVERSAL = "SELECT from_thought_id, to_thought_id, weight FROM edge"


def _advance_clock_on_every_read(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make the retrieval module's clock move one step per read; return what it hands out."""
    reads: list[str] = []

    class _Advancing(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
            instant = _FIRST_READING + _STEP * len(reads)
            reads.append(instant.isoformat())
            return instant if tz is None else instant.astimezone(tz)

    monkeypatch.setattr(
        retrieval_module, "datetime", types.SimpleNamespace(datetime=_Advancing, UTC=datetime.UTC)
    )
    return reads


def _spy_on_statements(
    store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, object]]:
    """Record every statement the store runs, with its bound parameters."""
    real_execute = store._db.execute
    statements: list[tuple[str, object]] = []

    async def _spy(sql: str, parameters: object = None) -> object:
        statements.append((sql, parameters))
        return await real_execute(sql, parameters)

    monkeypatch.setattr(store._db, "execute", _spy)
    return statements


def _instants_bound_by(
    statements: list[tuple[str, object]], reads: list[str], marker: str
) -> set[str]:
    """The clock readings bound as parameters by the statements that contain ``marker``."""
    bound: set[str] = set()
    for sql, parameters in statements:
        if marker in sql and isinstance(parameters, (list, tuple)):
            bound.update(str(value) for value in parameters if value in reads)
    return bound


class _Search:
    """One search over the shared-instant fixture: its result and the instants it bound."""

    def __init__(self, result: HybridSearchResult, bound: dict[str, set[str]]) -> None:
        self.ids = _ids(result)
        self.scores = dict(result.results)
        self.bound = bound


class TestOneInstantPerSearch:
    """The boost, the ceiling count and the traversal judge an edge at the same instant.

    The clock moves one step on every read. ``R`` has a ``CONSOLIDATED_FROM`` edge to
    ``S``, which also matches the query, but weakly (so the boost sees the edge and the
    expansion still raises ``S``), and a valid one to ``T``. The edge to ``S`` ends half
    a step after the earliest instant any query of the first run bound: a search that
    read the clock once per query would keep the edge in the earliest query and drop it
    from every later one.
    """

    async def _run(
        self,
        make_store: MakeStore,
        monkeypatch: pytest.MonkeyPatch,
        *,
        ceiling: int,
        edge_ends: str,
    ) -> _Search:
        store = await make_store(ceiling=ceiling)
        await _add_reflection(store)
        await _add_source(store, "S", text=_WEAK_MATCH, valid_until=edge_ends)
        await _add_source(store, "T", weight=0.5)
        reads = _advance_clock_on_every_read(monkeypatch)
        statements = _spy_on_statements(store, monkeypatch)

        result = await _search(store, graph_weight=0.3)

        assert len(set(reads)) > 1
        return _Search(
            result,
            {
                name: _instants_bound_by(statements, reads, marker)
                for name, marker in (
                    ("boost", _BOOST),
                    ("count", _CEILING_COUNT),
                    ("traversal", _TRAVERSAL),
                )
            },
        )

    @pytest.mark.parametrize(
        ("ceiling", "queries"),
        [(50, {"boost", "count", "traversal"}), (1, {"boost", "count"})],
        ids=["traversal-reached", "ceiling-decides"],
    )
    async def test_the_three_queries_bind_one_captured_instant(
        self,
        make_store: MakeStore,
        monkeypatch: pytest.MonkeyPatch,
        ceiling: int,
        queries: set[str],
    ) -> None:
        open_run = await self._run(make_store, monkeypatch, ceiling=ceiling, edge_ends=_FAR_FUTURE)
        first_read = min(
            datetime.datetime.fromisoformat(instant)
            for bound in open_run.bound.values()
            for instant in bound
        )

        ends_after = await self._run(
            make_store, monkeypatch, ceiling=ceiling, edge_ends=(first_read + _STEP / 2).isoformat()
        )
        ends_before = await self._run(
            make_store, monkeypatch, ceiling=ceiling, edge_ends=(first_read - _STEP / 2).isoformat()
        )

        # The edge outlives the earliest read only: if any query read a later
        # instant it would drop the edge and the result would differ.
        assert ends_after.ids == open_run.ids
        assert ends_after.scores == pytest.approx(open_run.scores)
        # An edge that ended before every read changes the result, so the check above can fail.
        assert (ends_before.ids, ends_before.scores) != (open_run.ids, open_run.scores)
        for run in (open_run, ends_after, ends_before):
            assert {name for name, bound in run.bound.items() if bound} >= queries
            assert {instant for bound in run.bound.values() for instant in bound} == {
                first_read.isoformat()
            }


class TestWithoutAnEndedEdgeNothingChanges:
    """No lineage edge has ended: the result and its order are what the validity test left alone.

    The expected orders were recorded on the release tip, before either expansion query
    tested ``valid_until``. ``R1`` and ``R2`` share a source; ``R3`` has more sources than
    the ceiling and is skipped as a giant cluster; some edges end in the far future and
    some never end; ``note`` matches the query and links to ``R1``.
    """

    async def _fixture(self, make_store: MakeStore) -> SqliteEngravaCore:
        store = await make_store(ceiling=3)
        for reflection, text in (
            ("R1", "zebra alpha reflection"),
            ("R2", "zebra beta reflection"),
            ("R3", "zebra gamma reflection"),
        ):
            await _add_reflection(store, reflection, text)
        await _add_source(store, "a1", reflection_id="R1", weight=0.9)
        await _add_source(store, "a2", reflection_id="R1", weight=0.6, valid_until=_FAR_FUTURE)
        await _add_source(store, "a3", reflection_id="R1", weight=0.3)
        for source, weight, valid_until in (
            ("b1", 0.5, _FAR_FUTURE),
            ("b2", 0.4, None),
        ):
            await _add_source(
                store, source, reflection_id="R2", weight=weight, valid_until=valid_until
            )
        for source, weight in (("c1", 0.9), ("c2", 0.8), ("c3", 0.7), ("c4", 0.6)):
            await _add_source(store, source, reflection_id="R3", weight=weight)
        await store.create_thought(_thought("note", "zebra note"))
        await _link(store, "note", "R1", weight=0.5)
        await _link(store, "R2", "a2", weight=0.8)
        return store

    async def test_the_expansion_alone_returns_the_same_rows_in_the_same_order(
        self, make_store: MakeStore
    ) -> None:
        store = await self._fixture(make_store)

        result = await _search(store)

        assert _ids(result) == ["note", "R1", "R2", "R3", "a1", "a2", "b1", "b2", "a3"]
        assert "graph_expansion" in result.backends_used

    async def test_with_the_graph_boost_on_too(self, make_store: MakeStore) -> None:
        store = await self._fixture(make_store)

        result = await _search(store, graph_weight=0.3)

        assert _ids(result) == ["note", "R1", "a1", "a2", "R2", "R3", "a3", "b1", "b2"]
        assert {"graph", "graph_expansion"} <= result.backends_used
