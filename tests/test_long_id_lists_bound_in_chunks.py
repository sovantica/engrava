"""A long id list is bound in chunks that fit SQLite's variable limit.

SQLite limits how many values one statement may bind (999 in builds before 3.32). The
retrieval engine lists a candidate set of ids in ``IN (...)``, so a large pool must be run
as several statements whose ids, together with the statement's other bound values, fit
the budget, and the results merged so the caller sees what one statement returned.

Every test lowers the limit on a **fresh** connection before the statement under test first
runs (SQLite keeps prepared statements in the connection's cache, and one prepared before the
limit was lowered still runs) and patches the engine's ``_SQLITE_MAX_VARS`` to the same
number. The comparison answer comes from a separate connection with the default limit and the
constant intact, where the 130 ids below are one statement.
"""

from __future__ import annotations

import contextlib
import datetime
import shutil
import sqlite3
from typing import TYPE_CHECKING, TypeVar

import aiosqlite
import pytest

from engrava import HygienePolicyConfig, SqliteEngravaCore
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
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.core import retrieval

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

#: How many observations and reflections the seed holds. Both are far above every lowered
#: limit below, so each site runs over a list several chunks long.
_OBSERVATIONS = 130
_REFLECTIONS = 30
_PAST = "2001-01-01T00:00:00+00:00"
_NOW_ISO = "2026-06-01T00:00:00+00:00"
_NOW = datetime.datetime(2026, 6, 1, tzinfo=datetime.UTC)
_PRIORITIES = (Priority.P1, Priority.P2, Priority.P3, Priority.P4)
_T = TypeVar("_T")


def _oid(index: int) -> str:
    return f"t{index:03d}"


def _rid(index: int) -> str:
    return f"r{index:03d}"


_OBSERVATION_IDS = [_oid(i) for i in range(_OBSERVATIONS)]
_REFLECTION_IDS = [_rid(i) for i in range(_REFLECTIONS)]
_ALL_IDS = [*_OBSERVATION_IDS, *_REFLECTION_IDS]


def _record(thought_id: str, index: int, *, reflection: bool = False) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.REFLECTION if reflection else ThoughtType.OBSERVATION,
        essence="zebra",
        content=f"zebra {index}",
        priority=_PRIORITIES[index % 4],
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=index,
        updated_cycle=index,
        source="test",
        metadata={
            "unit": f"u{index % 5}",
            "k0": index % 2,
            "k1": index % 3,
            "k2": index % 4,
            "k3": index % 5,
            "k4": "x",
            "k5": "y",
        },
    )


def _edge(from_id: str, to_id: str, edge_type: EdgeType, weight: float) -> EdgeRecord:
    return EdgeRecord(
        edge_id=f"{from_id}>{to_id}",
        from_thought_id=from_id,
        to_thought_id=to_id,
        edge_type=edge_type,
        weight=weight,
        created_cycle=0,
        source=KnowledgeSource.DREAMING,
    )


async def _seed(path: Path) -> None:
    """130 observations (some expired, some archived), 30 reflections and their edges."""
    conn = await aiosqlite.connect(str(path))
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    try:
        await store.ensure_schema()
        for index in range(_OBSERVATIONS):
            await store.create_thought(_record(_oid(index), index))
        for index in range(_REFLECTIONS):
            await store.create_thought(_record(_rid(index), index, reflection=True))
        # Written directly: the public calls refuse a past expiry.
        await conn.execute(
            "UPDATE thought SET expires_at = ? WHERE thought_id IN "
            "(SELECT thought_id FROM thought WHERE thought_id LIKE 't%' "
            "AND CAST(substr(thought_id, 2) AS INTEGER) % 13 = 0)",
            (_PAST,),
        )
        await conn.execute(
            "UPDATE thought SET lifecycle_status = 'ARCHIVED' WHERE thought_id IN "
            "(SELECT thought_id FROM thought WHERE thought_id LIKE 't%' "
            "AND CAST(substr(thought_id, 2) AS INTEGER) % 17 = 1)"
        )
        await conn.commit()
        # Reflection i lists 1 + (i % 8) sources, each with its own weight.
        for index in range(_REFLECTIONS):
            for member in range(1 + index % 8):
                source = (index * 3 + member * 7) % _OBSERVATIONS
                await store.create_edge(
                    _edge(
                        _rid(index),
                        _oid(source),
                        EdgeType.CONSOLIDATED_FROM,
                        1.0 - 0.001 * (index * 8 + member),
                    )
                )
        # A ring and a chord among the observations, for the adjacency read.
        for index in range(_OBSERVATIONS):
            for step, weight in ((1, 0.8), (5, 0.6)):
                other = (index + step) % _OBSERVATIONS
                await store.create_edge(
                    _edge(
                        _oid(index),
                        _oid(other),
                        EdgeType.ASSOCIATED,
                        weight - 0.0001 * index,
                    )
                )
        await conn.commit()
    finally:
        await conn.close()


@pytest.fixture
async def seed(tmp_path: Path) -> Path:
    path = tmp_path / "seed.db"
    await _seed(path)
    return path


async def _lowered_connection(path: Path, limit: int | None) -> aiosqlite.Connection:
    """A fresh connection with its variable limit lowered before any statement runs."""
    conn = await aiosqlite.connect(str(path))
    conn.row_factory = aiosqlite.Row
    if limit is not None:
        await conn._execute(
            conn._conn.setlimit,
            sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER,
            limit,
        )
    return conn


@contextlib.asynccontextmanager
async def _open(
    path: Path, *, limit: int | None = None, **store_kwargs: object
) -> AsyncIterator[SqliteEngravaCore]:
    conn = await _lowered_connection(path, limit)
    try:
        store = SqliteEngravaCore(conn, **store_kwargs)  # type: ignore[arg-type]
        await store.ensure_schema()
        yield store
    finally:
        await conn.close()


async def _same_as_one_statement(
    path: Path,
    call: Callable[[SqliteEngravaCore], Awaitable[_T]],
    *,
    limit: int,
    monkeypatch: pytest.MonkeyPatch,
) -> _T:
    """Run *call* on a connection limited to *limit*; it equals the unlimited answer.

    The expected answer is read first, on a separate connection with the default limit and
    the engine's constant intact, so the 130 ids are one statement. The limited run follows,
    on a fresh connection, with the constant lowered to the same number.
    """
    async with _open(path) as unlimited:
        expected = await call(unlimited)
    with monkeypatch.context() as patch:
        patch.setattr(retrieval, "_SQLITE_MAX_VARS", limit)
        async with _open(path, limit=limit) as limited:
            actual = await call(limited)
    assert actual == expected
    return actual


def _filter_clause(count: int) -> tuple[str, list[object]]:
    """A metadata predicate of *count* equality terms, as the search paths compile it."""
    predicates = [
        FieldPredicate(path, FieldOp.EQ, value)
        for path, value in (
            ("$.k4", "x"),
            ("$.k5", "y"),
            ("$.k4", "x"),
            ("$.k5", "y"),
            ("$.k4", "x"),
            ("$.k5", "y"),
        )[:count]
    ]
    compiled = compile_effective_predicate(MetadataFilter(predicates), None, column="metadata_json")
    assert compiled is not None
    return compiled


def _scores() -> dict[str, float]:
    """A candidate map where a reflection's score rises with its id."""
    scores = {_oid(i): 0.1 + 0.001 * i for i in range(_OBSERVATIONS)}
    scores.update({_rid(i): 0.5 + 0.01 * i for i in range(_REFLECTIONS)})
    return scores


# ---------------------------------------------------------------------------
# The helper
# ---------------------------------------------------------------------------


class TestTheChunkingHelper:
    """``_id_chunks`` splits to the budget, drops duplicates and reads the limit when called."""

    def test_the_chunk_size_is_the_budget_less_the_other_values_over_the_copies(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(retrieval, "_SQLITE_MAX_VARS", 20)
        ids = [f"i{n}" for n in range(50)]
        assert [len(c) for c in retrieval._id_chunks(ids)] == [20, 20, 10]
        assert [len(c) for c in retrieval._id_chunks(ids, other_values=5)] == [15, 15, 15, 5]
        assert [len(c) for c in retrieval._id_chunks(ids, copies=2)] == [10] * 5
        sizes = [len(c) for c in retrieval._id_chunks(ids, other_values=5, copies=2)]
        assert sizes == [7] * 7 + [1]

    def test_a_chunk_always_holds_at_least_one_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Other values that fill the budget leave SQLite's own limit to decide (one id)."""
        monkeypatch.setattr(retrieval, "_SQLITE_MAX_VARS", 20)
        for other_values in (19, 20, 500):
            chunks = retrieval._id_chunks(["a", "b", "c"], other_values=other_values)
            assert chunks == [["a"], ["b"], ["c"]]

    def test_the_limit_is_read_when_called(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ids = [f"i{n}" for n in range(30)]
        assert len(retrieval._id_chunks(ids)) == 1
        monkeypatch.setattr(retrieval, "_SQLITE_MAX_VARS", 10)
        assert len(retrieval._id_chunks(ids)) == 3

    def test_duplicates_are_dropped_keeping_the_first_of_each_in_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(retrieval, "_SQLITE_MAX_VARS", 3)
        assert retrieval._id_chunks(["b", "a", "b", "c", "a", "d"]) == [["b", "a", "c"], ["d"]]

    def test_an_empty_list_is_no_chunk_and_any_iterable_is_taken(self) -> None:
        assert retrieval._id_chunks([]) == []
        assert retrieval._id_chunks({"only"}) == [["only"]]
        assert retrieval._id_chunks(iter(range(3))) == [[0, 1, 2]]


# ---------------------------------------------------------------------------
# Every chunked statement, over a list longer than the limit
# ---------------------------------------------------------------------------


class TestEverySiteMatchesOneStatement:
    """Each site, over more ids than one statement may bind, answers as one statement does."""

    async def test_vec0_results_are_filtered_in_input_order(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        results = [(thought_id, 1.0 - 0.001 * n) for n, thought_id in enumerate(_OBSERVATION_IDS)]
        reordered = [*reversed(results[:40]), *results[40:]]

        async def call(store: SqliteEngravaCore) -> list[tuple[str, float]]:
            return await store._retrieval._filter_expired_results(reordered)

        kept = await _same_as_one_statement(seed, call, limit=8, monkeypatch=monkeypatch)
        assert 0 < len(kept) < len(reordered)  # expired and archived rows are dropped
        assert kept == [pair for pair in reordered if pair in kept]  # input order kept

    async def test_cycle_recency_scores(self, seed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        async def call(store: SqliteEngravaCore) -> dict[str, float]:
            return await store._retrieval._load_recency_scores(
                thought_ids=set(_ALL_IDS), current_cycle=300, recency_half_life=50
            )

        scores = await _same_as_one_statement(seed, call, limit=8, monkeypatch=monkeypatch)
        assert set(scores) == set(_ALL_IDS)

    async def test_transaction_recency_scores(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def call(store: SqliteEngravaCore) -> dict[str, float]:
            return await store._retrieval._load_transaction_recency_scores(
                thought_ids=set(_ALL_IDS), now=_NOW, half_life_seconds=3600.0
            )

        scores = await _same_as_one_statement(seed, call, limit=8, monkeypatch=monkeypatch)
        assert set(scores) == set(_ALL_IDS)

    async def test_priority_scores(self, seed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        async def call(store: SqliteEngravaCore) -> dict[str, float]:
            return await store._retrieval._load_priority_scores(thought_ids=set(_ALL_IDS))

        scores = await _same_as_one_statement(seed, call, limit=8, monkeypatch=monkeypatch)
        assert set(scores) == set(_ALL_IDS)
        assert len(set(scores.values())) > 1

    async def test_the_reflection_type_lookup(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """150 window ids at limit 8; the reflections' member counts run in the same call."""

        async def call(store: SqliteEngravaCore) -> list[str]:
            return await store._retrieval._find_healthy_reflection_seeds(
                combined=_scores(),
                expansion_top_n=30,
                reflection_source_ceiling=4,
                now_iso=_NOW_ISO,
            )

        seeds = await _same_as_one_statement(seed, call, limit=8, monkeypatch=monkeypatch)
        assert seeds  # some reflections pass the source ceiling ...
        assert len(seeds) < _REFLECTIONS  # ... and some do not

    async def test_the_member_counts_with_a_filter_bound_beside_the_ids(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The filter's values and the instant leave room for four ids, not eight."""
        fragment, params = _filter_clause(4)
        limit = 1 + len(params) + 4

        async def call(store: SqliteEngravaCore) -> list[str]:
            return await store._retrieval._find_healthy_reflection_seeds(
                combined=_scores(),
                expansion_top_n=30,
                reflection_source_ceiling=4,
                now_iso=_NOW_ISO,
                _filter_clause=(fragment, params),
            )

        # The type lookup binds no other value, so it needs no more room than this.
        seeds = await _same_as_one_statement(seed, call, limit=limit, monkeypatch=monkeypatch)
        assert seeds

    async def test_the_sources_of_reflections_across_chunks_in_one_order(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """30 reflections, scored so their rank order is the reverse of their id order."""

        async def call(
            store: SqliteEngravaCore,
        ) -> tuple[list[tuple[str, float]], list[tuple[str, str]], int]:
            combined = {_rid(i): 0.5 + 0.01 * i for i in range(_REFLECTIONS)}
            sources: dict[str, str] = {}
            added = await store._retrieval._expand_via_consolidated_from(
                combined=combined,
                expansion_top_n=30,
                propagation_factor=0.7,
                max_sources_per_reflection=20,
                reflection_source_ceiling=50,
                expansion_sources=sources,
                now_iso=_NOW_ISO,
            )
            return list(combined.items()), list(sources.items()), added

        items, sources, added = await _same_as_one_statement(
            seed, call, limit=10, monkeypatch=monkeypatch
        )
        assert added > 0
        assert sources  # observations the pool did not hold, introduced through reflections
        assert [parent for _, parent in sources] == sorted(parent for _, parent in sources)
        assert items

    async def test_expansion_targets_with_a_filter_and_the_instant_beside_the_ids(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fragment, params = _filter_clause(6)
        limit = 1 + len(params) + 8

        async def call(store: SqliteEngravaCore) -> frozenset[str]:
            return await store._retrieval._filter_observation_ids(
                _OBSERVATION_IDS, include_archived=False, _filter_clause=(fragment, params)
            )

        found = await _same_as_one_statement(seed, call, limit=limit, monkeypatch=monkeypatch)
        assert 0 < len(found) < _OBSERVATIONS  # expired and archived rows are left out

    async def test_expansion_targets_without_a_filter(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def call(store: SqliteEngravaCore) -> frozenset[str]:
            return await store._retrieval._filter_observation_ids(
                _OBSERVATION_IDS, include_archived=True
            )

        found = await _same_as_one_statement(seed, call, limit=8, monkeypatch=monkeypatch)
        assert 0 < len(found) < _OBSERVATIONS  # expired rows are still left out

    async def test_collapse_unit_keys_with_the_path_reads_bound_before_the_ids(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Three paths bind six values before the ids, which leave room for seven."""
        paths = ("$.unit", "$.k0", "$.k3")
        limit = 6 + 7

        async def call(store: SqliteEngravaCore) -> dict[str, tuple[object, ...] | None]:
            return await store._retrieval._fetch_collapse_unit_keys(
                thought_ids=_ALL_IDS, paths=paths
            )

        keys = await _same_as_one_statement(seed, call, limit=limit, monkeypatch=monkeypatch)
        assert set(keys) == set(_ALL_IDS)
        assert keys[_oid(7)] == ("u2", 1, 2)

    async def test_the_reflection_ids_among_the_candidates(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def call(store: SqliteEngravaCore) -> tuple[set[str], list[tuple[str, float]]]:
            combined = _scores()
            ids = await store._retrieval._apply_reflection_filter_boost(
                combined=combined,
                include_reflections=True,
                resolved_reflection_boost=2.0,
                needs_reflection_ids=True,
            )
            return ids, list(combined.items())

        ids, items = await _same_as_one_statement(seed, call, limit=8, monkeypatch=monkeypatch)
        assert ids == set(_REFLECTION_IDS)
        assert dict(items)[_rid(3)] == pytest.approx(2.0 * (0.5 + 0.03))

    async def test_adjacency_binds_each_chunk_twice(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No filter: five values besides two copies of each chunk. At limit 15, chunks of 5."""

        async def call(store: SqliteEngravaCore) -> list[tuple[str, list[tuple[str, float]]]]:
            found = await store._retrieval._fetch_candidate_adjacency(
                _OBSERVATION_IDS, max_neighbors=3, now_iso=_NOW_ISO
            )
            return list(found.items())

        found = await _same_as_one_statement(seed, call, limit=15, monkeypatch=monkeypatch)
        assert len(found) == _OBSERVATIONS
        assert all(len(neighbours) == 3 for _, neighbours in found)

    async def test_adjacency_with_a_filter_bound_twice_beside_the_chunk_twice(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The filter's values twice, the instants, edge types and cap leave room for 4 ids."""
        fragment, params = _filter_clause(4)
        limit = 5 + 2 * len(params) + 2 * 4

        async def call(store: SqliteEngravaCore) -> list[tuple[str, list[tuple[str, float]]]]:
            found = await store._retrieval._fetch_candidate_adjacency(
                _OBSERVATION_IDS,
                max_neighbors=3,
                now_iso=_NOW_ISO,
                _filter_clause=(fragment, params),
            )
            return list(found.items())

        found = await _same_as_one_statement(seed, call, limit=limit, monkeypatch=monkeypatch)
        assert len(found) == _OBSERVATIONS

    async def test_a_duplicate_id_across_a_chunk_boundary_counts_once(
        self, seed: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An ``IN`` list ignores a repeat; two chunks holding it must not return its rows twice."""
        ids = [*_OBSERVATION_IDS[:12], *_OBSERVATION_IDS[:12]]

        async def call(store: SqliteEngravaCore) -> dict[str, list[tuple[str, float]]]:
            return await store._retrieval._fetch_candidate_adjacency(
                ids, max_neighbors=3, now_iso=_NOW_ISO
            )

        found = await _same_as_one_statement(seed, call, limit=15, monkeypatch=monkeypatch)
        assert all(len(neighbours) == 3 for neighbours in found.values())


# ---------------------------------------------------------------------------
# Control: under the default budget each statement runs once
# ---------------------------------------------------------------------------


class TestTheDefaultBudgetKeepsOneStatement:
    """A list below the limit is still one statement per site (no behaviour change)."""

    async def test_a_list_below_the_limit_is_bound_in_one_statement(self, seed: Path) -> None:
        statements: list[str] = []
        async with _open(seed) as store:
            await store._db.set_trace_callback(statements.append)
            try:
                await store._retrieval._load_priority_scores(thought_ids=set(_ALL_IDS))
            finally:
                await store._db.set_trace_callback(None)
        selects = [s for s in statements if s.lstrip().startswith("SELECT thought_id, priority")]
        assert len(selects) == 1


# ---------------------------------------------------------------------------
# A real search above the 999 floor
# ---------------------------------------------------------------------------


async def _seed_large(path: Path) -> None:
    """1300 matching thoughts, every tenth a reflection listing three of its neighbours."""
    conn = await aiosqlite.connect(str(path))
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    try:
        await store.ensure_schema()
        for index in range(1300):
            await store.create_thought(_record(f"p{index:04d}", index, reflection=index % 10 == 0))
        for index in range(0, 1300, 10):
            for neighbour in (index + 1, index + 2, index + 3):
                await store.create_edge(
                    _edge(
                        f"p{index:04d}",
                        f"p{neighbour:04d}",
                        EdgeType.CONSOLIDATED_FROM,
                        0.9,
                    )
                )
        await conn.commit()
    finally:
        await conn.close()


class TestASearchAboveTheFloorRaisesNothing:
    """With the limit at 999 and the engine's constant unpatched, large pools are searched."""

    @pytest.mark.parametrize(
        "recency",
        [{"current_cycle": 2000}, {"recency_now": _NOW_ISO}],
        ids=["cycle-recency", "transaction-recency"],
    )
    async def test_search_hybrid_over_1300_candidates_matches_the_unlimited_search(
        self, tmp_path: Path, recency: dict[str, object]
    ) -> None:
        path = tmp_path / "large.db"
        await _seed_large(path)
        arguments: dict[str, object] = {
            "top_k": 1200,
            "priority_weight": 0.5,
            "recency_weight": 0.2,
            "reflection_boost": 2.0,
            "graph_weight": 0.3,
            **recency,
        }
        async with _open(path) as unlimited:
            expected = await unlimited.search_hybrid("zebra", **arguments)  # type: ignore[arg-type]
        async with _open(path, limit=999) as limited:
            actual = await limited.search_hybrid("zebra", **arguments)  # type: ignore[arg-type]
        assert len(expected.results) == 1200
        assert actual == expected


# ---------------------------------------------------------------------------
# Restore refreshes the sqlite-vec index in chunks
# ---------------------------------------------------------------------------


class TestRestoreRefreshesTheVectorIndexInChunks:
    """More replaced embedding rows than the limit allows still restore and refresh."""

    def test_a_merge_that_replaces_120_embedding_rows_at_limit_100(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("sqlite_vec")
        import asyncio

        from click.testing import CliRunner

        from engrava.cli.main import cli
        from engrava.infrastructure.sqlite import aiosqlite_connect
        from tests._vector_index_support import (
            AXIS_X,
            AXIS_Y,
            AXIS_Z,
            MODEL,
            embedding_rowids,
            index_equals_table,
            open_core,
            thought,
            vec_rowids,
        )

        limit = 100
        path = tmp_path / "vec.db"
        snapshot = tmp_path / "snapshot.jsonl"

        async def build() -> None:
            store = await open_core(path)
            try:
                for index in range(120):
                    await store.create_thought(thought(f"v{index:03d}"))
                    await store.store_embedding(
                        f"v{index:03d}", [AXIS_X, AXIS_Y, AXIS_Z][index % 3], model_name=MODEL
                    )
                await store._db.commit()
            finally:
                await store.close()

        async def after_the_next_open() -> tuple[bool, int, int]:
            reopened = await open_core(path)
            try:
                return (
                    await index_equals_table(reopened._db),
                    len(await embedding_rowids(reopened._db)),
                    len(await vec_rowids(reopened._db)),
                )
            finally:
                await reopened.close()

        asyncio.run(build())
        taken = CliRunner().invoke(cli, ["--db", str(path), "snapshot", "-o", str(snapshot)])
        assert taken.exit_code == 0, taken.output

        real_connect = aiosqlite_connect.connect

        async def limited_connect(*args: object, **kwargs: object) -> aiosqlite.Connection:
            conn = await real_connect(*args, **kwargs)  # type: ignore[arg-type]
            await conn._execute(conn._conn.setlimit, sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, limit)
            return conn

        with monkeypatch.context() as patch:
            patch.setattr(aiosqlite_connect, "connect", limited_connect)
            patch.setattr(retrieval, "_SQLITE_MAX_VARS", limit)
            restored = CliRunner().invoke(cli, ["--db", str(path), "restore", "-i", str(snapshot)])
        assert restored.exit_code == 0, restored.output
        assert asyncio.run(after_the_next_open()) == (True, 120, 120)


# ---------------------------------------------------------------------------
# The protected-priorities guards bind one value
# ---------------------------------------------------------------------------

_FILLERS = tuple(f"X{n:04d}" for n in range(1000))
#: "P1" and 1000 further entries, once distinct and once as copies of "P1".
_LONG_PROTECTED = {
    "distinct": ("P1", *_FILLERS),
    "copies": ("P1",) * 1001,
}
_HYGIENE_NOW = datetime.datetime(2026, 1, 1, 12, tzinfo=datetime.UTC)
_LONG_AGO = "2000-01-01T00:00:00+00:00"


def _cold(index: int, priority: Priority) -> ThoughtRecord:
    """A thought old enough that any hygiene policy below may archive it."""
    return ThoughtRecord(
        thought_id=f"h{index:03d}",
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {index}",
        content=f"content {index}",
        priority=priority,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=index,
        updated_cycle=index,
        source="test",
        confidence=0.5,
        action_outcome_score=0.0,
        created_at=_LONG_AGO,
        updated_at=_LONG_AGO,
    )


async def _seed_priorities(path: Path, *, archived: bool) -> None:
    """Six thoughts, P1 to P4 and two more P1 and P2; optionally already hygiene-archived."""
    priorities = (Priority.P1, Priority.P2, Priority.P3, Priority.P4, Priority.P1, Priority.P2)
    conn = await aiosqlite.connect(str(path))
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    try:
        await store.ensure_schema()
        for index, priority in enumerate(priorities):
            await store.create_thought(_cold(index, priority))
        if archived:
            await conn.execute(
                "UPDATE thought SET lifecycle_status = 'ARCHIVED', archived_at_cycle = 1, "
                "archived_at = ?",
                (_LONG_AGO,),
            )
        await conn.commit()
    finally:
        await conn.close()


async def _hygiene_pass(
    path: Path, protected: tuple[str, ...], *, limit: int | None, collect: bool
) -> list[tuple[str, str]]:
    """Run one hygiene pass on a copy of *path*; return every thought and its status."""
    copy = path.with_name(f"{path.stem}-{'short' if limit is None else 'long'}.db")
    shutil.copyfile(path, copy)
    policy = HygienePolicyConfig(
        enabled=True,
        min_inactivity_age_seconds=0,
        eviction_threshold=0.0 if collect else 1.0,
        auto_gc_enabled=collect,
        gc_min_archive_age_cycles=0,
        gc_restore_window_seconds=0,
        protected_priorities=protected,
    )
    async with _open(copy, limit=limit, hygiene_policy=policy) as store:
        await store.run_hygiene(current_cycle=1000, now=_HYGIENE_NOW)
        cursor = await store._db.execute(
            "SELECT thought_id, lifecycle_status FROM thought ORDER BY thought_id"
        )
        return [(str(row[0]), str(row[1])) for row in await cursor.fetchall()]


@pytest.mark.parametrize("variant", sorted(_LONG_PROTECTED))
class TestAHugeProtectedListIsOneBoundValue:
    """The configuration accepts any length, and the guards no longer bind one value each."""

    async def test_the_archive_pass_protects_what_a_short_list_protects(
        self, tmp_path: Path, variant: str
    ) -> None:
        path = tmp_path / "archive.db"
        await _seed_priorities(path, archived=False)
        short = await _hygiene_pass(path, ("P1",), limit=None, collect=False)
        long = await _hygiene_pass(path, _LONG_PROTECTED[variant], limit=999, collect=False)
        assert long == short
        statuses = dict(short)
        assert statuses["h000"] == statuses["h004"] == "ACTIVE"  # P1 is protected
        assert statuses["h001"] == "ARCHIVED"  # P2 is not

    async def test_the_collection_pass_protects_what_a_short_list_protects(
        self, tmp_path: Path, variant: str
    ) -> None:
        path = tmp_path / "collect.db"
        await _seed_priorities(path, archived=True)
        short = await _hygiene_pass(path, ("P1",), limit=None, collect=True)
        long = await _hygiene_pass(path, _LONG_PROTECTED[variant], limit=999, collect=True)
        assert long == short
        assert [thought_id for thought_id, _ in short] == ["h000", "h004"]  # only P1 survives

    def test_the_archived_gc_of_the_command_line_protects_what_a_short_list_protects(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
    ) -> None:
        import asyncio

        from click.testing import CliRunner

        from engrava.cli.main import cli
        from engrava.infrastructure.sqlite import aiosqlite_connect

        path = tmp_path / "gc.db"
        asyncio.run(_seed_priorities(path, archived=True))
        real_connect = aiosqlite_connect.connect

        async def limited_connect(*args: object, **kwargs: object) -> aiosqlite.Connection:
            conn = await real_connect(*args, **kwargs)  # type: ignore[arg-type]
            await conn._execute(conn._conn.setlimit, sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
            return conn

        survivors: dict[str, list[str]] = {}
        for name, protected, limit in (
            ("short", ("P1",), None),
            ("long", _LONG_PROTECTED[variant], 999),
        ):
            target = tmp_path / f"{name}.db"
            shutil.copyfile(path, target)
            config = tmp_path / f"{name}.yaml"
            entries = "".join(f"    - {entry}\n" for entry in protected)
            config.write_text(
                f"database:\n  path: {target}\nhygiene_policy:\n  protected_priorities:\n{entries}",
                encoding="utf-8",
            )
            with monkeypatch.context() as patch:
                if limit is not None:
                    patch.setattr(aiosqlite_connect, "connect", limited_connect)
                result = CliRunner().invoke(
                    cli, ["--db", str(target), "--config", str(config), "gc"]
                )
            assert result.exit_code == 0, result.output
            connection = sqlite3.connect(target)
            try:
                survivors[name] = [
                    row[0]
                    for row in connection.execute("SELECT thought_id FROM thought ORDER BY 1")
                ]
            finally:
                connection.close()
        assert survivors["long"] == survivors["short"] == ["h000", "h004"]

    async def test_the_command_line_clause_binds_one_value_whatever_the_length(
        self, tmp_path: Path, variant: str
    ) -> None:
        from engrava.cli.config import EngravaCLIConfig
        from engrava.cli.main import _resolve_gc_protection

        entries = "".join(f"    - {entry}\n" for entry in _LONG_PROTECTED[variant])
        config = tmp_path / "engrava.yaml"
        config.write_text(
            f"database:\n  path: {tmp_path / 'x.db'}\nhygiene_policy:\n"
            f"  protected_priorities:\n{entries}",
            encoding="utf-8",
        )
        cli_config = EngravaCLIConfig(db_path=tmp_path / "x.db", config_path=config)
        clause, params, _, protected = await _resolve_gc_protection(
            cli_config, include_pinned=False
        )
        assert protected == _LONG_PROTECTED[variant]
        assert len(params) == 1
        assert clause.count("?") == 1
