"""``valid_time=`` and the ``thought_visibility`` filters apply before ranking.

Each predicate is applied inside every candidate-producing arm, before that arm's
limit, so the top-k is filled from the rows that pass and is never cut by rows the
predicate excludes. The discriminating shape, for each arm:

* the excluded rows are the arm's strongest matches and fill its whole candidate
  budget (``fts_top_k`` / ``vector_top_k`` set to ``top_k``, or a store sized to
  exhaust the default pool), and the test first asserts that the unfiltered arm
  returns nothing but excluded rows;
* with the predicate, the top-k is the eligible rows. A predicate applied after the
  arm's limit would return nothing.

The visibility scenarios use rows whose ``visibility`` column disagrees with the
``visibility`` key of their metadata, so a predicate that reads the metadata instead
of the column selects the other group.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import SqliteEngravaCore, ThoughtVisibility, ValidTime
from tests._valid_time_support import MID, T1, T2, T3, T4, thought
from tests.test_sqlite_vec import sqlite_vec_required

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

DIMENSION = 4
#: A row's embedding identical to the query vector (cosine 1.0).
NEAR = [1.0, 0.0, 0.0, 0.0]
#: A small positive cosine against the query vector: still a candidate, but weaker.
FAR = [0.1, 0.995, 0.0, 0.0]
TOP_K = 3
STRONG_TEXT = "widget widget widget widget widget"
WEAK_TEXT = "widget filler filler filler filler filler filler filler"

EXCLUDED_IDS = {f"excluded{i}" for i in range(TOP_K)}
ELIGIBLE_IDS = {f"eligible{i}" for i in range(TOP_K)}


@dataclass(frozen=True)
class Scenario:
    """One predicate under test: the fields that exclude a row, admit it, and the call."""

    name: str
    excluded: dict[str, Any]
    eligible: dict[str, Any]
    call: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return self.name


_OUTSIDE = {"valid_from": T3, "valid_until": T4}
_INSIDE = {"valid_from": T1, "valid_until": T3}
_PRIVATE_COLUMN = {"visibility": ThoughtVisibility.PRIVATE, "metadata": {"visibility": "public"}}
_PUBLIC_COLUMN = {"visibility": ThoughtVisibility.PUBLIC, "metadata": {"visibility": "private"}}

SCENARIOS = (
    Scenario("valid_at", _OUTSIDE, _INSIDE, {"valid_time": ValidTime.at(MID)}),
    Scenario("valid_within", _OUTSIDE, _INSIDE, {"valid_time": ValidTime.within(T1, T2)}),
    Scenario("valid_between", _OUTSIDE, _INSIDE, {"valid_time": ValidTime.between(T1, T3)}),
    Scenario(
        "thought_visibility", _PRIVATE_COLUMN, _PUBLIC_COLUMN, {"thought_visibility": "public"}
    ),
    Scenario(
        "thought_visibility_member",
        _PRIVATE_COLUMN,
        _PUBLIC_COLUMN,
        {"thought_visibility": ThoughtVisibility.PUBLIC},
    ),
    Scenario(
        "exclude_thought_visibility",
        _PRIVATE_COLUMN,
        _PUBLIC_COLUMN,
        {"exclude_thought_visibility": "private"},
    ),
)


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store with the NumPy vector arm and no embedding provider."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await conn.close()


def _ids(results: list[tuple[str, float]]) -> set[str]:
    return {thought_id for thought_id, _ in results}


async def _populate(store: SqliteEngravaCore, scenario: Scenario, *, excluded: int = TOP_K) -> None:
    """``excluded`` strong matches the predicate drops, and ``TOP_K`` weaker ones it keeps."""
    for i in range(excluded):
        thought_id = f"excluded{i}"
        await store.create_thought(
            thought(thought_id, content=STRONG_TEXT, essence=STRONG_TEXT, **scenario.excluded)
        )
        await store.store_embedding(thought_id, NEAR, model_name="fixture")
    for i in range(TOP_K):
        thought_id = f"eligible{i}"
        await store.create_thought(
            thought(thought_id, content=WEAK_TEXT, essence=WEAK_TEXT, **scenario.eligible)
        )
        await store.store_embedding(thought_id, FAR, model_name="fixture")


@pytest.mark.parametrize("scenario", SCENARIOS, ids=repr)
class TestEveryArmFillsTopKFromEligibleRows:
    """FTS only, vector only, hybrid and the query-less window, on a NumPy store."""

    async def test_fts_only(self, store: SqliteEngravaCore, scenario: Scenario) -> None:
        await _populate(store, scenario)
        shared: dict[str, Any] = {"top_k": TOP_K, "fts_top_k": TOP_K, "vector_weight": 0.0}

        assert _ids(await store.search_fts("widget", top_k=TOP_K)) == EXCLUDED_IDS
        control = await store.search_hybrid("widget", **shared)
        assert _ids(control.results) == EXCLUDED_IDS

        filtered = await store.search_hybrid("widget", **shared, **scenario.call)

        assert _ids(filtered.results) == ELIGIBLE_IDS
        assert "fts5" in filtered.backends_used
        assert "vector" not in filtered.backends_used

    async def test_vector_only(self, store: SqliteEngravaCore, scenario: Scenario) -> None:
        await _populate(store, scenario)
        shared: dict[str, Any] = {
            "query_vector": NEAR,
            "top_k": TOP_K,
            "vector_top_k": TOP_K,
            "fts_weight": 0.0,
        }

        assert _ids(await store.search_similar(NEAR, top_k=TOP_K)) == EXCLUDED_IDS
        control = await store.search_hybrid("zzz-no-fts-match", **shared)
        assert _ids(control.results) == EXCLUDED_IDS

        filtered = await store.search_hybrid("zzz-no-fts-match", **shared, **scenario.call)

        assert _ids(filtered.results) == ELIGIBLE_IDS
        assert "vector" in filtered.backends_used
        assert "fts5" not in filtered.backends_used

    async def test_hybrid(self, store: SqliteEngravaCore, scenario: Scenario) -> None:
        await _populate(store, scenario)
        shared: dict[str, Any] = {
            "query_vector": NEAR,
            "top_k": TOP_K,
            "fts_top_k": TOP_K,
            "vector_top_k": TOP_K,
        }

        control = await store.search_hybrid("widget", **shared)
        assert _ids(control.results) == EXCLUDED_IDS

        filtered = await store.search_hybrid("widget", **shared, **scenario.call)

        assert _ids(filtered.results) == ELIGIBLE_IDS
        assert {"fts5", "vector"} <= filtered.backends_used

    async def test_query_less_window(self, store: SqliteEngravaCore, scenario: Scenario) -> None:
        """Eight newer excluded rows fill the whole widened window (``2 * 4`` rows)."""
        top_k, widening = 2, 4
        excluded_count = top_k * widening
        for i in range(excluded_count):
            await store.create_thought(
                thought(f"excluded{i}", updated_cycle=100 - i, **scenario.excluded)
            )
        for i in range(TOP_K):
            await store.create_thought(
                thought(f"eligible{i}", updated_cycle=10 - i, **scenario.eligible)
            )
        shared: dict[str, Any] = {"top_k": top_k, "fts_weight": 0.0, "vector_weight": 0.0}

        window = await store._retrieval._fallback_hybrid_results(
            top_k=excluded_count, current_cycle=None, recency_half_life=1
        )
        assert {thought_id for thought_id, _ in window} == {
            f"excluded{i}" for i in range(excluded_count)
        }
        control = await store.search_hybrid("", **shared)
        assert _ids(control.results) <= {f"excluded{i}" for i in range(excluded_count)}
        assert len(control.results) == top_k

        filtered = await store.search_hybrid("", **shared, **scenario.call)

        assert _ids(filtered.results) == {"eligible0", "eligible1"}
        assert not {"fts5", "vector"} & filtered.backends_used


@pytest.mark.parametrize("scenario", SCENARIOS, ids=repr)
class TestRecallFillsTopKFromEligibleRows:
    """``recall`` forwards the predicate; the store is sized to exhaust the default pool."""

    async def test_recall(self, store: SqliteEngravaCore, scenario: Scenario) -> None:
        pool = 50
        await _populate(store, scenario, excluded=pool + 1)

        control = await store.recall("widget", top_k=TOP_K)
        assert all(thought_id.startswith("excluded") for thought_id, _ in control.results)
        assert len(control.results) == TOP_K

        filtered = await store.recall("widget", top_k=TOP_K, **scenario.call)

        assert _ids(filtered.results) == ELIGIBLE_IDS


@sqlite_vec_required
@pytest.mark.parametrize("scenario", SCENARIOS, ids=repr)
class TestVectorArmOnASqliteVecStore:
    """A predicate takes the exhaustive path on a ``vec0`` store, and fills the top-k."""

    async def _build(self, tmp_path: Path) -> SqliteEngravaCore:
        db = await aiosqlite.connect(str(tmp_path / "vec.db"))
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA foreign_keys=ON")
        store = SqliteEngravaCore(db)
        store._owns_connection = True
        await store.ensure_schema()
        await store._configure_vector_backend(
            backend_name="sqlite-vec", embedding_dimension=DIMENSION
        )
        return store

    async def test_vector_only(
        self, tmp_path: Path, scenario: Scenario, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await self._build(tmp_path)
        try:
            backend = store._vector_backend
            assert backend is not None
            await _populate(store, scenario)
            backend_calls: list[object] = []
            numpy_clauses: list[object] = []
            real_search = backend.search
            real_numpy = store._retrieval._search_similar_numpy

            async def counting_search(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
                backend_calls.append(args)
                return await real_search(*args, **kwargs)

            async def counting_numpy(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
                numpy_clauses.append(kwargs.get("_filter_clause"))
                return await real_numpy(*args, **kwargs)

            monkeypatch.setattr(backend, "search", counting_search)
            monkeypatch.setattr(store._retrieval, "_search_similar_numpy", counting_numpy)
            shared: dict[str, Any] = {
                "query_vector": NEAR,
                "top_k": TOP_K,
                "vector_top_k": TOP_K,
                "fts_weight": 0.0,
            }

            # The unfiltered arm is served by vec0 and holds only excluded rows.
            arm = await store.search_similar(NEAR, top_k=TOP_K)
            assert _ids(arm) == EXCLUDED_IDS
            control = await store.search_hybrid("zzz-no-fts-match", **shared)
            assert _ids(control.results) == EXCLUDED_IDS
            assert len(backend_calls) == 2
            assert numpy_clauses == []

            backend_calls.clear()
            filtered = await store.search_hybrid("zzz-no-fts-match", **shared, **scenario.call)

            assert _ids(filtered.results) == ELIGIBLE_IDS
            assert backend_calls == [], "a predicate must not use the vec0 KNN path"
            assert len(numpy_clauses) == 1
            assert numpy_clauses[0] is not None
        finally:
            await store.close()
