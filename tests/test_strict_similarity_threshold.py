"""A vector candidate is kept only when its similarity is strictly above the threshold.

Both vector arms (the brute-force numpy arm and the sqlite-vec ``vec0`` arm) used
to keep a candidate at ``similarity >= threshold``. At the default threshold of
``0.0`` that kept orthogonal candidates (cosine exactly zero), which padded the
result of a small store with rows that have nothing in common with the query.
"""

from __future__ import annotations

import importlib.util
import math
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SearchConfig, SqliteEngravaCore
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    MakeStore = Callable[[bool], Awaitable[SqliteEngravaCore]]

_QUERY = [1.0, 0.0, 0.0, 0.0]

# Cosines against ``_QUERY`` that are exact in float32 and float64 alike: the
# query itself gives 1.0, ``[1, 1, 1, 1]`` gives 1 / 2 = 0.5, an orthogonal unit
# vector gives 0.0 and the negated query gives -1.0.
_VECTORS: dict[str, list[float]] = {
    "same": [1.0, 0.0, 0.0, 0.0],
    "above": [0.51, 0.86, 0.0, 0.0],  # cosine about 0.51
    "half": [1.0, 1.0, 1.0, 1.0],  # cosine exactly 0.5
    "ortho": [0.0, 1.0, 0.0, 0.0],  # cosine exactly 0.0
    "opposite": [-1.0, 0.0, 0.0, 0.0],  # cosine exactly -1.0
}

_needs_sqlite_vec = pytest.mark.skipif(
    importlib.util.find_spec("sqlite_vec") is None, reason="sqlite-vec package not installed"
)


def _thought(thought_id: str, essence: str = "vector row") -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=essence,
        content=f"body of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


@pytest.fixture
async def make_store(tmp_path: Path) -> AsyncIterator[MakeStore]:
    """Build stores holding ``_VECTORS``; ``True`` selects the sqlite-vec arm."""
    connections: list[aiosqlite.Connection] = []

    async def _make(use_vec0: bool) -> SqliteEngravaCore:
        conn = await aiosqlite.connect(str(tmp_path / f"strict-{len(connections)}.db"))
        conn.row_factory = aiosqlite.Row
        connections.append(conn)
        store = SqliteEngravaCore(conn, search_config=SearchConfig(graph_expansion_enabled=False))
        await store.ensure_schema()
        if use_vec0:
            await store._configure_vector_backend(backend_name="sqlite-vec", embedding_dimension=4)
        for thought_id, vector in _VECTORS.items():
            await store.create_thought(_thought(thought_id))
            await store.store_embedding(thought_id, vector, model_name="strict-test")
        await conn.commit()
        return store

    yield _make
    for conn in connections:
        await conn.close()


_ARMS = [
    pytest.param(False, id="numpy"),
    pytest.param(True, id="vec0", marks=_needs_sqlite_vec),
]


async def _ids(store: SqliteEngravaCore, threshold: float) -> list[str]:
    results = await store.search_similar(_QUERY, top_k=10, threshold=threshold)
    return [thought_id for thought_id, _ in results]


@pytest.mark.parametrize("use_vec0", _ARMS)
class TestTheDefaultThreshold:
    async def test_orthogonal_and_opposite_candidates_are_not_returned(
        self, make_store: MakeStore, use_vec0: bool
    ) -> None:
        store = await make_store(use_vec0)

        returned = await _ids(store, 0.0)

        assert "ortho" not in returned
        assert "opposite" not in returned
        assert returned == ["same", "above", "half"]

    async def test_the_default_argument_is_the_strict_zero_threshold(
        self, make_store: MakeStore, use_vec0: bool
    ) -> None:
        store = await make_store(use_vec0)

        results = await store.search_similar(_QUERY, top_k=10)

        assert [thought_id for thought_id, _ in results] == ["same", "above", "half"]

    async def test_a_negative_threshold_still_admits_a_zero_cosine(
        self, make_store: MakeStore, use_vec0: bool
    ) -> None:
        store = await make_store(use_vec0)

        returned = await _ids(store, -0.5)

        assert "ortho" in returned
        assert "opposite" not in returned


@pytest.mark.parametrize("use_vec0", _ARMS)
class TestAnExactTie:
    async def test_a_candidate_equal_to_the_threshold_is_dropped(
        self, make_store: MakeStore, use_vec0: bool
    ) -> None:
        store = await make_store(use_vec0)

        returned = await _ids(store, 0.5)

        assert "half" not in returned
        assert returned == ["same", "above"]

    async def test_a_candidate_just_below_the_threshold_is_kept(
        self, make_store: MakeStore, use_vec0: bool
    ) -> None:
        store = await make_store(use_vec0)

        returned = await _ids(store, math.nextafter(0.5, 0.0))

        assert returned == ["same", "above", "half"]

    async def test_a_candidate_just_above_the_threshold_is_kept(
        self, make_store: MakeStore, use_vec0: bool
    ) -> None:
        store = await make_store(use_vec0)

        returned = await _ids(store, 0.5)

        assert "above" in returned


class TestTheMeasuredScoreOnTheVec0Arm:
    @_needs_sqlite_vec
    async def test_the_score_a_search_reports_is_dropped_when_used_as_the_threshold(
        self, make_store: MakeStore
    ) -> None:
        """The vec0 arm reports a float32-derived score; that exact value is a tie."""
        store = await make_store(True)
        scored = dict(await store.search_similar(_QUERY, top_k=10, threshold=-2.0))

        returned = await _ids(store, scored["above"])

        assert "above" not in returned
        assert "same" in returned


class TestHybridSearchInheritsTheStrictThreshold:
    async def test_an_orthogonal_row_does_not_pad_a_vector_only_result(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store(False)

        result = await store.search_hybrid(
            "zzzunmatchedquery", query_vector=_QUERY, top_k=10, vector_weight=1.0
        )

        returned = [thought_id for thought_id, _ in result.results]
        assert "ortho" not in returned
        assert "opposite" not in returned
        assert returned[:2] == ["same", "above"]
