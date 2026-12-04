"""A full sqlite-vec window that leaves fewer than ``top_k`` live rows is answered exactly.

sqlite-vec applies ``k`` before the live-row filter, so expired, archived and retired rows
nearest the query can fill the window and leave nothing. The engine tells a window the index
exhausted (fewer rows than asked for, or the threshold rejected its farthest row) from one that
was full, from the statement's own rows before ranking. A full window with fewer than ``top_k``
live rows is discarded and the exact NumPy arm answers, with every argument the sqlite-vec
branch honours; an exhausted window is used as it is, even when short.

Each case seeds the same rows into a sqlite-vec store and a NumPy store and compares what the
query returns.
"""

from __future__ import annotations

import importlib.util
import math
from typing import TYPE_CHECKING

import pytest

from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import EdgeType, LifecycleStatus, Priority
from engrava.extensions.dreaming import DreamingExtension
from tests._vec0_window_support import (
    MODEL,
    QUERY,
    add,
    ids,
    open_store,
    seed,
    unit,
    watch,
)
from tests._vector_index_support import thought, vec_rowids

if TYPE_CHECKING:
    from pathlib import Path

    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        importlib.util.find_spec("sqlite_vec") is None, reason="sqlite-vec package not installed"
    ),
]

#: A vector-only hybrid query: the vector arm alone decides the pool and the order.
_VECTOR_ONLY = {"vector_weight": 1.0, "priority_weight": 0.0}


class TestAFullWindowOfNonLiveRowsIsAnsweredExactly:
    async def test_twelve_expired_rows_nearest_and_ten_live_give_three_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """top_k 3 asks for a window of 12; 12 expired rows fill it and leave no live row."""
        store = await open_store(tmp_path, "vec")
        twin = await open_store(tmp_path, "numpy", backend="numpy")
        try:
            for each in (store, twin):
                await seed(each, expired=12, live=10)
            exact = await twin.search_similar(QUERY, top_k=3)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3)
        finally:
            await store.close()
            await twin.close()

        assert seen.fetches == [12]
        assert seen.numpy_reads == [(3, 0.0, False)]
        assert ids(answer) == ids(exact) == ["l0000", "l0001", "l0002"]
        assert answer == exact

    async def test_six_hundred_expired_rows_nearest_and_three_hundred_live_give_two_hundred(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The window is capped at 500 and holds only expired rows; the exact read gives 200.

        The exact answer is the NumPy arm's read of the same store: both read the one
        ``embedding`` table.
        """
        store = await open_store(tmp_path, "vec")
        try:
            await seed(store, expired=600, live=300)
            exact = await store._retrieval._search_similar_numpy(QUERY, 200, 0.0)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=200)
        finally:
            await store.close()

        assert seen.fetches == [500]
        assert seen.numpy_reads == [(200, 0.0, False)]
        assert len(answer) == 200
        assert answer == exact

    async def test_a_vector_only_hybrid_query_fills_its_pool(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """250 expired rows nearest, 100 live, top_k 60: the arm's window of 240 is all expired."""
        store = await open_store(tmp_path, "vec")
        twin = await open_store(tmp_path, "numpy", backend="numpy")
        try:
            for each in (store, twin):
                await seed(each, expired=250, live=100)
            exact = await twin.search_hybrid("", QUERY, top_k=60, **_VECTOR_ONLY)
            seen = watch(monkeypatch, store)
            answer = await store.search_hybrid("", QUERY, top_k=60, **_VECTOR_ONLY)
        finally:
            await store.close()
            await twin.close()

        assert seen.fetches == [240]
        assert seen.numpy_reads == [(60, 0.0, False)]
        assert len(answer.results) == 60
        assert answer.results == exact.results

    async def test_the_archive_strategy_keeps_the_index_rows_and_still_gives_three_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Archived rows keep their vec0 vectors, so after the cleanup the window is still full."""
        store = await open_store(tmp_path, "vec", ttl_strategy="archive")
        try:
            await seed(store, expired=12, live=10)
            cleaned = await store.cleanup_expired()
            indexed = await vec_rowids(store._db)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3)
        finally:
            await store.close()

        assert cleaned.expired_count == 12
        assert len(indexed) == 22
        assert seen.fetches == [12]
        assert seen.numpy_reads == [(3, 0.0, False)]
        assert ids(answer) == ["l0000", "l0001", "l0002"]

    async def test_one_ownerless_hit_and_eleven_expired_rows_nearest_give_three_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A vec0 row whose owner is gone fills a slot of the window but not of the ranked list.

        The backend's ranked list holds 11 rows, one short of the 12 asked for, yet the window
        was full: the engine must not read the length of the ranked list as an exhausted index.
        """
        store = await open_store(tmp_path, "vec")
        twin = await open_store(tmp_path, "numpy", backend="numpy")
        try:
            for each in (store, twin):
                await seed(each, expired=11, live=10)
            await store._db.execute(
                "INSERT INTO embedding_vec(rowid, embedding) VALUES (?, ?)", (10_000, "[1.0,0.0]")
            )
            await store._db.commit()
            assert store._vector_backend is not None
            window = await store._vector_backend.search(store._db, QUERY, 12, 0.0)
            exact = await twin.search_similar(QUERY, top_k=3)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3)
        finally:
            await store.close()
            await twin.close()

        assert window is not None
        assert len(window) == 11
        assert window.exhausted is False
        assert seen.numpy_reads == [(3, 0.0, False)]
        assert ids(answer) == ids(exact) == ["l0000", "l0001", "l0002"]
        assert answer == exact


class TestTheFallbackForwardsEveryArgument:
    async def test_the_threshold_reaches_the_exact_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two live rows clear 0.8; a fallback that dropped the threshold would add a third."""
        store = await open_store(tmp_path, "vec")
        twin = await open_store(tmp_path, "numpy", backend="numpy")
        try:
            for each in (store, twin):
                await seed(each, expired=12, live=0)
                for index, angle in enumerate([0.2, 0.25] + [1.3] * 8):
                    await add(each, f"l{index:04d}", angle)
            exact = await twin.search_similar(QUERY, top_k=3, threshold=0.8)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3, threshold=0.8)
        finally:
            await store.close()
            await twin.close()

        assert seen.numpy_reads == [(3, 0.8, False)]
        assert ids(answer) == ids(exact) == ["l0000", "l0001"]
        assert all(score > 0.8 for _, score in answer)
        assert answer == exact

    async def test_include_archived_reaches_the_exact_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Three archived rows lie behind the expired window; the caller asked for them."""
        store = await open_store(tmp_path, "vec")
        twin = await open_store(tmp_path, "numpy", backend="numpy")
        try:
            for each in (store, twin):
                await seed(each, expired=12, live=0)
                for index in range(3):
                    await add(
                        each, f"a{index:04d}", 0.05 + 0.001 * index, status=LifecycleStatus.ARCHIVED
                    )
                for index in range(5):
                    await add(each, f"l{index:04d}", 0.3 + 0.001 * index)
            exact = await twin.search_similar(QUERY, top_k=3, include_archived=True)
            plain = await twin.search_similar(QUERY, top_k=3)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3, include_archived=True)
        finally:
            await store.close()
            await twin.close()

        assert ids(plain) == ["l0000", "l0001", "l0002"]
        assert seen.numpy_reads == [(3, 0.0, True)]
        assert ids(answer) == ids(exact) == ["a0000", "a0001", "a0002"]
        assert answer == exact

    async def test_a_dreaming_run_with_its_own_min_similarity_forms_the_same_edges(
        self, tmp_path: Path
    ) -> None:
        """16 expired rows nearest ``q`` fill its window; ``min_similarity`` 0.5 is not the default.

        ``q`` links to the two live rows above 0.5 and not to the one below, on both arms.
        """
        links: dict[str, set[frozenset[str]]] = {}
        for backend in ("sqlite-vec", "numpy"):
            store = await open_store(tmp_path, backend, backend=backend)
            try:
                await _crowd_around_q(store)
                result = await _extension().run_consolidation(store, current_cycle=10)
                assert result.promoted_ids == ["q"]
                links[backend] = await _links(store)
            finally:
                await store.close()

        assert links["numpy"] == {frozenset({"q", "target"}), frozenset({"q", "middle"})}
        assert links["sqlite-vec"] == links["numpy"]


async def _crowd_around_q(store: SqliteEngravaCore) -> None:
    """``q`` is promotable; 16 expired rows are nearest it; three live P1 rows lie behind them."""
    await add_dreaming(store, "q", 0.0, Priority.P2)
    for index in range(16):
        await add_dreaming(store, f"expired-{index:02d}", 1.0 + index, Priority.P2, expired=True)
    await add_dreaming(store, "target", 35.0, Priority.P1)
    await add_dreaming(store, "middle", 55.0, Priority.P1)
    await add_dreaming(store, "far", 65.0, Priority.P1)


async def add_dreaming(
    store: SqliteEngravaCore,
    thought_id: str,
    degrees: float,
    priority: Priority,
    *,
    expired: bool = False,
) -> None:
    """Store a thought a promotion can reach, *degrees* from the query."""
    await store.create_thought(
        thought(
            thought_id,
            priority=priority,
            lifecycle_status=LifecycleStatus.ACTIVE,
            updated_cycle=3,
            confirmation_count=4,
            confidence=0.9,
            expires_at="2001-01-01T00:00:00+00:00" if expired else None,
        )
    )
    await store.store_embedding(thought_id, unit(math.radians(degrees)), model_name=MODEL)


def _extension() -> DreamingExtension:
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=0.0,
            max_p1_fraction=1.0,
            gates=DreamingGates(
                min_age_cycles=0, allow_zero_confirmation=True, enable_reflections=False
            ),
            edges=EdgeCreationConfig(enabled=True, top_k=3, min_similarity=0.5),
        )
    )


async def _links(store: SqliteEngravaCore) -> set[frozenset[str]]:
    edges = await store.list_edges(edge_type=EdgeType.ASSOCIATED, limit=100)
    return {frozenset({e.from_thought_id, e.to_thought_id}) for e in edges}


class TestAForcedFallbackReadsOneStateOfTheStore:
    async def test_a_write_held_at_the_exact_read_lands_wholly_after_it(
        self, tmp_path: Path
    ) -> None:
        """The exact read runs and fetches in one worker operation, so a barrier after it holds.

        The barrier fires once the worker operation that runs the exact read has finished and
        expires every live row on the same connection. Read in two operations (a statement,
        then its rows) the result would be the first row of the old state and nothing of the
        new one; read in one, it is the whole old state.
        """
        store = await open_store(tmp_path, "vec")
        twin = await open_store(tmp_path, "numpy", backend="numpy")
        try:
            for each in (store, twin):
                await seed(each, expired=12, live=10)
            old_state = await twin.search_similar(QUERY, top_k=3)
            barrier = _Barrier(store, "e.vector_blob")
            answer = await store.search_similar(QUERY, top_k=3)
            barrier.lift()
            after = await store.search_similar(QUERY, top_k=3)
        finally:
            await store.close()
            await twin.close()

        assert barrier.fired
        assert ids(old_state) == ["l0000", "l0001", "l0002"]
        assert answer == old_state
        assert after == []


class _Barrier:
    """Expire every live row on the store's connection right after one statement's operation."""

    def __init__(self, store: SqliteEngravaCore, marker: str) -> None:
        self._store = store
        self._marker = marker
        self._real_execute = store._db._execute
        self.fired = False
        store._db._execute = self._hooked  # type: ignore[method-assign]

    async def _hooked(self, function: object, *args: object, **kwargs: object) -> object:
        result = await self._real_execute(function, *args, **kwargs)
        if not self.fired and any(isinstance(arg, str) and self._marker in arg for arg in args):
            self.fired = True
            await self._store._db.execute(
                "UPDATE thought SET expires_at = '2001-01-01T00:00:00+00:00' "
                "WHERE thought_id LIKE 'l%'"
            )
            await self._store._db.commit()
        return result

    def lift(self) -> None:
        self._store._db._execute = self._real_execute  # type: ignore[method-assign]
