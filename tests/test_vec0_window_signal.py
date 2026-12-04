"""How the sqlite-vec arm tells an exhausted window from a full one, and what that costs.

The backend reports, with its ranked hits and from the statement's own rows before ranking,
whether the window was exhausted: the statement returned fewer rows than it was asked for, or
the threshold rejected the window's farthest row. The engine falls back to the exact NumPy arm
only for a full window that leaves fewer than ``top_k`` live rows, so a clean store, and a
store whose non-live rows fit in the window, still cost one sqlite-vec statement and no scan.
Where the two arms already computed similarity differently (float32 against float64), the
cases below record the difference, which the fallback keeps.
"""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING

import pytest

from tests._vec0_window_support import (
    QUERY,
    add,
    add_vector,
    ids,
    open_store,
    seed,
    watch,
)

if TYPE_CHECKING:
    from pathlib import Path

needs_sqlite_vec = pytest.mark.skipif(
    importlib.util.find_spec("sqlite_vec") is None, reason="sqlite-vec package not installed"
)

_VECTOR_ONLY = {"vector_weight": 1.0, "priority_weight": 0.0}


@needs_sqlite_vec
class TestTheCommonPathIsOneStatementAndNoScan:
    async def test_a_clean_store(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        store = await open_store(tmp_path, "clean")
        try:
            await seed(store, expired=0, live=30)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=10)
        finally:
            await store.close()

        assert len(answer) == 10
        assert seen.fetches == [40]
        assert seen.numpy_reads == []

    async def test_non_live_rows_that_fit_in_the_window(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Five expired rows in a window of 12 leave seven live rows, enough for top_k 3."""
        store = await open_store(tmp_path, "fits")
        try:
            await seed(store, expired=5, live=10)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3)
        finally:
            await store.close()

        assert ids(answer) == ["l0000", "l0001", "l0002"]
        assert seen.fetches == [12]
        assert seen.numpy_reads == []

    async def test_an_exhausted_window_is_used_as_it_is_even_when_short(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ten rows in all: the statement returns fewer than the 12 asked for, nothing is hidden."""
        store = await open_store(tmp_path, "short")
        try:
            await seed(store, expired=8, live=2)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3)
        finally:
            await store.close()

        assert ids(answer) == ["l0000", "l0001"]
        assert seen.fetches == [12]
        assert seen.numpy_reads == []

    async def test_an_empty_store(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        store = await open_store(tmp_path, "empty")
        try:
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3)
        finally:
            await store.close()

        assert answer == []
        assert seen.fetches == [12]
        assert seen.numpy_reads == []

    async def test_a_threshold_that_rejects_the_windows_farthest_row_does_not_fall_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Five rows clear 0.5; the window of 32 is full, but its farthest row (0.27) does not.

        Fewer than top_k 8 live rows pass, yet no row beyond the window can, so the short
        answer is the complete one, and it equals the exact arm's.
        """
        store = await open_store(tmp_path, "cut")
        twin = await open_store(tmp_path, "cut-numpy", backend="numpy")
        try:
            for each in (store, twin):
                for index in range(5):
                    await add(each, f"n{index:04d}", 0.1 + 0.01 * index)
                for index in range(35):
                    await add(each, f"f{index:04d}", 1.3 + 0.001 * index)
            exact = await twin.search_similar(QUERY, top_k=8, threshold=0.5)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=8, threshold=0.5)
        finally:
            await store.close()
            await twin.close()

        assert seen.fetches == [32]
        assert seen.numpy_reads == []
        assert ids(answer) == ids(exact) == [f"n{index:04d}" for index in range(5)]


@needs_sqlite_vec
class TestWhereTheTwoArmsAlreadyDifferNumerically:
    """sqlite-vec computes cosine distance in float32 and NumPy in float64; the fallback keeps that.

    The exhaustion test uses sqlite-vec's own similarity, so each difference below is recorded
    as it is: sqlite-vec answers from its own numbers and no fallback hides the gap.
    """

    async def test_a_row_within_float32_rounding_of_the_threshold(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Query [1, 0] against [1, 1]: 0.7071067812 in float64, 0.7071067691 in float32.

        Three live rows, then twelve expired ones fill the window. A threshold of 0.707106775
        lies between the two numbers: sqlite-vec rejects every row of the window, the farthest
        included, so its answer is complete and it returns none; NumPy returns the three.
        """
        store = await open_store(tmp_path, "boundary")
        twin = await open_store(tmp_path, "boundary-numpy", backend="numpy")
        try:
            for each in (store, twin):
                for index in range(3):
                    await add_vector(each, f"l{index:04d}", [1.0, 1.0])
                for index in range(12):
                    await add_vector(each, f"x{index:04d}", [1.0, 1.0], expired=True)
            exact = await twin.search_similar(QUERY, top_k=3, threshold=0.707106775)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3, threshold=0.707106775)
        finally:
            await store.close()
            await twin.close()

        assert seen.fetches == [12]
        assert seen.numpy_reads == []
        assert answer == []
        assert ids(exact) == ["l0000", "l0001", "l0002"]

    async def test_a_zero_vector_gets_no_distance_from_sqlite_vec(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Three live [0, 0] vectors: sqlite-vec returns none, NumPy scores them 0.0."""
        store = await open_store(tmp_path, "zero")
        twin = await open_store(tmp_path, "zero-numpy", backend="numpy")
        try:
            for each in (store, twin):
                for index in range(3):
                    await add_vector(each, f"z{index:04d}", [0.0, 0.0])
            exact = await twin.search_similar(QUERY, top_k=3, threshold=-0.1)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3, threshold=-0.1)
        finally:
            await store.close()
            await twin.close()

        assert seen.numpy_reads == []
        assert answer == []
        assert ids(exact) == ["z0000", "z0001", "z0002"]
        assert [score for _, score in exact] == [0.0, 0.0, 0.0]

    async def test_a_magnitude_that_overflows_float32_arithmetic(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """[1e20, 0] is finite, yet sqlite-vec overflows on it: none; NumPy returns it."""
        store = await open_store(tmp_path, "overflow")
        twin = await open_store(tmp_path, "overflow-numpy", backend="numpy")
        try:
            for each in (store, twin):
                await add_vector(each, "big", [1e20, 0.0])
            exact = await twin.search_similar(QUERY, top_k=3)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=3)
        finally:
            await store.close()
            await twin.close()

        assert seen.numpy_reads == []
        assert answer == []
        assert ids(exact) == ["big"]

    async def test_a_magnitude_that_underflows_float32_arithmetic(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Query [0, 1] against three [1e-30, 0]: sqlite-vec's window holds null distances."""
        store = await open_store(tmp_path, "underflow")
        twin = await open_store(tmp_path, "underflow-numpy", backend="numpy")
        try:
            for each in (store, twin):
                for index in range(3):
                    await add_vector(each, f"s{index:04d}", [1e-30, 0.0])
            raw = await store._db.execute_fetchall(
                "SELECT rowid, distance FROM embedding_vec WHERE embedding MATCH ? AND k = ?",
                ("[0.0,1.0]", 12),
            )
            exact = await twin.search_similar([0.0, 1.0], top_k=3, threshold=-0.1)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar([0.0, 1.0], top_k=3, threshold=-0.1)
        finally:
            await store.close()
            await twin.close()

        assert [distance for _, distance in raw] == [None, None, None]
        assert seen.numpy_reads == []
        assert answer == []
        assert ids(exact) == ["s0000", "s0001", "s0002"]
        assert [score for _, score in exact] == [0.0, 0.0, 0.0]


@needs_sqlite_vec
class TestADistanceTieAtTheWindowsEdge:
    async def test_six_hundred_identical_vectors_in_a_collapsed_query(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Which of the tied rows a collapsed query returns follows the size of its window.

        600 live rows share one vector and each is its own collapse unit. sqlite-vec hands tied
        rows back highest rowid first, so a window holds the rows stored last; the engine then
        orders the window by score and id. With the default factors the collapsed pull is
        200 rows (t0400 to t0599 of the rows stored in id order, whose first ten sorted are
        t0400 to t0409); a 500-row pull holds t0100 to t0599, whose first ten sorted are
        t0100 to t0109. This records both, because the pull is the only thing that differs.
        """
        store = await open_store(tmp_path, "tie")
        try:
            for index in range(600):
                thought_id = f"t{index:04d}"
                await add_vector(store, thought_id, [1.0, 0.0], metadata={"unit": thought_id})
            assert store._vector_backend is not None
            old_window = await store._vector_backend.search(store._db, QUERY, 500, 0.0)
            seen = watch(monkeypatch, store)
            answer = await store.search_hybrid(
                "", QUERY, top_k=10, collapse_key="$.unit", **_VECTOR_ONLY
            )
        finally:
            await store.close()

        assert old_window is not None
        old_pool = sorted(old_window, key=lambda hit: (-hit[1], hit[0]))[:200]
        assert ids(old_pool)[:10] == [f"t{index:04d}" for index in range(100, 110)]
        assert seen.fetches == [200]
        assert seen.numpy_reads == []
        assert [thought_id for thought_id, _ in answer.results] == [
            f"t{index:04d}" for index in range(400, 410)
        ]
