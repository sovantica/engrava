"""The sqlite-vec arm fetches one widened pool: the larger of two widenings, never fewer than asked.

``search_hybrid`` widens its vector arm by ``collapse_pool_factor`` when it collapses, and the
sqlite-vec branch of ``search_similar`` over-fetches that pool by ``vec0_overfetch_factor``.
Those are two ways to widen one pull, so the pull is the larger of them (the over-fetch of the
pool as it was before the collapse widening, or the collapsed pool itself), never their
product. It is also never below ``top_k``, whatever the cap, and a pull above the ``k`` that
sqlite-vec itself accepts (4096, in every release from 0.1.0) is answered by the exact NumPy
arm instead of failing.

The ``k`` is read where the engine hands it to the backend: a spy on the backend's ``search``.
"""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING

import pytest

from engrava import SearchConfig
from engrava.domain.models.filters import FieldOp, FieldPredicate, MetadataFilter
from tests._vec0_window_support import QUERY, add, ids, open_store, watch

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


async def _clean_store(
    tmp_path: Path, name: str, rows: int = 6, **store_kwargs: object
) -> SqliteEngravaCore:
    """A store of *rows* live rows at distinct angles, none expired."""
    store = await open_store(tmp_path, name, **store_kwargs)
    for index in range(rows):
        await add(store, f"c{index:04d}", 0.01 + 0.0016 * index, metadata={"unit": f"u{index}"})
    return store


class TestTheFetchIsTheLargerWidening:
    async def test_defaults_fetch_200_with_or_without_a_collapse(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _clean_store(tmp_path, "defaults")
        try:
            seen = watch(monkeypatch, store)
            await store.search_hybrid("", QUERY, top_k=10, **_VECTOR_ONLY)
            await store.search_hybrid("", QUERY, top_k=10, collapse_key="$.unit", **_VECTOR_ONLY)
        finally:
            await store.close()

        assert seen.fetches == [200, 200]

    @pytest.mark.parametrize(
        ("collapse_factor", "overfetch_factor", "expected"),
        [(2, 4, 200), (4, 2, 200), (8, 8, 400), (1, 4, 200), (4, 1, 200)],
    )
    async def test_the_collapsed_pull_is_the_maximum_of_the_two_not_their_product(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        collapse_factor: int,
        overfetch_factor: int,
        expected: int,
    ) -> None:
        """The pool before the collapse is 50: the arm asks 50 * c, the over-fetch is 50 * o."""
        config = SearchConfig(
            collapse_pool_factor=collapse_factor, vec0_overfetch_factor=overfetch_factor
        )
        store = await _clean_store(tmp_path, "factors", search_config=config)
        try:
            seen = watch(monkeypatch, store)
            await store.search_hybrid("", QUERY, top_k=10, collapse_key="$.unit", **_VECTOR_ONLY)
        finally:
            await store.close()

        assert seen.fetches == [expected]

    async def test_a_larger_pool_before_the_collapse_widens_both_terms(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A caller's pool of 90 is over-fetched 4x (360); the collapsed pool is 360 too."""
        store = await _clean_store(tmp_path, "pool")
        try:
            seen = watch(monkeypatch, store)
            await store.search_hybrid(
                "", QUERY, top_k=10, vector_top_k=90, collapse_key="$.unit", **_VECTOR_ONLY
            )
        finally:
            await store.close()

        assert seen.fetches == [360]

    async def test_a_direct_search_over_fetches_its_own_top_k(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _clean_store(tmp_path, "direct")
        try:
            seen = watch(monkeypatch, store)
            await store.search_similar(QUERY, top_k=50)
        finally:
            await store.close()

        assert seen.fetches == [200]


class TestTheFetchIsNeverBelowTopK:
    async def test_a_request_above_the_cap_fetches_top_k_and_matches_numpy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """900 clean rows, top_k 600: 600 fetched and 600 returned, as NumPy returns them."""
        store = await _clean_store(tmp_path, "wide", rows=900)
        try:
            exact = await store._retrieval._search_similar_numpy(QUERY, 600, 0.0)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=600)
        finally:
            await store.close()

        assert seen.fetches == [600]
        assert len(answer) == 600
        assert ids(answer) == ids(exact)

    async def test_the_cap_still_bounds_the_over_fetch_below_top_k(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Up to 500 the cap bounds the fetch as before; above it the fetch is top_k."""
        store = await _clean_store(tmp_path, "cap", rows=12)
        try:
            seen = watch(monkeypatch, store)
            for top_k in (125, 126, 500, 501):
                await store.search_similar(QUERY, top_k=top_k)
        finally:
            await store.close()

        assert seen.fetches == [500, 500, 500, 501]


class TestAFetchAboveSqliteVecsLimitIsAnsweredExactly:
    async def test_the_limit_itself_is_still_a_sqlite_vec_statement(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _clean_store(tmp_path, "limit")
        try:
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=4096)
        finally:
            await store.close()

        assert seen.fetches == [4096]
        assert seen.numpy_reads == []
        assert len(answer) == 6

    async def test_a_direct_search_above_it_reads_numpy_and_does_not_fail(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _clean_store(tmp_path, "above")
        twin = await _clean_store(tmp_path, "above-numpy", backend="numpy")
        try:
            exact = await twin.search_similar(QUERY, top_k=5000)
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(QUERY, top_k=5000)
        finally:
            await store.close()
            await twin.close()

        assert seen.fetches == []
        assert seen.numpy_reads == [(5000, 0.0, False)]
        assert answer == exact
        assert len(answer) == 6

    async def test_a_collapsed_arm_pool_above_it_reads_numpy_and_does_not_fail(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pool of 1100 widened by the collapse factor 4 asks for 4400, above 4096."""
        store = await _clean_store(tmp_path, "pool-above")
        twin = await _clean_store(tmp_path, "pool-above-numpy", backend="numpy")
        arguments = {"vector_top_k": 1100, "collapse_key": "$.unit", **_VECTOR_ONLY}
        try:
            exact = await twin.search_hybrid("", QUERY, top_k=10, **arguments)
            seen = watch(monkeypatch, store)
            answer = await store.search_hybrid("", QUERY, top_k=10, **arguments)
        finally:
            await store.close()
            await twin.close()

        assert seen.fetches == []
        assert seen.numpy_reads == [(4400, 0.0, False)]
        assert answer.results == exact.results
        assert len(answer.results) == 6


class TestAMetadataFilterKeepsTheExactPath:
    async def test_a_filtered_search_never_reaches_sqlite_vec(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _clean_store(tmp_path, "filtered")
        try:
            seen = watch(monkeypatch, store)
            answer = await store.search_similar(
                QUERY, top_k=3, filters=MetadataFilter([FieldPredicate("$.unit", FieldOp.EQ, "u1")])
            )
        finally:
            await store.close()

        assert seen.fetches == []
        assert ids(answer) == ["c0001"]
