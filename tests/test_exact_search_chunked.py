"""The exact (NumPy) vector search scores the fetched rows in bounded chunks.

A row's score depends on that row alone, so the chunk size and the pool around
a row never move it, and the answer is today's: the reference below is a copy
of the previous whole-pool scoring (one float64 matrix, ``matrix @ query``).
The memory bound, the worker-thread bound and the two exceptions of the
non-uniform path are pinned as well.
"""

from __future__ import annotations

import asyncio
import datetime
import struct
import threading
import tracemalloc
from typing import TYPE_CHECKING

import aiosqlite
import numpy as np
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.core import retrieval
from engrava.infrastructure.sqlite.core.scoring import _select_top_scored

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import numpy.typing as npt

_NOW = datetime.datetime.now(datetime.UTC).isoformat()


def _thought(
    thought_id: str,
    *,
    status: LifecycleStatus = LifecycleStatus.ACTIVE,
    scope: str | None = None,
) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=status,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        metadata={} if scope is None else {"scope": scope},
    )


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    core = SqliteEngravaCore(conn)
    try:
        await core.ensure_schema()
        yield core
    finally:
        await conn.close()


async def _add(
    core: SqliteEngravaCore,
    vectors: dict[str, list[float]],
    *,
    status: LifecycleStatus = LifecycleStatus.ACTIVE,
    scope: str | None = None,
) -> None:
    for thought_id, vector in vectors.items():
        await core.create_thought(_thought(thought_id, status=status, scope=scope))
        await core.store_embedding(thought_id, vector)


async def _add_bulk(core: SqliteEngravaCore, rows: int, dimension: int, *, owners: int = 8) -> None:
    """Store ``rows`` random float32 embeddings over ``owners`` thoughts, by SQL."""
    for index in range(owners):
        await core.create_thought(_thought(f"o{index:03d}"))
    rng = np.random.default_rng(11)
    matrix = rng.standard_normal((rows, dimension)).astype(np.float32)
    await core._db.executemany(
        "INSERT INTO embedding "
        "(embedding_id, owner_type, owner_id, model_name, dimension, vector_blob, created_at) "
        "VALUES (?, 'THOUGHT', ?, 'bulk', ?, ?, ?)",
        [
            (f"e{i:06d}", f"o{i % owners:03d}", dimension, matrix[i].tobytes(), _NOW)
            for i in range(rows)
        ],
    )
    await core._db.commit()


def _reference(
    vectors: dict[str, list[float]],
    query: list[float],
    top_k: int,
    threshold: float,
    *,
    snap: bool = False,
) -> list[tuple[str, float]]:
    """A copy of the whole-pool scoring that ran before the chunked one."""
    ids = list(vectors)
    matrix = np.asarray(
        [np.asarray(vectors[i], dtype=np.float32) for i in ids], dtype=np.float32
    ).astype(np.float64)
    query_arr = np.asarray(query, dtype=np.float64)
    q_norm = float(np.linalg.norm(query_arr))
    norms = np.linalg.norm(matrix, axis=1)
    dot_products = matrix @ query_arr
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    scores = np.where(norms > 0.0, dot_products / (safe_norms * q_norm), 0.0)
    if snap:
        scores = np.round(scores, 10)
    return _select_top_scored(ids, scores, threshold, top_k)


def _assert_same_answer(got: list[tuple[str, float]], want: list[tuple[str, float]]) -> None:
    assert [i for i, _ in got] == [i for i, _ in want]
    for (_, a), (_, b) in zip(got, want, strict=True):
        assert abs(a - b) <= 1e-12


def _assert_scores_within(got: list[tuple[str, float]], want: list[tuple[str, float]]) -> None:
    """Same ids kept, and each id scored within 1e-12 of the reference (order aside)."""
    assert sorted(i for i, _ in got) == sorted(i for i, _ in want)
    reference = dict(want)
    for thought_id, score in got:
        assert abs(score - reference[thought_id]) <= 1e-12


def _random_vectors(
    count: int, dimension: int, seed: int, prefix: str = "t"
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((count, dimension)).astype(np.float32)
    return {f"{prefix}{i:04d}": matrix[i].tolist() for i in range(count)}


def _small_chunks(monkeypatch: pytest.MonkeyPatch, rows: int, dimension: int) -> None:
    monkeypatch.setattr(retrieval, "_SCORE_CHUNK_BYTES", rows * dimension * 8)


_DIM = 6
_ALL = 1_000  # larger than any pool below, so top_k never cuts
_FLOOR = -2.0  # below every cosine, so the threshold keeps every row


class TestRowLocalScores:
    @pytest.mark.parametrize("pool", [1, 2, 7, 5], ids=["p1", "p2", "p7", "p5-two-chunks-plus-one"])
    async def test_a_row_scores_the_same_in_every_pool(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, pool: int
    ) -> None:
        _small_chunks(monkeypatch, 2, _DIM)  # chunk_rows * 2 + 1 == 5
        rng = np.random.default_rng(3)
        target = rng.standard_normal(_DIM).astype(np.float32).tolist()
        query = rng.standard_normal(_DIM).astype(np.float32).tolist()
        others = _random_vectors(pool - 1, _DIM, seed=pool)
        await _add(store, {**others, "zz-target": target})
        got = dict(await store._retrieval._search_similar_numpy(query, _ALL, _FLOOR))
        alone = retrieval._score_rows_chunked(
            [np.asarray(target, dtype=np.float32).tobytes()],
            _DIM,
            np.asarray(query, dtype=np.float64),
            float(np.linalg.norm(np.asarray(query, dtype=np.float64))),
        )
        assert got["zz-target"] == float(alone[0])  # bit-identical, not approximate

    async def test_five_identical_vectors_one_score_and_id_order(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _small_chunks(monkeypatch, 2, 3)
        vector = [0.1, 0.7, -0.3]
        ids = ["e", "c", "a", "d", "b"]
        await _add(store, dict.fromkeys(ids, vector))
        got = await store._retrieval._search_similar_numpy([0.4, -0.2, 0.9], _ALL, _FLOOR)
        assert [i for i, _ in got] == ["a", "b", "c", "d", "e"]
        assert len({s for _, s in got}) == 1


def _identical_scores(
    dimension: int, rows: int, seed: int = 0
) -> tuple[npt.NDArray[np.float64], float]:
    """Score ``rows`` copies of one vector in one call; return the scores and a lone score."""
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(dimension).astype(np.float32)
    query = rng.standard_normal(dimension)
    q_norm = float(np.linalg.norm(query))
    blob = vector.tobytes()
    scores = retrieval._score_rows_chunked([blob] * rows, dimension, query, q_norm)
    alone = retrieval._score_rows_chunked([blob], dimension, query, q_norm)
    return scores, float(alone[0])


class TestIdenticalRowsScoreIdentically:
    """No dimension, chunk size or tail length moves a row's score by a bit."""

    async def test_53_identical_vectors_at_10000_components_tie_by_id(
        self, store: SqliteEngravaCore
    ) -> None:
        # 4 MiB holds 52 rows of 10,000 float64 components: 52 rows, then a singleton tail.
        dimension = 10_000
        assert retrieval._SCORE_CHUNK_BYTES // (dimension * 8) == 52
        rng = np.random.default_rng(0)
        vector = rng.standard_normal(dimension).astype(np.float32).tolist()
        query = rng.standard_normal(dimension).tolist()
        ids = [f"i{n:02d}" for n in range(53)]
        await _add(store, dict.fromkeys(reversed(ids), vector))
        got = await store._retrieval._search_similar_numpy(query, _ALL, _FLOOR)
        assert [i for i, _ in got] == ids
        assert len({s for _, s in got}) == 1

    @pytest.mark.parametrize("dimension", [3, 384, 8_192, 8_193, 10_000, 20_000])
    def test_53_identical_rows_one_score_at_the_default_chunk_size(self, dimension: int) -> None:
        scores, alone = _identical_scores(dimension, 53)
        assert set(scores.tolist()) == {alone}

    @pytest.mark.parametrize("dimension", [8_193, 20_000])
    def test_a_singleton_tail_chunk_scores_like_the_full_chunks(self, dimension: int) -> None:
        chunk_rows = retrieval._SCORE_CHUNK_BYTES // (dimension * 8)
        scores, alone = _identical_scores(dimension, chunk_rows + 1)
        assert set(scores.tolist()) == {alone}

    @pytest.mark.parametrize("chunk_rows", [1, 2, 3, 5, 53])
    @pytest.mark.parametrize("dimension", [10_000, 20_000])
    def test_forced_small_chunk_sizes(
        self, monkeypatch: pytest.MonkeyPatch, dimension: int, chunk_rows: int
    ) -> None:
        _small_chunks(monkeypatch, chunk_rows, dimension)
        scores, alone = _identical_scores(dimension, 53)
        assert set(scores.tolist()) == {alone}

    @pytest.mark.parametrize("dimension", [8_193, 20_000])
    def test_a_row_among_other_vectors_scores_as_it_does_alone(self, dimension: int) -> None:
        rng = np.random.default_rng(1)
        target = rng.standard_normal(dimension).astype(np.float32)
        others = rng.standard_normal((60, dimension)).astype(np.float32)
        query = rng.standard_normal(dimension)
        q_norm = float(np.linalg.norm(query))
        blobs = [row.tobytes() for row in others[:30]]
        blobs += [target.tobytes()]
        blobs += [row.tobytes() for row in others[30:]]
        scores = retrieval._score_rows_chunked(blobs, dimension, query, q_norm)
        alone = retrieval._score_rows_chunked([target.tobytes()], dimension, query, q_norm)
        assert float(scores[30]) == float(alone[0])


class TestSameAnswerAsBefore:
    @pytest.mark.parametrize("chunk_rows", [None, 3], ids=["default-chunk", "small-chunks"])
    async def test_uniform_corpus(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, chunk_rows: int | None
    ) -> None:
        if chunk_rows is not None:
            _small_chunks(monkeypatch, chunk_rows, 16)
        vectors = _random_vectors(40, 16, seed=1)
        query = _random_vectors(1, 16, seed=2)["t0000"]
        await _add(store, vectors)
        got = await store._retrieval._search_similar_numpy(query, 10, 0.0)
        _assert_same_answer(got, _reference(vectors, query, 10, 0.0))

    async def test_zero_norm_rows_score_zero_and_never_pass_a_positive_threshold(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _small_chunks(monkeypatch, 2, 8)
        vectors = _random_vectors(9, 8, seed=4)
        vectors["z1"] = [0.0] * 8
        vectors["z2"] = [0.0] * 8
        query = _random_vectors(1, 8, seed=5)["t0000"]
        await _add(store, vectors)
        # Threshold below zero keeps the zero-norm rows, at exactly 0.0.
        got = await store._retrieval._search_similar_numpy(query, _ALL, _FLOOR)
        _assert_same_answer(got, _reference(vectors, query, _ALL, _FLOOR))
        assert dict(got)["z1"] == 0.0
        assert dict(got)["z2"] == 0.0
        # The default threshold is exclusive: a score of 0.0 is not kept.
        kept = await store._retrieval._search_similar_numpy(query, _ALL, 0.0)
        assert not {"z1", "z2"} & {i for i, _ in kept}

    async def test_ties_between_identical_vectors_break_by_id(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _small_chunks(monkeypatch, 2, 8)
        vectors = _random_vectors(5, 8, seed=6)
        twin = _random_vectors(1, 8, seed=7, prefix="x")["x0000"]
        vectors.update({"tie-d": twin, "tie-a": twin, "tie-c": twin, "tie-b": twin})
        query = twin  # the tied rows are the best matches
        await _add(store, vectors)
        got = await store._retrieval._search_similar_numpy(query, 6, 0.0)
        assert [i for i, _ in got[:4]] == ["tie-a", "tie-b", "tie-c", "tie-d"]
        # Scores: within 1e-12 of the reference's own, unsnapped. The reference
        # ties the identical rows only up to rounding, so the order is checked
        # apart, against the reference with its scores snapped before ordering.
        _assert_scores_within(got, _reference(vectors, query, 6, 0.0))
        assert [i for i, _ in got] == [i for i, _ in _reference(vectors, query, 6, 0.0, snap=True)]

    async def test_threshold_cuts_inside_the_pool_and_stays_exclusive(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _small_chunks(monkeypatch, 4, 16)
        vectors = _random_vectors(30, 16, seed=8)
        query = _random_vectors(1, 16, seed=9)["t0000"]
        await _add(store, vectors)
        everything = await store._retrieval._search_similar_numpy(query, _ALL, _FLOOR)
        middle = everything[len(everything) // 2][1]
        got = await store._retrieval._search_similar_numpy(query, _ALL, middle - 1e-6)
        _assert_same_answer(got, _reference(vectors, query, _ALL, middle - 1e-6))
        assert 0 < len(got) < len(everything)
        # A threshold placed at a row's own score drops that row: strict ``>``.
        at_score = await store._retrieval._search_similar_numpy(query, _ALL, middle)
        assert all(score > middle for _, score in at_score)
        assert everything[len(everything) // 2][0] not in {i for i, _ in at_score}

    async def test_top_k_above_the_pool_returns_the_whole_pool(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _small_chunks(monkeypatch, 3, 16)
        vectors = _random_vectors(12, 16, seed=10)
        query = _random_vectors(1, 16, seed=11)["t0000"]
        await _add(store, vectors)
        got = await store._retrieval._search_similar_numpy(query, 500, _FLOOR)
        assert len(got) == 12
        _assert_same_answer(got, _reference(vectors, query, 500, _FLOOR))

    async def test_a_metadata_filter_scores_only_the_matching_rows(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _small_chunks(monkeypatch, 3, 16)
        mine = _random_vectors(14, 16, seed=12, prefix="a")
        theirs = _random_vectors(14, 16, seed=13, prefix="b")
        query = _random_vectors(1, 16, seed=14)["t0000"]
        await _add(store, mine, scope="mine")
        await _add(store, theirs, scope="theirs")
        got = await store._retrieval._search_similar_numpy(
            query,
            8,
            _FLOOR,
            _filter_clause=("json_extract(t.metadata_json, '$.scope') = ?", ["mine"]),
        )
        _assert_same_answer(got, _reference(mine, query, 8, _FLOOR))

    @pytest.mark.parametrize("include_archived", [False, True])
    async def test_include_archived_both_ways(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, include_archived: bool
    ) -> None:
        _small_chunks(monkeypatch, 3, 16)
        live = _random_vectors(10, 16, seed=15, prefix="l")
        gone = _random_vectors(7, 16, seed=16, prefix="g")
        query = _random_vectors(1, 16, seed=17)["t0000"]
        await _add(store, live)
        await _add(store, gone, status=LifecycleStatus.ARCHIVED)
        got = await store._retrieval._search_similar_numpy(
            query, _ALL, _FLOOR, include_archived=include_archived
        )
        pool = {**live, **gone} if include_archived else live
        _assert_same_answer(got, _reference(pool, query, _ALL, _FLOOR))

    async def test_equal_scores_of_different_vectors_are_the_documented_exemption(
        self, store: SqliteEngravaCore
    ) -> None:
        """Pins the answer of a corpus the order guarantee does not cover.

        ``b`` is ``a`` with its first two components swapped, so the two cosines
        are equal in exact arithmetic. The whole-pool scoring that ran before
        gave both the same float64 score; each row is now scored on its own and
        the two scores may differ by an ulp, so which of them a ``top_k`` keeps
        follows that ulp, not the id order. The ``-1`` threshold keeps both and
        the zero vector (score 0.0); ``top_k=2`` keeps the zero vector and one.
        """
        a = [-1.269113540649414, 0.011099486611783504, -1.0998241901397705]
        b = [a[1], a[0], a[2]]
        pool = {"a": a, "b": b, "zero": [0.0, 0.0, 0.0]}
        before = dict(_reference(pool, [1.0, 1.0, 1.0], 3, -1.0))
        assert before["a"] == before["b"] == -0.8105860660014721
        await _add(store, pool)
        scores = dict(await store._retrieval._search_similar_numpy([1.0, 1.0, 1.0], 3, -1.0))
        assert abs(scores["a"] - before["a"]) <= 1e-12
        assert abs(scores["b"] - before["b"]) <= 1e-12
        got = await store._retrieval._search_similar_numpy([1.0, 1.0, 1.0], 2, -1.0)
        assert got == [("zero", 0.0), ("a", scores["a"])]


class TestBoundedMemory:
    async def test_peak_extra_memory_is_at_most_twice_the_raw_float32_size(
        self, store: SqliteEngravaCore
    ) -> None:
        rows, dimension = 10_000, 384
        await _add_bulk(store, rows, dimension, owners=200)
        query = np.random.default_rng(5).standard_normal(dimension).astype(np.float32).tolist()
        search = store._retrieval._search_similar_numpy
        await search(query, 10, 0.0)  # warm-up: imports, caches, the statement
        raw = rows * dimension * 4
        tracemalloc.start()
        try:
            base, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            hits = await search(query, 10, 0.0)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(hits) == 10
        assert peak - base <= 2.0 * raw, f"peak extra {(peak - base) / raw:.2f}x of the raw size"


class TestWorkerThread:
    @staticmethod
    def _spy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        """Record the id of the thread each scoring pass runs on."""
        seen: list[int] = []
        real = retrieval._score_rows_chunked

        def spy(*args: object, **kwargs: object) -> npt.NDArray[np.float64]:
            seen.append(threading.get_ident())
            return real(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(retrieval, "_score_rows_chunked", spy)
        return seen

    @pytest.mark.parametrize(
        ("rows", "dimension", "in_thread"),
        [(1_024, 1_024, True), (1_023, 1_024, False), (2_048, 512, True), (1_025, 1_024, True)],
        ids=["at-the-bound", "one-row-below", "other-shape-at-the-bound", "above"],
    )
    async def test_the_bound_is_rows_times_dimension_at_least_2_pow_20(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        rows: int,
        dimension: int,
        in_thread: bool,
    ) -> None:
        assert retrieval._SCORE_THREAD_COMPONENTS == 2**20
        await _add_bulk(store, rows, dimension)
        seen = self._spy(monkeypatch)
        query = np.random.default_rng(6).standard_normal(dimension).astype(np.float32).tolist()
        hits = await store._retrieval._search_similar_numpy(query, 5, _FLOOR)
        assert len(hits) == 5
        assert len(seen) == 1
        assert (seen[0] != threading.get_ident()) is in_thread

    async def test_a_cancelled_search_stops_waiting(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancel after the worker has started: the await ends, the worker finishes later."""
        await _add_bulk(store, 1_024, 1_024)
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        real = retrieval._score_rows_chunked

        def gated(*args: object, **kwargs: object) -> npt.NDArray[np.float64]:
            started.set()
            release.wait(timeout=10)
            try:
                return real(*args, **kwargs)  # type: ignore[arg-type]
            finally:
                finished.set()

        monkeypatch.setattr(retrieval, "_score_rows_chunked", gated)
        query = np.random.default_rng(6).standard_normal(1_024).astype(np.float32).tolist()
        task = asyncio.ensure_future(store._retrieval._search_similar_numpy(query, 5, _FLOOR))
        try:
            async with asyncio.timeout(15):  # watchdog: a hang fails, it does not stall
                # Wait for the scoring to have begun, in another thread so the loop stays free.
                assert await asyncio.to_thread(started.wait, 10), "scoring never started"
                assert not task.done()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not finished.is_set()  # the worker is still computing, not awaited
                release.set()
                assert await asyncio.to_thread(finished.wait, 10), "the worker never finished"
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.to_thread(finished.wait, 10)


class TestNonUniformPath:
    async def test_a_short_blob_raises_struct_error(self, store: SqliteEngravaCore) -> None:
        await _add(store, _random_vectors(3, 4, seed=1, prefix="a"))
        await _add(store, {"zz": [1.0, 2.0, 3.0, 4.0]})
        await store._db.execute(
            "UPDATE embedding SET vector_blob = ? WHERE owner_id = 'zz'",
            (struct.pack("3f", 1, 2, 3),),
        )
        await store._db.commit()
        with pytest.raises(struct.error):
            await store._retrieval._search_similar_numpy([0.1, 0.2, 0.3, 0.4], 5, _FLOOR)

    async def test_a_row_of_another_dimension_raises_value_error(
        self, store: SqliteEngravaCore
    ) -> None:
        await _add(store, _random_vectors(3, 4, seed=1, prefix="a"))
        await _add(store, {"zz": [1.0, 2.0, 3.0, 4.0]})
        await store._db.execute(
            "UPDATE embedding SET dimension = 3, vector_blob = ? WHERE owner_id = 'zz'",
            (struct.pack("3f", 1, 2, 3),),
        )
        await store._db.commit()
        with pytest.raises(ValueError, match=r"inhomogeneous|setting an array element"):
            await store._retrieval._search_similar_numpy([0.1, 0.2, 0.3, 0.4], 5, _FLOOR)
