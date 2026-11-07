"""What the sqlite-vec backend reports about the window of one statement.

The backend returns its ranked hits together with whether the statement's window was
exhausted: it returned fewer rows than it was asked for, or the threshold rejected its
farthest row. The report is derived from the statement's own rows before ranking drops the
hits that have no live owner and those the threshold rejects, so the length of the ranked
list does not stand in for it. These cases drive the backend with a mocked connection.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

from engrava.infrastructure.sqlite.vector_sqlite_vec import RankedWindow, SqliteVecSearchBackend


class TestTheBackendReportsTheWindow:
    """The report is derived from the statement's rows, with a mocked connection."""

    async def test_the_ranked_hits_equal_the_plain_list(self) -> None:
        db = AsyncMock()
        db.execute_fetchall.return_value = [("t-aaa", 0.1), ("t-bbb", 0.2)]

        window = await SqliteVecSearchBackend(dimension=4).search(db, [0.1] * 4, top_k=5)

        assert isinstance(window, RankedWindow)
        assert window == [("t-aaa", 0.9), ("t-bbb", 0.8)]

    async def test_fewer_rows_than_asked_for_is_an_exhausted_window(self) -> None:
        db = AsyncMock()
        db.execute_fetchall.return_value = [("t-aaa", 0.1), ("t-bbb", 0.2)]

        window = await SqliteVecSearchBackend(dimension=4).search(db, [0.1] * 4, top_k=3)

        assert window is not None
        assert window.exhausted is True

    async def test_as_many_rows_as_asked_for_is_a_full_window(self) -> None:
        db = AsyncMock()
        db.execute_fetchall.return_value = [("t-aaa", 0.1), ("t-bbb", 0.2)]

        window = await SqliteVecSearchBackend(dimension=4).search(db, [0.1] * 4, top_k=2)

        assert window is not None
        assert window.exhausted is False

    async def test_a_hit_with_no_owner_still_counts_as_a_row_of_the_window(self) -> None:
        """Ranking drops it, so the ranked list is short of top_k while the window is full."""
        db = AsyncMock()
        db.execute_fetchall.return_value = [(None, 0.0), ("t-aaa", 0.1), ("t-bbb", 0.2)]

        window = await SqliteVecSearchBackend(dimension=4).search(db, [0.1] * 4, top_k=3)

        assert window is not None
        assert len(window) == 2
        assert window.exhausted is False

    async def test_a_threshold_that_rejects_the_farthest_row_exhausts_a_full_window(self) -> None:
        """Every row beyond the window is no nearer than the farthest, so none can pass either."""
        db = AsyncMock()
        db.execute_fetchall.return_value = [("t-aaa", 0.1), ("t-bbb", 0.6)]
        backend = SqliteVecSearchBackend(dimension=4)

        rejected = await backend.search(db, [0.1] * 4, top_k=2, threshold=0.5)
        passed = await backend.search(db, [0.1] * 4, top_k=2, threshold=0.3)

        assert rejected is not None
        assert rejected == [("t-aaa", 0.9)]
        assert rejected.exhausted is True
        assert passed is not None
        assert len(passed) == 2
        assert passed.exhausted is False

    async def test_a_threshold_equal_to_the_farthest_similarity_rejects_it(self) -> None:
        """The bound is exclusive, as it is when ranking."""
        db = AsyncMock()
        db.execute_fetchall.return_value = [("t-aaa", 0.25), ("t-bbb", 0.5)]

        window = await SqliteVecSearchBackend(dimension=4).search(
            db, [0.1] * 4, top_k=2, threshold=0.5
        )

        assert window is not None
        assert window.exhausted is True

    async def test_null_distances_sort_first_and_give_no_farthest_row(self) -> None:
        db = AsyncMock()
        db.execute_fetchall.return_value = [("t-aaa", None), ("t-bbb", None)]

        window = await SqliteVecSearchBackend(dimension=4).search(
            db, [0.1] * 4, top_k=2, threshold=-0.1
        )

        assert window is not None
        assert window == []
        assert window.exhausted is False

    async def test_a_tracked_backend_reads_the_rows_after_the_counters(self) -> None:
        db = AsyncMock()
        backend = SqliteVecSearchBackend(dimension=4, tracked=True)

        db.execute_fetchall.return_value = [("9", "9", "t-aaa", 0.1), ("9", "9", "t-bbb", 0.2)]
        full = await backend.search(db, [0.1] * 4, top_k=2)
        db.execute_fetchall.return_value = [("9", "9", "t-aaa", 0.1), ("9", "9", "t-bbb", 0.2)]
        short = await backend.search(db, [0.1] * 4, top_k=5)

        assert full is not None
        assert full.exhausted is False
        assert short is not None
        assert short.exhausted is True

    async def test_a_tracked_search_that_finds_nothing_is_exhausted(self) -> None:
        """The counters' own row comes back with no neighbour; one row is fewer than asked."""
        db = AsyncMock()
        db.execute_fetchall.return_value = [("9", "9", None, None)]

        window = await SqliteVecSearchBackend(dimension=4, tracked=True).search(
            db, [0.1] * 4, top_k=12
        )

        assert window is not None
        assert window == []
        assert window.exhausted is True

    async def test_a_window_of_no_rows_is_exhausted(self) -> None:
        window = await SqliteVecSearchBackend(dimension=4).search(AsyncMock(), [0.1] * 4, top_k=0)

        assert window == []
        assert window is not None
        assert window.exhausted is True
