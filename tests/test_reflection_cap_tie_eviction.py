"""``reflection_topk_cap`` keeps the best-placed reflections of a score tie.

When more reflections than the cap allows sit in the top-k window, the excess are evicted
lowest score first. Reflections with equal scores are evicted worst-placed first, so the best
placed of a tie straddling the cap survive: the freshest on the query-less fallback (the window's
own order), the first by the path's order on the vector path (ties by thought id). The count
evicted, the backfill and the survivors' order are those of any other eviction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from engrava import SearchConfig
from engrava.domain.enums import LifecycleStatus, ThoughtType
from tests._vec0_window_support import MODEL, unit
from tests._vector_index_support import open_core, thought

if TYPE_CHECKING:
    from pathlib import Path

    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

#: Three of ten slots: ``int(10 * 0.3)``.
_CAP = 0.3
_TOP_K = 10
_VECTOR_ONLY = {
    "fts_weight": 0.0,
    "vector_weight": 1.0,
    "recency_weight": 0.0,
    "priority_weight": 0.0,
    "graph_weight": 0.0,
}


async def _open(tmp_path: Path) -> SqliteEngravaCore:
    return await open_core(
        tmp_path / "cap.db",
        backend="numpy",
        dimension=2,
        search_config=SearchConfig(reflection_topk_cap=_CAP),
    )


async def _add(
    store: SqliteEngravaCore,
    thought_id: str,
    kind: ThoughtType,
    *,
    cycle: int = 0,
    angle: float | None = None,
) -> None:
    await store.create_thought(
        thought(
            thought_id,
            thought_type=kind,
            lifecycle_status=LifecycleStatus.ACTIVE,
            updated_cycle=cycle,
        )
    )
    if angle is not None:
        await store.store_embedding(thought_id, unit(angle), model_name=MODEL)


def _reflections(result_ids: list[str]) -> list[str]:
    return [thought_id for thought_id in result_ids if "refl" in thought_id]


class TestAScoreTieStraddlingTheCap:
    async def test_the_query_less_fallback_keeps_the_best_placed_of_equal_scores(
        self, tmp_path: Path
    ) -> None:
        """Eight reflections score alike, three slots: the three freshest stay, five go.

        Without a recency reference every row scores 0.0 and the fallback's only signal is the
        window's order, freshest first. ``refl-0`` is the freshest.
        """
        store = await _open(tmp_path)
        try:
            for index in range(8):
                await _add(store, f"refl-{index}", ThoughtType.REFLECTION, cycle=100 - index)
            for index in range(12):
                await _add(store, f"obs-{index:02d}", ThoughtType.OBSERVATION)
            result = await store.search_hybrid("", top_k=_TOP_K, priority_weight=0.0)
        finally:
            await store.close()

        result_ids = [thought_id for thought_id, _ in result.results]
        assert len({score for _, score in result.results}) == 1
        assert _reflections(result_ids) == ["refl-0", "refl-1", "refl-2"]
        assert result.reflections_evicted == 5
        assert len(result.results) == _TOP_K

    async def test_the_vector_path_keeps_the_first_of_equal_scores_by_thought_id(
        self, tmp_path: Path
    ) -> None:
        """Identical vectors tie every score; ties order by thought id, so ``a-refl-0`` leads."""
        store = await _open(tmp_path)
        try:
            for index in range(8):
                await _add(store, f"a-refl-{index}", ThoughtType.REFLECTION, angle=0.0)
            for index in range(12):
                await _add(store, f"b-obs-{index:02d}", ThoughtType.OBSERVATION, angle=0.0)
            result = await store.search_hybrid("", unit(0.0), top_k=_TOP_K, **_VECTOR_ONLY)
        finally:
            await store.close()

        result_ids = [thought_id for thought_id, _ in result.results]
        assert _reflections(result_ids) == ["a-refl-0", "a-refl-1", "a-refl-2"]
        assert result.reflections_evicted == 5
        assert len(result.results) == _TOP_K

    async def test_distinct_scores_still_decide_first_and_the_tie_only_the_rest(
        self, tmp_path: Path
    ) -> None:
        """One reflection outscores seven that tie: it stays, and so do the two best placed."""
        store = await _open(tmp_path)
        try:
            await _add(store, "refl-top", ThoughtType.REFLECTION, angle=0.0)
            for index in range(7):
                await _add(store, f"refl-tie-{index}", ThoughtType.REFLECTION, angle=0.5)
            for index in range(12):
                await _add(store, f"obs-{index:02d}", ThoughtType.OBSERVATION, angle=1.0)
            result = await store.search_hybrid("", unit(0.0), top_k=_TOP_K, **_VECTOR_ONLY)
        finally:
            await store.close()

        result_ids = [thought_id for thought_id, _ in result.results]
        assert _reflections(result_ids) == ["refl-top", "refl-tie-0", "refl-tie-1"]
        assert result.reflections_evicted == 5
        assert result_ids[:3] == ["refl-top", "refl-tie-0", "refl-tie-1"]

    async def test_the_backfill_and_the_survivors_order_are_those_of_any_eviction(
        self, tmp_path: Path
    ) -> None:
        """The slots the eviction frees fill from the off-list observations, best first."""
        store = await _open(tmp_path)
        try:
            for index in range(8):
                await _add(store, f"a-refl-{index}", ThoughtType.REFLECTION, angle=0.0)
            for index in range(12):
                await _add(store, f"b-obs-{index:02d}", ThoughtType.OBSERVATION, angle=0.0)
            result = await store.search_hybrid("", unit(0.0), top_k=_TOP_K, **_VECTOR_ONLY)
        finally:
            await store.close()

        assert [thought_id for thought_id, _ in result.results] == [
            "a-refl-0",
            "a-refl-1",
            "a-refl-2",
            *[f"b-obs-{index:02d}" for index in range(7)],
        ]


class TestDistinctScoresAreUnchanged:
    async def test_the_lowest_scoring_excess_reflections_are_evicted(self, tmp_path: Path) -> None:
        """With a recency reference every reflection scores differently; the freshest three stay."""
        store = await _open(tmp_path)
        try:
            for index in range(8):
                await _add(store, f"refl-{index}", ThoughtType.REFLECTION, cycle=100 - index)
            for index in range(12):
                await _add(store, f"obs-{index:02d}", ThoughtType.OBSERVATION)
            result = await store.search_hybrid(
                "", top_k=_TOP_K, priority_weight=0.0, recency_weight=1.0, current_cycle=100
            )
        finally:
            await store.close()

        result_ids = [thought_id for thought_id, _ in result.results]
        assert _reflections(result_ids) == ["refl-0", "refl-1", "refl-2"]
        assert result.reflections_evicted == 5
