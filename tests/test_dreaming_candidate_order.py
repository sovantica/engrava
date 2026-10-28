"""Dreaming reads bounded candidate pools; the listing order decides who is inside.

``run_consolidation`` and its clustering read ``list_thoughts`` with a
``candidates_limit`` bound. When more candidates are eligible than the bound,
which of the rows tied on ``updated_cycle`` fall inside it decides the
promotions, the clusters and the reflections stored from them. The listing now
breaks such ties by ``thought_id`` descending, so the pool is the same on every
run and does not depend on insertion order. This module pins that: on a store
whose candidates all tie on the cycle and whose pool exceeds the bound, the
pool is the highest ids, whichever order the rows were inserted in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.extensions.dreaming import DreamingExtension

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from engrava.domain.models.embedding import EmbeddingRecord

_POOL_SIZE = 12
_BOUND = 5
_ALL_IDS = [f"d-{i:02d}" for i in range(_POOL_SIZE)]
_HIGHEST = ["d-11", "d-10", "d-09", "d-08", "d-07"]

# Ids in the order the rows are written: ascending, then descending. Insertion
# order is the opposite of id order in the second case, which is the one an
# unspecified tie order would get wrong.
_INSERTION_ORDERS = {
    "ascending": _ALL_IDS,
    "descending": list(reversed(_ALL_IDS)),
}


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store with the core schema."""
    db = await aiosqlite.connect(":memory:")
    db.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(db=db)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await db.close()


async def _seed(store: SqliteEngravaCore, ids: Sequence[str]) -> None:
    """Write ``ids`` in the order given: every row ties on ``updated_cycle``."""
    for thought_id in ids:
        await store.create_thought(
            ThoughtRecord(
                thought_id=thought_id,
                thought_type=ThoughtType.OBSERVATION,
                essence="test",
                content="content about a topic",
                priority=Priority.P2,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=0,
                updated_cycle=3,
                source="test",
                confirmation_count=5,
                confidence=0.9,
            )
        )


def _config(*, enable_reflections: bool = False, bound: int = _BOUND) -> DreamingConfig:
    """Every candidate qualifies; the pool is bounded to ``bound`` rows."""
    return DreamingConfig(
        enabled=True,
        promote_threshold=0.0,
        max_p1_fraction=0.25,
        candidates_limit=bound,
        gates=DreamingGates(
            min_age_cycles=0,
            allow_zero_confirmation=True,
            max_promoted_per_run=200,
            enable_reflections=enable_reflections,
            cluster_algorithm="agglomerative",
            min_cluster_size=2,
            clustering_min_new_candidates=0,
        ),
        edges=EdgeCreationConfig(enabled=False),
    )


@pytest.mark.parametrize("insertion", sorted(_INSERTION_ORDERS))
class TestBoundedCandidatePool:
    """The pool at the bound is the highest ids among the tied candidates."""

    async def test_consolidation_admits_the_highest_ids(
        self, store: SqliteEngravaCore, insertion: str
    ) -> None:
        await _seed(store, _INSERTION_ORDERS[insertion])
        extension = DreamingExtension(config=_config())

        result = await extension.run_consolidation(store, current_cycle=10)

        assert result.candidates_evaluated == _BOUND
        assert set(result.scores) == set(_HIGHEST)

    async def test_promotion_walks_the_pool_in_id_order(
        self, store: SqliteEngravaCore, insertion: str
    ) -> None:
        """Equal scores promote the first rows of the pool: the highest ids."""
        await _seed(store, _INSERTION_ORDERS[insertion])
        extension = DreamingExtension(config=_config())

        result = await extension.run_consolidation(store, current_cycle=10)

        # 12 thoughts at a 0.25 fraction leave three promotion slots.
        assert result.promoted_ids == ["d-11", "d-10", "d-09"]
        promoted = await store.list_thoughts(priority="P1", limit=100)
        assert {t.thought_id for t in promoted} == {"d-11", "d-10", "d-09"}

    async def test_clustering_reads_the_same_pool(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        insertion: str,
    ) -> None:
        """The cluster read is bounded the same way, so it sees the same rows."""
        await _seed(store, _INSERTION_ORDERS[insertion])
        requested: list[str] = []
        real_get_embedding = store.get_embedding

        async def spy(thought_id: str) -> EmbeddingRecord | None:
            requested.append(thought_id)
            return await real_get_embedding(thought_id)

        monkeypatch.setattr(store, "get_embedding", spy)
        extension = DreamingExtension(config=_config(enable_reflections=True))

        await extension.run_consolidation(store, current_cycle=10)

        assert set(requested) == set(_HIGHEST)


@pytest.mark.parametrize("insertion", sorted(_INSERTION_ORDERS))
class TestPromotionCapsOverAWholePool:
    """The bound does not cut the pool, yet the tie order still decides who is promoted."""

    async def test_the_promotion_slots_go_to_the_highest_ids(
        self, store: SqliteEngravaCore, insertion: str
    ) -> None:
        await _seed(store, _INSERTION_ORDERS[insertion])
        extension = DreamingExtension(config=_config(bound=100))

        result = await extension.run_consolidation(store, current_cycle=10)

        # All twelve tied candidates are read; 12 thoughts at a 0.25 fraction
        # leave three promotion slots, and equal scores promote the pool's first
        # rows: the highest ids.
        assert result.candidates_evaluated == _POOL_SIZE
        assert set(result.scores) == set(_ALL_IDS)
        assert result.promotion_capped is True
        assert result.promoted_ids == ["d-11", "d-10", "d-09"]
        promoted = await store.list_thoughts(priority="P1", limit=100)
        assert {t.thought_id for t in promoted} == {"d-11", "d-10", "d-09"}
