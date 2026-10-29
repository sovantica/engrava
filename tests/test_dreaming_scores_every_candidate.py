"""The promotion cap stops promoting, not scoring.

``run_consolidation`` scores every candidate it evaluates and reports the score
of each in ``ConsolidationResult.scores``. The per-run cap on promotions used to
end the loop at the first qualifying candidate beyond it, so the rest of the
window was left unscored while ``candidates_evaluated`` still counted it. These
tests pin that every candidate is scored whatever the cap, and that which
thoughts are promoted does not change.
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
    from collections.abc import AsyncIterator

_IDS = [f"c-{i}" for i in range(5)]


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


def _observation(thought_id: str, *, priority: Priority = Priority.P2) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="test",
        content=f"content {thought_id}",
        priority=priority,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=3,
        source="test",
        confirmation_count=5,
        confidence=0.9,
    )


def _config(*, max_promoted: int) -> DreamingConfig:
    """Every candidate qualifies; the per-run cap is ``max_promoted``."""
    return DreamingConfig(
        enabled=True,
        promote_threshold=0.0,
        max_p1_fraction=1.0,
        gates=DreamingGates(
            min_age_cycles=0,
            allow_zero_confirmation=True,
            max_promoted_per_run=max_promoted,
            enable_reflections=False,
        ),
        edges=EdgeCreationConfig(enabled=False),
    )


async def _seed(store: SqliteEngravaCore, ids: list[str]) -> None:
    for thought_id in ids:
        await store.create_thought(_observation(thought_id))


class TestScoresCoverTheWindow:
    async def test_every_candidate_is_scored_when_the_cap_is_reached(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed(store, _IDS)
        extension = DreamingExtension(config=_config(max_promoted=2))

        result = await extension.run_consolidation(store, current_cycle=10)

        assert result.candidates_evaluated == 5
        assert len(result.scores) == 5 == result.candidates_evaluated
        assert set(result.scores) == set(_IDS)
        assert result.promoted_count == 2
        assert len(result.promoted_ids) == 2

    async def test_the_promoted_thoughts_are_the_first_qualifying_ones(
        self, store: SqliteEngravaCore
    ) -> None:
        """The cap decides who is promoted exactly as before: the walk's first two."""
        await _seed(store, _IDS)
        extension = DreamingExtension(config=_config(max_promoted=2))

        result = await extension.run_consolidation(store, current_cycle=10)

        listed = await store.list_thoughts(lifecycle_status="ACTIVE", limit=100)
        walk = [t.thought_id for t in listed]
        assert result.promoted_ids == walk[:2]
        promoted = await store.list_thoughts(priority="P1", limit=100)
        assert {t.thought_id for t in promoted} == set(walk[:2])

    async def test_a_thought_beyond_the_cap_keeps_its_priority_and_gets_a_score(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed(store, _IDS)
        extension = DreamingExtension(config=_config(max_promoted=2))

        result = await extension.run_consolidation(store, current_cycle=10)

        beyond = [tid for tid in _IDS if tid not in result.promoted_ids]
        assert len(beyond) == 3
        for thought_id in beyond:
            assert result.scores[thought_id] > 0.0
            record = await store.get_thought(thought_id)
            assert record is not None
            assert record.priority is Priority.P2

    async def test_control_below_the_cap_scores_and_promotes_everything(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed(store, _IDS)
        extension = DreamingExtension(config=_config(max_promoted=20))

        result = await extension.run_consolidation(store, current_cycle=10)

        assert len(result.scores) == 5 == result.candidates_evaluated
        assert result.promoted_count == 5

    async def test_a_candidate_already_at_p1_after_the_cap_is_still_scored(
        self, store: SqliteEngravaCore
    ) -> None:
        """A thought already at P1 uses no slot, and is scored whatever the cap did.

        The listing walks the tied candidates by id, highest first, so ``a-p1``
        comes after every thought the cap could have stopped on.
        """
        await _seed(store, _IDS[:4])
        await store.create_thought(_observation("a-p1", priority=Priority.P1))
        extension = DreamingExtension(config=_config(max_promoted=1))

        result = await extension.run_consolidation(store, current_cycle=10)

        assert len(result.scores) == 5 == result.candidates_evaluated
        assert "a-p1" in result.scores
        assert result.promoted_count == 1
