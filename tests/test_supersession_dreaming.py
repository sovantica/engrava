"""What dreaming and the hygiene sweeps do with a superseded pair.

Behaviour that stays as it is, and the supersession docs say so:

* dreaming's edge creation treats any existing edge as a connection, so a
  superseded pair gets no dreamed ``ASSOCIATED`` edge;
* superseding a REFLECTION moves none of its ``CONSOLIDATED_FROM`` memberships to
  the successor, and a successor REFLECTION without memberships is judged by the
  orphan sweep like any other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.extensions.dreaming import DreamingExtension
from tests._supersession_support import AT

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _thought(
    thought_id: str,
    *,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    source_type: KnowledgeSource = KnowledgeSource.EXPERIENCE,
) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=f"essence of {thought_id}",
        content=f"content of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        source_type=source_type,
    )


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """An in-memory store."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    opened = SqliteEngravaCore(conn)
    await opened.ensure_schema()
    yield opened
    await conn.close()


async def _dream(store: SqliteEngravaCore) -> int:
    """Run one dreaming pass that creates edges for every promoted thought."""
    config = DreamingConfig(
        enabled=True,
        promote_threshold=0.0,
        gates=DreamingGates(min_age_cycles=0, allow_zero_confirmation=True),
        edges=EdgeCreationConfig(enabled=True, top_k=1, min_similarity=0.5, edge_weight_factor=0.5),
    )
    result = await DreamingExtension(config=config).run_consolidation(store, current_cycle=10)
    return result.edges_created


async def _two_similar_thoughts(store: SqliteEngravaCore, *, superseded: bool) -> None:
    """``old`` and ``new``, with near-identical vectors; ``new`` replaces ``old`` if asked."""
    await store.create_thought(_thought("old"))
    if superseded:
        await store.supersede_thought("old", _thought("new"), at=AT)
    else:
        await store.create_thought(_thought("new"))
    await store.store_embedding("old", [0.9, 0.1, 0.0, 0.0], model_name="test")
    await store.store_embedding("new", [0.85, 0.15, 0.0, 0.0], model_name="test")


class TestDreamedEdges:
    """A pair that is already connected is not connected again."""

    async def test_two_similar_thoughts_are_associated_by_dreaming(
        self, store: SqliteEngravaCore
    ) -> None:
        """The control: without a supersession the pair does get its dreamed edge."""
        await _two_similar_thoughts(store, superseded=False)

        created = await _dream(store)

        assert created >= 1
        assert [e.edge_type for e in await store.get_edges("old")] == [EdgeType.ASSOCIATED]

    async def test_a_superseded_pair_gets_no_dreamed_association(
        self, store: SqliteEngravaCore
    ) -> None:
        await _two_similar_thoughts(store, superseded=True)

        created = await _dream(store)

        assert created == 0
        assert [e.edge_type for e in await store.get_edges("old")] == [EdgeType.SUPERSEDES]


class TestReflections:
    """A reflection's memberships stay with the reflection that holds them."""

    async def _reflection_with_a_member(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_thought("member"))
        await store.create_thought(
            _thought(
                "reflection",
                thought_type=ThoughtType.REFLECTION,
                source_type=KnowledgeSource.DREAMING,
            )
        )
        await store.create_edge(
            EdgeRecord(
                edge_id="membership",
                from_thought_id="reflection",
                to_thought_id="member",
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=1.0,
                created_cycle=0,
            )
        )

    async def test_no_membership_moves_to_the_successor(self, store: SqliteEngravaCore) -> None:
        await self._reflection_with_a_member(store)

        await store.supersede_thought(
            "reflection", _thought("next", thought_type=ThoughtType.REFLECTION), at=AT
        )

        assert [e.edge_type for e in await store.get_edges("next")] == [EdgeType.SUPERSEDES]
        kept = await store.get_edges("reflection", direction="OUT")
        assert [(e.edge_type, e.to_thought_id) for e in kept] == [
            (EdgeType.CONSOLIDATED_FROM, "member")
        ]
        assert await store.consolidated_member_ids("next") == []

    @pytest.mark.parametrize(
        ("source_type", "retired"),
        [(KnowledgeSource.DREAMING, 1), (KnowledgeSource.EXPERIENCE, 0)],
        ids=["dreaming-sourced", "caller-sourced"],
    )
    async def test_a_successor_without_memberships_is_judged_by_the_orphan_sweep_as_any_is(
        self, store: SqliteEngravaCore, source_type: KnowledgeSource, retired: int
    ) -> None:
        await self._reflection_with_a_member(store)
        await store.supersede_thought(
            "reflection",
            _thought("next", thought_type=ThoughtType.REFLECTION, source_type=source_type),
            at=AT,
        )

        assert await store.retire_orphan_reflections() == retired

        successor = await store.get_thought("next")
        assert successor is not None
        assert (successor.lifecycle_status is LifecycleStatus.ARCHIVED) == bool(retired)
