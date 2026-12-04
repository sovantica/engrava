"""Dreaming runs one scope partition at a time against a store that is not SQLite.

``DreamingStoreProtocol`` carries everything a partitioned run needs
(``scope_partitions``, the metadata ``filters`` of ``list_thoughts``,
``count_thoughts``, ``search_similar`` and ``thought_exists_by_source``, and the
``endpoint_filters`` of ``list_edges``), so a store that implements it without any
SQL can be consolidated. The extension itself runs no SQL and imports no
infrastructure (``tests/test_extension_infrastructure_boundary.py`` pins that).
"""

from __future__ import annotations

import math

import pytest

from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import EdgeType, LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import MetadataValue, ThoughtRecord
from engrava.domain.protocols.dreaming import DreamingStoreProtocol
from engrava.extensions.dreaming import DreamingExtension
from tests._memory_dreaming_store import MemoryDreamingStore


def _thought(thought_id: str, scope: str | None) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="note",
        content=f"content {thought_id}",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=3,
        source="test",
        confirmation_count=4,
        confidence=0.9,
        metadata=metadata,
    )


async def _fill(store: MemoryDreamingStore, scope: str, base_angle: float) -> list[str]:
    ids = [f"{scope}-{index}" for index in range(3)]
    for index, thought_id in enumerate(ids):
        await store.create_thought(_thought(thought_id, scope))
        angle = math.radians(base_angle + 2.0 * index)
        await store.store_embedding(thought_id, [math.cos(angle), math.sin(angle), 0.0])
    return ids


def _extension(algorithm: str) -> DreamingExtension:
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=0.0,
            max_p1_fraction=1.0,
            gates=DreamingGates(
                min_age_cycles=0,
                allow_zero_confirmation=True,
                min_cluster_size=3,
                cluster_algorithm=algorithm,  # type: ignore[arg-type]
                cluster_similarity_threshold=0.5,
                clustering_min_new_candidates=0,
                cold_start_clustering=True,
                cluster_quality_gating_enabled=False,
            ),
            edges=EdgeCreationConfig(enabled=True, top_k=2, min_similarity=0.5),
        )
    )


def test_the_memory_store_satisfies_the_protocol() -> None:
    assert isinstance(MemoryDreamingStore(), DreamingStoreProtocol)


@pytest.mark.parametrize("algorithm", ["agglomerative", "lpa"])
async def test_a_two_partition_run_over_a_store_without_sql(algorithm: str) -> None:
    store = MemoryDreamingStore()
    a_ids = await _fill(store, "a", 0.0)
    b_ids = await _fill(store, "b", 1.0)

    result = await _extension(algorithm).run_consolidation(store, current_cycle=10)

    assert [outcome.scope for outcome in result.partitions] == ["a", "b"]
    assert result.promoted_count == 6
    assert result.edges_created > 0
    assert result.reflections_created == 2
    for edge in store.edges.values():
        if edge.edge_type is EdgeType.ASSOCIATED:
            assert edge.from_thought_id[0] == edge.to_thought_id[0]
    reflections = [t for t in store.thoughts.values() if t.thought_type is ThoughtType.REFLECTION]
    members = {
        (r.metadata or {}).get("scope"): sorted(
            e.to_thought_id
            for e in store.edges.values()
            if e.from_thought_id == r.thought_id and e.edge_type is EdgeType.CONSOLIDATED_FROM
        )
        for r in reflections
    }
    assert members == {"a": a_ids, "b": b_ids}
    assert "scope_partitions" in store.calls


async def test_a_second_run_over_the_same_store_creates_nothing_new() -> None:
    store = MemoryDreamingStore()
    await _fill(store, "a", 0.0)
    await _fill(store, "b", 1.0)
    extension = _extension("agglomerative")

    await extension.run_consolidation(store, current_cycle=10)
    second = await extension.run_consolidation(store, current_cycle=11)

    assert second.reflections_created == 0
