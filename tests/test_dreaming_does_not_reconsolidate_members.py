"""A thought already consolidated into an active reflection is not consolidated again.

Dreaming's idempotence check is an exact hash of the eligible member ids, so one
new neighbour would change the hash and a second reflection would be minted over
largely the same members. A member that already has an inbound ``CONSOLIDATED_FROM``
edge from an ``ACTIVE`` reflection of its own scope is therefore dropped with the
other ineligible members before the size check and the hash: the rest of the cluster
still consolidates, and new neighbours consolidate among themselves. Once that
reflection is retired the exclusion ends, but the hash still finds it for an
unchanged member set.

The exclusion applies only when the members it leaves still number at least
``min_cluster_size``. With none left the cluster is skipped (nothing new to
summarise). With at least one but fewer than ``min_cluster_size`` left, the
excluded members are kept and the whole cluster continues, so a lone newcomer is
not left out of every reflection for good. The boundary tests below walk every
regime.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import EdgeType, KnowledgeSource, LifecycleStatus, Priority, ThoughtType
from engrava.domain.models import MetadataValue, ThoughtRecord
from engrava.domain.models.edge import EdgeRecord
from engrava.extensions.dreaming import DreamingExtension

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from engrava.domain.models.embedding import EmbeddingRecord

# Seven lines with enough non-generic vocabulary to clear the keyphrase gate,
# distinct enough to clear the duplicate gate, and without a capitalised word
# the named-entity gate could compare.
_CONTENT = {
    "A": "[USER] I practised violin pieces in the morning",
    "B": "[USER] I played violin scales after breakfast yesterday",
    "C": "[USER] I recorded violin etudes for my teacher",
    "D": "[USER] I tuned the violin strings before the lesson",
    "E": "[USER] I rehearsed violin duets with a friend",
    "F": "[USER] I polished the violin bow with rosin",
    "G": "[USER] I borrowed violin sheet music from the library",
}
# A, B and C share one direction; D, E, F and G lean slightly away from it, near
# enough for every pair to clear the 0.5 clustering threshold.
_LEAN = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.2, "E": 0.2, "F": 0.2, "G": 0.1}
_ALGORITHMS = ["agglomerative", "lpa"]


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    db = await aiosqlite.connect(str(tmp_path / "reconsolidate.db"))
    db.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(db)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await db.close()


def _extension(
    algorithm: str = "agglomerative",
    *,
    allowed_types: tuple[str, ...] = ("OBSERVATION",),
    gating: bool = True,
    min_size: int = 3,
    self_filter_mode: Literal["any", "self_only", "external_only"] = "any",
) -> DreamingExtension:
    """Clustering is deterministic: every pair of seeded members is above the threshold.

    ``clustering_min_new_candidates=0`` turns the early-stop guard off, and a
    ``promote_threshold`` of 1.0 promotes nothing, so a pass only clusters. The
    quality gates are switched off only where a reflection is a cluster member:
    its content carries a random id, which the named-entity gate would read.
    """
    gates = DreamingGates(
        min_confirmations=0,
        min_age_cycles=0,
        min_cluster_size=min_size,
        cluster_algorithm=algorithm,  # type: ignore[arg-type]
        cluster_allowed_types=allowed_types,
        clustering_min_new_candidates=0,
        cluster_similarity_threshold=0.5,
        cold_start_clustering=False,
        cluster_quality_gating_enabled=gating,
    )
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=1.0,
            self_filter_mode=self_filter_mode,
            gates=gates,
            edges=EdgeCreationConfig(enabled=False),
            clustering_backend="numpy",
        )
    )


def _observation(key: str) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {"source": {"is_self": False, "confidence": "high"}}
    return ThoughtRecord(
        thought_id=key,
        thought_type=ThoughtType.OBSERVATION,
        essence=_CONTENT[key][:60],
        content=_CONTENT[key],
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        metadata=metadata,
    )


async def _add(store: SqliteEngravaCore, keys: str, *, linked_to: str = "") -> None:
    """Persist observations with their vectors; link them to ``linked_to`` for the LPA path."""
    for key in keys:
        await store.create_thought(_observation(key))
        vector = [1.0, _LEAN[key]] + [0.0] * 6
        await store.store_embedding(key, vector, model_name="test")
    # The LPA path clusters over dream ASSOCIATED edges: a complete graph over
    # the new keys and the ones already there.
    group = sorted(set(keys) | set(linked_to))
    for i, left in enumerate(group):
        for right in group[i + 1 :]:
            if left in keys or right in keys:
                await store.create_edge(
                    EdgeRecord(
                        edge_id=f"assoc-{left}-{right}",
                        from_thought_id=left,
                        to_thought_id=right,
                        edge_type=EdgeType.ASSOCIATED,
                        weight=1.0,
                        created_cycle=1,
                        source=KnowledgeSource.DREAMING,
                    )
                )


async def _reflections(store: SqliteEngravaCore) -> dict[str, frozenset[str]]:
    """Every REFLECTION of the store and its consolidated members, by id."""
    found = await store.list_thoughts(thought_type="REFLECTION", limit=100)
    return {
        r.thought_id: frozenset(await store.consolidated_member_ids(r.thought_id)) for r in found
    }


async def _status(store: SqliteEngravaCore, thought_id: str) -> LifecycleStatus:
    record = await store.get_thought(thought_id)
    assert record is not None
    return record.lifecycle_status


async def _after_two_passes(
    store: SqliteEngravaCore, algorithm: str
) -> tuple[DreamingExtension, str, str]:
    """Consolidate A, B, C; add D, E, F; consolidate again. Return the two reflection ids."""
    extension = _extension(algorithm)
    await _add(store, "ABC")
    first = await extension.run_consolidation(store, current_cycle=5)
    assert first.reflections_created == 1
    [(abc_id, abc_members)] = (await _reflections(store)).items()
    assert abc_members == frozenset("ABC")

    await _add(store, "DEF", linked_to="ABC")
    raw = await extension._build_clusters(store, 6)
    assert raw == [frozenset("ABCDEF")]
    second = await extension.run_consolidation(store, current_cycle=6)
    assert second.reflections_created == 1
    others = {rid: members for rid, members in (await _reflections(store)).items() if rid != abc_id}
    [(def_id, def_members)] = others.items()
    assert def_members == frozenset("DEF")
    return extension, abc_id, def_id


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
class TestNewNeighboursConsolidateAmongThemselves:
    async def test_the_second_reflection_covers_only_the_new_members(
        self, store: SqliteEngravaCore, algorithm: str
    ) -> None:
        _, abc_id, def_id = await _after_two_passes(store, algorithm)

        reflections = await _reflections(store)
        assert reflections == {abc_id: frozenset("ABC"), def_id: frozenset("DEF")}

    async def test_the_first_reflection_stays_active_and_no_member_changes_status(
        self, store: SqliteEngravaCore, algorithm: str
    ) -> None:
        _, abc_id, def_id = await _after_two_passes(store, algorithm)

        assert await _status(store, abc_id) is LifecycleStatus.ACTIVE
        assert await _status(store, def_id) is LifecycleStatus.ACTIVE
        for key in "ABCDEF":
            assert await _status(store, key) is LifecycleStatus.ACTIVE

    async def test_a_pass_that_changes_nothing_creates_nothing(
        self, store: SqliteEngravaCore, algorithm: str
    ) -> None:
        extension, _abc_id, _def_id = await _after_two_passes(store, algorithm)

        third = await extension.run_consolidation(store, current_cycle=7)

        assert third.reflections_created == 0
        assert len(await _reflections(store)) == 2

    async def test_an_archived_reflection_still_deduplicates_an_unchanged_member_set(
        self, store: SqliteEngravaCore, algorithm: str
    ) -> None:
        extension, abc_id, def_id = await _after_two_passes(store, algorithm)
        await store.update_thought(abc_id, lifecycle_status=LifecycleStatus.ARCHIVED)

        created = await extension._create_reflections(store, [frozenset("ABC")], current_cycle=7)

        assert created == 0
        assert await _status(store, def_id) is LifecycleStatus.ACTIVE
        assert set(await _reflections(store)) == {abc_id, def_id}

    async def test_a_changed_member_set_outside_active_reflections_is_consolidated(
        self, store: SqliteEngravaCore, algorithm: str
    ) -> None:
        extension, abc_id, def_id = await _after_two_passes(store, algorithm)
        await store.update_thought(abc_id, lifecycle_status=LifecycleStatus.ARCHIVED)
        await _add(store, "G", linked_to="ABC")

        created = await extension._create_reflections(store, [frozenset("ABCG")], current_cycle=8)

        assert created == 1
        reflections = await _reflections(store)
        assert frozenset("ABCG") in reflections.values()
        assert reflections[def_id] == frozenset("DEF")


class TestWhateverTheClusterTypesAre:
    @pytest.mark.parametrize("algorithm", _ALGORITHMS)
    async def test_the_rule_holds_when_reflections_may_be_cluster_members(
        self, store: SqliteEngravaCore, algorithm: str
    ) -> None:
        """With REFLECTION admitted as a cluster type, an active one's members are still skipped.

        On the agglomerative path the first reflection joins the cluster beside the new
        thoughts, so the new reflection holds it and D, E and F; the LPA graph has no
        reflection in it. Either way, A, B and C stay out.
        """
        extension = _extension(algorithm, allowed_types=("OBSERVATION", "REFLECTION"), gating=False)
        await _add(store, "ABC")
        assert (await extension.run_consolidation(store, current_cycle=5)).reflections_created == 1
        [abc_id] = await _reflections(store)
        await _add(store, "DEF", linked_to="ABC")

        result = await extension.run_consolidation(store, current_cycle=6)

        assert result.reflections_created == 1
        [new_members] = [m for rid, m in (await _reflections(store)).items() if rid != abc_id]
        assert frozenset("DEF") <= new_members
        assert not new_members & frozenset("ABC")
        for key in "ABCDEF":
            assert await _status(store, key) is LifecycleStatus.ACTIVE

    async def test_an_explicit_mixed_cluster_drops_only_the_consolidated_members(
        self, store: SqliteEngravaCore
    ) -> None:
        extension = _extension(allowed_types=("OBSERVATION", "REFLECTION"), gating=False)
        await _add(store, "ABC")
        await extension.run_consolidation(store, current_cycle=5)
        [abc_id] = await _reflections(store)
        await _add(store, "DEF", linked_to="ABC")

        created = await extension._create_reflections(
            store, [frozenset("ABCDEF") | {abc_id}], current_cycle=6
        )

        assert created == 1
        [new_members] = [m for rid, m in (await _reflections(store)).items() if rid != abc_id]
        assert new_members == frozenset("DEF") | {abc_id}


def _reflection(
    thought_id: str,
    *,
    scope: str | None = None,
    status: LifecycleStatus = LifecycleStatus.ACTIVE,
    thought_type: ThoughtType = ThoughtType.REFLECTION,
) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence="a summary",
        content="{}",
        priority=Priority.P2,
        lifecycle_status=status,
        created_cycle=0,
        updated_cycle=0,
        source=f"manual:{thought_id}",
        metadata=metadata,
    )


async def _edge(
    store: SqliteEngravaCore,
    source_id: str,
    target_id: str,
    edge_type: EdgeType = EdgeType.CONSOLIDATED_FROM,
) -> None:
    await store.create_edge(
        EdgeRecord(
            edge_id=f"edge-{source_id}-{target_id}-{edge_type.value}",
            from_thought_id=source_id,
            to_thought_id=target_id,
            edge_type=edge_type,
            weight=1.0,
            created_cycle=1,
            source=KnowledgeSource.DREAMING,
        )
    )


async def _consolidate_abc_after(
    store: SqliteEngravaCore,
    prior: ThoughtRecord,
    *,
    edge_type: EdgeType = EdgeType.CONSOLIDATED_FROM,
    member_scope: str | None = None,
) -> int:
    """Link ``prior`` to A, B and C, then ask for a reflection over exactly those three."""
    await _add(store, "ABC")
    if member_scope is not None:
        for key in "ABC":
            await store.update_thought(
                key,
                metadata={
                    "source": {"is_self": False, "confidence": "high"},
                    "scope": member_scope,
                },
            )
    await store.create_thought(prior)
    for key in "ABC":
        await _edge(store, prior.thought_id, key, edge_type)
    return await _extension()._create_reflections(store, [frozenset("ABC")], current_cycle=5)


class TestWhatCountsAsConsolidated:
    """Each case builds a reflection by hand: edge, type, status and scope are the variable."""

    async def test_an_active_reflection_of_the_same_scope_excludes_its_members(
        self, store: SqliteEngravaCore
    ) -> None:
        assert await _consolidate_abc_after(store, _reflection("prior")) == 0

    async def test_a_retired_reflection_does_not(self, store: SqliteEngravaCore) -> None:
        prior = _reflection("prior", status=LifecycleStatus.ARCHIVED)
        assert await _consolidate_abc_after(store, prior) == 1

    async def test_an_edge_of_another_type_does_not(self, store: SqliteEngravaCore) -> None:
        created = await _consolidate_abc_after(
            store, _reflection("prior"), edge_type=EdgeType.ASSOCIATED
        )
        assert created == 1

    async def test_an_active_thought_that_is_not_a_reflection_does_not(
        self, store: SqliteEngravaCore
    ) -> None:
        prior = _reflection("prior", thought_type=ThoughtType.OBSERVATION)
        assert await _consolidate_abc_after(store, prior) == 1

    @pytest.mark.parametrize(
        ("member_scope", "reflection_scope", "excluded"),
        [
            pytest.param(None, None, True, id="default-default"),
            pytest.param("a", "a", True, id="same-named-scope"),
            pytest.param(None, "b", False, id="default-member-other-reflection"),
            pytest.param("a", "b", False, id="named-other-scope"),
            pytest.param("a", None, False, id="named-member-default-reflection"),
        ],
    )
    async def test_only_a_reflection_of_the_members_own_scope_excludes(
        self,
        store: SqliteEngravaCore,
        member_scope: str | None,
        reflection_scope: str | None,
        excluded: bool,
    ) -> None:
        prior = _reflection("prior", scope=reflection_scope)

        created = await _consolidate_abc_after(store, prior, member_scope=member_scope)

        assert created == (0 if excluded else 1)

    async def test_a_partly_consolidated_cluster_still_consolidates_the_rest(
        self, store: SqliteEngravaCore
    ) -> None:
        """One member of an active reflection is dropped; the other three still make a cluster."""
        await _add(store, "ABCD")
        await store.create_thought(_reflection("prior"))
        await _edge(store, "prior", "A")

        created = await _extension()._create_reflections(
            store, [frozenset("ABCD")], current_cycle=5
        )

        assert created == 1
        reflections = await _reflections(store)
        assert reflections["prior"] == frozenset("A")
        [new_members] = [m for rid, m in reflections.items() if rid != "prior"]
        assert new_members == frozenset("BCD")


async def _reflected(store: SqliteEngravaCore, keys: str) -> None:
    """Create an ACTIVE reflection ``prior`` that already consolidates ``keys``."""
    await store.create_thought(_reflection("prior"))
    for key in keys:
        await _edge(store, "prior", key)


# (min_cluster_size, cluster, members already in an active reflection, the new reflection's
# members, or None when the cluster is skipped)
_BOUNDARIES = [
    pytest.param(3, "ABCD", "ABCD", None, id="min3-none-left-skipped"),
    pytest.param(3, "ABCD", "ABC", "ABCD", id="min3-one-left-whole-cluster"),
    pytest.param(3, "ABCDE", "ABC", "ABCDE", id="min3-two-left-whole-cluster"),
    pytest.param(3, "ABCDEF", "ABC", "DEF", id="min3-exactly-min-left-only-the-rest"),
    pytest.param(3, "ABCDEFG", "ABC", "DEFG", id="min3-more-than-min-left-only-the-rest"),
    pytest.param(2, "ABC", "ABC", None, id="min2-none-left-skipped"),
    pytest.param(2, "ABC", "AB", "ABC", id="min2-one-left-whole-cluster"),
    pytest.param(2, "ABCD", "AB", "CD", id="min2-exactly-min-left-only-the-rest"),
    pytest.param(3, "AB", "A", None, id="min3-cluster-too-small-before-the-exclusion"),
    pytest.param(3, "AB", "AB", None, id="min3-small-cluster-none-left"),
]


class TestWhatTheExclusionLeaves:
    """The exclusion applies only when the members it leaves still form a cluster."""

    @pytest.mark.parametrize(("min_size", "cluster", "reflected", "expected"), _BOUNDARIES)
    async def test_each_regime_of_members_left(
        self,
        store: SqliteEngravaCore,
        min_size: int,
        cluster: str,
        reflected: str,
        expected: str | None,
    ) -> None:
        await _add(store, cluster)
        await _reflected(store, reflected)

        created = await _extension(min_size=min_size)._create_reflections(
            store, [frozenset(cluster)], current_cycle=5
        )

        reflections = await _reflections(store)
        assert reflections["prior"] == frozenset(reflected)
        others = [members for rid, members in reflections.items() if rid != "prior"]
        if expected is None:
            assert created == 0
            assert others == []
        else:
            assert created == 1
            assert others == [frozenset(expected)]
        assert await _status(store, "prior") is LifecycleStatus.ACTIVE
        for key in cluster:
            assert await _status(store, key) is LifecycleStatus.ACTIVE

    @pytest.mark.parametrize(("min_size", "cluster", "reflected", "expected"), _BOUNDARIES)
    async def test_a_second_pass_over_the_same_cluster_creates_nothing(
        self,
        store: SqliteEngravaCore,
        min_size: int,
        cluster: str,
        reflected: str,
        expected: str | None,
    ) -> None:
        """A second pass over the unchanged cluster creates nothing."""
        await _add(store, cluster)
        await _reflected(store, reflected)
        extension = _extension(min_size=min_size)
        await extension._create_reflections(store, [frozenset(cluster)], current_cycle=5)
        before = await _reflections(store)

        created = await extension._create_reflections(store, [frozenset(cluster)], current_cycle=6)

        assert created == 0
        assert await _reflections(store) == before

    async def test_the_whole_cluster_reflection_overlaps_the_earlier_one(
        self, store: SqliteEngravaCore
    ) -> None:
        """One newcomer left of four: the new reflection also holds the three already reflected."""
        await _add(store, "ABCD")
        await _reflected(store, "ABC")

        created = await _extension()._create_reflections(
            store, [frozenset("ABCD")], current_cycle=5
        )

        assert created == 1
        reflections = await _reflections(store)
        [new_id] = [rid for rid in reflections if rid != "prior"]
        assert reflections[new_id] == frozenset("ABCD")
        assert reflections[new_id] & reflections["prior"] == frozenset("ABC")
        for key in "ABC":
            incoming = await store.get_edges(key, direction="IN")
            sources = {
                e.from_thought_id for e in incoming if e.edge_type == EdgeType.CONSOLIDATED_FROM
            }
            assert sources == {"prior", new_id}

    async def test_a_cluster_too_small_before_the_exclusion_stays_too_small(
        self, store: SqliteEngravaCore
    ) -> None:
        """Restoring the excluded members brings back the cluster, not the size rule."""
        await _add(store, "AB")
        await _reflected(store, "A")

        created = await _extension()._create_reflections(store, [frozenset("AB")], current_cycle=5)

        assert created == 0
        assert set(await _reflections(store)) == {"prior"}

    async def test_the_other_eligibility_rules_still_apply_to_the_restored_cluster(
        self, store: SqliteEngravaCore
    ) -> None:
        """A member the metadata filter rejects is not brought back with the reflected ones.

        B is self-authored and the filter keeps external thoughts only, so the cluster A, B, C,
        D has three eligible members. A and C are reflected, leaving only D, so the cluster
        continues whole; "whole" means the three eligible members, never B.
        """
        await _add(store, "ABCD")
        await store.update_thought(
            "B", metadata={"source": {"is_self": True, "confidence": "high"}}
        )
        await _reflected(store, "AC")

        created = await _extension(self_filter_mode="external_only")._create_reflections(
            store, [frozenset("ABCD")], current_cycle=5
        )

        assert created == 1
        reflections = await _reflections(store)
        [new_members] = [m for rid, m in reflections.items() if rid != "prior"]
        assert new_members == frozenset("ACD")


class TestALoneNewcomerJoinsItsCluster:
    """A lone newcomer joins its cluster, end to end on both clustering paths."""

    @pytest.mark.parametrize("algorithm", _ALGORITHMS)
    async def test_one_new_neighbour_is_consolidated_with_the_group_it_joins(
        self, store: SqliteEngravaCore, algorithm: str
    ) -> None:
        extension = _extension(algorithm)
        await _add(store, "ABC")
        assert (await extension.run_consolidation(store, current_cycle=5)).reflections_created == 1
        [abc_id] = await _reflections(store)
        await _add(store, "D", linked_to="ABC")
        assert await extension._build_clusters(store, 6) == [frozenset("ABCD")]

        result = await extension.run_consolidation(store, current_cycle=6)

        assert result.reflections_created == 1
        reflections = await _reflections(store)
        assert reflections[abc_id] == frozenset("ABC")
        assert frozenset("ABCD") in reflections.values()
        assert await _status(store, abc_id) is LifecycleStatus.ACTIVE
        for key in "ABCD":
            assert await _status(store, key) is LifecycleStatus.ACTIVE

    @pytest.mark.parametrize("algorithm", _ALGORITHMS)
    async def test_a_pass_that_changes_nothing_afterwards_creates_nothing(
        self, store: SqliteEngravaCore, algorithm: str
    ) -> None:
        extension = _extension(algorithm)
        await _add(store, "ABC")
        await extension.run_consolidation(store, current_cycle=5)
        await _add(store, "D", linked_to="ABC")
        await extension.run_consolidation(store, current_cycle=6)

        third = await extension.run_consolidation(store, current_cycle=7)

        assert third.reflections_created == 0
        assert len(await _reflections(store)) == 2


_MEMBERS = [f"m-{i:02d}" for i in range(20)]


async def _seed_twenty(store: SqliteEngravaCore) -> None:
    """Twenty observations on one direction; the content gates never matter here."""
    for index, thought_id in enumerate(_MEMBERS):
        await store.create_thought(
            ThoughtRecord(
                thought_id=thought_id,
                thought_type=ThoughtType.OBSERVATION,
                essence=f"note {index}",
                content=f"[USER] I wrote note number {index} about violin practice",
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=0,
                updated_cycle=0,
                source="test",
            )
        )
        await store.store_embedding(thought_id, [1.0] + [0.0] * 7, model_name="test")


class _Reads:
    """Count the store reads one pass makes."""

    def __init__(self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch) -> None:
        self.edges: list[tuple[str, str]] = []
        self.thoughts: list[str] = []
        self.embeddings: list[str] = []
        real_edges = store.get_edges
        real_thought = store.get_thought
        real_embedding = store.get_embedding

        async def edges(thought_id: str, *, direction: str = "BOTH") -> list[EdgeRecord]:
            self.edges.append((thought_id, direction))
            return await real_edges(thought_id, direction=direction)

        async def thought(thought_id: str) -> ThoughtRecord | None:
            self.thoughts.append(thought_id)
            return await real_thought(thought_id)

        async def embedding(thought_id: str) -> EmbeddingRecord | None:
            self.embeddings.append(thought_id)
            return await real_embedding(thought_id)

        monkeypatch.setattr(store, "get_edges", edges)
        monkeypatch.setattr(store, "get_thought", thought)
        monkeypatch.setattr(store, "get_embedding", embedding)


class TestTheCostOfTheCheck:
    async def test_one_edge_read_per_member_and_one_read_per_distinct_reflection(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _seed_twenty(store)
        for reflection_id, members in (("r-1", _MEMBERS[:10]), ("r-2", _MEMBERS[10:])):
            await store.create_thought(_reflection(reflection_id))
            for member in members:
                await _edge(store, reflection_id, member)
        reads = _Reads(store, monkeypatch)

        created = await _extension()._create_reflections(
            store, [frozenset(_MEMBERS)], current_cycle=5
        )

        assert created == 0
        assert sorted(reads.edges) == [(member, "IN") for member in _MEMBERS]
        assert sorted(reads.embeddings) == _MEMBERS
        assert reads.thoughts.count("r-1") == 1
        assert reads.thoughts.count("r-2") == 1

    async def test_a_reflection_over_two_clusters_is_read_once_for_the_pass(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _seed_twenty(store)
        await store.create_thought(_reflection("r-1"))
        for member in _MEMBERS:
            await _edge(store, "r-1", member)
        reads = _Reads(store, monkeypatch)

        created = await _extension()._create_reflections(
            store,
            [frozenset(_MEMBERS[:10]), frozenset(_MEMBERS[10:])],
            current_cycle=5,
        )

        assert created == 0
        assert len(reads.edges) == 20
        assert reads.thoughts.count("r-1") == 1

    async def test_control_members_without_a_reflection_cost_the_edge_read_only(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _seed_twenty(store)
        reads = _Reads(store, monkeypatch)

        await _extension()._create_reflections(store, [frozenset(_MEMBERS)], current_cycle=5)

        assert sorted(reads.edges) == [(member, "IN") for member in _MEMBERS]
        assert not [tid for tid in reads.thoughts if not tid.startswith("m-")]
