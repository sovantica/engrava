"""Orphan REFLECTION lifecycle tests — retire a synthesis once its cluster leaves ACTIVE.

A REFLECTION is a derived synthesis of a live cluster. When every thought it
was consolidated from is no longer ACTIVE, the REFLECTION must transition
ACTIVE -> ARCHIVED during the consolidation pass so ordinary ``gc`` reclaims
it (cascading its centroid embedding and CONSOLIDATED_FROM edges). A
partially-archived cluster keeps its REFLECTION; a REFLECTION with no sources
is never retired by the all-non-ACTIVE rule firing over an empty set.

All assertions read lifecycle state back through raw SQLite (not the public
ORM) where the contract is about the persisted row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import (
    DreamingConfig,
    DreamingGates,
    EdgeCreationConfig,
)
from engrava.domain.enums import (
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
)
from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.thought import ThoughtRecord
from engrava.extensions.dreaming import DreamingExtension
from engrava.infrastructure.sqlite.core import lifecycle as lifecycle_module
from tests._token_support import spy_on

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


# ---------------------------------------------------------------------------
# Fixtures + helpers
# ---------------------------------------------------------------------------


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    """Fresh ``SqliteEngravaCore`` backed by an on-disk SQLite database."""
    db = await aiosqlite.connect(str(tmp_path / "orphan.db"))
    db.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(db=db)
    await s.ensure_schema()
    yield s
    await db.close()


def _obs(tid: str, *, essence: str = "topic", content: str = "content") -> ThoughtRecord:
    """Build a minimal ACTIVE OBSERVATION thought."""
    return ThoughtRecord(
        thought_id=tid,
        thought_type=ThoughtType.OBSERVATION,
        essence=essence,
        content=content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        confirmation_count=5,
        confidence=0.9,
    )


def _reflection_cfg() -> DreamingConfig:
    """Config that creates REFLECTIONs from a 2-member agglomerative cluster."""
    return DreamingConfig(
        enabled=True,
        promote_threshold=0.0,
        max_p1_fraction=1.0,
        # OBS_ONLY, not ALL: a second run_consolidation() call (most of this
        # file's tests call it twice, once to create the REFLECTION and once
        # to sweep it) runs promotion *before* the sweep, in the same pass. A
        # REFLECTION is itself a promotion candidate under ALL, and with
        # promote_threshold=0.0 it clears the bar -- which would raise it to
        # the now-protected P1 priority moments before the sweep inspects it,
        # making every orphan in this file unretireable. These tests are about
        # the orphan sweep, not about promoting REFLECTIONs, so promotion is
        # scoped to OBSERVATIONs only.
        promote_targets="OBS_ONLY",
        gates=DreamingGates(
            min_age_cycles=0,
            allow_zero_confirmation=True,
            max_promoted_per_run=50,
            enable_reflections=True,
            cluster_algorithm="agglomerative",
            min_cluster_size=2,
            cluster_quality_gating_enabled=False,
        ),
        edges=EdgeCreationConfig(
            enabled=True,
            top_k=3,
            min_similarity=0.5,
            edge_weight_factor=0.5,
        ),
    )


async def _seed_reflection(store: SqliteEngravaCore) -> tuple[str, list[str]]:
    """Create two clustered OBSERVATIONs and dream a REFLECTION over them.

    Returns the REFLECTION id and the list of its source ids.
    """
    t1 = await store.create_thought(_obs("o1", essence="python async programming"))
    t2 = await store.create_thought(_obs("o2", essence="asyncio concurrency python"))
    await store.store_embedding(t1.thought_id, [0.9, 0.1, 0.0], model_name="test")
    await store.store_embedding(t2.thought_id, [0.88, 0.12, 0.0], model_name="test")

    ext = DreamingExtension(config=_reflection_cfg())
    result = await ext.run_consolidation(store, current_cycle=1)
    assert result.reflections_created >= 1

    reflections = await store.list_thoughts(thought_type=ThoughtType.REFLECTION)
    rid = reflections[0].thought_id
    sources = await store.consolidated_member_ids(rid)
    assert set(sources) == {t1.thought_id, t2.thought_id}
    return rid, sources


async def _raw_lifecycle(store: SqliteEngravaCore, thought_id: str) -> str | None:
    """Read ``lifecycle_status`` directly from the SQLite row."""
    cursor = await store._db.execute(
        "SELECT lifecycle_status FROM thought WHERE thought_id = ?",
        (thought_id,),
    )
    row = await cursor.fetchone()
    return None if row is None else str(row["lifecycle_status"])


async def _raw_thought_count(store: SqliteEngravaCore, thought_id: str) -> int:
    """Raw COUNT(*) of thought rows with the given id."""
    cursor = await store._db.execute(
        "SELECT COUNT(*) AS n FROM thought WHERE thought_id = ?",
        (thought_id,),
    )
    row = await cursor.fetchone()
    return 0 if row is None else int(row["n"])


async def _raw_embedding_count(store: SqliteEngravaCore, owner_id: str) -> int:
    """Raw COUNT(*) of embedding rows owned by the given thought."""
    cursor = await store._db.execute(
        "SELECT COUNT(*) AS n FROM embedding WHERE owner_id = ?",
        (owner_id,),
    )
    row = await cursor.fetchone()
    return 0 if row is None else int(row["n"])


async def _raw_outgoing_edge_count(store: SqliteEngravaCore, from_id: str) -> int:
    """Raw COUNT(*) of edges leaving the given thought."""
    cursor = await store._db.execute(
        "SELECT COUNT(*) AS n FROM edge WHERE from_thought_id = ?",
        (from_id,),
    )
    row = await cursor.fetchone()
    return 0 if row is None else int(row["n"])


# ---------------------------------------------------------------------------
# Orphan retire (100% sources non-ACTIVE)
# ---------------------------------------------------------------------------


class TestOrphanRetire:
    """A REFLECTION whose every source left ACTIVE is retired ACTIVE -> ARCHIVED."""

    async def test_all_sources_archived_retires_reflection(self, store: SqliteEngravaCore) -> None:
        """All sources ARCHIVED -> REFLECTION transitions to ARCHIVED (raw read-back)."""
        rid, sources = await _seed_reflection(store)
        assert await _raw_lifecycle(store, rid) == "ACTIVE"

        for sid in sources:
            await store.update_thought(sid, lifecycle_status=LifecycleStatus.ARCHIVED)

        ext = DreamingExtension(config=_reflection_cfg())
        result = await ext.run_consolidation(store, current_cycle=2)

        assert result.orphans_retired == 1
        assert await _raw_lifecycle(store, rid) == "ARCHIVED"

    async def test_all_sources_done_retires_reflection(self, store: SqliteEngravaCore) -> None:
        """Sources transitioned ACTIVE->DONE (non-ACTIVE) also orphan the REFLECTION."""
        rid, sources = await _seed_reflection(store)
        for sid in sources:
            await store.update_thought(sid, lifecycle_status=LifecycleStatus.DONE)

        ext = DreamingExtension(config=_reflection_cfg())
        result = await ext.run_consolidation(store, current_cycle=2)

        assert result.orphans_retired == 1
        assert await _raw_lifecycle(store, rid) == "ARCHIVED"

    async def test_retired_reflection_not_recalled(self, store: SqliteEngravaCore) -> None:
        """After retire, the orphan does not surface in search_similar / search_hybrid."""
        rid, sources = await _seed_reflection(store)
        for sid in sources:
            await store.update_thought(sid, lifecycle_status=LifecycleStatus.ARCHIVED)
        ext = DreamingExtension(config=_reflection_cfg())
        await ext.run_consolidation(store, current_cycle=2)

        # Query on the REFLECTION's own topic vector — pre-retire it would rank.
        sim = await store.search_similar([0.9, 0.1, 0.0], top_k=10)
        assert rid not in {tid for tid, _ in sim}

        hybrid = await store.search_hybrid("", [0.9, 0.1, 0.0], top_k=10)
        assert rid not in {tid for tid, _ in hybrid.results}

        only = await store.search_reflections_only("", [0.9, 0.1, 0.0], top_k=10)
        assert rid not in {tid for tid, _ in only.results}

    async def test_dreaming_sourced_zero_edges_is_retired(self, store: SqliteEngravaCore) -> None:
        """A dreaming-created REFLECTION whose edges are all gone is retired.

        Dreaming always sets ``source_type=KnowledgeSource.DREAMING`` on a
        REFLECTION it creates. With zero resolvable ``CONSOLIDATED_FROM``
        edges, that is enough on its own to call it fully orphaned -- the
        store cannot tell "never had an edge" apart from "had one and the
        source was hard-deleted" (see
        ``test_hard_deleted_sources_retires_dreaming_reflection`` below for
        that exact scenario); both are treated the same way for a
        dreaming-created REFLECTION.
        """
        reflection = ThoughtRecord(
            thought_id="orphan-noedge-dreaming",
            thought_type=ThoughtType.REFLECTION,
            essence="REFLECTION [x]",
            content="{}",
            priority=Priority.P2,
            lifecycle_status=LifecycleStatus.ACTIVE,
            created_cycle=0,
            updated_cycle=0,
            source="dreaming:deadbeef",
            source_type=KnowledgeSource.DREAMING,
        )
        await store.create_thought(reflection)

        retired = await store.retire_orphan_reflections()

        assert retired == 1
        assert await _raw_lifecycle(store, "orphan-noedge-dreaming") == "ARCHIVED"

    async def test_hard_deleted_sources_retires_dreaming_reflection(
        self, store: SqliteEngravaCore
    ) -> None:
        """The first hard delete of a source retires the REFLECTION; the sweep has nothing left.

        Deleting a source thought removes its ``CONSOLIDATED_FROM`` edge with it
        (cascade), so a sweep that only looked at live sources would leave a
        REFLECTION like this ``ACTIVE`` forever. A hard delete now retires the
        REFLECTIONs the thought fed in the same unit, so the REFLECTION is
        ``ARCHIVED`` after the first delete, while the second source is still
        live, and the sweep that follows retires nothing.
        """
        rid, sources = await _seed_reflection(store)
        await store.delete_thought(sources[0])
        assert await _raw_lifecycle(store, rid) == "ARCHIVED"
        await store.delete_thought(sources[1])
        # The cascade really did remove both edges -- not a vacuous orphan.
        assert await store.consolidated_source_statuses(rid) == []

        retired = await store.retire_orphan_reflections()

        assert retired == 0
        assert await _raw_lifecycle(store, rid) == "ARCHIVED"

    async def test_legacy_hard_deleted_sources_are_retired_by_the_sweep(
        self, store: SqliteEngravaCore
    ) -> None:
        """A REFLECTION whose sources were hard-deleted before the delete retired it is swept.

        Seeds the state an older release left behind: every source row and every
        ``CONSOLIDATED_FROM`` edge removed with plain SQL, the dreaming-created
        REFLECTION still ``ACTIVE``. A dreaming-sourced REFLECTION with no
        remaining edges is fully orphaned, the same as one whose sources are all
        non-ACTIVE, and the sweep retires it.
        """
        rid, sources = await _seed_reflection(store)
        await store._db.execute("DELETE FROM edge WHERE from_thought_id = ?", (rid,))
        for sid in sources:
            await store._db.execute("DELETE FROM thought WHERE thought_id = ?", (sid,))
        await store._db.commit()
        assert await _raw_lifecycle(store, rid) == "ACTIVE"
        assert await store.consolidated_source_statuses(rid) == []

        retired = await store.retire_orphan_reflections()

        assert retired == 1
        assert await _raw_lifecycle(store, rid) == "ARCHIVED"

    async def test_gc_cascades_retired_orphan(self, store: SqliteEngravaCore) -> None:
        """After retire + gc, the orphan row, its centroid, and edges are all gone."""
        rid, sources = await _seed_reflection(store)
        for sid in sources:
            await store.update_thought(sid, lifecycle_status=LifecycleStatus.ARCHIVED)
        ext = DreamingExtension(config=_reflection_cfg())
        await ext.run_consolidation(store, current_cycle=2)
        assert await _raw_lifecycle(store, rid) == "ARCHIVED"

        # Emulate ordinary gc: delete edges/embeddings/thought for ARCHIVED rows.
        await store._db.execute(
            "DELETE FROM edge WHERE from_thought_id IN "
            "(SELECT thought_id FROM thought WHERE lifecycle_status = 'ARCHIVED') "
            "OR to_thought_id IN "
            "(SELECT thought_id FROM thought WHERE lifecycle_status = 'ARCHIVED')"
        )
        await store._db.execute(
            "DELETE FROM embedding WHERE owner_id IN "
            "(SELECT thought_id FROM thought WHERE lifecycle_status = 'ARCHIVED')"
        )
        await store._db.execute("DELETE FROM thought WHERE lifecycle_status = 'ARCHIVED'")
        await store._db.commit()

        assert await _raw_thought_count(store, rid) == 0
        assert await _raw_embedding_count(store, rid) == 0
        assert await _raw_outgoing_edge_count(store, rid) == 0


# ---------------------------------------------------------------------------
# Partial-archived must NOT retire (guard against over-eager GC)
# ---------------------------------------------------------------------------


class TestPartialArchivedKept:
    """A REFLECTION with any still-ACTIVE source is kept."""

    async def test_one_active_source_keeps_reflection(self, store: SqliteEngravaCore) -> None:
        """Archiving only one of two sources leaves the REFLECTION ACTIVE."""
        rid, sources = await _seed_reflection(store)
        await store.update_thought(sources[0], lifecycle_status=LifecycleStatus.ARCHIVED)
        # sources[1] stays ACTIVE.

        ext = DreamingExtension(config=_reflection_cfg())
        result = await ext.run_consolidation(store, current_cycle=2)

        assert result.orphans_retired == 0
        assert await _raw_lifecycle(store, rid) == "ACTIVE"

    async def test_non_dreaming_zero_source_reflection_not_retired(
        self, store: SqliteEngravaCore
    ) -> None:
        """A non-dreaming REFLECTION with no CONSOLIDATED_FROM edges is never retired.

        Defensive/legacy shape: a REFLECTION built directly (not by dreaming,
        so ``source_type`` is not ``DREAMING``) with zero source edges. The
        deleted-sources rule only fires for a dreaming-created REFLECTION --
        see ``test_dreaming_sourced_zero_edges_is_retired`` above for that
        case -- so this one is left alone, exactly as a zero-edge
        all-non-ACTIVE rule firing over an empty set always has been.
        """
        reflection = ThoughtRecord(
            thought_id="orphan-noedge",
            thought_type=ThoughtType.REFLECTION,
            essence="REFLECTION [x]",
            content="{}",
            priority=Priority.P2,
            lifecycle_status=LifecycleStatus.ACTIVE,
            created_cycle=0,
            updated_cycle=0,
            source="manual",
            source_type=KnowledgeSource.EXPERIENCE,
        )
        await store.create_thought(reflection)

        ext = DreamingExtension(config=_reflection_cfg())
        result = await ext.run_consolidation(store, current_cycle=2)

        assert result.orphans_retired == 0
        assert await _raw_lifecycle(store, "orphan-noedge") == "ACTIVE"

    async def test_extra_active_source_keeps_reflection(self, store: SqliteEngravaCore) -> None:
        """Adding a third still-ACTIVE source edge leaves the REFLECTION ACTIVE."""
        rid, _sources = await _seed_reflection(store)
        # Add a brand-new ACTIVE source edge but leave both originals ACTIVE.
        extra = await store.create_thought(_obs("o3", essence="python async extra"))
        await store.store_embedding(extra.thought_id, [0.87, 0.13, 0.0], model_name="test")
        await store.create_edge(
            EdgeRecord(
                edge_id="e-extra",
                from_thought_id=rid,
                to_thought_id=extra.thought_id,
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=1.0,
                created_cycle=2,
                source=KnowledgeSource.DREAMING,
            )
        )
        ext = DreamingExtension(config=_reflection_cfg())
        result = await ext.run_consolidation(store, current_cycle=3)
        assert result.orphans_retired == 0
        assert await _raw_lifecycle(store, rid) == "ACTIVE"


# ---------------------------------------------------------------------------
# Protection — pinned / protected-priority REFLECTIONs are never retired
# ---------------------------------------------------------------------------


class TestProtectedReflectionKept:
    """A pinned or protected-priority REFLECTION survives the sweep regardless."""

    async def test_pinned_reflection_survives_all_sources_archived(
        self, store: SqliteEngravaCore
    ) -> None:
        """Pinning the REFLECTION keeps it ACTIVE even once every source is archived."""
        rid, sources = await _seed_reflection(store)
        await store.update_thought(rid, pinned=True)
        for sid in sources:
            await store.update_thought(sid, lifecycle_status=LifecycleStatus.ARCHIVED)

        retired = await store.retire_orphan_reflections()

        assert retired == 0
        assert await _raw_lifecycle(store, rid) == "ACTIVE"

    async def test_p1_reflection_survives_all_sources_archived(
        self, store: SqliteEngravaCore
    ) -> None:
        """Raising the REFLECTION to the default protected priority (P1) keeps it ACTIVE."""
        rid, sources = await _seed_reflection(store)
        await store.update_thought(rid, priority=Priority.P1)
        for sid in sources:
            await store.update_thought(sid, lifecycle_status=LifecycleStatus.ARCHIVED)

        retired = await store.retire_orphan_reflections()

        assert retired == 0
        assert await _raw_lifecycle(store, rid) == "ACTIVE"

    async def test_pinned_dreaming_reflection_survives_hard_deleted_sources(
        self, store: SqliteEngravaCore
    ) -> None:
        """Pinning also protects the deleted-sources path, not just the all-archived one."""
        rid, sources = await _seed_reflection(store)
        await store.update_thought(rid, pinned=True)
        for sid in sources:
            await store.delete_thought(sid)

        retired = await store.retire_orphan_reflections()

        assert retired == 0
        assert await _raw_lifecycle(store, rid) == "ACTIVE"


# ---------------------------------------------------------------------------
# Idempotence / determinism
# ---------------------------------------------------------------------------


class TestSweepIdempotence:
    """The orphan sweep retires each orphan once and is a no-op afterwards."""

    async def test_second_pass_is_noop(self, store: SqliteEngravaCore) -> None:
        """Running consolidation twice retires the orphan once, then 0 on re-run."""
        rid, sources = await _seed_reflection(store)
        for sid in sources:
            await store.update_thought(sid, lifecycle_status=LifecycleStatus.ARCHIVED)

        ext = DreamingExtension(config=_reflection_cfg())
        first = await ext.run_consolidation(store, current_cycle=2)
        second = await ext.run_consolidation(store, current_cycle=3)

        assert first.orphans_retired == 1
        assert second.orphans_retired == 0
        assert await _raw_lifecycle(store, rid) == "ARCHIVED"

    async def test_source_statuses_helper_is_deterministic(self, store: SqliteEngravaCore) -> None:
        """``consolidated_source_statuses`` reports each source exactly once."""
        rid, sources = await _seed_reflection(store)
        statuses = await store.consolidated_source_statuses(rid)
        assert sorted(statuses) == ["ACTIVE", "ACTIVE"]

        await store.update_thought(sources[0], lifecycle_status=LifecycleStatus.ARCHIVED)
        statuses_after = await store.consolidated_source_statuses(rid)
        assert sorted(statuses_after) == ["ACTIVE", "ARCHIVED"]


# ---------------------------------------------------------------------------
# Full-coverage sweep — orphans beyond the first page are still retired
# ---------------------------------------------------------------------------


def _reflection_record(rid: str, *, updated_cycle: int) -> ThoughtRecord:
    """Build a minimal ACTIVE REFLECTION at a fixed ``updated_cycle``."""
    return ThoughtRecord(
        thought_id=rid,
        thought_type=ThoughtType.REFLECTION,
        essence=f"REFLECTION [{rid}]",
        content="{}",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=updated_cycle,
        updated_cycle=updated_cycle,
        source=f"dreaming:{rid}",
        source_type=KnowledgeSource.DREAMING,
    )


async def _add_source(
    store: SqliteEngravaCore,
    reflection_id: str,
    source_id: str,
    *,
    lifecycle: LifecycleStatus,
) -> None:
    """Create an OBSERVATION at ``lifecycle`` and a CONSOLIDATED_FROM edge to it."""
    await store.create_thought(_obs(source_id, essence=f"src {source_id}"))
    if lifecycle is not LifecycleStatus.ACTIVE:
        await store.update_thought(source_id, lifecycle_status=lifecycle)
    await store.create_edge(
        EdgeRecord(
            edge_id=f"e-{reflection_id}-{source_id}",
            from_thought_id=reflection_id,
            to_thought_id=source_id,
            edge_type=EdgeType.CONSOLIDATED_FROM,
            weight=1.0,
            created_cycle=0,
            source=KnowledgeSource.DREAMING,
        )
    )


class TestSweepCoversAllActiveReflections:
    """The sweep retires orphans regardless of how many ACTIVE REFLECTIONs exist.

    The sweep pages through ACTIVE REFLECTIONs, which ``list_thoughts`` orders
    by ``updated_cycle DESC``, rather than reading one capped page. The test
    below puts an orphan with a low ``updated_cycle`` (old, untouched) beyond
    the first page and checks that it is still retired.
    """

    async def test_orphan_beyond_first_page_is_retired(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A low-``updated_cycle`` orphan on a later page is still retired.

        Builds two ACTIVE REFLECTIONs with a single-row page size:

        * ``r-fresh`` (``updated_cycle=10``) keeps a still-ACTIVE source -> the
          first page under ``DESC`` ordering -> must stay ACTIVE.
        * ``r-orphan`` (``updated_cycle=1``) has only an ARCHIVED source -> a
          later page -> must transition ACTIVE -> ARCHIVED.

        With ``candidates_limit=1`` and a single-row sweep page, ``r-fresh``
        alone would fill the first page; the sweep continues to the next page
        and retires ``r-orphan``.
        """
        # Force single-row pagination so two REFLECTIONs span two pages. The
        # sweep is store-owned (retire_orphan_reflections), so the page-size
        # constant lives in the lifecycle module.
        monkeypatch.setattr(lifecycle_module, "_ORPHAN_SWEEP_PAGE_SIZE", 1)

        # Most-recently-updated REFLECTION with a live source (first DESC page).
        await store.create_thought(_reflection_record("r-fresh", updated_cycle=10))
        await _add_source(store, "r-fresh", "src-live", lifecycle=LifecycleStatus.ACTIVE)

        # Older REFLECTION whose only source is archived -> a full orphan.
        await store.create_thought(_reflection_record("r-orphan", updated_cycle=1))
        await _add_source(store, "r-orphan", "src-dead", lifecycle=LifecycleStatus.ARCHIVED)

        ext = DreamingExtension(
            config=DreamingConfig(
                enabled=True,
                promote_threshold=0.0,
                max_p1_fraction=1.0,
                promote_targets="ALL",
                candidates_limit=1,
                gates=DreamingGates(
                    min_age_cycles=0,
                    allow_zero_confirmation=True,
                    max_promoted_per_run=50,
                    enable_reflections=True,
                ),
            )
        )
        list_calls = spy_on(store, "list_thoughts")
        result = await ext.run_consolidation(store, current_cycle=11)

        # Raw read-back: the orphan retired, the one with a live source stayed.
        assert result.orphans_retired == 1
        assert await _raw_lifecycle(store, "r-orphan") == "ARCHIVED"
        assert await _raw_lifecycle(store, "r-fresh") == "ACTIVE"

        # The patch reached the sweep: its REFLECTION listing read one-row pages,
        # and read past the first. With the real page size every read starts at
        # offset 0 and asks for 500 rows, so a patch that missed its target
        # turns this red.
        sweep_reads = [
            (kwargs["limit"], kwargs["offset"])
            for _, kwargs in list_calls
            if kwargs.get("thought_type") == ThoughtType.REFLECTION.value
            and kwargs.get("lifecycle_status") == LifecycleStatus.ACTIVE.value
        ]
        assert {limit for limit, _ in sweep_reads} == {1}
        assert any(offset > 0 for _, offset in sweep_reads)
