"""A hard delete retires the REFLECTIONs the deleted thought fed.

Hard-deleting one member of a dreaming cluster used to leave its text in the ACTIVE
REFLECTION that summarises the cluster, ranked first for the deleted text. Every hard
delete (``delete_thought``, the TTL ``delete`` strategy, hygiene garbage collection and
``engrava gc``) now retires each ACTIVE REFLECTION that has a ``CONSOLIDATED_FROM`` edge
to the deleted thought, unless the REFLECTION is pinned or of a protected priority. The
retirement is not erasure: the row keeps the text, and search never returns it.
"""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import KnowledgeSource, Priority, SqliteEngravaCore, ThoughtRecord
from engrava.config import DreamingConfig, DreamingGates
from engrava.extensions.dreaming import DreamingExtension
from tests._delete_reflection_support import (
    DELETE_PATHS,
    World,
    make_world,
    member_thought,
    reflection_thought,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

MARKER = "zx91-passport-number"
TEXTS = [
    "alice drinks green tea every morning in kyoto",
    "alice drinks green tea every morning in kyoto garden",
    "alice drinks green tea every single morning in kyoto",
    f"alice drinks green tea every morning in kyoto {MARKER}",
]


class _DropsPinned(SqliteEngravaCore):
    """A store whose row mapper omits ``pinned``, as an extended store's can."""

    def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
        return super()._row_to_thought(row).model_copy(update={"pinned": False})


class _BagOfWords:
    """Deterministic 16-dimension bag-of-words embedding provider."""

    dimension = 16
    model_name = "bag-of-words-16"

    async def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in text.lower().split():
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


def _dreaming() -> DreamingExtension:
    return DreamingExtension(
        DreamingConfig(
            enabled=True,
            gates=DreamingGates(
                cluster_algorithm="agglomerative",
                enable_reflections=True,
                cluster_quality_gating_enabled=False,
                clustering_min_new_candidates=0,
                min_cluster_size=3,
            ),
        )
    )


async def _store_with(texts: list[str], path: Path) -> SqliteEngravaCore:
    conn = await aiosqlite.connect(str(path))
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn, embedding_provider=_BagOfWords(), auto_embed=True)
    await store.ensure_schema()
    for index, text in enumerate(texts):
        await store.create_thought(member_thought(f"m{index}", content=text, essence=text[:200]))
    return store


async def _reflections(store: SqliteEngravaCore) -> list[tuple[str, str, str, int]]:
    cursor = await store._db.execute(
        "SELECT thought_id, lifecycle_status, content, revision FROM thought "
        "WHERE thought_type = 'REFLECTION' ORDER BY thought_id"
    )
    return [tuple(r) for r in await cursor.fetchall()]  # type: ignore[misc]


class TestTheProbeAsARegression:
    """The four-member cluster with a marker in one member, deleted through the API."""

    async def test_delete_retires_the_reflection_and_the_cluster_can_re_form(
        self, tmp_path: Path
    ) -> None:
        exposed = await _store_with(TEXTS, tmp_path / "exposed.db")
        control = await _store_with(TEXTS[:3], tmp_path / "control.db")
        try:
            assert (
                await _dreaming().run_consolidation(exposed, current_cycle=5)
            ).reflections_created == 1
            assert (
                await _dreaming().run_consolidation(control, current_cycle=5)
            ).reflections_created == 1
            (rid, status, _content, revision) = (await _reflections(exposed))[0]
            control_before = await _reflections(control)
            assert status == "ACTIVE"

            assert await exposed.delete_thought("m3") is True

            retired = (await _reflections(exposed))[0]
            assert retired[:2] == (rid, "ARCHIVED")
            assert retired[3] == revision + 1
            for include_archived in (False, True):
                hits = await exposed.search_hybrid(
                    MARKER, top_k=10, include_archived=include_archived
                )
                assert rid not in {thought_id for thought_id, _ in hits.results}
            stored = await exposed.get_thought(rid)
            assert stored is not None
            assert MARKER in stored.content

            second = await _dreaming().run_consolidation(exposed, current_cycle=6)
            assert second.reflections_created == 1
            assert second.orphans_retired == 0
            rows = await _reflections(exposed)
            fresh = [row for row in rows if row[0] != rid]
            assert len(fresh) == 1
            assert fresh[0][1] == "ACTIVE"
            assert MARKER not in fresh[0][2]
            assert set(await exposed.consolidated_member_ids(fresh[0][0])) == {"m0", "m1", "m2"}

            await _dreaming().run_consolidation(control, current_cycle=6)
            assert await _reflections(control) == control_before
        finally:
            await exposed._db.close()
            await control._db.close()


@pytest.fixture(params=DELETE_PATHS)
async def world(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[World]:
    """The member, a live sibling and one REFLECTION, journaling on, for each hard-delete path."""
    seeded = await make_world(request.param, tmp_path, journal=True)
    yield seeded
    await seeded.close()


class TestWhoIsRetired:
    """Every ACTIVE REFLECTION with an edge to the deleted thought, and only those."""

    async def test_two_reflections_fed_by_the_member_are_both_retired(self, world: World) -> None:
        await world.add_reflection("r2")

        await world.delete()

        assert await world.status(world.target) is None
        assert await world.status("r1") == "ARCHIVED"
        assert await world.status("r2") == "ARCHIVED"

    async def test_a_reflection_in_another_scope_is_retired(self, world: World) -> None:
        await world.add_reflection("r-other", scope="other")

        await world.delete()

        assert await world.status("r-other") == "ARCHIVED"

    async def test_a_reflection_made_through_the_api_is_retired(self, world: World) -> None:
        await world.store.create_thought(
            reflection_thought("r-api", source="api", source_type=KnowledgeSource.EXPERIENCE)
        )
        await world.link("r-api", world.target)
        await world.link("r-api", world.live)

        await world.delete()

        assert await world.status("r-api") == "ARCHIVED"

    async def test_a_reflection_that_does_not_summarise_the_member_is_unchanged(
        self, world: World
    ) -> None:
        await world.add_reflection("r-elsewhere", members=(world.live,))
        before = await world.row("r-elsewhere")

        await world.delete()

        assert before is not None
        after = await world.row("r-elsewhere")
        assert after is not None
        assert tuple(after) == tuple(before)
        assert "r-elsewhere" not in await world.retired_in_the_journal()

    async def test_a_reflection_that_a_trigger_archived_is_skipped(self, world: World) -> None:
        await world.sql(
            "CREATE TRIGGER archive_it BEFORE DELETE ON thought WHEN OLD.thought_id = 'm-gone' "
            "BEGIN UPDATE thought SET lifecycle_status = 'ARCHIVED' WHERE thought_id = 'r1'; END"
        )
        before = await world.row("r1")
        assert before is not None

        await world.delete()

        after = await world.row("r1")
        assert after is not None
        assert after["lifecycle_status"] == "ARCHIVED"
        assert after["revision"] == before["revision"]
        assert await world.status(world.target) is None
        assert "r1" not in await world.retired_in_the_journal()


class TestProtection:
    """A pinned or protected-priority REFLECTION keeps its place, read from the stored row."""

    async def test_pinned_and_p1_reflections_stay_active(self, world: World) -> None:
        await world.add_reflection("r-pin", pinned=True)
        await world.add_reflection("r-p1", priority=Priority.P1)

        await world.delete()

        assert await world.status("r-pin") == "ACTIVE"
        assert await world.status("r-p1") == "ACTIVE"
        assert await world.status("r1") == "ARCHIVED"
        assert await world.retired_in_the_journal() == {"r1"}

    @pytest.mark.parametrize("path", DELETE_PATHS)
    async def test_an_empty_protected_set_retires_a_p1_reflection(
        self, path: str, tmp_path: Path
    ) -> None:
        seeded = await make_world(path, tmp_path, protected_priorities=())
        try:
            await seeded.add_reflection("r-p1", priority=Priority.P1)

            await seeded.delete()

            assert await seeded.status("r-p1") == "ARCHIVED"
        finally:
            await seeded.close()

    async def test_a_pin_set_by_a_trigger_during_the_delete_still_protects(
        self, world: World
    ) -> None:
        await world.sql(
            "CREATE TRIGGER pin_it BEFORE DELETE ON thought WHEN OLD.thought_id = 'm-gone' "
            "BEGIN UPDATE thought SET pinned = 1 WHERE thought_id = 'r1'; END"
        )

        await world.delete()

        assert await world.status("r1") == "ACTIVE"
        assert await world.status(world.target) is None
        assert "r1" not in await world.retired_in_the_journal()

    @pytest.mark.parametrize("path", [p for p in DELETE_PATHS if p != "engrava_gc"])
    async def test_a_store_whose_mapper_drops_pinned_still_honours_a_stored_pin(
        self, path: str, tmp_path: Path
    ) -> None:
        seeded = await make_world(path, tmp_path, journal=True, store_cls=_DropsPinned)
        try:
            await seeded.add_reflection("r-pin", pinned=True)
            row = await seeded.row("r-pin")
            assert row is not None
            assert row["pinned"] == 1

            await seeded.delete()

            assert await seeded.status("r-pin") == "ACTIVE"
            assert await seeded.status("r1") == "ARCHIVED"
            assert await seeded.retired_in_the_journal() == {"r1"}
        finally:
            await seeded.close()
