"""The retirement a hard delete makes is journaled, atomic with the delete, and can veto it.

Covers every hard-delete path with the same fixtures (see ``_delete_reflection_support``):
the journal entry and the revision of the retirement, a trigger that vetoes the delete or
the retirement, a failing journal append, a ``suspend_auto_commit`` window, and the orphan
sweep, which stays separate from the retirement.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

import pytest

from engrava import LifecycleStatus, Priority, StaleDataError
from engrava.infrastructure.sqlite.journal_writer import JournalWriter
from tests._delete_reflection_support import (
    DELETE_PATHS,
    REPORTED_WHEN_DELETED,
    REPORTED_WHEN_KEPT,
    World,
    make_world,
    member_thought,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

#: A trigger that keeps the member: its own ``DELETE`` matches no row.
VETO_MEMBER = (
    "CREATE TRIGGER veto_member BEFORE DELETE ON thought WHEN OLD.thought_id = 'm-gone' "
    "BEGIN SELECT RAISE(IGNORE); END"
)
#: A trigger that refuses the flip of the REFLECTION.
VETO_FLIP = (
    "CREATE TRIGGER veto_flip BEFORE UPDATE ON thought WHEN OLD.thought_id = 'r1' "
    "BEGIN SELECT RAISE(IGNORE); END"
)


class _BoomError(Exception):
    """Raised by a test to fail a write unit."""


@pytest.fixture(params=DELETE_PATHS)
async def world(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[World]:
    """The member, a live sibling and one REFLECTION, journaling on, for each path."""
    seeded = await make_world(request.param, tmp_path, journal=True)
    yield seeded
    await seeded.close()


async def _unchanged(world: World, before_member: object, before_reflection: object) -> None:
    """The member and the REFLECTION are as they were, and nothing is left half-written."""
    member = await world.row(world.target)
    reflection = await world.row("r1")
    assert member is not None
    assert reflection is not None
    assert tuple(member) == tuple(before_member)  # type: ignore[call-overload]
    assert tuple(reflection) == tuple(before_reflection)  # type: ignore[call-overload]
    assert world.store._db.in_transaction is False
    cursor = await world.store._db.execute(
        "SELECT COUNT(*) FROM edge WHERE to_thought_id = ?", (world.target,)
    )
    assert (await cursor.fetchone())[0] == 1


class TestJournalAndRevision:
    """One ``UPDATE_THOUGHT`` entry for the retirement, a revision bump, the delete's own entry."""

    async def test_a_delete_journals_and_stamps_the_retirement(self, world: World) -> None:
        before = await world.row("r1")
        assert before is not None

        assert await world.delete() == REPORTED_WHEN_DELETED[world.path]

        after = await world.row("r1")
        assert after is not None
        assert after["lifecycle_status"] == "ARCHIVED"
        assert after["revision"] == before["revision"] + 1
        entries = await world.journal()
        updates = [delta for kind, target, delta in entries if kind == "UPDATE_THOUGHT"]
        assert [target for kind, target, _ in entries if kind == "UPDATE_THOUGHT"] == ["r1"]
        stored = await world.store._read_back_thought("r1")
        assert updates[0]["after"] == stored.model_dump(mode="json")
        assert updates[0]["before"]["lifecycle_status"] == "ACTIVE"  # type: ignore[index]
        assert [t for kind, t, _ in entries if kind == "DELETE_THOUGHT"] == [world.target]
        assert (await world.store.verify_journal()).valid is True

    async def test_a_delete_of_an_id_that_never_existed_retires_nothing(
        self, tmp_path: Path
    ) -> None:
        seeded = await make_world("delete_thought", tmp_path, journal=True)
        try:
            await seeded.store._db.execute("PRAGMA foreign_keys = OFF")
            await seeded.sql(
                "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type, weight, "
                "created_cycle) VALUES ('e-ghost', 'r1', 'ghost', 'CONSOLIDATED_FROM', 1.0, 0)"
            )

            assert await seeded.store.delete_thought("ghost") is False

            assert await seeded.status("r1") == "ACTIVE"
            assert await seeded.journal() == []
        finally:
            await seeded.close()


class TestVetoesAndOrder:
    """A trigger can keep the delete, observe its order, or refuse the retirement."""

    async def test_a_trigger_that_keeps_the_member_leaves_no_retirement(self, world: World) -> None:
        await world.sql(VETO_MEMBER)
        before = await world.row("r1")
        assert before is not None

        await world.delete()

        reflection = await world.row("r1")
        assert reflection is not None
        assert reflection["lifecycle_status"] == "ACTIVE"
        assert reflection["revision"] == before["revision"]
        assert await world.row(world.target) is not None
        assert [target for _, target, _ in await world.journal() if target == "r1"] == []
        if world.path != "engrava_gc":
            assert await world.journal() == []

    async def test_the_retirement_runs_after_the_parent_delete(self, world: World) -> None:
        await world.sql("CREATE TABLE audit (status TEXT)")
        await world.sql(
            "CREATE TRIGGER audit_it BEFORE DELETE ON thought WHEN OLD.thought_id = 'm-gone' "
            "BEGIN INSERT INTO audit SELECT lifecycle_status FROM thought "
            "WHERE thought_id = 'r1'; END"
        )

        await world.delete()

        cursor = await world.store._db.execute("SELECT status FROM audit")
        assert [row[0] for row in await cursor.fetchall()] == ["ACTIVE"]
        assert await world.status("r1") == "ARCHIVED"

    async def test_a_refused_retirement_vetoes_the_delete(self, world: World) -> None:
        await world.sql(VETO_FLIP)
        before_member, before_reflection = await world.row(world.target), await world.row("r1")
        assert before_member is not None
        assert before_reflection is not None

        assert await world.delete() == REPORTED_WHEN_KEPT[world.path]

        await _unchanged(world, before_member, before_reflection)
        assert await world.journal() == []

    async def test_the_journal_records_what_a_trigger_did_to_the_row(self, world: World) -> None:
        await world.sql(
            "CREATE TRIGGER touch_it AFTER UPDATE ON thought "
            "WHEN NEW.thought_id = 'r1' AND NEW.lifecycle_status = 'ARCHIVED' "
            "BEGIN UPDATE thought SET essence = 'changed by a trigger' WHERE thought_id = 'r1'; END"
        )

        await world.delete()

        stored = await world.store._read_back_thought("r1")
        assert stored.essence == "changed by a trigger"
        (entry,) = [d for kind, t, d in await world.journal() if kind == "UPDATE_THOUGHT"]
        assert entry["after"]["essence"] == "changed by a trigger"  # type: ignore[index]

    async def test_a_stale_token_retires_nothing(self, tmp_path: Path) -> None:
        seeded = await make_world("delete_thought", tmp_path, journal=True)
        try:
            versioned = await seeded.store.get_thought_versioned(seeded.target)
            assert versioned is not None
            await seeded.store.update_thought(seeded.target, essence="moved on")
            before_member, before_reflection = (
                await seeded.row(seeded.target),
                await seeded.row("r1"),
            )
            journal_before = await seeded.journal()

            with pytest.raises(StaleDataError):
                await seeded.store.delete_thought(seeded.target, expected_revision=versioned.token)

            assert before_member is not None
            assert before_reflection is not None
            await _unchanged(seeded, before_member, before_reflection)
            assert await seeded.journal() == journal_before
        finally:
            await seeded.close()


def _read(db_path: Path, sql: str) -> list[tuple[object, ...]]:
    """Read through a connection of its own: only what has been committed is visible."""
    outside = sqlite3.connect(db_path, timeout=1)
    try:
        return outside.execute(sql).fetchall()
    finally:
        outside.close()


class TestFailureAndWindows:
    """A failed or windowed write unit takes the delete and the retirement together."""

    async def test_a_failing_journal_append_for_the_retirement_undoes_the_delete(
        self, world: World, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_append = JournalWriter.append

        async def failing_append(
            self: JournalWriter, mutation_type: str, target_id: str | None, delta: dict[str, object]
        ) -> object:
            if mutation_type == "UPDATE_THOUGHT":
                raise _BoomError
            return await real_append(self, mutation_type, target_id, delta)

        monkeypatch.setattr(JournalWriter, "append", failing_append)
        before_member, before_reflection = await world.row(world.target), await world.row("r1")
        assert before_member is not None
        assert before_reflection is not None

        if world.path == "engrava_gc":
            assert await world.delete() == 1
        else:
            with pytest.raises(_BoomError):
                await world.delete()

        await _unchanged(world, before_member, before_reflection)
        assert await world.journal() == []
        # The store goes on as after any failed write unit.
        await world.store.create_thought(member_thought("after-failure"))
        assert await world.status("after-failure") == "ACTIVE"

    @pytest.mark.parametrize("path", DELETE_PATHS)
    async def test_inside_a_suspended_window_the_delete_and_the_retirement_stay_pending(
        self, path: str, tmp_path: Path
    ) -> None:
        if path == "engrava_gc":
            pytest.skip("the command runs on a connection of its own")
        seeded = await make_world(path, tmp_path, journal=True)
        try:
            async with seeded.store.suspend_auto_commit():
                await seeded.store.create_thought(member_thought("pending"))
                await seeded.delete()
                assert await seeded.status("r1") == "ARCHIVED"
                assert await seeded.row(seeded.target) is None
                committed = "SELECT lifecycle_status FROM thought WHERE thought_id = 'r1'"
                assert _read(seeded.db_path, committed) == [("ACTIVE",)]
            assert _read(seeded.db_path, committed) == [("ARCHIVED",)]
            assert _read(seeded.db_path, "SELECT 1 FROM thought WHERE thought_id = 'pending'")
            assert not _read(seeded.db_path, "SELECT 1 FROM thought WHERE thought_id = 'm-gone'")
        finally:
            await seeded.close()

    @pytest.mark.parametrize("path", DELETE_PATHS)
    async def test_an_exception_that_escapes_the_window_rolls_both_back(
        self, path: str, tmp_path: Path
    ) -> None:
        if path == "engrava_gc":
            pytest.skip("the command runs on a connection of its own")
        seeded = await make_world(path, tmp_path, journal=True)
        try:
            before_member, before_reflection = (
                await seeded.row(seeded.target),
                await seeded.row("r1"),
            )
            assert before_member is not None
            assert before_reflection is not None

            async def failing_window() -> None:
                async with seeded.store.suspend_auto_commit():
                    await seeded.store.create_thought(member_thought("pending"))
                    await seeded.delete()
                    assert await seeded.status("r1") == "ARCHIVED"
                    raise _BoomError

            with pytest.raises(_BoomError):
                await failing_window()

            await _unchanged(seeded, before_member, before_reflection)
            assert await seeded.status("pending") is None
            assert await seeded.journal() == []
        finally:
            await seeded.close()


class TestTheSweepIsSeparate:
    """Hygiene's orphan sweep retires on its own account, whether or not a delete follows."""

    async def test_the_sweep_retires_a_reflection_whose_only_source_a_trigger_kept(
        self, tmp_path: Path
    ) -> None:
        seeded = await make_world("hygiene_gc", tmp_path, journal=True)
        try:
            await seeded.add_reflection("r-only", members=(seeded.target,))
            await seeded.sql(VETO_MEMBER)

            result = await seeded.store.run_hygiene(current_cycle=1000)

            assert result.gc_count == 0
            assert _read(seeded.db_path, "SELECT 1 FROM thought WHERE thought_id = 'm-gone'")
            states = dict(_read(seeded.db_path, "SELECT thought_id, lifecycle_status FROM thought"))
            assert states["r-only"] == "ARCHIVED"
            assert states["r1"] == "ACTIVE"
        finally:
            await seeded.close()


class TestEngravaGc:
    """What is particular to the command: a bulk delete by filter, on a connection of its own."""

    async def test_a_refused_retirement_names_the_reflection_and_deletes_nothing(
        self, tmp_path: Path
    ) -> None:
        seeded = await make_world("engrava_gc", tmp_path, journal=True)
        try:
            await seeded.sql(VETO_FLIP)

            result = await seeded.run_gc()

            assert result.exit_code == 1
            assert "r1" in result.output
            assert await seeded.status(seeded.target) == "ARCHIVED"
            assert await seeded.status("r1") == "ACTIVE"
            assert await seeded.journal() == []
            cursor = await seeded.store._db.execute("SELECT COUNT(*) FROM edge")
            assert (await cursor.fetchone())[0] == 2
        finally:
            await seeded.close()

    async def test_only_a_reflection_fed_by_a_row_that_is_gone_is_retired(
        self, tmp_path: Path
    ) -> None:
        seeded = await make_world("engrava_gc", tmp_path, journal=True)
        try:
            await seeded.store.create_thought(
                member_thought("m-kept", lifecycle_status=LifecycleStatus.ARCHIVED)
            )
            await seeded.add_reflection("r-kept", members=("m-kept", seeded.live))
            await seeded.sql(
                "CREATE TRIGGER keep_one BEFORE DELETE ON thought WHEN OLD.thought_id = 'm-kept' "
                "BEGIN SELECT RAISE(IGNORE); END"
            )

            await seeded.run_gc()

            assert await seeded.status(seeded.target) is None
            assert await seeded.status("m-kept") == "ARCHIVED"
            assert await seeded.status("r1") == "ARCHIVED"
            assert await seeded.status("r-kept") == "ACTIVE"
        finally:
            await seeded.close()

    async def test_include_pinned_still_leaves_a_protected_reflection_active(
        self, tmp_path: Path
    ) -> None:
        seeded = await make_world("engrava_gc", tmp_path, journal=True)
        try:
            await seeded.store.create_thought(
                member_thought("m-pinned", lifecycle_status=LifecycleStatus.ARCHIVED, pinned=True)
            )
            for reflection_id, extra in (
                ("r-plain", {}),
                ("r-pin", {"pinned": True}),
                ("r-p1", {"priority": Priority.P1}),
            ):
                await seeded.add_reflection(
                    reflection_id, members=("m-pinned", seeded.live), **extra
                )

            assert (await seeded.run_gc()).exit_code == 0
            assert await seeded.status("m-pinned") == "ARCHIVED"
            assert await seeded.status("r-plain") == "ACTIVE"

            assert (await seeded.run_gc("--include-pinned")).exit_code == 0
            assert await seeded.status("m-pinned") is None
            assert await seeded.status("r-plain") == "ARCHIVED"
            assert await seeded.status("r-pin") == "ACTIVE"
            assert await seeded.status("r-p1") == "ACTIVE"
        finally:
            await seeded.close()

    async def test_gc_expired_with_the_delete_strategy_retires_too(self, tmp_path: Path) -> None:
        seeded = await make_world("ttl_delete", tmp_path, journal=True)
        try:
            seeded.use_the_delete_strategy()

            result = await seeded.run_gc("--expired")

            assert result.exit_code == 0
            assert "strategy: delete" in result.output
            assert await seeded.status(seeded.target) is None
            # The archived-row pass that follows collects what the first pass retired.
            events = [(kind, target) for kind, target, _ in await seeded.journal()]
            assert events == [
                ("UPDATE_THOUGHT", "r1"),
                ("DELETE_THOUGHT", seeded.target),
                ("DELETE_THOUGHT", "r1"),
            ]
        finally:
            await seeded.close()

    @pytest.mark.parametrize(
        ("configured", "retired", "kept"),
        [(("P3",), {"r-p1"}, {"r1"}), ((), {"r1", "r-p1"}, set())],
        ids=["p3-protected", "nothing-protected"],
    )
    async def test_gc_expired_reads_the_configured_protection(
        self,
        tmp_path: Path,
        configured: tuple[str, ...],
        retired: set[str],
        kept: set[str],
    ) -> None:
        seeded = await make_world(
            "ttl_delete", tmp_path, journal=True, protected_priorities=configured
        )
        try:
            seeded.use_the_delete_strategy()
            await seeded.add_reflection("r-p1", priority=Priority.P1)

            assert (await seeded.run_gc("--expired")).exit_code == 0

            assert await seeded.status(seeded.target) is None
            journaled = {t for kind, t, _ in await seeded.journal() if kind == "UPDATE_THOUGHT"}
            assert journaled == retired
            for reflection_id in kept:
                assert await seeded.status(reflection_id) == "ACTIVE"
        finally:
            await seeded.close()

    async def test_a_refused_retirement_in_the_ttl_pass_keeps_that_thought_only(
        self, tmp_path: Path
    ) -> None:
        seeded = await make_world("ttl_delete", tmp_path, journal=True)
        try:
            seeded.use_the_delete_strategy()
            await seeded.sql(VETO_FLIP)

            result = await seeded.run_gc("--expired")

            assert result.exit_code == 0
            # The rolled-back candidate is refused, not cleaned up: it is counted as kept.
            assert "Cleaned up 0 expired thoughts (strategy: delete)." in result.output
            assert "Kept 1 expired thoughts because a trigger refused the delete." in result.output
            assert await seeded.status(seeded.target) == "ACTIVE"
            assert await seeded.status("r1") == "ACTIVE"
            assert await seeded.journal() == []
        finally:
            await seeded.close()

    async def test_a_refusal_in_the_archived_pass_leaves_the_ttl_pass_committed(
        self, tmp_path: Path
    ) -> None:
        seeded = await make_world("ttl_delete", tmp_path, journal=True)
        try:
            seeded.use_the_delete_strategy()
            await seeded.store.create_thought(
                member_thought("m-arch", lifecycle_status=LifecycleStatus.ARCHIVED)
            )
            await seeded.add_reflection("r-arch", members=("m-arch", seeded.live))
            await seeded.sql(
                "CREATE TRIGGER veto_arch BEFORE UPDATE ON thought WHEN OLD.thought_id = 'r-arch' "
                "BEGIN SELECT RAISE(IGNORE); END"
            )

            result = await seeded.run_gc("--expired")

            assert result.exit_code == 1
            assert "r-arch" in result.output
            # The TTL pass committed before the archived pass was refused.
            assert await seeded.status(seeded.target) is None
            assert await seeded.status("r1") == "ARCHIVED"
            # The archived pass rolled back: nothing it would have collected is gone.
            assert await seeded.status("m-arch") == "ARCHIVED"
            assert await seeded.status("r-arch") == "ACTIVE"
        finally:
            await seeded.close()
