"""``engrava gc`` keeps a thought a ``BEFORE DELETE`` trigger kept, and both passes report it.

A user trigger may refuse a delete with ``RAISE(IGNORE)``. The library's own delete paths
keep the row, its children and its vectors in that case. These tests pin that the archived
pass of ``engrava gc`` does too, that an edge goes only when one of its endpoints is deleted,
and that ``cleanup_expired()`` and ``gc --expired`` count a refused row separately from a
changed one.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sqlite3
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner, Result

from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    CleanupResult,
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    VerificationStatus,
)
from engrava.cli.main import cli
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from tests._vector_index_support import (
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    MODEL,
    needs_sqlite_vec,
    open_core,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

HAS_VEC = importlib.util.find_spec("sqlite_vec") is not None


def raw_rowids(db_path: Path, table: str) -> list[int]:
    """Read ``table``'s rowids on a plain connection with sqlite-vec loaded.

    No store is opened, so no backend is configured and nothing repairs the
    vector index before it is inspected.
    """
    import sqlite_vec

    conn = sqlite3.connect(db_path)
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return [int(row[0]) for row in conn.execute(f"SELECT rowid FROM {table} ORDER BY rowid")]  # noqa: S608
    finally:
        conn.close()


PAST = "2000-01-01T00:00:00+00:00"
KEPT_BY_TRIGGER = "Kept 1 archived thoughts because a trigger refused the delete."
PROTECTED_LINE = "because they are protected"
CLEANED_UP_TWO_BY_DELETE = "Cleaned up 2 expired thoughts (strategy: delete)."
KEPT_EXPIRED_BY_TRIGGER = "Kept 1 expired thoughts because a trigger refused the delete."


def veto_delete(*thought_ids: str) -> str:
    """A trigger that makes the delete of each named thought a silent no-op."""
    names = ", ".join(f"'{t}'" for t in thought_ids)
    return (
        f"CREATE TRIGGER veto_delete BEFORE DELETE ON thought WHEN OLD.thought_id IN ({names}) "
        "BEGIN SELECT RAISE(IGNORE); END"
    )


def veto_archive(thought_id: str) -> str:
    """A trigger that makes the archive (an update) of one thought a silent no-op."""
    return (
        "CREATE TRIGGER veto_update BEFORE UPDATE ON thought "
        f"WHEN OLD.thought_id = '{thought_id}' BEGIN SELECT RAISE(IGNORE); END"
    )


def run_sql(db_path: Path, *statements: str) -> None:
    """Run raw statements on a second connection and commit them."""
    conn = sqlite3.connect(str(db_path))
    try:
        for statement in statements:
            conn.execute(statement)
        conn.commit()
    finally:
        conn.close()


def query(db_path: Path, sql: str) -> list[tuple[object, ...]]:
    """Read rows through a plain connection."""
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def write_config(tmp_path: Path, db_path: Path, *, strategy: str | None, journal: bool) -> Path:
    """Write the ``engrava.yaml`` the command reads."""
    text = f"database:\n  path: {db_path}\n"
    if journal:
        text += "journal:\n  enabled: true\n"
    if strategy is not None:
        text += f"ttl:\n  strategy: {strategy}\n"
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(text, encoding="utf-8")
    return config_path


async def run_gc(db_path: Path, config_path: Path, *options: str) -> Result:
    """Invoke ``engrava gc`` on its own event loop, in a thread."""
    args = ["--db", str(db_path), "--config", str(config_path), "gc", *options]
    return await asyncio.to_thread(CliRunner().invoke, cli, args)


def action(action_id: str, source: str) -> ActionRecord:
    """A non-terminal action sourced from ``source``."""
    return ActionRecord(
        action_id=action_id,
        source_thought_id=source,
        action_type=ActionType.CLI_OUTPUT,
        intent=f"intent {action_id}",
        status=ActionStatus.PLANNED,
        verification_status=VerificationStatus.PENDING,
    )


def edge(edge_id: str, source: str, target: str) -> EdgeRecord:
    """An ``ASSOCIATED`` edge."""
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=source,
        to_thought_id=target,
        edge_type=EdgeType.ASSOCIATED,
        weight=0.5,
        created_cycle=1,
    )


async def seed_archived(
    db_path: Path, *, journal: bool, kept: tuple[str, ...] = ("t0",)
) -> list[int]:
    """Seed the archived-pass corpus and return the rowids of the kept thoughts' vectors.

    ``t0`` (and any other ``kept`` id) and ``t2`` are ARCHIVED, ``t1`` is ACTIVE. Edges:
    ``t1 -> t0``, ``t0 -> t2`` and, when two thoughts are kept, ``t0 -> t3``. ``t0`` and
    ``t2`` each carry an embedding (and, behind sqlite-vec, a vector) and an action.
    """
    store = await open_core(db_path, journal_enabled=journal)
    try:
        archived = LifecycleStatus.ARCHIVED
        for thought_id in ("t0", "t2", *[k for k in kept if k not in ("t0", "t2")]):
            await store.create_thought(thought(thought_id, lifecycle_status=archived))
        await store.create_thought(thought("t1", lifecycle_status=LifecycleStatus.ACTIVE))
        await store.create_edge(edge("e-t1-t0", "t1", "t0"))
        await store.create_edge(edge("e-t0-t2", "t0", "t2"))
        for other in kept:
            if other != "t0":
                await store.create_edge(edge(f"e-t0-{other}", "t0", other))
        await store.store_embedding("t0", AXIS_X, model_name=MODEL)
        await store.store_embedding("t2", AXIS_Y, model_name=MODEL)
        await store.create_action(action("a-t0", "t0"))
        await store.create_action(action("a-t2", "t2"))
        await store._db.commit()
        cursor = await store._db.execute(
            "SELECT rowid FROM embedding WHERE owner_id = 't0' ORDER BY rowid"
        )
        return [int(r[0]) for r in await cursor.fetchall()]
    finally:
        await store.close()


class TestArchivedPassKeepsWhatATriggerKept:
    """A thought the trigger kept keeps its children; the rest is collected as before."""

    async def test_the_kept_thought_stays_whole_and_the_count_says_why(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "a.db"
        config = write_config(tmp_path, db_path, strategy=None, journal=True)
        kept_rowids = await seed_archived(db_path, journal=True)
        run_sql(db_path, veto_delete("t0"))

        result = await run_gc(db_path, config)

        assert result.exit_code == 0, result.output
        assert query(db_path, "SELECT thought_id FROM thought ORDER BY 1") == [("t0",), ("t1",)]
        # The edge from the surviving thought stays; the edge to the deleted one goes.
        assert query(db_path, "SELECT edge_id FROM edge ORDER BY 1") == [("e-t1-t0",)]
        assert query(db_path, "SELECT owner_id FROM embedding") == [("t0",)]
        assert query(db_path, "SELECT action_id FROM action") == [("a-t0",)]
        deleted = query(
            db_path, "SELECT target_id FROM journal_entry WHERE mutation_type = 'DELETE_THOUGHT'"
        )
        assert deleted == [("t2",)]
        if HAS_VEC:
            assert raw_rowids(db_path, "embedding") == kept_rowids
            assert raw_rowids(db_path, "embedding_vec") == kept_rowids
        assert "Collected 1 archived thoughts." in result.output
        assert KEPT_BY_TRIGGER in result.output
        assert PROTECTED_LINE not in result.output

    async def test_an_edge_between_two_kept_thoughts_stays(self, tmp_path: Path) -> None:
        db_path = tmp_path / "a.db"
        config = write_config(tmp_path, db_path, strategy=None, journal=False)
        await seed_archived(db_path, journal=False, kept=("t0", "t3"))
        run_sql(db_path, veto_delete("t0", "t3"))

        result = await run_gc(db_path, config)

        assert result.exit_code == 0, result.output
        assert "Collected 1 archived thoughts." in result.output
        assert "Kept 2 archived thoughts because a trigger refused the delete." in result.output
        assert query(db_path, "SELECT thought_id FROM thought ORDER BY 1") == [
            ("t0",),
            ("t1",),
            ("t3",),
        ]
        assert query(db_path, "SELECT edge_id FROM edge ORDER BY 1") == [
            ("e-t0-t3",),
            ("e-t1-t0",),
        ]

    async def test_without_a_trigger_the_pass_collects_both(self, tmp_path: Path) -> None:
        db_path = tmp_path / "a.db"
        config = write_config(tmp_path, db_path, strategy=None, journal=True)
        await seed_archived(db_path, journal=True)

        result = await run_gc(db_path, config)

        assert result.exit_code == 0, result.output
        assert result.output == "Collected 2 archived thoughts.\n"
        assert query(db_path, "SELECT thought_id FROM thought") == [("t1",)]
        assert query(db_path, "SELECT edge_id FROM edge") == []
        assert query(db_path, "SELECT owner_id FROM embedding") == []
        assert query(db_path, "SELECT action_id FROM action") == []
        deleted = query(
            db_path,
            "SELECT target_id FROM journal_entry WHERE mutation_type = 'DELETE_THOUGHT' ORDER BY 1",
        )
        assert deleted == [("t0",), ("t2",)]
        if HAS_VEC:
            assert raw_rowids(db_path, "embedding_vec") == []

    async def test_a_protected_thought_and_a_refused_one_are_counted_apart(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "a.db"
        config = write_config(tmp_path, db_path, strategy=None, journal=False)
        await seed_archived(db_path, journal=False)
        run_sql(
            db_path,
            "UPDATE thought SET pinned = 1 WHERE thought_id = 't2'",
            veto_delete("t0"),
        )

        result = await run_gc(db_path, config)

        assert result.exit_code == 0, result.output
        assert result.output == (
            "Collected 0 archived thoughts.\n"
            "Kept 1 archived thoughts because they are protected.\n" + KEPT_BY_TRIGGER + "\n"
        )

    async def test_the_dry_run_does_not_print_a_refused_line(self, tmp_path: Path) -> None:
        db_path = tmp_path / "a.db"
        config = write_config(tmp_path, db_path, strategy=None, journal=False)
        await seed_archived(db_path, journal=False)
        run_sql(db_path, veto_delete("t0"))

        result = await run_gc(db_path, config, "--dry-run")

        assert result.exit_code == 0, result.output
        assert "refused" not in result.output
        assert query(db_path, "SELECT COUNT(*) FROM thought") == [(3,)]


async def seed_expired(db_path: Path, *, strategy: str) -> None:
    """Seed three ACTIVE thoughts whose TTL has passed, under ``strategy``."""
    store = await open_core(db_path, backend="numpy", ttl_strategy=strategy)
    try:
        for thought_id in ("t0", "t1", "t2"):
            await store.create_thought(
                thought(thought_id, lifecycle_status=LifecycleStatus.ACTIVE, expires_at=PAST)
            )
        await store._db.commit()
    finally:
        await store.close()


class TestCleanupExpiredCountsWhatChanged:
    """``cleanup_expired()`` reports rows changed and rows refused apart."""

    @pytest.mark.parametrize(
        ("strategy", "trigger"),
        [("delete", veto_delete("t0")), ("archive", veto_archive("t0"))],
    )
    async def test_a_refused_row_is_vetoed_not_applied(
        self, tmp_path: Path, strategy: str, trigger: str
    ) -> None:
        db_path = tmp_path / "b.db"
        await seed_expired(db_path, strategy=strategy)
        run_sql(db_path, trigger)
        store = await open_core(db_path, backend="numpy", ttl_strategy=strategy)
        try:
            result = await store.cleanup_expired()
        finally:
            await store.close()

        assert result.expired_count == 3
        assert result.applied_count == 2
        assert result.vetoed_count == 1
        status = dict(query(db_path, "SELECT thought_id, lifecycle_status FROM thought"))
        if strategy == "delete":
            assert status == {"t0": "ACTIVE"}
        else:
            assert status == {"t0": "ACTIVE", "t1": "ARCHIVED", "t2": "ARCHIVED"}

    @pytest.mark.parametrize("strategy", ["delete", "archive"])
    async def test_without_a_trigger_every_candidate_is_applied(
        self, tmp_path: Path, strategy: str
    ) -> None:
        db_path = tmp_path / "b.db"
        await seed_expired(db_path, strategy=strategy)
        store = await open_core(db_path, backend="numpy", ttl_strategy=strategy)
        try:
            result = await store.cleanup_expired()
        finally:
            await store.close()

        assert (result.expired_count, result.applied_count, result.vetoed_count) == (3, 3, 0)

    def test_the_new_counts_default_to_zero(self) -> None:
        result = CleanupResult(expired_count=1, strategy_applied="delete", timestamp=PAST)

        assert (result.applied_count, result.vetoed_count) == (0, 0)


def vanish_before_the_unit(
    monkeypatch: pytest.MonkeyPatch, db_path: Path, thought_id: str
) -> list[str]:
    """Delete ``thought_id`` on a second connection after the candidate read, before its write.

    ``cleanup_expired`` reads its candidates, then opens the unit that writes them; the
    hook runs between the two. Returns the list the hook appends to when it fires.
    """
    fired: list[str] = []
    original: Callable[..., object] = SqliteEngravaCore._write_readback_savepoint

    def hooked(self: SqliteEngravaCore, name: str, *, begin: str) -> object:
        if name == "cleanup_expired" and not fired:
            run_sql(db_path, f"DELETE FROM thought WHERE thought_id = '{thought_id}'")  # noqa: S608
            fired.append(thought_id)
        return original(self, name, begin=begin)

    monkeypatch.setattr(SqliteEngravaCore, "_write_readback_savepoint", hooked)
    return fired


class TestAVanishedCandidate:
    """A candidate another connection removed is in neither new count."""

    @pytest.mark.parametrize("strategy", ["delete", "archive"])
    async def test_it_is_counted_as_expired_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strategy: str
    ) -> None:
        db_path = tmp_path / "b.db"
        await seed_expired(db_path, strategy=strategy)
        fired = vanish_before_the_unit(monkeypatch, db_path, "t0")
        store = await open_core(db_path, backend="numpy", ttl_strategy=strategy)
        try:
            result = await store.cleanup_expired()
        finally:
            await store.close()

        assert fired == ["t0"]
        assert result.expired_count == 3
        assert result.applied_count == 2
        assert result.vetoed_count == 0

    async def test_the_command_does_not_report_it_as_cleaned_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_path = tmp_path / "b.db"
        config = write_config(tmp_path, db_path, strategy="delete", journal=False)
        await seed_expired(db_path, strategy="delete")
        fired = vanish_before_the_unit(monkeypatch, db_path, "t0")

        result = await run_gc(db_path, config, "--expired")

        assert fired == ["t0"]
        assert result.exit_code == 0, result.output
        assert result.output.startswith("Cleaned up 2 expired thoughts (strategy: delete).")
        assert "refused" not in result.output


class TestGcExpiredReportsWhatChanged:
    """``gc --expired`` prints the rows changed and, apart, the rows refused."""

    async def test_a_refused_delete_is_reported_apart(self, tmp_path: Path) -> None:
        db_path = tmp_path / "b.db"
        config = write_config(tmp_path, db_path, strategy="delete", journal=False)
        await seed_expired(db_path, strategy="delete")
        run_sql(db_path, veto_delete("t0"))

        result = await run_gc(db_path, config, "--expired")

        assert result.exit_code == 0, result.output
        assert result.output.startswith(CLEANED_UP_TWO_BY_DELETE + "\n")
        assert KEPT_EXPIRED_BY_TRIGGER in result.output
        assert query(db_path, "SELECT thought_id FROM thought") == [("t0",)]

    async def test_a_refused_archive_is_reported_apart(self, tmp_path: Path) -> None:
        db_path = tmp_path / "b.db"
        config = write_config(tmp_path, db_path, strategy="archive", journal=False)
        await seed_expired(db_path, strategy="archive")
        run_sql(db_path, veto_archive("t0"))

        result = await run_gc(db_path, config, "--expired")

        assert result.exit_code == 0, result.output
        assert result.output.startswith("Cleaned up 2 expired thoughts (strategy: archive).\n")
        assert "Kept 1 expired thoughts because a trigger refused the archive." in result.output
        assert query(db_path, "SELECT lifecycle_status FROM thought WHERE thought_id = 't0'") == [
            ("ACTIVE",)
        ]

    async def test_an_archive_pass_that_moved_nothing_still_collects(self, tmp_path: Path) -> None:
        db_path = tmp_path / "b.db"
        config = write_config(tmp_path, db_path, strategy="archive", journal=False)
        store = await open_core(db_path, backend="numpy", ttl_strategy="archive")
        try:
            await store.create_thought(
                thought("t0", lifecycle_status=LifecycleStatus.ACTIVE, expires_at=PAST)
            )
            await store.create_thought(thought("t9", lifecycle_status=LifecycleStatus.ARCHIVED))
            await store._db.commit()
        finally:
            await store.close()
        run_sql(db_path, veto_archive("t0"))

        result = await run_gc(db_path, config, "--expired")

        assert result.exit_code == 0, result.output
        assert result.output.startswith("Cleaned up 0 expired thoughts (strategy: archive).\n")
        assert query(db_path, "SELECT thought_id, lifecycle_status FROM thought") == [
            ("t0", "ACTIVE")
        ]

    async def test_without_a_trigger_the_output_is_unchanged(self, tmp_path: Path) -> None:
        db_path = tmp_path / "b.db"
        config = write_config(tmp_path, db_path, strategy="delete", journal=False)
        await seed_expired(db_path, strategy="delete")

        result = await run_gc(db_path, config, "--expired")

        assert result.exit_code == 0, result.output
        assert result.output == "Cleaned up 3 expired thoughts (strategy: delete).\n"
        assert "refused" not in result.output


async def seed_expired_with_vectors(db_path: Path) -> int:
    """Seed three expired ACTIVE thoughts, each with a vector, journaling on.

    Returns the rowid of ``t0``'s embedding, read by its owner before any run: the same
    rowid addresses its vector in the ``embedding_vec`` index.
    """
    store = await open_core(db_path, journal_enabled=True, ttl_strategy="delete")
    try:
        for thought_id, axis in (("t0", AXIS_X), ("t1", AXIS_Y), ("t2", AXIS_Z)):
            await store.create_thought(
                thought(thought_id, lifecycle_status=LifecycleStatus.ACTIVE, expires_at=PAST)
            )
            await store.store_embedding(thought_id, axis, model_name=MODEL)
        await store._db.commit()
        cursor = await store._db.execute("SELECT rowid FROM embedding WHERE owner_id = 't0'")
        row = await cursor.fetchone()
        assert row is not None
        return int(row[0])
    finally:
        await store.close()


def deleted_thought_ids(db_path: Path) -> list[object]:
    """The ids the journal recorded as deleted, in order."""
    rows = query(
        db_path,
        "SELECT target_id FROM journal_entry WHERE mutation_type = 'DELETE_THOUGHT' ORDER BY 1",
    )
    return [row[0] for row in rows]


@needs_sqlite_vec
class TestAVetoedExpiredThoughtKeepsItsVector:
    """A delete a trigger refused keeps the thought's vector and leaves no journal entry."""

    async def test_gc_expired_keeps_the_vector_and_journals_only_the_deletions(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "v.db"
        config = write_config(tmp_path, db_path, strategy="delete", journal=True)
        vetoed_rowid = await seed_expired_with_vectors(db_path)
        run_sql(db_path, veto_delete("t0"))

        result = await run_gc(db_path, config, "--expired")

        assert result.exit_code == 0, result.output
        assert result.output.startswith(CLEANED_UP_TWO_BY_DELETE + "\n")
        assert KEPT_EXPIRED_BY_TRIGGER in result.output
        assert query(db_path, "SELECT thought_id FROM thought") == [("t0",)]
        assert query(db_path, "SELECT owner_id FROM embedding") == [("t0",)]
        assert raw_rowids(db_path, "embedding_vec") == [vetoed_rowid]
        assert deleted_thought_ids(db_path) == ["t1", "t2"]

    async def test_cleanup_expired_keeps_the_vector_and_journals_only_the_deletions(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "v.db"
        vetoed_rowid = await seed_expired_with_vectors(db_path)
        run_sql(db_path, veto_delete("t0"))
        store = await open_core(db_path, journal_enabled=True, ttl_strategy="delete")
        try:
            result = await store.cleanup_expired()
            # The index's own search, not the store's: the store's search filters expired
            # rows, so it would return nothing for a thought that is still stored.
            assert store._vector_backend is not None
            hits = await store._vector_backend.search(store._db, AXIS_X, top_k=3)
        finally:
            await store.close()

        assert (result.expired_count, result.applied_count, result.vetoed_count) == (3, 2, 1)
        assert hits is not None
        assert [thought_id for thought_id, _ in hits] == ["t0"]
        # Read before any other configured open, which could repair the index.
        assert raw_rowids(db_path, "embedding_vec") == [vetoed_rowid]
        assert deleted_thought_ids(db_path) == ["t1", "t2"]


def test_cleanup_result_public_shape() -> None:
    """The result's fields, their order and the new defaults are public surface."""
    import dataclasses

    from engrava.domain.models.ttl import CleanupResult

    fields = dataclasses.fields(CleanupResult)
    assert [f.name for f in fields] == [
        "expired_count",
        "strategy_applied",
        "timestamp",
        "pinned_kept_count",
        "applied_count",
        "vetoed_count",
    ]
    old_style = CleanupResult(3, "delete", "2026-01-01T00:00:00+00:00")
    assert (old_style.pinned_kept_count, old_style.applied_count, old_style.vetoed_count) == (
        0,
        0,
        0,
    )
