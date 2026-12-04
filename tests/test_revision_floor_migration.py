"""The revision floor's schema objects: six triggers and one ``_metadata`` value.

A row deleted and created again under the same id has to start above every revision a deleted
row held, so ``schema_core.sql`` declares, and the 21 -> 22 step creates, an ``AFTER DELETE``
and an ``AFTER INSERT`` trigger on each of ``thought``, ``edge`` and ``action``, and the
``revision_floor`` value they work on, seeded ``-1`` ("no delete recorded"). This module pins
the objects themselves: that a fresh database and a migrated one have the same ones, that a
partial bootstrap without an ``edge`` or ``action`` table gets the rest, that the migrator's own
checks name them, and that the one ``UPDATE`` an insert trigger runs fires nothing else.

What the triggers do to a store's rows is in ``tests/test_revision_floor.py`` and
``tests/test_revision_floor_restore.py``.
"""

from __future__ import annotations

import re
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.exceptions import CoreMigrationError
from tests.test_migration_upgrade_chains import (
    _bootstrap_core_at_version,
    _norm_sql,
    _seed_legacy_rows,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_TABLES = ("thought", "edge", "action")
_ALL_TRIGGERS = sorted(
    f"{table}_revision_floor_{kind}" for table in _TABLES for kind in ("delete", "insert")
)
_THOUGHT_TRIGGERS = ["thought_revision_floor_delete", "thought_revision_floor_insert"]
_FLOOR_TRIGGERS_SQL = (
    "SELECT name, tbl_name, sql FROM sqlite_master WHERE type = 'trigger' "
    "AND name LIKE '%!_revision!_floor!_%' ESCAPE '!' ORDER BY name"
)


async def _floor_triggers(db: aiosqlite.Connection) -> list[tuple[str, str, str]]:
    """The revision-floor triggers as ``(name, table, normalised SQL)``, in name order."""
    cursor = await db.execute(_FLOOR_TRIGGERS_SQL)
    return [(row[0], row[1], _norm_sql(row[2])) for row in await cursor.fetchall()]


async def _floor(db: aiosqlite.Connection) -> str | None:
    """The stored ``revision_floor`` text, or ``None`` when the key is absent."""
    cursor = await db.execute("SELECT value FROM _metadata WHERE key = 'revision_floor'")
    row = await cursor.fetchone()
    return None if row is None else str(row[0])


async def _user_version(db: aiosqlite.Connection) -> int:
    cursor = await db.execute("PRAGMA user_version")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _memory() -> aiosqlite.Connection:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    return conn


async def _migrated(seed: int) -> AsyncIterator[aiosqlite.Connection]:
    """A database built at ``seed`` and brought to the head by ``ensure_schema``."""
    conn = await _memory()
    try:
        await _bootstrap_core_at_version(conn, seed)
        await SqliteEngravaCore(conn).ensure_schema()
        yield conn
    finally:
        await conn.close()


@pytest.fixture
async def fresh() -> AsyncIterator[aiosqlite.Connection]:
    """A database created at the head by ``schema_core.sql``."""
    conn = await _memory()
    try:
        await SqliteEngravaCore(conn).ensure_schema()
        yield conn
    finally:
        await conn.close()


class TestAFreshDatabase:
    async def test_it_has_the_six_triggers_each_on_its_own_table_and_the_floor_at_minus_one(
        self, fresh: aiosqlite.Connection
    ) -> None:
        triggers = await _floor_triggers(fresh)

        assert await _floor(fresh) == "-1"
        assert [(name, table) for name, table, _ in triggers] == [
            ("action_revision_floor_delete", "action"),
            ("action_revision_floor_insert", "action"),
            ("edge_revision_floor_delete", "edge"),
            ("edge_revision_floor_insert", "edge"),
            ("thought_revision_floor_delete", "thought"),
            ("thought_revision_floor_insert", "thought"),
        ]
        for name, table, sql in triggers:
            if name.endswith("_delete"):
                assert f"AFTER DELETE ON {table} BEGIN" in sql
                # The floor only goes up: it is set only when the removed revision is higher.
                assert "ANDCAST(valueASINTEGER)<OLD.revision" in sql.replace(" ", ""), sql
            else:
                assert f"AFTER INSERT ON {table} WHEN NEW.revision <=" in sql


class TestAMigratedDatabase:
    @pytest.mark.parametrize("seed", [5, 12, 21])
    async def test_it_reaches_22_with_the_six_triggers_and_the_seed(self, seed: int) -> None:
        async for conn in _migrated(seed):
            assert await _user_version(conn) == 22
            assert [name for name, _, _ in await _floor_triggers(conn)] == _ALL_TRIGGERS
            assert await _floor(conn) == "-1"

    @pytest.mark.parametrize("seed", [12, 21])
    async def test_its_triggers_and_seed_are_a_fresh_databases_by_name_and_sql_text(
        self, fresh: aiosqlite.Connection, seed: int
    ) -> None:
        async for migrated in _migrated(seed):
            assert await _floor_triggers(migrated) == await _floor_triggers(fresh)
            assert await _floor(migrated) == await _floor(fresh) == "-1"

    async def test_a_floor_already_there_is_kept_and_no_row_is_touched(self) -> None:
        conn = await _memory()
        try:
            await _bootstrap_core_at_version(conn, 21)
            await _seed_legacy_rows(conn)
            await conn.execute("UPDATE thought SET revision = 4 WHERE thought_id = 't-2'")
            await conn.execute("INSERT INTO _metadata (key, value) VALUES ('revision_floor', '9')")
            await conn.commit()
            before = [
                tuple(row)
                for row in await (
                    await conn.execute("SELECT thought_id, revision FROM thought ORDER BY 1")
                ).fetchall()
            ]

            await SqliteEngravaCore(conn).ensure_schema()

            assert await _floor(conn) == "9"
            after = [
                tuple(row)
                for row in await (
                    await conn.execute("SELECT thought_id, revision FROM thought ORDER BY 1")
                ).fetchall()
            ]
            assert after == before == [("t-1", 0), ("t-2", 4)]
        finally:
            await conn.close()


class TestAThoughtOnlyPartialBootstrap:
    """A step with a table guard is written for a database that holds no ``edge`` or ``action``."""

    async def test_it_reaches_22_with_the_thought_triggers_and_the_seed_and_no_error(self) -> None:
        conn = await _memory()
        try:
            await _bootstrap_core_at_version(conn, 21)
            await _seed_legacy_rows(conn)
            for table in ("edge", "embedding", "action"):
                await conn.execute(f"DROP TABLE {table}")
            await conn.commit()

            await SqliteEngravaCore(conn).ensure_schema()

            assert await _user_version(conn) == 22
            assert [name for name, _, _ in await _floor_triggers(conn)] == _THOUGHT_TRIGGERS
            assert await _floor(conn) == "-1"
        finally:
            await conn.close()


class TestTheMigratorsChecks:
    """The checks the 21 -> 22 step runs before it stamps the version name the new objects."""

    @pytest.mark.parametrize("name", _ALL_TRIGGERS)
    async def test_a_missing_trigger_is_named(self, fresh: aiosqlite.Connection, name: str) -> None:
        await fresh.execute(f"DROP TRIGGER {name}")
        migrator = SqliteEngravaCore(fresh)._migrator

        with pytest.raises(CoreMigrationError, match=f"{name} missing after create"):
            await migrator._require_revision_floor(22)

    async def test_a_missing_floor_is_named(self, fresh: aiosqlite.Connection) -> None:
        await fresh.execute("DELETE FROM _metadata WHERE key = 'revision_floor'")
        migrator = SqliteEngravaCore(fresh)._migrator

        with pytest.raises(CoreMigrationError, match="holds no revision_floor value"):
            await migrator._require_revision_floor(22)

    async def test_a_table_that_is_absent_is_owed_no_trigger(
        self, fresh: aiosqlite.Connection
    ) -> None:
        await fresh.execute("DROP TABLE edge")
        await fresh.execute("DROP TABLE action")

        await SqliteEngravaCore(fresh)._migrator._require_revision_floor(22)

        assert [name for name, _, _ in await _floor_triggers(fresh)] == _THOUGHT_TRIGGERS

    async def test_the_checks_are_skipped_without_a_metadata_table(
        self, fresh: aiosqlite.Connection
    ) -> None:
        await fresh.execute("DROP TABLE _metadata")
        migrator = SqliteEngravaCore(fresh)._migrator

        await migrator._add_revision_floor()
        await migrator._require_revision_floor(22)


def _update_in(trigger_sql: str) -> str:
    """The one ``UPDATE`` statement in a trigger's stored text, with its row reference bound."""
    body = trigger_sql.split(" BEGIN ", 1)[1].rsplit(" END", 1)[0]
    return body.strip().rstrip(";").replace("NEW.", "")


class TestTheInsertTriggersUpdateFiresNothingElse:
    """No other trigger runs on the ``UPDATE`` of ``revision`` that an insert trigger makes."""

    @pytest.mark.parametrize(
        ("table", "key"), [("thought", "thought_id"), ("edge", "edge_id"), ("action", "action_id")]
    )
    async def test_it_sets_revision_alone_and_no_trigger_is_attached_to_that(
        self, fresh: aiosqlite.Connection, table: str, key: str
    ) -> None:
        cursor = await fresh.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = ?",
            (f"{table}_revision_floor_insert",),
        )
        sql = " ".join(str((await cursor.fetchone())[0]).split())
        update = _update_in(sql)

        # One assignment, to ``revision``, from the floor, and the row found by its key alone.
        shape = re.sub(r"\(SELECT .*\)", "(...)", update)
        assert shape == f"UPDATE {table} SET revision = (...) WHERE {key} = {key}"  # noqa: S608 -- fixed names
        bound = update.replace(f"WHERE {key} = {key}", f"WHERE {key} = 0")
        plan = await (await fresh.execute(f"EXPLAIN {bound}")).fetchall()
        assert "Program" not in {row[1] for row in plan}

    async def test_the_control_an_update_of_the_full_text_columns_does_run_a_trigger(
        self, fresh: aiosqlite.Connection
    ) -> None:
        plan = await (
            await fresh.execute("EXPLAIN UPDATE thought SET content = 'x' WHERE thought_id = 'x'")
        ).fetchall()

        assert "Program" in {row[1] for row in plan}

    async def test_a_row_the_trigger_moves_keeps_its_full_text_entry_stamps_and_journal(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "isolation.db"
        conn = await aiosqlite.connect(path)
        conn.row_factory = aiosqlite.Row
        try:
            await SqliteEngravaCore(conn, journal_enabled=True).ensure_schema()
            await conn.commit()
        finally:
            await conn.close()
        raw = sqlite3.connect(path)
        try:
            insert = (
                "INSERT INTO thought (thought_id, thought_type, essence, content, priority, "
                "updated_at, updated_cycle, revision) "
                "VALUES (?, 'OBSERVATION', ?, ?, 'P2', '2026-01-02T03:04:05+00:00', 7, ?)"
            )
            raw.execute(insert, ("old", "old essence", "old content", 3))
            raw.execute("DELETE FROM thought WHERE thought_id = 'old'")
            raw.execute(insert, ("new", "marmot essence", "marmot content", 0))
            raw.commit()

            row = raw.execute(
                "SELECT revision, updated_at, updated_cycle FROM thought WHERE thought_id = 'new'"
            ).fetchone()
            matches = raw.execute(
                "SELECT rowid FROM thought_fts WHERE thought_fts MATCH 'marmot'"
            ).fetchall()
            raw.execute("INSERT INTO thought_fts(thought_fts, rank) VALUES ('integrity-check', 1)")
            thought_rowid = raw.execute(
                "SELECT rowid FROM thought WHERE thought_id = 'new'"
            ).fetchone()[0]
            docsize = raw.execute("SELECT COUNT(*) FROM thought_fts_docsize").fetchone()[0]
            journal = raw.execute("SELECT COUNT(*) FROM journal_entry").fetchone()[0]
        finally:
            raw.close()

        assert row == (4, "2026-01-02T03:04:05+00:00", 7)
        assert matches == [(thought_rowid,)]
        assert docsize == 1
        assert journal == 0
