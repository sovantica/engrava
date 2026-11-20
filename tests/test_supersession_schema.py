"""Schema head 22: the version that keeps older builds away from a ``SUPERSEDES`` edge.

``SUPERSEDES`` is a member of ``EdgeType`` that a build at head 21 does not know.
An edge row stores its type as plain text, so a database written at 21 can already
hold it; what 22 adds is the stamp, which makes a build that does not know the type
refuse the database instead of failing on the first edge it reads. This module covers the stamp and
each place that reads it, each tested on the name it imports the head under:

* a fresh database is created at 22, and a 21 database is migrated to 22 without
  changing a table or a row;
* a build whose head is 21 refuses a 22 database, through the migrator, the CLI
  and the read-only opener (the old build is simulated by patching that module's
  own ``CORE_SCHEMA_HEAD_VERSION``);
* a 21 database under this build is migrated by ``ensure_schema`` and ``engrava
  migrate``, and the CLI and the read-only opener ask for that.
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava import SchemaVersionError, SqliteEngravaCore, open_read_only, open_store
from engrava.cli import main as cli_main
from engrava.cli.main import cli
from engrava.infrastructure.sqlite import engrava_core as core_module
from engrava.infrastructure.sqlite.core import migrator as migrator_module
from tests._supersession_support import AT, START, thought
from tests.test_migration_upgrade_chains import _bootstrap_core_at_version, _seed_legacy_rows

if TYPE_CHECKING:
    from pathlib import Path

#: The head before this schema step, and the head this build has.
OLD_HEAD = 21
HEAD = 22


def _stamp(path: Path, version: int) -> None:
    """Stamp ``path`` with a ``user_version`` without touching anything else."""
    connection = sqlite3.connect(path)
    try:
        connection.execute(f"PRAGMA user_version = {version}")
        connection.commit()
    finally:
        connection.close()


def _stamped(path: Path) -> int:
    connection = sqlite3.connect(path)
    try:
        return int(connection.execute("PRAGMA user_version").fetchone()[0])
    finally:
        connection.close()


async def _head_database(path: Path) -> Path:
    """A database created by this build, holding one supersession."""
    async with open_store(path) as store:
        await store.create_thought(thought("a", valid_from=START))
        await store.supersede_thought("a", thought("b"), at=AT)
    return path


async def _schema_and_rows(db: aiosqlite.Connection) -> tuple[list[tuple[object, ...]], ...]:
    """Every ``sqlite_master`` entry but an index, and every row of the three core tables.

    The 22 step replaces two thought indexes with three, adds three triggers
    that count the changes to ``embedding``, and adds six that keep a re-created row above
    the revision floor; the tests of those changes are in ``test_hot_path_index_migration.py``,
    ``test_embedding_change_counters.py`` and ``test_revision_floor_migration.py``.
    """
    master = await db.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master "
        "WHERE type != 'index' AND name NOT LIKE 'embedding_generation_%' "
        "AND name NOT LIKE '%_revision_floor_%' ORDER BY name"
    )
    contents = [[tuple(row) for row in await master.fetchall()]]
    for table in ("thought", "edge", "embedding"):
        cursor = await db.execute(f"SELECT * FROM {table} ORDER BY 1")  # noqa: S608 -- fixed names
        contents.append([tuple(row) for row in await cursor.fetchall()])
    return tuple(contents)


class TestTheStamp:
    """22 is the head, and moving to it changes no table."""

    async def test_a_fresh_database_is_created_at_22(self, tmp_path: Path) -> None:
        path = tmp_path / "fresh.db"

        async with open_store(path):
            pass

        assert _stamped(path) == HEAD

    async def test_a_21_database_is_migrated_to_22_and_no_table_or_row_changes(self) -> None:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        try:
            await _bootstrap_core_at_version(conn, OLD_HEAD)
            await _seed_legacy_rows(conn)
            before = await _schema_and_rows(conn)
            stamp = await (await conn.execute("PRAGMA user_version")).fetchone()
            assert stamp is not None
            assert stamp[0] == OLD_HEAD

            await SqliteEngravaCore(conn).ensure_schema()

            assert await _schema_and_rows(conn) == before
            stamp = await (await conn.execute("PRAGMA user_version")).fetchone()
            assert stamp is not None
            assert stamp[0] == HEAD
        finally:
            await conn.close()

    async def test_the_head_constants_are_22(self) -> None:
        assert migrator_module.CORE_SCHEMA_HEAD_VERSION == HEAD
        assert core_module.CORE_SCHEMA_HEAD_VERSION == HEAD
        assert cli_main.CORE_SCHEMA_HEAD_VERSION == HEAD


class TestABuildThatPredatesTheEdgeType:
    """A build whose head is 21 refuses a 22 database, wherever it reads the stamp."""

    async def test_the_migrator_refuses_it_and_leaves_the_stamp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = await _head_database(tmp_path / "head.db")
        monkeypatch.setattr(migrator_module, "CORE_SCHEMA_HEAD_VERSION", OLD_HEAD)
        conn = await aiosqlite.connect(path)
        conn.row_factory = aiosqlite.Row
        try:
            with pytest.raises(SchemaVersionError) as caught:
                await SqliteEngravaCore(conn).ensure_schema()
        finally:
            await conn.close()

        assert caught.value.reason == "newer_than_head"
        assert caught.value.current_version == HEAD
        assert _stamped(path) == HEAD

    def test_the_cli_refuses_it_on_stderr_with_a_failing_exit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = asyncio.run(_head_database(tmp_path / "head.db"))
        monkeypatch.setattr(cli_main, "CORE_SCHEMA_HEAD_VERSION", OLD_HEAD)

        result = CliRunner().invoke(cli, ["--db", str(path), "info"])

        assert result.exit_code != 0
        assert f"Database schema is at version {HEAD}, newer than" in result.stderr
        assert f"head version ({OLD_HEAD})" in result.stderr
        assert "upgrade engrava" in result.stderr
        assert _stamped(path) == HEAD

    async def test_the_read_only_opener_refuses_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = await _head_database(tmp_path / "head.db")
        monkeypatch.setattr(core_module, "CORE_SCHEMA_HEAD_VERSION", OLD_HEAD)

        with pytest.raises(SchemaVersionError) as caught:
            async with open_read_only(path):
                pytest.fail("the open must not succeed")

        assert caught.value.reason == "newer_than_head"
        assert caught.value.current_version == HEAD
        assert _stamped(path) == HEAD


class TestThisBuildOnA21Database:
    """The database a 0.7.x build left behind is one step short of head."""

    def test_the_cli_asks_for_a_migration_and_does_not_migrate(self, tmp_path: Path) -> None:
        path = asyncio.run(_head_database(tmp_path / "old.db"))
        _stamp(path, OLD_HEAD)

        result = CliRunner().invoke(cli, ["--db", str(path), "info"])

        assert result.exit_code == 0, result.output
        assert f"schema is at version {OLD_HEAD}, behind" in result.stderr
        assert f"head version ({HEAD})" in result.stderr
        assert "engrava migrate" in result.stderr
        assert _stamped(path) == OLD_HEAD

    def test_engrava_migrate_brings_it_to_22(self, tmp_path: Path) -> None:
        path = asyncio.run(_head_database(tmp_path / "old.db"))
        _stamp(path, OLD_HEAD)

        result = CliRunner().invoke(cli, ["--db", str(path), "migrate"])

        assert result.exit_code == 0, result.output
        assert _stamped(path) == HEAD

    async def test_the_read_only_opener_asks_for_a_read_write_open_first(
        self, tmp_path: Path
    ) -> None:
        path = await _head_database(tmp_path / "old.db")
        _stamp(path, OLD_HEAD)

        with pytest.raises(SchemaVersionError) as caught:
            async with open_read_only(path):
                pytest.fail("the open must not succeed")

        assert caught.value.reason == "behind_head_read_only"
        assert caught.value.current_version == OLD_HEAD
        assert f"v{HEAD}" in str(caught.value)
        assert _stamped(path) == OLD_HEAD
