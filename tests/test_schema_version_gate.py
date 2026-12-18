"""The CLI schema-version gate.

A plain connection never learns whether the database it is about to act on is
even at the version it understands. The gate checks the database's stamped
``user_version`` before a command acts on it, and classifies the command as
destructive or read:

* a **destructive** command (``gc``, ``restore``) refuses outright on any
  schema that is not exactly head — below head because deleting through an
  engine that does not understand the schema it is deleting from is how a
  vector outlives its thought (see ``test_referential_integrity.py``'s
  ``TestDeletionOnAPreCascadeSchema`` and ``test_sqlite_vec.py``'s
  ``TestVectorOwnershipIsTheThoughtNotTheEmbeddingRow``), and above head
  because this build cannot understand it either;
* a **read** command (``info``, ``verify``, ``export``, ``snapshot``,
  ``recall`` without ``--config``, and a ``query`` that parses as
  ``FIND``/``COUNT``/``SELECT``) warns on stderr and proceeds on a behind
  schema, but still refuses above head. ``recall`` run through ``--config``
  refuses a behind schema too: a configured recall requires the current core
  schema and checks for pending extension migrations before it opens the
  store for search, and never migrates;
* ``remember`` and ``link`` refuse a pre-existing database that is not at
  head, and create one that is absent or zero-byte at head;
* ``query`` classifies the *parsed* command, not the CLI command name — an
  ``EXTENSION`` command can write, so it is refused on a behind schema like
  any other destructive operation (there is no read-only accessor for
  it to run under).

``gc``'s own behind-schema refusal is covered directly in
``test_deletion_blast_radius.py`` (alongside the blast-radius corpus it
otherwise shares), so this module does not repeat it; it covers gc's
above-head refusal and the rest of the gate.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava import LifecycleStatus, Priority, SqliteEngravaCore, ThoughtRecord, ThoughtType
from engrava.cli import memory_commands
from engrava.cli.main import (
    _ahead_schema_refusal,
    _behind_schema_refusal,
    _behind_schema_warning,
    cli,
)
from engrava.cli.store_resolution import ResolvedStore
from engrava.config import load_config
from engrava.domain.protocols.hooks import MindQLExtension
from engrava.infrastructure.sqlite import engrava_core
from engrava.infrastructure.sqlite.engrava_core import CORE_SCHEMA_HEAD_VERSION
from engrava.infrastructure.sqlite.extension_migrations import (
    _SQL_ENSURE_HISTORY_TABLE,
    _SQL_ENSURE_VERSIONS_TABLE,
    _SQL_INSERT_HISTORY,
    _SQL_UPSERT_VERSION,
    ExtensionMigrationRunner,
    _checksum,
)
from tests._recall_note_text import N1_LINE
from tests.test_migration_upgrade_chains import _bootstrap_core_at_version

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from engrava import EngravaConfig
    from engrava.domain.manifest import ExtensionManifest
    from engrava.infrastructure.sqlite.extension_migrations import MigrationStatus

#: The schema version the "behind" fixture is stamped at — well below head,
#: and (per test_deletion_blast_radius.py's own fixture) genuinely
#: pre-cascade, so it is representative of a real behind schema rather than
#: an arbitrary "not head" number.
_BEHIND_VERSION = 11

_AHEAD_VERSION = CORE_SCHEMA_HEAD_VERSION + 1


def _make_thought(tid: str = "t-1") -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=tid,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence-{tid}",
        content=f"content-{tid}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=1,
        updated_cycle=1,
        source="test",
    )


def _behind_db(tmp_path: Path, name: str = "behind.db") -> Path:
    """A real pre-cascade (core-11) single-file database with one thought."""
    db_path = tmp_path / name

    async def _setup() -> None:
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        await _bootstrap_core_at_version(conn, _BEHIND_VERSION)
        await conn.execute(
            "INSERT INTO thought (thought_id, thought_type, essence, content, "
            "priority, lifecycle_status) VALUES ('t-1', 'OBSERVATION', 'e', 'c', 'P2', 'ACTIVE')"
        )
        await conn.commit()
        await conn.close()

    asyncio.run(_setup())
    return db_path


def _head_db(tmp_path: Path, name: str = "head.db") -> Path:
    """A real head-schema single-file database with one thought."""
    db_path = tmp_path / name

    async def _setup() -> None:
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn, embedding_provider=None, auto_embed=False)
        store._owns_connection = True
        await store.ensure_schema()
        await store.create_thought(_make_thought())
        await store.close()

    asyncio.run(_setup())
    return db_path


def _ahead_db(tmp_path: Path, name: str = "ahead.db") -> Path:
    """A real head-schema database subsequently stamped above this build's head."""
    db_path = _head_db(tmp_path, name=name)

    async def _bump() -> None:
        conn = await aiosqlite.connect(str(db_path))
        await conn.execute(f"PRAGMA user_version = {_AHEAD_VERSION}")
        await conn.commit()
        await conn.close()

    asyncio.run(_bump())
    return db_path


async def _stamped_version(db_path: Path) -> int:
    conn = await aiosqlite.connect(str(db_path))
    try:
        cursor = await conn.execute("PRAGMA user_version")
        row = await cursor.fetchone()
        return int(row[0]) if row else 0
    finally:
        await conn.close()


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


# ---------------------------------------------------------------------------
# Read-classified commands: warn and attempt on behind, refuse on ahead
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command_args", [["info"], ["verify"], ["export"]])
def test_read_command_warns_and_attempts_on_a_behind_schema(
    runner: CliRunner, tmp_path: Path, command_args: list[str]
) -> None:
    db_path = _behind_db(tmp_path)
    result = runner.invoke(cli, ["--db", str(db_path), *command_args])

    assert result.exit_code == 0, result.output
    assert "behind" in result.output.lower()
    # A warn-and-attempt must not itself migrate the database.
    assert asyncio.run(_stamped_version(db_path)) == _BEHIND_VERSION


@pytest.mark.parametrize("command_args", [["info"], ["verify"], ["export"]])
def test_read_command_refuses_on_an_ahead_schema(
    runner: CliRunner, tmp_path: Path, command_args: list[str]
) -> None:
    db_path = _ahead_db(tmp_path)
    result = runner.invoke(cli, ["--db", str(db_path), *command_args])

    assert result.exit_code != 0, result.output
    assert "newer" in result.output.lower()
    assert asyncio.run(_stamped_version(db_path)) == _AHEAD_VERSION


def test_single_file_snapshot_warns_and_attempts_on_a_behind_schema(
    runner: CliRunner, tmp_path: Path
) -> None:
    db_path = _behind_db(tmp_path)
    out = tmp_path / "snap.jsonl"
    result = runner.invoke(cli, ["--db", str(db_path), "snapshot", "-o", str(out)])

    assert result.exit_code == 0, result.output
    assert "behind" in result.output.lower()
    assert out.exists()
    assert asyncio.run(_stamped_version(db_path)) == _BEHIND_VERSION


def test_single_file_snapshot_refuses_on_an_ahead_schema(runner: CliRunner, tmp_path: Path) -> None:
    db_path = _ahead_db(tmp_path)
    out = tmp_path / "snap.jsonl"
    result = runner.invoke(cli, ["--db", str(db_path), "snapshot", "-o", str(out)])

    assert result.exit_code != 0, result.output
    assert "newer" in result.output.lower()
    assert not out.exists()


# ---------------------------------------------------------------------------
# query: classifies the parsed command, not the CLI command name
# ---------------------------------------------------------------------------


def test_query_find_warns_and_attempts_on_a_behind_schema(
    runner: CliRunner, tmp_path: Path
) -> None:
    db_path = _behind_db(tmp_path)
    result = runner.invoke(
        cli, ["--db", str(db_path), "query", "FIND thoughts WHERE lifecycle_status = 'ACTIVE'"]
    )

    assert result.exit_code == 0, result.output
    assert "behind" in result.output.lower()
    assert "t-1" in result.output


def test_query_select_refuses_on_an_ahead_schema(runner: CliRunner, tmp_path: Path) -> None:
    db_path = _ahead_db(tmp_path)
    result = runner.invoke(cli, ["--db", str(db_path), "query", "SELECT * FROM thought"])

    assert result.exit_code != 0, result.output
    assert "newer" in result.output.lower()


def test_query_extension_refuses_on_a_behind_schema(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EXTENSION command is refused like a destructive one on a behind schema.

    There is no read-only accessor an extension handler could be
    restricted to, so the gate treats any EXTENSION command as capable of
    writing and refuses it exactly like a destructive built-in — never mind
    that this particular handler only reads.
    """

    async def _handler(conn: object, args: object) -> list[dict[str, object]]:
        del conn, args
        return [{"ok": True}]

    fake_extensions = {
        "PING": MindQLExtension(command_name="PING", handler=_handler, description="echo")
    }
    monkeypatch.setattr(
        "engrava.cli.main._load_mindql_extensions",
        lambda: fake_extensions,
    )

    db_path = _behind_db(tmp_path)
    result = runner.invoke(cli, ["--db", str(db_path), "query", "PING"])

    assert result.exit_code != 0, result.output
    assert "migrate" in result.output.lower()


# ---------------------------------------------------------------------------
# gc: destructive, refuses on an ahead schema too (behind is covered in
# test_deletion_blast_radius.py alongside the shared blast-radius corpus)
# ---------------------------------------------------------------------------


def test_gc_refuses_on_an_ahead_schema(runner: CliRunner, tmp_path: Path) -> None:
    db_path = _ahead_db(tmp_path)
    result = runner.invoke(cli, ["--db", str(db_path), "gc"])

    assert result.exit_code != 0, result.output
    assert "newer" in result.output.lower()


# ---------------------------------------------------------------------------
# restore: destructive; a pre-existing behind or ahead target refuses, a
# fresh target bootstraps
# ---------------------------------------------------------------------------


def test_restore_refuses_on_a_pre_existing_behind_target(runner: CliRunner, tmp_path: Path) -> None:
    db_path = _behind_db(tmp_path)
    snap = tmp_path / "snap.jsonl"
    snap.write_text("", encoding="utf-8")

    result = runner.invoke(cli, ["--db", str(db_path), "restore", "-i", str(snap)])

    assert result.exit_code != 0, result.output
    assert "migrate" in result.output.lower()
    assert asyncio.run(_stamped_version(db_path)) == _BEHIND_VERSION


def test_restore_refuses_on_a_pre_existing_ahead_target(runner: CliRunner, tmp_path: Path) -> None:
    db_path = _ahead_db(tmp_path)
    snap = tmp_path / "snap.jsonl"
    snap.write_text("", encoding="utf-8")

    result = runner.invoke(cli, ["--db", str(db_path), "restore", "-i", str(snap)])

    assert result.exit_code != 0, result.output
    assert "newer" in result.output.lower()
    assert asyncio.run(_stamped_version(db_path)) == _AHEAD_VERSION


def test_restore_still_bootstraps_a_fresh_target(runner: CliRunner, tmp_path: Path) -> None:
    """A target that does not exist yet is a fresh restore, not a behind one."""
    db_path = tmp_path / "does-not-exist-yet.db"
    snap = tmp_path / "snap.jsonl"
    snap.write_text("", encoding="utf-8")

    result = runner.invoke(cli, ["--db", str(db_path), "restore", "-i", str(snap)])

    assert result.exit_code == 0, result.output
    assert asyncio.run(_stamped_version(db_path)) == CORE_SCHEMA_HEAD_VERSION


# ---------------------------------------------------------------------------
# Service mode: the same classification, applied to a named service database
# ---------------------------------------------------------------------------


def _behind_service_db(data_dir: Path, name: str) -> Path:
    """A real pre-cascade (core-11) service database at ``<data_dir>/<name>.db``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / f"{name}.db"

    async def _setup() -> None:
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        await _bootstrap_core_at_version(conn, _BEHIND_VERSION)
        await conn.execute(
            "INSERT INTO thought (thought_id, thought_type, essence, content, "
            "priority, lifecycle_status) VALUES ('t-1', 'OBSERVATION', 'e', 'c', 'P2', 'ACTIVE')"
        )
        await conn.commit()
        await conn.close()

    asyncio.run(_setup())
    return db_path


def test_service_snapshot_warns_and_attempts_without_migrating(
    runner: CliRunner, tmp_path: Path
) -> None:
    """snapshot --service on a behind target warns, exports, and never migrates it.

    ``EngravaManager.get_store`` normally calls ``ensure_schema()`` as part
    of opening a service — which would itself be exactly the implicit
    migration this warn-and-attempt read must not cause. The
    ``migrate=False`` path (``peek_schema_version`` + ``get_store(...,
    migrate=False)``) is what this test actually pins.
    """
    data_dir = tmp_path / "services"
    db_path = _behind_service_db(data_dir, "target")
    out = tmp_path / "svc.jsonl"

    result = runner.invoke(
        cli,
        [
            "--db",
            str(data_dir / "placeholder.db"),
            "snapshot",
            "--service",
            "target",
            "-o",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "behind" in result.output.lower()
    assert out.exists()
    assert asyncio.run(_stamped_version(db_path)) == _BEHIND_VERSION


def test_service_restore_refuses_on_a_pre_existing_behind_target(
    runner: CliRunner, tmp_path: Path
) -> None:
    data_dir = tmp_path / "services"
    db_path = _behind_service_db(data_dir, "target")
    snap = tmp_path / "snap.jsonl"
    snap.write_text("", encoding="utf-8")

    result = runner.invoke(
        cli,
        [
            "--db",
            str(data_dir / "placeholder.db"),
            "restore",
            "-i",
            str(snap),
            "--service",
            "target",
        ],
    )

    assert result.exit_code != 0, result.output
    assert "migrate" in result.output.lower()
    assert asyncio.run(_stamped_version(db_path)) == _BEHIND_VERSION


# ---------------------------------------------------------------------------
# migrate: calls ensure_schema() unconditionally
# ---------------------------------------------------------------------------
#
# migrate is deliberately not gated by _apply_*_schema_gate — running the
# pending migrations (or refusing to, per ensure_schema's own rules) is its
# entire job. But ensure_schema() can still raise SchemaVersionError itself
# (a populated sub-floor database, or one stamped above this build's head
# version), and the CLI must turn that into a clean, non-zero-exit message
# rather than an uncaught traceback.


def test_migrate_reports_a_clean_message_on_an_ahead_schema(
    runner: CliRunner, tmp_path: Path
) -> None:
    db_path = _ahead_db(tmp_path)

    result = runner.invoke(cli, ["--db", str(db_path), "migrate"])

    assert result.exit_code != 0, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        "an ahead schema must be a clean refusal, not an uncaught exception"
    )
    assert "newer" in result.output.lower()
    assert asyncio.run(_stamped_version(db_path)) == _AHEAD_VERSION


def test_migrate_reports_a_clean_message_on_a_populated_sub_floor_schema(
    runner: CliRunner, tmp_path: Path
) -> None:
    """A real legacy shape: below the bootstrap floor, but not empty.

    Built by hand rather than via ``_bootstrap_core_at_version`` (which only
    reconstructs versions 2 and up): a bare ``thought`` table with one row,
    stamped at the SQLite default ``user_version`` of 0, is exactly the
    shape ``ensure_schema`` cannot tell apart from an empty file without
    checking for a row.
    """
    db_path = tmp_path / "populated-sub-floor.db"

    async def _setup() -> None:
        conn = await aiosqlite.connect(str(db_path))
        await conn.execute("CREATE TABLE thought (thought_id TEXT PRIMARY KEY, essence TEXT)")
        await conn.execute(
            "INSERT INTO thought (thought_id, essence) VALUES ('legacy-1', 'predates the ladder')"
        )
        await conn.commit()
        await conn.close()

    asyncio.run(_setup())

    result = runner.invoke(cli, ["--db", str(db_path), "migrate"])

    assert result.exit_code != 0, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        "a populated sub-floor schema must be a clean refusal, not an uncaught exception"
    )
    assert "populated" in result.output.lower() or "carries a core table" in result.output.lower()
    assert asyncio.run(_stamped_version(db_path)) == 0, "a refusal must not stamp any version"


def test_migrate_still_bootstraps_a_genuinely_empty_database(
    runner: CliRunner, tmp_path: Path
) -> None:
    """The ordinary case is unaffected: an empty file still migrates to head."""
    db_path = tmp_path / "empty.db"

    result = runner.invoke(cli, ["--db", str(db_path), "migrate"])

    assert result.exit_code == 0, result.output
    assert asyncio.run(_stamped_version(db_path)) == CORE_SCHEMA_HEAD_VERSION


# ---------------------------------------------------------------------------
# recall: warns and runs on a behind schema (bare tiers), refuses on a behind
# schema under --config, and refuses above head on every tier
# ---------------------------------------------------------------------------
#
# ``--db`` and the default path open a bare connection, which never migrates,
# so a read can warn and run against the schema as stored. ``--config`` builds
# the configured store without migrating it, and requires the current core
# schema (then checks for pending extension migrations) before it opens the
# store for search: a schema below head is refused (naming ``engrava migrate``)
# instead of warned about.

_TIERS = ["db", "config"]


def _target_args(tier: str, tmp_path: Path, db_path: Path) -> list[str]:
    """The global options that point a command at *db_path* through one store tier."""
    if tier == "db":
        return ["--db", str(db_path)]
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(f"database:\n  path: {db_path}\n", encoding="utf-8")
    return ["--config", str(config_path)]


_LONG_AGO_NS = 946_684_800 * 10**9


def _files_of(db_path: Path) -> dict[str, tuple[bytes, int]]:
    """The database file and any side file beside it, as (contents, modification time)."""
    return {
        entry.name: (entry.read_bytes(), entry.stat().st_mtime_ns)
        for entry in sorted(db_path.parent.iterdir())
        if entry.is_file() and entry.name.startswith(db_path.name)
    }


def _pinned_files_of(db_path: Path) -> dict[str, tuple[bytes, int]]:
    """Set every file's modification time far in the past, then read them.

    A command that touches a file it refuses would otherwise leave a modification
    time that differs from the one recorded only by the width of a clock tick.
    """
    for entry in db_path.parent.iterdir():
        if entry.is_file() and entry.name.startswith(db_path.name):
            os.utime(entry, ns=(_LONG_AGO_NS, _LONG_AGO_NS))
    return _files_of(db_path)


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
@pytest.mark.parametrize("tier", _TIERS)
def test_recall_refuses_an_ahead_schema(
    runner: CliRunner, tmp_path: Path, tier: str, as_json: bool
) -> None:
    db_path = _ahead_db(tmp_path)
    before = _pinned_files_of(db_path)

    args = [*_target_args(tier, tmp_path, db_path), "recall", "essence"]
    result = runner.invoke(cli, [*args, "--json"] if as_json else args)

    assert _files_of(db_path) == before, (
        "a refused database must be left alone: same bytes, same modification time"
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == "", "a refusal must print no results and no JSON object"
    assert result.stderr.strip() == _ahead_schema_refusal(_AHEAD_VERSION, command="recall")


@pytest.mark.parametrize("tier", _TIERS)
def test_a_database_under_a_path_with_uri_characters_is_still_checked(
    runner: CliRunner, tmp_path: Path, tier: str
) -> None:
    """``#``, ``?`` and ``%`` in a directory name must reach the check as part of the path."""
    odd_dir = tmp_path / "a#b?c%41"
    odd_dir.mkdir()
    db_path = _ahead_db(odd_dir)
    before = _pinned_files_of(db_path)

    result = runner.invoke(cli, [*_target_args(tier, tmp_path, db_path), "recall", "essence"])

    assert _files_of(db_path) == before, (
        "a refused database must be left alone: same bytes, same modification time"
    )
    assert result.exit_code == 1, result.output
    assert result.stderr.strip() == _ahead_schema_refusal(_AHEAD_VERSION, command="recall")


@pytest.mark.parametrize("tier", _TIERS)
def test_a_database_named_by_a_relative_path_is_still_checked(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tier: str
) -> None:
    """A relative ``--db`` or ``database.path`` is read from the current directory."""
    db_path = _ahead_db(tmp_path)
    monkeypatch.chdir(tmp_path)
    before = _pinned_files_of(db_path)

    args = [*_target_args(tier, tmp_path, db_path.relative_to(tmp_path)), "recall", "essence"]
    result = runner.invoke(cli, args)

    assert _files_of(db_path) == before, (
        "a refused database must be left alone: same bytes, same modification time"
    )
    assert result.exit_code == 1, result.output
    assert result.stderr.strip() == _ahead_schema_refusal(_AHEAD_VERSION, command="recall")


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_recall_warns_and_runs_on_a_behind_schema_on_the_bare_tier(
    runner: CliRunner, tmp_path: Path, as_json: bool
) -> None:
    db_path = _behind_db(tmp_path)

    args = ["--db", str(db_path), "recall", "c"]
    result = runner.invoke(cli, [*args, "--json"] if as_json else args)

    assert asyncio.run(_stamped_version(db_path)) == _BEHIND_VERSION, "a read must not migrate"
    assert result.exit_code == 0, result.output
    assert result.stderr.strip() == (
        _behind_schema_warning(_BEHIND_VERSION, command="recall") + "\n" + N1_LINE
    )
    assert result.stdout.strip(), "the read must still answer (rows, or '(no rows)')"
    if as_json:
        assert json.loads(result.stdout)["schema"] == "engrava.cli.recall.v1"


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_recall_refuses_a_behind_schema_on_the_config_tier(
    runner: CliRunner, tmp_path: Path, as_json: bool
) -> None:
    db_path = _behind_db(tmp_path)
    before = _pinned_files_of(db_path)

    args = [*_target_args("config", tmp_path, db_path), "recall", "c"]
    result = runner.invoke(cli, [*args, "--json"] if as_json else args)

    assert asyncio.run(_stamped_version(db_path)) == _BEHIND_VERSION, "a read must not migrate"
    assert _files_of(db_path) == before, (
        "a refused database must be left alone: same bytes, same modification time"
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == "", "a refusal must print no results and no JSON object"
    assert result.stderr.strip() == _behind_schema_refusal(_BEHIND_VERSION, command="recall")


def test_recall_does_not_initialise_a_zero_byte_file_it_reaches_through_the_config(
    runner: CliRunner, tmp_path: Path
) -> None:
    """``recall`` refuses a zero-byte file instead of initialising it."""
    db_path = tmp_path / "empty.db"
    db_path.touch()
    before = _pinned_files_of(db_path)

    result = runner.invoke(cli, [*_target_args("config", tmp_path, db_path), "recall", "c"])

    assert _files_of(db_path) == before, "a refused file must be left alone"
    assert result.exit_code == 1, result.output
    assert result.stdout == "", "a refusal must print no results"
    assert result.stderr.strip() == _behind_schema_refusal(0, command="recall")


@pytest.mark.parametrize(
    ("command_args", "schema"),
    [
        (["info"], "ahead"),
        (["recall", "essence"], "ahead"),
        (["gc"], "ahead"),
        (["gc"], "behind"),
        (["remember", "a new thought"], "ahead"),
        (["remember", "a new thought"], "behind"),
    ],
)
def test_a_schema_refusal_is_plain_text_under_the_root_json_format(
    runner: CliRunner, tmp_path: Path, command_args: list[str], schema: str
) -> None:
    db_path = _ahead_db(tmp_path) if schema == "ahead" else _behind_db(tmp_path)
    expected = (
        _ahead_schema_refusal(_AHEAD_VERSION, command=command_args[0])
        if schema == "ahead"
        else _behind_schema_refusal(_BEHIND_VERSION, command=command_args[0])
    )

    result = runner.invoke(cli, ["--db", str(db_path), "--format", "json", *command_args])

    assert result.exit_code == 1, result.output
    assert result.stdout == "", "a refusal must print no JSON object"
    assert result.stderr.strip() == expected


@pytest.mark.parametrize("tier", _TIERS)
def test_recall_on_a_head_schema_runs_without_a_schema_warning(
    runner: CliRunner, tmp_path: Path, tier: str
) -> None:
    db_path = _head_db(tmp_path)

    result = runner.invoke(cli, [*_target_args(tier, tmp_path, db_path), "recall", "essence"])

    assert asyncio.run(_stamped_version(db_path)) == CORE_SCHEMA_HEAD_VERSION
    assert result.exit_code == 0, result.output
    assert result.stderr == N1_LINE + "\n", (
        "a head schema warns of nothing but the missing provider"
    )
    assert result.stdout.strip(), "the read must answer (rows, or '(no rows)')"


# ---------------------------------------------------------------------------
# recall --config never migrates: not the core schema, and not an extension's
# ---------------------------------------------------------------------------
#
# A configured read opens the store the configuration describes, but it must not
# apply what that store would apply as a write. A database on which a configured
# extension still has migrations to apply is refused, naming them; the check and
# the open share one connection, so there is no gap between them to migrate in.

_PROBE_TABLE_SQL = "CREATE TABLE probe_extension_table (id TEXT PRIMARY KEY);\n"
_MORE_TABLE_SQL = "CREATE TABLE probe_more_table (id TEXT PRIMARY KEY);\n"


@pytest.fixture
def make_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., str]]:
    """Write an importable module with the given source and files; returns its name."""
    modules: list[str] = []

    def make(source: str, files: dict[str, str | bytes] | None = None) -> str:
        module = f"extension_migration_probe_{uuid.uuid4().hex}"
        directory = tmp_path / f"{module}_dir"
        directory.mkdir()
        for filename, content in (files or {}).items():
            data = content if isinstance(content, bytes) else content.encode("utf-8")
            (directory / filename).write_bytes(data)
        (directory / f"{module}.py").write_text(source, encoding="utf-8")
        monkeypatch.syspath_prepend(str(directory))
        modules.append(module)
        return module

    yield make
    for module in modules:
        sys.modules.pop(module, None)


@pytest.fixture
def make_extension(make_module: Callable[..., str]) -> Callable[..., str]:
    """Build an extension manifest module; each call returns the ``module:MANIFEST`` path."""

    def make(*, name: str = "probe", files: dict[str, str | bytes] | None = None) -> str:
        declared = {"001_probe.sql": _PROBE_TABLE_SQL} if files is None else files
        paths = ", ".join(f"Path(__file__).with_name({filename!r})" for filename in declared)
        module = make_module(
            "from pathlib import Path\n"
            "from engrava.domain.manifest import ExtensionManifest\n"
            "from engrava.domain.protocols.hooks import DefaultEngravaHooks\n"
            "MANIFEST = ExtensionManifest(\n"
            f"    name={name!r},\n"
            "    version='1.0.0',\n"
            "    hooks_class=DefaultEngravaHooks,\n"
            f"    schema_migrations=[{paths}],\n"
            ")\n",
            declared,
        )
        return f"{module}:MANIFEST"

    return make


def _config_file(
    directory: Path,
    db_path: Path | str,
    manifests: Sequence[str] = (),
    *,
    extra: str = "",
    filename: str = "engrava.yaml",
) -> Path:
    """Write a configuration naming *db_path* and the given manifests."""
    text = f"database:\n  path: {json.dumps(str(db_path))}\n"
    if manifests:
        text += "manifests:\n" + "".join(f"  - {manifest}\n" for manifest in manifests)
    path = directory / filename
    path.write_text(text + extra, encoding="utf-8")
    return path


def _head_db_of(directory: Path, name: str, thought_id: str) -> Path:
    """A head database named *name* in *directory*, holding one thought."""
    db_path = directory / name

    async def _setup() -> None:
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn, embedding_provider=None, auto_embed=False)
        store._owns_connection = True
        await store.ensure_schema()
        await store.create_thought(_make_thought(thought_id))
        await store.close()

    asyncio.run(_setup())
    return db_path


def _wal_head_db(tmp_path: Path, name: str = "wal-head.db") -> Path:
    """A head database switched to WAL, which the file keeps."""
    db_path = _head_db(tmp_path, name=name)
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    finally:
        conn.close()
    return db_path


def _logical_state(db_path: Path) -> dict[str, Any]:
    """Tables, ``user_version`` and the extension bookkeeping rows, from a new connection."""
    conn = sqlite3.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True)
    try:
        tables = sorted(
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        )
        history = (
            conn.execute(
                "SELECT extension_name, migration_index, migration_file, checksum "
                "FROM extension_schema_migrations ORDER BY 1, 2"
            ).fetchall()
            if "extension_schema_migrations" in tables
            else None
        )
        summary = (
            conn.execute(
                "SELECT extension_name, version FROM extension_schema_versions ORDER BY 1"
            ).fetchall()
            if "extension_schema_versions" in tables
            else None
        )
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()
    return {"tables": tables, "history": history, "summary": summary, "user_version": version}


def _drop_history(db_path: Path) -> None:
    """Leave only the summary row an older build wrote: no checksummed history."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TABLE extension_schema_migrations")
        conn.commit()
    finally:
        conn.close()


_PENDING_REFUSAL = (
    "Database {db} has pending extension migrations ({names}); 'recall' does not apply them. "
    "Apply them with ensure_schema() on a store opened with these manifests (from_config() "
    "does it), or run a write command such as 'engrava --config {config} remember TEXT' "
    "first, then run 'recall' again."
)


def _pending_refusal(db_path: Path, config_path: Path, *names: str) -> str:
    return _PENDING_REFUSAL.format(db=db_path, config=config_path, names=", ".join(names))


def _remember(runner: CliRunner, config_path: Path) -> None:
    """Run a configured write, which applies the pending extension migrations."""
    result = runner.invoke(cli, ["--config", str(config_path), "remember", "a new thought"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "command_args",
    [["recall", "c"], ["remember", "a new thought"]],
    ids=["recall", "remember"],
)
def test_only_a_write_applies_a_pending_extension_migration_to_a_head_database(
    runner: CliRunner,
    tmp_path: Path,
    make_extension: Callable[..., str],
    command_args: list[str],
) -> None:
    """The gate covers the core schema; a write applies extension migrations and a read refuses."""
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [make_extension()])
    before = _pinned_files_of(db_path)

    result = runner.invoke(cli, ["--config", str(config_path), *command_args])

    state = _logical_state(db_path)
    if command_args[0] == "recall":
        assert result.exit_code == 1, result.output
        assert result.stdout == ""
        assert result.stderr == _pending_refusal(db_path, config_path, "001_probe.sql") + "\n"
        assert "probe_extension_table" not in state["tables"]
        assert "extension_schema_migrations" not in state["tables"]
        assert _files_of(db_path) == before, "a refusal leaves the files as they were"
    else:
        assert result.exit_code == 0, result.output
        assert "probe_extension_table" in state["tables"]
        assert [(row[0], row[1], row[2]) for row in state["history"]] == [
            ("probe", 1, "001_probe.sql")
        ]
        assert state["summary"] == [("probe", 1)]


def test_recall_refuses_a_pending_extension_migration_on_a_wal_database(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str]
) -> None:
    db_path = _wal_head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [make_extension()])
    before = _logical_state(db_path)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr == _pending_refusal(db_path, config_path, "001_probe.sql") + "\n"
    assert _logical_state(db_path) == before
    assert before["history"] is None
    assert before["user_version"] == CORE_SCHEMA_HEAD_VERSION


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_the_pending_refusal_names_every_pending_migration_sorted_and_is_plain_under_json(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str], as_json: bool
) -> None:
    """Two extensions listed in reverse file order: the line is the same plain line either way."""
    db_path = _head_db(tmp_path)
    late = make_extension(name="late", files={"010_late.sql": "CREATE TABLE late_t (id TEXT);\n"})
    early = make_extension(
        name="early", files={"002_early.sql": "CREATE TABLE early_t (id TEXT);\n"}
    )
    config_path = _config_file(tmp_path, db_path, [late, early])

    args = ["--config", str(config_path), "recall", "c"]
    result = runner.invoke(cli, [*args, "--json"] if as_json else args)

    assert result.exit_code == 1, result.output
    assert result.stdout == "", "a refusal prints no results and no JSON object"
    assert result.stderr == (
        _pending_refusal(db_path, config_path, "002_early.sql", "010_late.sql") + "\n"
    )


def _access_count(db_path: Path, thought_id: str) -> int:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT access_count FROM thought WHERE thought_id = ?", (thought_id,)
        ).fetchone()
    finally:
        conn.close()
    return int(row[0])


def test_recall_after_the_migrations_ran_neither_migrates_nor_loses_access_tracking(
    runner: CliRunner,
    tmp_path: Path,
    make_extension: Callable[..., str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = _head_db(tmp_path)
    config_path = _config_file(
        tmp_path,
        db_path,
        [make_extension()],
        extra="extensions:\n  dreaming:\n    enabled: true\n",
    )
    _remember(runner, config_path)
    count_before = _access_count(db_path, "t-1")

    def _must_not_run(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a configured recall must not migrate")

    monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _must_not_run)
    monkeypatch.setattr(ExtensionMigrationRunner, "apply_pending", _must_not_run)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "essence-t-1"])

    assert result.exit_code == 0, result.output
    assert "t-1" in result.stdout
    assert _access_count(db_path, "t-1") > count_before, (
        "dreaming's access tracking must still stage and persist the retrieval"
    )


def test_a_config_replaced_after_resolution_cannot_name_another_database_for_recall(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loader returns config A, then B: the database A is read and B is never built."""
    a = _head_db(tmp_path, name="a.db")
    b = tmp_path / "b.db"
    config_a = _config_file(tmp_path, a, filename="a.yaml")
    config_b = _config_file(tmp_path, b, filename="b.yaml")
    loads: list[Path] = []
    replies = iter([load_config(config_a), load_config(config_b)])

    def replaced(path: Path) -> EngravaConfig:
        loads.append(path)
        return next(replies)

    monkeypatch.setattr("engrava.config.load_config", replaced)

    result = runner.invoke(cli, ["--config", str(config_a), "recall", "essence-t-1"])

    assert not b.exists(), "the replacement config's database was built"
    assert len(loads) == 1, "the configuration must be loaded once, at resolution"
    assert result.exit_code == 0, result.output
    assert "t-1" in result.stdout


# --- the database swapped under a running recall ----------------------------


def _swap_before_the_builder_connects(
    monkeypatch: pytest.MonkeyPatch, db_path: Path, replacement: Path
) -> None:
    """Replace *db_path* with *replacement* just before the store builder opens it."""
    real_connect = engrava_core.connect

    async def swap_then_connect(database: str, **kwargs: Any) -> Any:  # noqa: ANN401
        await asyncio.to_thread(replacement.replace, db_path)
        return await real_connect(database, **kwargs)

    monkeypatch.setattr(engrava_core, "connect", swap_then_connect)


def _count_index_setup_and_searches(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every vector-index setup and search the store performs."""
    calls: list[str] = []
    for method in (
        "_configure_vector_backend",
        "_configure_vector_backend_without_index",
        "recall",
    ):
        original = getattr(SqliteEngravaCore, method)

        async def counting(
            self: SqliteEngravaCore,
            *args: Any,  # noqa: ANN401
            _original: Any = original,  # noqa: ANN401
            _name: str = method,
            **kwargs: Any,  # noqa: ANN401
        ) -> Any:  # noqa: ANN401
            calls.append(_name)
            return await _original(self, *args, **kwargs)

        monkeypatch.setattr(SqliteEngravaCore, method, counting)
    return calls


def test_a_database_swapped_for_one_with_pending_migrations_is_refused_not_migrated(
    runner: CliRunner,
    tmp_path: Path,
    make_extension: Callable[..., str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = _head_db(tmp_path, name="agent.db")
    config_path = _config_file(tmp_path, db_path, [make_extension()])
    _remember(runner, config_path)
    other = tmp_path / "other"
    other.mkdir()
    replacement = _head_db(other, name="agent.db")
    before = _logical_state(replacement)
    _swap_before_the_builder_connects(monkeypatch, db_path, replacement)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr == _pending_refusal(db_path, config_path, "001_probe.sql") + "\n"
    assert _logical_state(db_path) == before, "the swapped-in database was migrated"


@pytest.mark.parametrize("direction", ["ahead", "behind"])
def test_a_database_swapped_for_one_off_head_gets_the_core_refusal_and_no_search(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direction: str
) -> None:
    db_path = _head_db(tmp_path, name="agent.db")
    config_path = _config_file(tmp_path, db_path)
    other = tmp_path / "other"
    other.mkdir()
    replacement = (
        _ahead_db(other, name="agent.db") if direction == "ahead" else _behind_db(other, "agent.db")
    )
    _swap_before_the_builder_connects(monkeypatch, db_path, replacement)
    calls = _count_index_setup_and_searches(monkeypatch)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    expected = (
        _ahead_schema_refusal(_AHEAD_VERSION, command="recall")
        if direction == "ahead"
        else _behind_schema_refusal(_BEHIND_VERSION, command="recall")
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr == expected + "\n"
    assert calls == [], "no vector-index setup and no search may run on a refused database"


def test_a_database_removed_just_before_sqlite_opens_it_is_an_error_and_stays_absent(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _head_db(tmp_path, name="agent.db")
    config_path = _config_file(tmp_path, db_path)
    real_connect = engrava_core.connect

    async def connect_after_removal(database: str, **kwargs: Any) -> Any:  # noqa: ANN401
        db_path.unlink()
        return await real_connect(database, **kwargs)

    monkeypatch.setattr(engrava_core, "connect", connect_after_removal)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "unable to open database file" in result.stderr
    assert not db_path.exists(), "a read must never create the database it was asked to read"


def test_a_peer_that_commits_between_the_two_checks_does_not_change_what_recall_decides(
    runner: CliRunner,
    tmp_path: Path,
    make_extension: Callable[..., str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both checks read one snapshot: the peer's later commit is invisible to the refusal."""
    db_path = _wal_head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [make_extension()])
    peer_state: list[dict[str, Any]] = []
    original = ExtensionMigrationRunner.status

    async def status_after_a_peer_commit(
        self: ExtensionMigrationRunner,
        db: aiosqlite.Connection,
        manifests: Sequence[ExtensionManifest],
    ) -> MigrationStatus:
        # One transaction: the table, its history and the new core version appear together,
        # so a reader that lost its snapshot would find a fully applied migration.
        peer = sqlite3.connect(db_path, isolation_level=None)
        try:
            peer.execute("BEGIN")
            peer.execute(_PROBE_TABLE_SQL)
            peer.execute(_SQL_ENSURE_VERSIONS_TABLE)
            peer.execute(_SQL_ENSURE_HISTORY_TABLE)
            peer.execute(
                _SQL_INSERT_HISTORY,
                ("probe", 1, "001_probe.sql", _checksum(_PROBE_TABLE_SQL), 1.0, "1"),
            )
            peer.execute(_SQL_UPSERT_VERSION, ("probe", 1, 1.0, "001_probe.sql", "1"))
            peer.execute(f"PRAGMA user_version = {_AHEAD_VERSION}")
            peer.execute("COMMIT")
        finally:
            peer.close()
        peer_state.append(_logical_state(db_path))
        return await original(self, db, manifests)

    monkeypatch.setattr(ExtensionMigrationRunner, "status", status_after_a_peer_commit)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    assert len(peer_state) == 1, "the hook must have run between the two checks"
    assert peer_state[0]["user_version"] == _AHEAD_VERSION
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr == _pending_refusal(db_path, config_path, "001_probe.sql") + "\n", (
        "the snapshot the core check read owes the pending refusal, not the above-head one"
    )
    assert _logical_state(db_path) == peer_state[0], "recall wrote nothing"


# --- one configuration, one working directory --------------------------------


def test_a_relative_database_path_names_the_invocation_directorys_file_whatever_a_factory_does(
    runner: CliRunner,
    tmp_path: Path,
    make_module: Callable[..., str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invocation = tmp_path / "invocation"
    elsewhere = invocation / "tests"
    elsewhere.mkdir(parents=True)
    _head_db_of(invocation, "agent.db", "ours-note")
    theirs = _head_db_of(elsewhere, "agent.db", "theirs-note")
    theirs_before = _pinned_files_of(theirs)
    module = make_module(
        "import os\n"
        "from engrava.domain.manifest import ExtensionManifest\n"
        "from engrava.domain.protocols.hooks import DefaultEngravaHooks\n"
        "def make():\n"
        f"    os.chdir({str(elsewhere)!r})\n"
        "    return ExtensionManifest(name='noop', version='1.0.0', "
        "hooks_class=DefaultEngravaHooks, schema_migrations=[])\n"
    )
    config_path = _config_file(tmp_path, "agent.db", [f"{module}:make"])
    monkeypatch.chdir(invocation)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "essence-ours-note"])

    assert Path.cwd().resolve() == elsewhere.resolve(), "the factory must have changed directory"
    assert result.exit_code == 0, result.output
    assert "ours-note" in result.stdout
    assert "theirs-note" not in result.stdout
    assert _files_of(theirs) == theirs_before, "the other directory's database must be untouched"


# --- the order of statements on the connection recall uses -------------------

_SETUP_PRAGMAS = ["PRAGMA foreign_keys=ON", "PRAGMA synchronous=NORMAL", "PRAGMA busy_timeout=5000"]
_WRITE_STATEMENT = re.compile(
    r"\s*(CREATE|ALTER|DROP|INSERT|UPDATE|DELETE|REPLACE|VACUUM)\b", re.IGNORECASE
)


@pytest.mark.parametrize("journal", ["rollback", "wal"])
def test_a_refused_recall_issues_only_setup_pragmas_and_reads_inside_one_read_transaction(
    runner: CliRunner,
    tmp_path: Path,
    make_extension: Callable[..., str],
    monkeypatch: pytest.MonkeyPatch,
    journal: str,
) -> None:
    applied = make_extension()
    further = make_extension(
        files={"001_probe.sql": _PROBE_TABLE_SQL, "002_more.sql": _MORE_TABLE_SQL}
    )
    db_path = _head_db(tmp_path) if journal == "rollback" else _wal_head_db(tmp_path)
    _remember(runner, _config_file(tmp_path, db_path, [applied], filename="first.yaml"))
    if journal == "rollback":
        # A configured write leaves the file in WAL mode; put it back for this variant.
        conn = sqlite3.connect(db_path)
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
        conn.close()
    config_path = _config_file(tmp_path, db_path, [further])
    trace: list[str] = []
    real_connect = engrava_core.connect

    async def traced_connect(database: str, **kwargs: Any) -> aiosqlite.Connection:  # noqa: ANN401
        conn = await real_connect(database, **kwargs)
        await conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(engrava_core, "connect", traced_connect)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    assert result.stderr == _pending_refusal(db_path, config_path, "002_more.sql") + "\n"
    assert trace[: len(_SETUP_PRAGMAS)] == _SETUP_PRAGMAS
    assert trace[len(_SETUP_PRAGMAS)] in {"BEGIN", "BEGIN DEFERRED"}
    assert trace[-1] == "ROLLBACK"
    reads = trace[len(_SETUP_PRAGMAS) + 1 : -1]
    assert "PRAGMA user_version" in reads[:2], "the deciding core read opens the transaction"
    assert len(reads) > 2, "the status reads sit inside the same transaction"
    assert all(
        statement.startswith("SELECT") or statement == "PRAGMA user_version" for statement in reads
    ), reads
    assert not [s for s in trace if _WRITE_STATEMENT.match(s)], trace
    assert not [s for s in trace if "journal_mode" in s or "IMMEDIATE" in s or "EXCLUSIVE" in s]


def test_the_connection_that_is_checked_is_the_connection_recall_searches_with(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path)
    core_checked: list[object] = []
    status_checked: list[object] = []
    searched: list[object] = []
    read_version = memory_commands._read_schema_version
    status = ExtensionMigrationRunner.status
    recall = SqliteEngravaCore.recall

    async def spy_version(conn: Any) -> int:  # noqa: ANN401
        core_checked.append(conn)
        return await read_version(conn)

    async def spy_status(
        self: ExtensionMigrationRunner,
        db: aiosqlite.Connection,
        manifests: Sequence[ExtensionManifest],
    ) -> MigrationStatus:
        status_checked.append(db)
        return await status(self, db, manifests)

    async def spy_recall(self: SqliteEngravaCore, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        searched.append(self._db)
        return await recall(self, *args, **kwargs)

    monkeypatch.setattr(memory_commands, "_read_schema_version", spy_version)
    monkeypatch.setattr(ExtensionMigrationRunner, "status", spy_status)
    monkeypatch.setattr(SqliteEngravaCore, "recall", spy_recall)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "essence"])

    assert result.exit_code == 0, result.output
    assert len(status_checked) == len(searched) == 1
    assert core_checked[-1] is status_checked[0] is searched[0], "the store was reopened"


def test_a_database_named_with_uri_syntax_is_the_file_recall_reads(
    runner: CliRunner, tmp_path: Path
) -> None:
    """The name carries ``?``, ``&``, ``=`` and ``#``; a decoy sits where a URI would cut it."""
    directory = tmp_path / "named"
    directory.mkdir()
    intended = _head_db_of(directory, "x?mode=ro&immutable=1#candidate.db", "intended-note")
    decoy = _head_db_of(directory, "x", "decoy-note")
    decoy_before = _pinned_files_of(decoy)["x"]
    config_path = _config_file(tmp_path, intended)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "essence-intended-note"])

    assert result.exit_code == 0, result.output
    assert "intended-note" in result.stdout
    assert "decoy-note" not in result.stdout
    assert _files_of(decoy)["x"] == decoy_before, "the decoy database must be untouched"


# --- manifests that share an extension name -----------------------------------


def _unexpected_extension_error(result: Any) -> str:  # noqa: ANN401
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "unexpected ExtensionMigrationError" in result.stderr, result.stderr
    assert "pending extension migrations" not in result.stderr
    return str(result.stderr)


def test_conflicting_same_name_manifests_over_a_legacy_summary_are_a_drift_error(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str]
) -> None:
    first = make_extension(files={"001_a.sql": _PROBE_TABLE_SQL})
    second = make_extension(files={"001_b.sql": _PROBE_TABLE_SQL})
    db_path = _head_db(tmp_path)
    _remember(runner, _config_file(tmp_path, db_path, [first], filename="first.yaml"))
    _drop_history(db_path)
    before = _logical_state(db_path)
    config_path = _config_file(tmp_path, db_path, [first, second])

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    assert "Historical migration drift" in _unexpected_extension_error(result)
    assert _logical_state(db_path) == before
    assert before["history"] is None


def test_identical_same_name_manifests_over_a_legacy_summary_let_recall_run(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str]
) -> None:
    first = make_extension(files={"001_a.sql": _PROBE_TABLE_SQL})
    second = make_extension(files={"001_a.sql": _PROBE_TABLE_SQL})
    db_path = _head_db(tmp_path)
    _remember(runner, _config_file(tmp_path, db_path, [first], filename="first.yaml"))
    _drop_history(db_path)
    config_path = _config_file(tmp_path, db_path, [first, second])

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "essence"])

    assert result.exit_code == 0, result.output
    assert _logical_state(db_path)["history"] is None, "recall adopts nothing"


@pytest.mark.parametrize("start", ["legacy_summary", "no_history"])
def test_same_name_manifests_declaring_one_filename_with_different_contents_are_a_checksum_error(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str], start: str
) -> None:
    first = make_extension(files={"001.sql": _PROBE_TABLE_SQL})
    second = make_extension(files={"001.sql": _MORE_TABLE_SQL})
    db_path = _head_db(tmp_path)
    if start == "legacy_summary":
        _remember(runner, _config_file(tmp_path, db_path, [first], filename="first.yaml"))
        _drop_history(db_path)
    before = _logical_state(db_path)
    config_path = _config_file(tmp_path, db_path, [first, second])

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    assert "checksum mismatch" in _unexpected_extension_error(result)
    assert _logical_state(db_path) == before


# --- the manifests are resolved once ------------------------------------------


def test_a_manifest_factory_that_fails_on_a_second_call_is_called_once(
    runner: CliRunner, tmp_path: Path, make_module: Callable[..., str]
) -> None:
    module = make_module(
        "from engrava.domain.manifest import ExtensionManifest\n"
        "from engrava.domain.protocols.hooks import DefaultEngravaHooks\n"
        "CALLS = []\n"
        "def make():\n"
        "    CALLS.append(1)\n"
        "    if len(CALLS) > 1:\n"
        "        raise RuntimeError('called twice')\n"
        "    return ExtensionManifest(name='once', version='1.0.0', "
        "hooks_class=DefaultEngravaHooks, schema_migrations=[])\n"
    )
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [f"{module}:make"])

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "essence"])

    assert result.exit_code == 0, result.output
    assert sys.modules[module].CALLS == [1]


def test_a_resolver_that_returns_nothing_the_first_time_is_asked_once(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path)
    calls: list[EngravaConfig] = []

    def resolver(config: EngravaConfig) -> list[ExtensionManifest]:
        calls.append(config)
        if len(calls) > 1:
            msg = "resolved twice"
            raise RuntimeError(msg)
        return []

    monkeypatch.setattr(SqliteEngravaCore, "_resolve_manifests", staticmethod(resolver))

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "essence"])

    assert result.exit_code == 0, result.output
    assert len(calls) == 1


# --- legacy bookkeeping and malformed pending files ----------------------------


def test_a_fully_applied_legacy_summary_runs_without_adopting_and_the_next_write_adopts(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str]
) -> None:
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [make_extension()])
    _remember(runner, config_path)
    _drop_history(db_path)
    before = _logical_state(db_path)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "essence"])

    assert result.exit_code == 0, result.output
    assert _logical_state(db_path) == before
    assert before["history"] is None
    _remember(runner, config_path)
    assert [row[2] for row in _logical_state(db_path)["history"]] == ["001_probe.sql"]


@pytest.mark.parametrize("verb", ["recall", "remember"])
def test_a_legacy_extension_version_stored_as_a_blob_is_refused_by_recall_as_by_the_writer(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str], verb: str
) -> None:
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [make_extension()])
    _remember(runner, config_path)
    _drop_history(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "UPDATE extension_schema_versions SET extension_version = CAST(extension_version AS BLOB)"
    )
    conn.commit()
    conn.close()

    args = ["recall", "essence-t-1"] if verb == "recall" else ["remember", "another thought"]
    result = runner.invoke(cli, ["--config", str(config_path), *args])

    stderr = _unexpected_extension_error(result)
    assert "extension_version is stored as blob, not TEXT" in stderr
    assert not _logical_state(db_path)["history"], "nothing is adopted"


@pytest.mark.parametrize("kind", ["invalid_utf8", "unterminated"])
def test_a_malformed_pending_file_is_the_runners_error_and_nothing_is_written(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str], kind: str
) -> None:
    malformed = (
        b"CREATE TABLE bad_t (\xff\xfe);" if kind == "invalid_utf8" else b"CREATE TABLE bad_t (id)"
    )
    db_path = _head_db(tmp_path)
    config_path = _config_file(
        tmp_path, db_path, [make_extension(files={"001_bad.sql": malformed})]
    )
    before = _pinned_files_of(db_path)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    _unexpected_extension_error(result)
    assert _files_of(db_path) == before


def test_a_legacy_prefix_with_a_malformed_pending_file_stays_unadopted_for_recall_but_not_a_write(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str]
) -> None:
    prefix = make_extension(files={"001_a.sql": _PROBE_TABLE_SQL})
    malformed = make_extension(
        files={"001_a.sql": _PROBE_TABLE_SQL, "002_bad.sql": b"CREATE TABLE bad_t (\xff\xfe);"}
    )
    db_path = _head_db(tmp_path)
    _remember(runner, _config_file(tmp_path, db_path, [prefix], filename="first.yaml"))
    _drop_history(db_path)
    config_path = _config_file(tmp_path, db_path, [malformed])
    before = _logical_state(db_path)

    recalled = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    _unexpected_extension_error(recalled)
    assert _logical_state(db_path) == before
    assert before["history"] is None

    written = runner.invoke(cli, ["--config", str(config_path), "remember", "a new thought"])

    _unexpected_extension_error(written)
    history = _logical_state(db_path)["history"]
    assert [(row[1], row[2]) for row in history] == [(1, "001_a.sql")], (
        "the write commits the adopted prefix before it rejects the malformed suffix"
    )


# --- the refusal adds no line of its own -----------------------------------------
#
# The refusal is one line and the refusal path writes nothing else. What every command
# emits (a warning from loading the configuration, ``--verbose`` diagnostics, records
# sent to a handler the embedder installed) still appears, before the refusal.


def _bare_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run as a bare process does: no handler anywhere, so warnings go to stderr as they are.

    Called inside the test, because pytest installs its capture handlers on the root
    logger for each phase, after fixtures have run.
    """
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    monkeypatch.setattr(logging.getLogger("engrava"), "handlers", [])


_ODD_DREAMING = "extensions:\n  dreaming:\n    enabled: true\n    signals:\n      frequency: 5\n"
_SIGNAL_WARNING = (
    "Dreaming signal weights sum to 5.950 (expected roughly 1.0); scoring may behave unexpectedly"
)


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_a_refusal_under_a_default_configuration_is_the_only_stderr_line(
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
    tmp_path: Path,
    make_extension: Callable[..., str],
    as_json: bool,
) -> None:
    _bare_logging(monkeypatch)
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [make_extension()])

    args = ["--config", str(config_path), "recall", "c"]
    result = runner.invoke(cli, [*args, "--json"] if as_json else args)

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr == _pending_refusal(db_path, config_path, "001_probe.sql") + "\n"


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_a_configuration_warning_comes_before_the_refusal_as_for_any_command(
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
    tmp_path: Path,
    make_extension: Callable[..., str],
    as_json: bool,
) -> None:
    _bare_logging(monkeypatch)
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [make_extension()], extra=_ODD_DREAMING)

    args = ["--config", str(config_path), "recall", "c"]
    result = runner.invoke(cli, [*args, "--json"] if as_json else args)

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr == (
        _SIGNAL_WARNING + "\n" + _pending_refusal(db_path, config_path, "001_probe.sql") + "\n"
    )


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_a_successful_recall_still_reports_the_configurations_warning(
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
    tmp_path: Path,
    make_extension: Callable[..., str],
    as_json: bool,
) -> None:
    _bare_logging(monkeypatch)
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [make_extension()], extra=_ODD_DREAMING)
    _remember(runner, config_path)

    args = ["--config", str(config_path), "recall", "essence-t-1"]
    result = runner.invoke(cli, [*args, "--json"] if as_json else args)

    assert result.exit_code == 0, result.output
    assert _SIGNAL_WARNING in result.stderr
    assert result.stderr.endswith(N1_LINE + "\n"), "the note still follows the warning"


# --- history that the writer reads through a view ---------------------------------


def _expose_history_through_a_view(db_path: Path) -> None:
    """Replace the history table with a view of it that reports a checksum nobody recorded."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("ALTER TABLE extension_schema_migrations RENAME TO history_rows")
        conn.execute(
            "CREATE VIEW extension_schema_migrations AS SELECT extension_name, migration_index, "
            "migration_file, 'sha256:mismatch' AS checksum, applied_at, extension_version "
            "FROM history_rows"
        )
        conn.commit()
    finally:
        conn.close()


@pytest.mark.parametrize("verb", ["recall", "remember"])
def test_history_exposed_through_a_view_is_checked_by_recall_as_by_the_writer(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str], verb: str
) -> None:
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [make_extension()])
    _remember(runner, config_path)
    _expose_history_through_a_view(db_path)

    args = ["recall", "essence-t-1"] if verb == "recall" else ["remember", "another thought"]
    result = runner.invoke(cli, ["--config", str(config_path), *args])

    assert "checksum mismatch" in _unexpected_extension_error(result)


@pytest.mark.parametrize("verb", ["recall", "remember"])
def test_a_checksum_stored_as_a_blob_is_refused_by_recall_as_by_the_writer(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str], verb: str
) -> None:
    db_path = _head_db(tmp_path)
    config_path = _config_file(tmp_path, db_path, [make_extension()])
    _remember(runner, config_path)
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE extension_schema_migrations SET checksum = CAST(checksum AS BLOB)")
    conn.commit()
    conn.close()

    args = ["recall", "essence-t-1"] if verb == "recall" else ["remember", "another thought"]
    result = runner.invoke(cli, ["--config", str(config_path), *args])

    assert "not TEXT" in _unexpected_extension_error(result)


# --- a cancelled BEGIN in the CLI's preflight -----------------------------------


async def test_cancelling_the_preflights_begin_twice_leaves_no_transaction_open() -> None:
    conn = await aiosqlite.connect(":memory:")
    try:
        entered, release = threading.Event(), threading.Event()

        def pause_inside_begin(statement: str) -> None:
            if statement == "BEGIN":
                entered.set()
                release.wait(10)

        await conn.set_trace_callback(pause_inside_begin)
        resolved = ResolvedStore(db_path=Path("unused.db"), source="config")
        task = asyncio.ensure_future(
            memory_commands._refuse_stale_configured_database(
                conn, manifests=[], resolved=resolved, command="recall"
            )
        )
        await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0.01)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await conn.set_trace_callback(None)  # type: ignore[arg-type]

        await conn.execute("BEGIN")
        assert conn.in_transaction is True
    finally:
        await conn.close()


def test_event_loop_shutdown_while_the_preflights_begin_runs_leaves_no_transaction_open() -> None:
    """``asyncio.run`` cancels every pending task at shutdown, the statement's own included."""
    entered, release = threading.Event(), threading.Event()
    in_the_owners_handler: list[object] = []
    resolved = ResolvedStore(db_path=Path("unused.db"), source="config")

    def pause_inside_the_first_begin(statement: str) -> None:
        if statement == "BEGIN" and not entered.is_set():
            entered.set()
            release.wait(10)

    async def own_the_connection() -> None:
        conn = await aiosqlite.connect(":memory:")
        try:
            await conn.set_trace_callback(pause_inside_the_first_begin)
            await memory_commands._refuse_stale_configured_database(
                conn, manifests=[], resolved=resolved, command="recall"
            )
        except asyncio.CancelledError:
            try:
                await conn.execute("BEGIN")
            except sqlite3.OperationalError as exc:
                in_the_owners_handler.append(str(exc))
            else:
                in_the_owners_handler.append("began")
                await conn.rollback()
            raise
        finally:
            await conn.close()

    release_later = threading.Timer(0.2, release.set)

    async def main() -> None:
        owner = asyncio.ensure_future(own_the_connection())
        await asyncio.to_thread(entered.wait, 10)
        release_later.start()
        assert not owner.done()

    try:
        asyncio.run(main())
    finally:
        release.set()
        release_later.join()

    assert in_the_owners_handler == ["began"]


async def test_a_preflight_cancelled_in_its_rollback_has_ended_its_transaction_on_exit() -> None:
    conn = await aiosqlite.connect(":memory:")
    try:
        entered, release = threading.Event(), threading.Event()

        def pause_inside_rollback(statement: str) -> None:
            if statement == "ROLLBACK" and not entered.is_set():
                entered.set()
                release.wait(10)

        await conn.set_trace_callback(pause_inside_rollback)
        resolved = ResolvedStore(db_path=Path("unused.db"), source="config")
        task = asyncio.ensure_future(
            memory_commands._refuse_stale_configured_database(
                conn, manifests=[], resolved=resolved, command="recall"
            )
        )
        await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        release_later = threading.Timer(0.2, release.set)
        release_later.start()
        try:
            with pytest.raises(asyncio.CancelledError):
                await task
            ended_before_the_call_returned = not conn.in_transaction
        finally:
            release.set()
            release_later.join()
        await conn.set_trace_callback(None)  # type: ignore[arg-type]

        assert ended_before_the_call_returned
        await conn.execute("BEGIN")
        assert conn.in_transaction is True
    finally:
        await conn.close()


# --- the refusal line is one ASCII line ----------------------------------------


def test_the_refusal_escapes_every_field_outside_printable_ascii(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str]
) -> None:
    db_path = _head_db(tmp_path, name="d\x01\xe9.db")
    migration = make_extension(files={"001_\x7f\u20ac.sql": _PROBE_TABLE_SQL})
    config_path = _config_file(tmp_path, db_path, [migration], filename="c\n\u2028.yaml")

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "c"])

    expected = (
        f"Database {tmp_path}/d\\x01\\xe9.db has pending extension migrations "
        "(001_\\x7f\\u20ac.sql); 'recall' does not apply them. Apply them with ensure_schema() "
        "on a store opened with these manifests (from_config() does it), or run a write "
        f"command such as 'engrava --config {tmp_path}/c\\n\\u2028.yaml remember TEXT' first, "
        "then run 'recall' again.\n"
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr_bytes == expected.encode("ascii")


# --- what the extension check does with the state it finds ---------------------


@pytest.mark.parametrize(
    "scenario", ["empty_manifest", "files_removed", "summary_mismatch", "checksum_drift"]
)
def test_the_extension_check_through_the_command_line(
    runner: CliRunner, tmp_path: Path, make_extension: Callable[..., str], scenario: str
) -> None:
    applied = make_extension(files={"001_a.sql": _PROBE_TABLE_SQL})
    db_path = _head_db(tmp_path)
    _remember(runner, _config_file(tmp_path, db_path, [applied], filename="first.yaml"))
    manifests = {
        "empty_manifest": [applied, make_extension(name="other", files={})],
        "files_removed": [make_extension(files={})],
        "summary_mismatch": [applied],
        "checksum_drift": [make_extension(files={"001_a.sql": _MORE_TABLE_SQL})],
    }[scenario]
    if scenario == "summary_mismatch":
        conn = sqlite3.connect(db_path)
        conn.execute("UPDATE extension_schema_versions SET version = 3")
        conn.commit()
        conn.close()
    before = _logical_state(db_path)
    config_path = _config_file(tmp_path, db_path, manifests)

    result = runner.invoke(cli, ["--config", str(config_path), "recall", "essence"])

    if scenario == "empty_manifest":
        assert result.exit_code == 0, result.output
    else:
        _unexpected_extension_error(result)
    assert _logical_state(db_path) == before


# ---------------------------------------------------------------------------
# remember / link: never migrate an existing database's core schema on their own
# ---------------------------------------------------------------------------
#
# ``remember`` and ``link`` are allowed to create a database that is not there
# yet. A file that already exists is different: below head it needs
# ``engrava migrate`` (the one command that is asked to migrate), and above head
# it is newer than this build understands. Either way the database file is left
# exactly as it was found, on ``--db`` and under ``--config`` alike.

_WRITE_VERBS = ["remember", "link"]

_COUNT_SQL = {
    "thought": "SELECT COUNT(*) FROM thought",
    "edge": "SELECT COUNT(*) FROM edge",
}


def _write_args(verb: str, *, as_json: bool = False) -> list[str]:
    """One valid invocation of *verb*; ``link`` joins the two thoughts the fixtures hold."""
    args = (
        ["remember", "a new thought"]
        if verb == "remember"
        else [
            "link",
            "t-1",
            "t-2",
            "--type",
            "ASSOCIATED",
        ]
    )
    return [*args, "--json"] if as_json else args


def _rows_written_by(verb: str) -> str:
    """The table *verb* adds a row to."""
    return "thought" if verb == "remember" else "edge"


def _row_count(db_path: Path, table: str) -> int:
    conn = sqlite3.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True)
    try:
        row = conn.execute(_COUNT_SQL[table]).fetchone()
        return int(row[0])
    finally:
        conn.close()


def _add_thought_row(db_path: Path, thought_id: str) -> None:
    """Add a second thought to a fixture, so ``link t-1 t-2`` has both endpoints."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO thought (thought_id, thought_type, essence, content, "
            "priority, lifecycle_status) VALUES (?, 'OBSERVATION', 'e', 'c', 'P2', 'ACTIVE')",
            (thought_id,),
        )
        conn.commit()
    finally:
        conn.close()


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
@pytest.mark.parametrize("tier", _TIERS)
@pytest.mark.parametrize("verb", _WRITE_VERBS)
def test_write_verb_refuses_an_ahead_schema(
    runner: CliRunner, tmp_path: Path, verb: str, tier: str, as_json: bool
) -> None:
    db_path = _ahead_db(tmp_path)
    _add_thought_row(db_path, "t-2")
    before = _pinned_files_of(db_path)

    result = runner.invoke(
        cli, [*_target_args(tier, tmp_path, db_path), *_write_args(verb, as_json=as_json)]
    )

    assert _files_of(db_path) == before, (
        "a refused database must be left alone: same bytes, same modification time"
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr.strip() == _ahead_schema_refusal(_AHEAD_VERSION, command=verb)


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
@pytest.mark.parametrize("tier", _TIERS)
@pytest.mark.parametrize("verb", _WRITE_VERBS)
def test_write_verb_refuses_a_behind_schema_and_leaves_it_alone(
    runner: CliRunner, tmp_path: Path, verb: str, tier: str, as_json: bool
) -> None:
    """The refusal names ``engrava migrate``, for ``link`` too."""
    db_path = _behind_db(tmp_path)
    _add_thought_row(db_path, "t-2")
    table = _rows_written_by(verb)
    rows_before = _row_count(db_path, table)
    before = _pinned_files_of(db_path)

    result = runner.invoke(
        cli, [*_target_args(tier, tmp_path, db_path), *_write_args(verb, as_json=as_json)]
    )

    assert asyncio.run(_stamped_version(db_path)) == _BEHIND_VERSION, "must not migrate"
    assert _row_count(db_path, table) == rows_before, "must not add a row"
    assert _files_of(db_path) == before, (
        "a refused database must be left alone: same bytes, same modification time"
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr.strip() == _behind_schema_refusal(_BEHIND_VERSION, command=verb)


@pytest.mark.parametrize("tier", _TIERS)
@pytest.mark.parametrize("schema", ["ahead", "behind"])
def test_link_checks_the_schema_before_it_looks_for_its_endpoints(
    runner: CliRunner, tmp_path: Path, tier: str, schema: str
) -> None:
    """``t-2`` is not in the database: the schema refusal comes first, not exit 4."""
    db_path = _ahead_db(tmp_path) if schema == "ahead" else _behind_db(tmp_path)
    before = _pinned_files_of(db_path)

    result = runner.invoke(cli, [*_target_args(tier, tmp_path, db_path), *_write_args("link")])

    assert _files_of(db_path) == before, (
        "a refused database must be left alone: same bytes, same modification time"
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    expected = (
        _ahead_schema_refusal(_AHEAD_VERSION, command="link")
        if schema == "ahead"
        else _behind_schema_refusal(_BEHIND_VERSION, command="link")
    )
    assert result.stderr.strip() == expected


@pytest.mark.parametrize("tier", _TIERS)
@pytest.mark.parametrize("verb", _WRITE_VERBS)
def test_write_verb_runs_on_a_head_schema(
    runner: CliRunner, tmp_path: Path, verb: str, tier: str
) -> None:
    db_path = _head_db(tmp_path)
    _add_thought_row(db_path, "t-2")
    table = _rows_written_by(verb)
    rows_before = _row_count(db_path, table)

    result = runner.invoke(cli, [*_target_args(tier, tmp_path, db_path), *_write_args(verb)])

    assert _row_count(db_path, table) == rows_before + 1
    assert asyncio.run(_stamped_version(db_path)) == CORE_SCHEMA_HEAD_VERSION
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert result.stdout.strip(), "the new thought or edge id is printed"


@pytest.mark.parametrize("tier", _TIERS)
def test_remember_creates_an_absent_database_at_head(
    runner: CliRunner, tmp_path: Path, tier: str
) -> None:
    db_path = tmp_path / "nested" / "new.db"

    result = runner.invoke(cli, [*_target_args(tier, tmp_path, db_path), *_write_args("remember")])

    assert asyncio.run(_stamped_version(db_path)) == CORE_SCHEMA_HEAD_VERSION
    assert _row_count(db_path, "thought") == 1
    assert result.exit_code == 0, result.output
    assert result.stderr.strip() == f"Created database: {db_path}"


@pytest.mark.parametrize("tier", _TIERS)
def test_link_creates_an_absent_database_at_head(
    runner: CliRunner, tmp_path: Path, tier: str
) -> None:
    """The path is created and stamped at head; the endpoints it names do not exist yet."""
    db_path = tmp_path / "nested" / "new.db"

    result = runner.invoke(cli, [*_target_args(tier, tmp_path, db_path), *_write_args("link")])

    assert asyncio.run(_stamped_version(db_path)) == CORE_SCHEMA_HEAD_VERSION
    assert _row_count(db_path, "edge") == 0
    assert result.exit_code == 4, result.output
    assert f"Created database: {db_path}" in result.stderr


@pytest.mark.parametrize("tier", _TIERS)
def test_remember_initialises_a_zero_byte_file(
    runner: CliRunner, tmp_path: Path, tier: str
) -> None:
    """A file with no schema object and no stamp holds nothing to migrate."""
    db_path = tmp_path / "empty.db"
    db_path.touch()

    result = runner.invoke(cli, [*_target_args(tier, tmp_path, db_path), *_write_args("remember")])

    assert asyncio.run(_stamped_version(db_path)) == CORE_SCHEMA_HEAD_VERSION
    assert _row_count(db_path, "thought") == 1
    assert result.exit_code == 0, result.output
    assert result.stderr == "", "an existing path is not reported as created"


@pytest.mark.parametrize("tier", _TIERS)
def test_link_initialises_a_zero_byte_file(runner: CliRunner, tmp_path: Path, tier: str) -> None:
    db_path = tmp_path / "empty.db"
    db_path.touch()

    result = runner.invoke(cli, [*_target_args(tier, tmp_path, db_path), *_write_args("link")])

    assert asyncio.run(_stamped_version(db_path)) == CORE_SCHEMA_HEAD_VERSION
    assert result.exit_code == 4, result.output
    assert "does not reference an existing thought" in result.stderr


@pytest.mark.parametrize("tier", _TIERS)
def test_remember_refuses_an_unstamped_file_that_holds_a_table(
    runner: CliRunner, tmp_path: Path, tier: str
) -> None:
    """Only a file with no schema object at all is treated as new.

    A file stamped 0 that already carries a table may hold someone's rows; it is
    a schema below head like any other, and ``engrava migrate`` is what decides
    whether it can be brought forward.
    """
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE thought (thought_id TEXT PRIMARY KEY, essence TEXT)")
    conn.execute("INSERT INTO thought (thought_id, essence) VALUES ('legacy-1', 'kept')")
    conn.commit()
    conn.close()
    before = _pinned_files_of(db_path)

    result = runner.invoke(cli, [*_target_args(tier, tmp_path, db_path), *_write_args("remember")])

    assert _files_of(db_path) == before, (
        "a refused database must be left alone: same bytes, same modification time"
    )
    assert result.exit_code == 1, result.output
    assert result.stderr.strip() == _behind_schema_refusal(0, command="remember")


@pytest.mark.parametrize("tier", _TIERS)
def test_link_checks_its_arguments_before_it_looks_at_the_database(
    runner: CliRunner, tmp_path: Path, tier: str
) -> None:
    db_path = _behind_db(tmp_path)
    before = _pinned_files_of(db_path)

    result = runner.invoke(
        cli,
        [
            *_target_args(tier, tmp_path, db_path),
            *["link", "t-1", "t-2", "--type", "ASSOCIATED", "--weight", "2"],
        ],
    )

    assert _files_of(db_path) == before
    assert result.exit_code == 2, result.output
    assert "--weight" in result.stderr


# ---------------------------------------------------------------------------
# The default path (no --db, no --config) is checked like an explicit one
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("verb", ["recall", *_WRITE_VERBS])
def test_the_default_path_refuses_an_ahead_schema(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENGRAVA_DB", raising=False)
    db_path = _ahead_db(tmp_path, name="engrava.db")
    _add_thought_row(db_path, "t-2")
    before = _pinned_files_of(db_path)

    result = runner.invoke(cli, ["recall", "essence"] if verb == "recall" else _write_args(verb))

    assert _files_of(db_path) == before, "a refused database must be left alone"
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr.strip() == _ahead_schema_refusal(_AHEAD_VERSION, command=verb)


@pytest.mark.parametrize("verb", _WRITE_VERBS)
def test_the_default_path_refuses_a_behind_schema_for_a_write(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENGRAVA_DB", raising=False)
    db_path = _behind_db(tmp_path, name="engrava.db")
    _add_thought_row(db_path, "t-2")
    before = _pinned_files_of(db_path)

    result = runner.invoke(cli, _write_args(verb))

    assert asyncio.run(_stamped_version(db_path)) == _BEHIND_VERSION, "must not migrate"
    assert _files_of(db_path) == before, "a refused database must be left alone"
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr.strip() == _behind_schema_refusal(_BEHIND_VERSION, command=verb)


def test_the_default_path_warns_and_runs_recall_on_a_behind_schema(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENGRAVA_DB", raising=False)
    db_path = _behind_db(tmp_path, name="engrava.db")

    result = runner.invoke(cli, ["recall", "c"])

    assert asyncio.run(_stamped_version(db_path)) == _BEHIND_VERSION, "a read must not migrate"
    assert result.exit_code == 0, result.output
    assert result.stderr.strip() == (
        _behind_schema_warning(_BEHIND_VERSION, command="recall") + "\n" + N1_LINE
    )
