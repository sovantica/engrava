"""Two processes open one older database at once; every core step runs once.

The first open after an upgrade migrates, and two workers started together can
both find the database behind. Process B reads its starting state and is then
**held just before it would take the write lock**, which is where an
implementation that decides early has already taken its stale decision. Process
A then migrates the database to the end, and B is released against a database
that is already current. Both must succeed, the database must end at the head
version with the schema a fresh database has, and a counter on the step bodies
must show each one ran exactly once between the two.

The hold names two kinds of point so the same scenario also reproduces the
failure on the code that decides early: the first ``BEGIN IMMEDIATE``, and the
point where the early implementation took its decision (for the foreign-key
step the call that recreates the child tables, for the fresh bootstrap the
check that the file holds no rows). Nothing waits for its peer while it holds
the write lock.
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.exceptions import SchemaVersionError
from tests._migration_race_support import ChildSpec, record_statements, run_held_then_peer
from tests.test_migration_upgrade_chains import (
    _bootstrap_core_at_version,
    _capture_schema_shape,
    _new_fresh_db,
    _seed_legacy_rows,
)

if TYPE_CHECKING:
    from pathlib import Path

_HEAD = 22

_JOURNAL_MODES = ["wal", "delete"]

#: The peer writes a row once it has migrated, so that a fresh-bootstrap opener
#: that decides late finds a populated core table.
_PEER_ROW = (
    "INSERT INTO thought (thought_id, thought_type, essence, content, priority, "
    "lifecycle_status) VALUES ('peer-row', 'OBSERVATION', 'peer', 'peer', 'P2', 'ACTIVE')"
)


async def _create(path: Path, version: int, journal_mode: str) -> None:
    """Create ``path`` at core ``version`` (``0`` is an empty file) with legacy rows."""
    async with aiosqlite.connect(path) as db:
        await db.execute(f"PRAGMA journal_mode={journal_mode}")
        if version:
            await _bootstrap_core_at_version(db, version)
            await _seed_legacy_rows(db)


def _build(path: Path, version: int, journal_mode: str) -> None:
    """Create the database from a test that has no event loop."""
    asyncio.run(_create(path, version, journal_mode))


def _user_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def _thought_ids(path: Path) -> list[str]:
    conn = sqlite3.connect(path)
    try:
        return [row[0] for row in conn.execute("SELECT thought_id FROM thought ORDER BY 1")]
    finally:
        conn.close()


def _matches_a_fresh_database(path: Path) -> bool:
    """Whether ``path`` has the schema a fresh head database has (indexes included)."""

    async def _compare() -> bool:
        fresh = await _new_fresh_db()
        migrated = await aiosqlite.connect(path)
        migrated.row_factory = aiosqlite.Row
        try:
            expected = await _capture_schema_shape(fresh)
            return expected.semantic_equal(await _capture_schema_shape(migrated))
        finally:
            await fresh.close()
            await migrated.close()

    return asyncio.run(_compare())


def _total_step_runs(*results: dict[str, Any]) -> dict[str, int]:
    """Sum the per-step body counters of every process."""
    total: dict[str, int] = {}
    for result in results:
        for step, runs in result["counters"].items():
            total[step] = total.get(step, 0) + runs
    return total


#: ``(starting version, hold statements, hold methods)``: where the held process
#: stops. The second and third columns are what the early-deciding code reaches
#: first; the current code reaches ``BEGIN IMMEDIATE`` first in every row.
_SCENARIOS = [
    pytest.param(21, ("BEGIN IMMEDIATE",), (), id="from-v21"),
    pytest.param(
        11,
        ("BEGIN IMMEDIATE", "SAVEPOINT recreate_fk"),
        ("_recreate_child_tables_with_fk_atomically",),
        id="from-v11-fk-step",
    ),
    pytest.param(0, ("BEGIN IMMEDIATE",), ("_has_any_core_table",), id="from-v0-bootstrap"),
]


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
@pytest.mark.parametrize(("version", "hold_statements", "hold_methods"), _SCENARIOS)
def test_a_peer_that_migrated_first_is_found_and_no_step_runs_twice(
    tmp_path: Path,
    version: int,
    hold_statements: tuple[str, ...],
    hold_methods: tuple[str, ...],
    journal_mode: str,
) -> None:
    db_path = tmp_path / "race.db"
    _build(db_path, version, journal_mode)
    after_open = (_PEER_ROW,) if version == 0 else ()

    held, peer = run_held_then_peer(
        ChildSpec(
            "core",
            str(db_path),
            hold_statements=hold_statements,
            hold_methods=hold_methods,
        ),
        ChildSpec("core", str(db_path), after_open_sql=after_open),
        tmp_path,
    )

    assert peer["error"] is None, peer["error"]
    assert held["error"] is None, held["error"]
    assert _user_version(db_path) == _HEAD
    assert _matches_a_fresh_database(db_path)
    expected_steps = {str(step): 1 for step in range(max(version, 2) + 1, _HEAD + 1)}
    if version == 0:
        expected_steps = {}
    assert _total_step_runs(held, peer) == expected_steps
    # The held process found the work done: none of its step bodies ran.
    assert held["counters"] == {}
    if version == 0:
        assert _thought_ids(db_path) == ["peer-row"]
    else:
        assert _thought_ids(db_path) == ["t-1", "t-2"]
    # The hold sat just before the lock was taken, with no lock held by the
    # held process: the point where its read of the old state was already stale.
    assert held["held_at"] == "statement BEGIN IMMEDIATE"


# ---------------------------------------------------------------------------
# Separate instrumentation: the protected reads happen after the lock is taken
# ---------------------------------------------------------------------------


async def _open_file(path: Path) -> aiosqlite.Connection:
    conn = await aiosqlite.connect(path)
    conn.row_factory = aiosqlite.Row
    return conn


def _statements_between(statements: list[str], start: int, end: int) -> list[str]:
    return statements[start + 1 : end]


async def test_every_step_re_reads_the_version_inside_its_own_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After each ``BEGIN IMMEDIATE`` the first statement is the version re-read.

    The decision to run or skip a step is taken from that read, so it must come
    after the lock and before the step body's own statements. The stamp follows
    the body and precedes the commit.
    """

    db_path = tmp_path / "order.db"
    await _create(db_path, 19, "wal")
    statements = record_statements(monkeypatch)
    conn = await _open_file(db_path)
    try:
        await SqliteEngravaCore(conn).ensure_schema()
    finally:
        await conn.close()

    begins = [i for i, text in enumerate(statements) if text == "BEGIN IMMEDIATE"]
    assert len(begins) == _HEAD - 19
    for begin in begins:
        assert statements[begin + 1] == "PRAGMA user_version"
        commit = statements.index("commit", begin)
        stamps = [
            text
            for text in _statements_between(statements, begin, commit)
            if text.startswith("PRAGMA user_version =")
        ]
        assert len(stamps) == 1
        assert statements[commit - 1] == stamps[0]


async def test_the_foreign_key_step_reads_child_table_state_only_under_its_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforcement goes off first, then the lock, and only then the presence checks."""

    db_path = tmp_path / "fk-order.db"
    await _create(db_path, 11, "wal")
    statements = record_statements(monkeypatch)
    conn = await _open_file(db_path)
    try:
        await SqliteEngravaCore(conn).ensure_schema()
    finally:
        await conn.close()

    off = statements.index("PRAGMA foreign_keys=OFF")
    begin = statements.index("BEGIN IMMEDIATE")
    assert off < begin
    before_lock = statements[off:begin]
    assert not [
        text for text in before_lock if "sqlite_master" in text or "foreign_key_list" in text
    ]
    assert statements[begin + 1] == "PRAGMA user_version"
    commit = statements.index("commit", begin)
    reads = [
        text
        for text in statements[begin + 1 : commit]
        if "foreign_key_list" in text or "sqlite_master" in text
    ]
    assert reads, "the presence checks must run, and run inside the lock"
    assert "PRAGMA foreign_keys=ON" in statements[commit:]


# ---------------------------------------------------------------------------
# What the under-lock re-read decides, with the first read made stale on purpose
# ---------------------------------------------------------------------------


def _stale_first_read(monkeypatch: pytest.MonkeyPatch, stale: int) -> None:
    """Make the open's first version read report ``stale`` once; later reads are real."""
    from engrava.infrastructure.sqlite.core.migrator import CoreSchemaMigrator

    real = CoreSchemaMigrator._read_user_version
    reads: list[int] = []

    async def _read(self: CoreSchemaMigrator) -> int:
        reads.append(1)
        return stale if len(reads) == 1 else await real(self)

    monkeypatch.setattr(CoreSchemaMigrator, "_read_user_version", _read)


async def test_a_step_that_finds_the_database_newer_than_head_refuses_and_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A peer stamped a version this build does not know between the read and the lock."""
    db_path = tmp_path / "newer.db"
    await _create(db_path, 21, "wal")
    conn = sqlite3.connect(db_path)
    conn.execute(f"PRAGMA user_version = {_HEAD + 1}")
    conn.close()
    _stale_first_read(monkeypatch, 21)

    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        with pytest.raises(SchemaVersionError) as refused:
            await SqliteEngravaCore(db).ensure_schema()
        assert db.in_transaction is False

    assert refused.value.reason == "newer_than_head"
    assert _user_version(db_path) == _HEAD + 1


async def test_a_bootstrap_that_finds_a_stamped_database_continues_from_its_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The re-read under the bootstrap's lock sends the open down the incremental path."""
    db_path = tmp_path / "stamped.db"
    await _create(db_path, 15, "wal")
    _stale_first_read(monkeypatch, 0)
    statements = record_statements(monkeypatch)

    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        await SqliteEngravaCore(db).ensure_schema()
    opened = list(statements)

    # No statement of the bootstrap script ran: the existing tables were not re-declared.
    assert not [text for text in opened if "CREATE TABLE IF NOT EXISTS thought (" in text]
    assert _user_version(db_path) == _HEAD
    assert await asyncio.to_thread(_matches_a_fresh_database, db_path) is True
    assert _thought_ids(db_path) == ["t-1", "t-2"]


async def test_a_bootstrap_that_finds_the_database_newer_than_head_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "bootstrap-newer.db"
    await _create(db_path, 21, "wal")
    conn = sqlite3.connect(db_path)
    conn.execute(f"PRAGMA user_version = {_HEAD + 1}")
    conn.close()
    _stale_first_read(monkeypatch, 0)

    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        with pytest.raises(SchemaVersionError) as refused:
            await SqliteEngravaCore(db).ensure_schema()
        assert db.in_transaction is False

    assert refused.value.reason == "newer_than_head"
    assert _user_version(db_path) == _HEAD + 1
