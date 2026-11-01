"""Two processes open one database with pending extension migrations at once.

The migrations of an extension are recorded in an append-only history. Two
workers that both read it before either wrote could each decide that the same
migration was pending: the second then re-ran a migration, hit the history's
uniqueness after the DDL had run, or failed a summary check against a history a
peer had just extended. Every decision (the bookkeeping setup, the history, the
summary, drift, downgrade and each pending migration) is now taken under the
write lock, and each migration still commits on its own so a prefix that
succeeded stays durable when a later one fails.

Each migration body appends a row to ``ext_run_log``, so a body that ran twice
leaves two rows.
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.exceptions import ExtensionMigrationError
from engrava.domain.manifest import ExtensionManifest
from engrava.domain.protocols.hooks import DefaultEngravaHooks
from engrava.infrastructure.sqlite.extension_migrations import ExtensionMigrationRunner
from tests._migration_race_support import ChildSpec, record_statements, run_held_then_peer

if TYPE_CHECKING:
    from pathlib import Path

_NAME = "race-ext"
_JOURNAL_MODES = ["wal", "delete"]

_FIRST = (
    "CREATE TABLE ext_run_log (migration TEXT NOT NULL);\nINSERT INTO ext_run_log VALUES ('001');"
)
_SECOND = "CREATE TABLE ext_two (id TEXT PRIMARY KEY);\nINSERT INTO ext_run_log VALUES ('002');"
_THIRD = "CREATE TABLE ext_three (id TEXT PRIMARY KEY);\nINSERT INTO ext_run_log VALUES ('003');"


def _migrations(directory: Path, *, third: str = _THIRD) -> list[Path]:
    """Write the three migration files and return them in order."""
    files = []
    for name, sql in (("001_init.sql", _FIRST), ("002_two.sql", _SECOND), ("003_three.sql", third)):
        path = directory / name
        path.write_text(sql, encoding="utf-8")
        files.append(path)
    return files


def _manifest(files: list[Path]) -> ExtensionManifest:
    return ExtensionManifest(
        name=_NAME,
        version="1.0.0",
        hooks_class=DefaultEngravaHooks,
        schema_migrations=files,
    )


async def _create(path: Path, journal_mode: str, applied: list[Path]) -> None:
    """Create a head database with ``applied`` already applied for the extension."""
    async with aiosqlite.connect(path) as db:
        await db.execute(f"PRAGMA journal_mode={journal_mode}")
        await SqliteEngravaCore(db, manifests=[_manifest(applied)]).ensure_schema()


class _Recorded:
    """What a separate connection finds on disk."""

    def __init__(self, path: Path) -> None:
        conn = sqlite3.connect(path, timeout=0)
        try:
            self.run_log = [row[0] for row in conn.execute("SELECT migration FROM ext_run_log")]
            self.history = [
                tuple(row)
                for row in conn.execute(
                    "SELECT migration_index, migration_file FROM extension_schema_migrations "
                    "WHERE extension_name = ? ORDER BY migration_index",
                    (_NAME,),
                )
            ]
            summary = conn.execute(
                "SELECT version FROM extension_schema_versions WHERE extension_name = ?",
                (_NAME,),
            ).fetchone()
            self.summary = None if summary is None else summary[0]
        finally:
            conn.close()


def _lock_is_free(path: Path) -> bool:
    """Whether a separate connection can take the write lock at once."""
    conn = sqlite3.connect(path, timeout=0, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ROLLBACK")
    except sqlite3.OperationalError:
        return False
    finally:
        conn.close()
    return True


# ---------------------------------------------------------------------------
# Two processes, forced interleaving
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
def test_a_peer_that_applied_both_pending_migrations_is_found_not_rerun(
    tmp_path: Path, journal_mode: str
) -> None:
    files = _migrations(tmp_path)
    db_path = tmp_path / "race.db"
    asyncio.run(_create(db_path, journal_mode, files[:1]))
    paths = tuple(str(path) for path in files)

    held, peer = run_held_then_peer(
        ChildSpec(
            "extension",
            str(db_path),
            hold_statements=("BEGIN IMMEDIATE", "SAVEPOINT ext_mig_"),
            extension_name=_NAME,
            extension_files=paths,
        ),
        ChildSpec("extension", str(db_path), extension_name=_NAME, extension_files=paths),
        tmp_path,
    )

    assert peer["error"] is None, peer["error"]
    assert held["error"] is None, held["error"]
    recorded = _Recorded(db_path)
    assert recorded.history == [(1, "001_init.sql"), (2, "002_two.sql"), (3, "003_three.sql")]
    assert recorded.summary == 3
    assert recorded.run_log == ["001", "002", "003"]
    # The held process stopped before its lock, not holding one.
    assert held["held_at"] == "statement BEGIN IMMEDIATE"


# ---------------------------------------------------------------------------
# A successful prefix stays durable when a later migration fails or is cancelled
# ---------------------------------------------------------------------------

_FAILING_THIRD = (
    "INSERT INTO ext_run_log VALUES ('003');\nINSERT INTO table_that_is_not_there VALUES (1);"
)
_CANCELLED_THIRD = (
    "INSERT INTO ext_run_log VALUES ('003');\nINSERT INTO ext_cancel_marker VALUES (1);"
)


async def _apply_from_empty(
    path: Path,
    journal_mode: str,
    files: list[Path],
    *,
    cancel: bool,
) -> tuple[BaseException | None, bool]:
    """Apply ``files`` to a head database; return what was raised and ``in_transaction``.

    With ``cancel`` set, a cancellation is delivered on the second statement of
    the third file (the first statement already ran, so there is something to
    undo).
    """
    await _create(path, journal_mode, [])
    db = await aiosqlite.connect(path)
    db.row_factory = aiosqlite.Row
    real_execute = db.execute
    caught: BaseException | None = None

    async def _execute(sql: str, *args: object, **kwargs: object) -> object:
        if cancel and "INSERT INTO ext_cancel_marker" in sql:
            raise asyncio.CancelledError
        return await real_execute(sql, *args, **kwargs)

    try:
        db.execute = _execute  # type: ignore[method-assign]
        try:
            await ExtensionMigrationRunner().apply_pending(_manifest(files), db)
        except BaseException as exc:  # noqa: BLE001 - the test classifies it
            caught = exc
        return caught, db.in_transaction
    finally:
        db.execute = real_execute  # type: ignore[method-assign]
        await db.close()


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
def test_a_failing_second_migration_leaves_the_first_durable_and_nothing_open(
    tmp_path: Path, journal_mode: str
) -> None:
    """Migrations 1 and 2 apply and commit; 3 fails; 1 and 2 are on disk, the lock is free."""
    files = _migrations(tmp_path, third=_FAILING_THIRD)
    db_path = tmp_path / "prefix.db"

    caught, in_transaction = asyncio.run(
        _apply_from_empty(db_path, journal_mode, files, cancel=False)
    )

    assert isinstance(caught, ExtensionMigrationError)
    assert caught.migration_file == "003_three.sql"
    assert in_transaction is False
    recorded = _Recorded(db_path)
    assert recorded.history == [(1, "001_init.sql"), (2, "002_two.sql")]
    assert recorded.summary == 2
    assert recorded.run_log == ["001", "002"]
    assert _lock_is_free(db_path)


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
def test_a_cancellation_inside_the_third_migration_leaves_the_earlier_ones_durable(
    tmp_path: Path, journal_mode: str
) -> None:
    """The same, with a cancellation delivered inside the failing migration."""
    files = _migrations(tmp_path, third=_CANCELLED_THIRD)
    db_path = tmp_path / "prefix-cancel.db"

    caught, in_transaction = asyncio.run(
        _apply_from_empty(db_path, journal_mode, files, cancel=True)
    )

    assert isinstance(caught, asyncio.CancelledError)
    assert in_transaction is False
    recorded = _Recorded(db_path)
    assert recorded.history == [(1, "001_init.sql"), (2, "002_two.sql")]
    assert recorded.summary == 2
    assert recorded.run_log == ["001", "002"]
    assert _lock_is_free(db_path)


# ---------------------------------------------------------------------------
# Separate instrumentation: every bookkeeping read is inside a lock
# ---------------------------------------------------------------------------


async def test_every_decision_and_write_runs_inside_a_write_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside a lock the runner only reads; the setup, the checks and the writes are locked.

    The reads before the first lock are the fast path's look at whether anything
    is pending (here one migration is). Everything that decides or writes, the
    bookkeeping DDL, the history load again, the savepoints, runs between a lock
    and its commit.
    """
    files = _migrations(tmp_path)
    db_path = tmp_path / "order.db"
    await _create(db_path, "wal", files[:1])
    statements = record_statements(monkeypatch)
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        await ExtensionMigrationRunner().apply_pending(_manifest(files), db)

    first_lock = statements.index("BEGIN IMMEDIATE")
    unlocked_reads = statements[:first_lock]
    assert unlocked_reads, "the fast path reads before it decides to take a lock"
    # Reads only; the first budgeted statement also reads the connection's busy timeout.
    assert all(text.startswith(("SELECT", "PRAGMA busy_timeout")) for text in unlocked_reads)

    inside = False
    units = 0
    for text in statements[first_lock:]:
        if text == "BEGIN IMMEDIATE":
            inside = True
            units += 1
        elif text in {"commit", "rollback"}:
            inside = False
        else:
            assert inside, f"{text!r} ran outside a write transaction"
    # Setup, preflight, then one unit for each of the two pending migrations.
    assert units == 4
    for begin, text in enumerate(statements):
        if text == "BEGIN IMMEDIATE":
            following = statements[begin + 1]
            assert following.startswith(("CREATE TABLE IF NOT EXISTS", "SELECT"))


# ---------------------------------------------------------------------------
# A transaction the caller already holds keeps the old behaviour
# ---------------------------------------------------------------------------


async def test_with_a_caller_transaction_open_nothing_takes_a_lock_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _migrations(tmp_path)
    db_path = tmp_path / "caller.db"
    await _create(db_path, "wal", [])
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        await db.execute("CREATE TABLE caller_marker (id INTEGER)")
        await db.execute("BEGIN")
        await db.execute("INSERT INTO caller_marker VALUES (1)")
        statements = record_statements(monkeypatch)

        await ExtensionMigrationRunner().apply_pending(_manifest(files), db)

        assert "BEGIN IMMEDIATE" not in statements
        # Each migration commits as it completes, the caller's transaction included.
        assert statements.count("commit") == len(files)
        assert db.in_transaction is False
    assert _Recorded(db_path).history == [
        (1, "001_init.sql"),
        (2, "002_two.sql"),
        (3, "003_three.sql"),
    ]
