"""An open that has nothing to migrate takes no write lock, so it never waits behind a writer.

A peer holding ``BEGIN IMMEDIATE`` (and not committing) is the worst case for an
open that locks: it would wait out the busy handler and then retry for up to the
open's budget. An open of a database that is already current must not notice
that peer at all. For the core ladder that means no ``BEGIN IMMEDIATE`` once
``user_version`` is at head; for an extension, one read outside any transaction
that finds every migration recorded and matching the manifest. Any other
finding goes to the locked units, which read everything again under the lock.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.exceptions import ExtensionMigrationError
from engrava.infrastructure.sqlite.extension_migrations import ExtensionMigrationRunner
from tests._migration_race_support import ChildSpec, record_statements, run_against_peer_lock
from tests.test_migration_race_extensions import (
    _NAME,
    _create,
    _manifest,
    _migrations,
    _Recorded,
)

if TYPE_CHECKING:
    from pathlib import Path

#: An open that waits for the peer cannot finish inside this; one that does not, does.
_QUICK_SECONDS = 2.0

#: The opener's own busy wait, much shorter than the time the peer holds on for.
_BUSY_SECONDS = 0.2

#: How long the peer keeps its lock when the open is expected to wait for it.
_HOLD_SECONDS = 1.0


def _hold_write_lock(path: Path) -> sqlite3.Connection:
    """A peer that has taken the write lock and does not commit."""
    peer = sqlite3.connect(path, timeout=0, isolation_level=None)
    peer.execute("BEGIN IMMEDIATE")
    return peer


def _release(peer: sqlite3.Connection) -> None:
    peer.execute("ROLLBACK")
    peer.close()


async def _open(
    path: Path,
    files: list[Path] | None,
    *,
    busy_seconds: float = 5.0,
    bound: float = _QUICK_SECONDS,
) -> float:
    """``ensure_schema`` on a new connection, within ``bound``; returns the seconds it took."""
    manifests = [] if files is None else [_manifest(files)]
    started = time.monotonic()
    async with aiosqlite.connect(path, timeout=busy_seconds) as db:
        db.row_factory = aiosqlite.Row
        await asyncio.wait_for(
            SqliteEngravaCore(db, manifests=manifests).ensure_schema(), timeout=bound
        )
    return time.monotonic() - started


# ---------------------------------------------------------------------------
# Nothing to do: no write lock
# ---------------------------------------------------------------------------


async def test_a_current_database_with_manifests_is_opened_without_a_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _migrations(tmp_path)
    db_path = tmp_path / "current.db"
    await _create(db_path, "wal", files)
    peer = _hold_write_lock(db_path)
    statements = record_statements(monkeypatch)
    try:
        elapsed = await _open(db_path, files)
    finally:
        _release(peer)

    assert "BEGIN IMMEDIATE" not in statements
    assert elapsed < _QUICK_SECONDS


async def test_a_current_database_without_manifests_is_opened_without_a_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "core-current.db"
    await _create(db_path, "wal", [])
    peer = _hold_write_lock(db_path)
    statements = record_statements(monkeypatch)
    try:
        elapsed = await _open(db_path, None)
    finally:
        _release(peer)

    assert "BEGIN IMMEDIATE" not in statements
    assert elapsed < _QUICK_SECONDS


def test_the_fast_read_is_retried_when_a_peer_holds_the_file_exclusively(tmp_path: Path) -> None:
    """In rollback-journal mode an exclusive peer blocks even a read; it is waited out.

    The opener is held just before the fast path's first read, so it is that read
    (not the open's earlier version read) which meets the peer's lock.
    """
    files = _migrations(tmp_path)
    db_path = tmp_path / "exclusive.db"
    asyncio.run(_create(db_path, "delete", files))
    first_read = "SELECT name FROM sqlite_master WHERE type='table' AND name IN"

    result = run_against_peer_lock(
        ChildSpec(
            "extension",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            hold_statements=(first_read,),
            extension_name=_NAME,
            extension_files=tuple(str(path) for path in files),
            trace=True,
        ),
        db_path,
        tmp_path,
        peer_statements=("BEGIN EXCLUSIVE",),
        hold_seconds=_HOLD_SECONDS,
    )

    assert result["error"] is None, result["error"]
    assert sum(1 for text in result["trace"] if text.startswith(first_read)) >= 2
    assert "BEGIN IMMEDIATE" not in result["trace"]


# ---------------------------------------------------------------------------
# Work to do: the locked path still runs and waits
# ---------------------------------------------------------------------------


async def test_an_open_with_a_pending_migration_waits_for_the_peer_and_applies_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _migrations(tmp_path)
    db_path = tmp_path / "pending.db"
    await _create(db_path, "wal", files[:2])
    peer = _hold_write_lock(db_path)
    release = asyncio.get_running_loop().call_later(_HOLD_SECONDS, peer.execute, "ROLLBACK")
    statements = record_statements(monkeypatch)
    try:
        elapsed = await _open(db_path, files, busy_seconds=_BUSY_SECONDS, bound=20.0)
    finally:
        release.cancel()
        peer.close()

    assert "BEGIN IMMEDIATE" in statements
    assert elapsed >= _HOLD_SECONDS * 0.5
    recorded = _Recorded(db_path)
    assert recorded.history == [(1, "001_init.sql"), (2, "002_two.sql"), (3, "003_three.sql")]
    assert recorded.run_log == ["001", "002", "003"]


# ---------------------------------------------------------------------------
# What the fast read finds that is not "current"
# ---------------------------------------------------------------------------


async def _apply(path: Path, files: list[Path]) -> None:
    """Apply ``files`` with a bare runner on a new connection."""
    async with aiosqlite.connect(path) as db:
        db.row_factory = aiosqlite.Row
        await ExtensionMigrationRunner().apply_pending(_manifest(files), db)


async def _error_of(
    path: Path,
    files: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    *,
    fast_path: bool,
) -> tuple[ExtensionMigrationError, list[str]]:
    """The error ``apply_pending`` raises, with the fast path on or forced off."""
    if not fast_path:

        async def _never_current(*_args: object, **_kwargs: object) -> bool:
            return False

        monkeypatch.setattr(ExtensionMigrationRunner, "_is_up_to_date", _never_current)
    statements = record_statements(monkeypatch)
    with pytest.raises(ExtensionMigrationError) as raised:
        await _apply(path, files)
    return raised.value, statements


@pytest.mark.parametrize("fast_path", [True, False], ids=["fast-path", "locked-path"])
async def test_drift_is_the_same_error_on_the_fast_path_and_the_locked_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast_path: bool
) -> None:
    files = _migrations(tmp_path)
    db_path = tmp_path / "drift.db"
    await _create(db_path, "wal", files)
    files[0].write_text("CREATE TABLE ext_run_log (migration TEXT, extra TEXT);", encoding="utf-8")

    error, statements = await _error_of(db_path, files, monkeypatch, fast_path=fast_path)

    assert "Historical migration drift: migration #1" in error.message
    assert "checksum mismatch" in error.message
    assert error.migration_file == "001_init.sql"
    assert ("BEGIN IMMEDIATE" in statements) is (not fast_path)


@pytest.mark.parametrize("fast_path", [True, False], ids=["fast-path", "locked-path"])
async def test_a_downgrade_is_the_same_error_on_the_fast_path_and_the_locked_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast_path: bool
) -> None:
    files = _migrations(tmp_path)
    db_path = tmp_path / "downgrade.db"
    await _create(db_path, "wal", files)

    error, statements = await _error_of(db_path, files[:2], monkeypatch, fast_path=fast_path)

    assert "Extension downgrade detected" in error.message
    assert "records 3 applied migration(s)" in error.message
    assert ("BEGIN IMMEDIATE" in statements) is (not fast_path)


async def test_a_summary_that_disagrees_with_the_history_is_left_to_the_locked_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The summary is read in its own statement and may lag a peer; the lock decides."""
    files = _migrations(tmp_path)
    db_path = tmp_path / "summary.db"
    await _create(db_path, "wal", files)
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE extension_schema_versions SET version = 1")
    conn.commit()
    conn.close()

    error, statements = await _error_of(db_path, files, monkeypatch, fast_path=True)

    assert "Inconsistent migration bookkeeping" in error.message
    assert "BEGIN IMMEDIATE" in statements


async def test_a_database_without_bookkeeping_goes_to_the_locked_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _migrations(tmp_path)
    db_path = tmp_path / "fresh.db"
    await _create(db_path, "wal", [])
    statements = record_statements(monkeypatch)

    await _open(db_path, files)

    assert "BEGIN IMMEDIATE" in statements
    assert _Recorded(db_path).history == [
        (1, "001_init.sql"),
        (2, "002_two.sql"),
        (3, "003_three.sql"),
    ]
