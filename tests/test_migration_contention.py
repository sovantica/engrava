"""A migrating open waits out a peer's lock, within one budget, and never re-runs a body.

SQLite's busy handler waits once and gives up, with no fairness between waiters.
The upgrade retries, at the points where a retry is safe: ``BEGIN IMMEDIATE``
that did not start, ``COMMIT`` that left its transaction open, and the
statements outside a transaction that a migrating open makes (the connection
pragmas, the first version read, the FTS probe). All of them draw on one
cumulative budget per open; when it is spent the open rolls back what it holds
and raises ``WriteContentionError`` naming the step.

Every case runs the opener in a spawned child that is **held before it would
take its lock**; the test process, as the peer, then takes the lock, releases
the child and keeps the lock for a bounded time. The opener's own busy wait is
shortened to 0.2 s, so a peer that holds for a second is "past one busy
interval" yet inside a budget of a minute. Nothing the opener waits on is a
signal from the peer, and the peer never waits for the opener while it holds
anything.
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from tests._migration_race_support import ChildSpec, run_against_peer_lock
from tests.test_migration_race_core import _create, _user_version

if TYPE_CHECKING:
    from pathlib import Path

_HEAD = 22

#: The opener's own busy wait, much shorter than the time a peer holds on for.
_BUSY_SECONDS = 0.2

#: How long the peer keeps its lock: several busy intervals, well inside the budget.
_HOLD_SECONDS = 1.0

_JOURNAL_MODES = ["wal", "delete"]

_BEGIN = ("BEGIN IMMEDIATE",)


def _count(result: dict[str, Any], statement: str) -> int:
    """How many times the child issued a statement that starts with ``statement``."""
    return sum(1 for text in result["trace"] if text.startswith(statement))


# ---------------------------------------------------------------------------
# BEGIN IMMEDIATE: retried after the busy handler gives up
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
def test_begin_is_retried_while_a_peer_holds_the_write_lock_past_one_busy_interval(
    tmp_path: Path, journal_mode: str
) -> None:
    db_path = tmp_path / "begin.db"
    asyncio.run(_create(db_path, 21, journal_mode))

    result = run_against_peer_lock(
        ChildSpec(
            "core",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            hold_statements=_BEGIN,
            trace=True,
        ),
        db_path,
        tmp_path,
        peer_statements=_BEGIN,
        hold_seconds=_HOLD_SECONDS,
    )

    assert result["error"] is None, result["error"]
    assert _user_version(db_path) == _HEAD
    assert result["counters"] == {"22": 1}
    # The first attempt met the peer's lock and gave up; the open issued it again.
    assert _count(result, "BEGIN IMMEDIATE") >= 2


# ---------------------------------------------------------------------------
# COMMIT: retried on the same transaction, the body never re-run
# ---------------------------------------------------------------------------


def test_a_busy_commit_is_retried_on_the_same_transaction_and_the_body_runs_once(
    tmp_path: Path,
) -> None:
    """A reader's snapshot blocks a rollback-journal commit until it ends."""
    db_path = tmp_path / "commit.db"
    asyncio.run(_create(db_path, 21, "delete"))

    result = run_against_peer_lock(
        ChildSpec(
            "core",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            hold_statements=_BEGIN,
            trace=True,
        ),
        db_path,
        tmp_path,
        peer_statements=("BEGIN", "SELECT COUNT(*) FROM thought"),
        hold_seconds=_HOLD_SECONDS,
    )

    assert result["error"] is None, result["error"]
    assert _user_version(db_path) == _HEAD
    # One transaction, one body run, and no rollback: the same COMMIT went again.
    assert result["counters"] == {"22": 1}
    assert _count(result, "BEGIN IMMEDIATE") == 1
    assert _count(result, "rollback") == 0
    assert _count(result, "commit") >= 2


# ---------------------------------------------------------------------------
# The budget runs out: typed error, nothing left open
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
def test_a_peer_that_holds_past_the_budget_fails_the_open_and_a_later_open_converges(
    tmp_path: Path, journal_mode: str
) -> None:
    db_path = tmp_path / "budget.db"
    asyncio.run(_create(db_path, 21, journal_mode))

    result = run_against_peer_lock(
        ChildSpec(
            "core",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            budget_seconds=1.0,
            hold_statements=_BEGIN,
        ),
        db_path,
        tmp_path,
        peer_statements=_BEGIN,
        hold_seconds=3.0,
    )

    assert _user_version(db_path) == 21
    assert result["counters"] == {}
    assert result["in_transaction_after"] is False
    assert result["error"]["type"] == "WriteContentionError"
    assert "core migration to schema version 22" in result["error"]["message"]

    async def _later_open() -> int:
        async with aiosqlite.connect(db_path) as db:
            db.row_factory = aiosqlite.Row
            await SqliteEngravaCore(db).ensure_schema()
        return _user_version(db_path)

    assert asyncio.run(_later_open()) == _HEAD


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
def test_the_budget_is_cumulative_across_the_transactions_of_one_open(
    tmp_path: Path, journal_mode: str
) -> None:
    """Each hold is inside the budget; their sum is not, so a later step is the one to fail."""
    db_path = tmp_path / "cumulative.db"
    asyncio.run(_create(db_path, 19, journal_mode))

    result = run_against_peer_lock(
        ChildSpec(
            "core",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            budget_seconds=1.5,
            hold_statements=_BEGIN,
            hold_every=True,
        ),
        db_path,
        tmp_path,
        peer_statements=_BEGIN,
        hold_seconds=1.0,
        max_holds=3,
    )

    assert result["error"]["type"] == "WriteContentionError"
    assert "core migration to schema version 21" in result["error"]["message"]
    # The step before it waited out its hold and committed; this one never started.
    assert _user_version(db_path) == 20
    assert result["counters"] == {"20": 1}
    assert result["held_count"] == 2
    assert result["in_transaction_after"] is False


def test_a_commit_that_stays_busy_past_the_budget_rolls_back_and_is_typed(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "commit-budget.db"
    asyncio.run(_create(db_path, 21, "delete"))

    result = run_against_peer_lock(
        ChildSpec(
            "core",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            budget_seconds=1.0,
            hold_statements=_BEGIN,
            trace=True,
        ),
        db_path,
        tmp_path,
        peer_statements=("BEGIN", "SELECT COUNT(*) FROM thought"),
        hold_seconds=3.0,
    )

    assert result["error"]["type"] == "WriteContentionError"
    assert "core migration to schema version 22" in result["error"]["message"]
    # The body ran once, was rolled back, and left the version where it was.
    assert result["counters"] == {"22": 1}
    assert _count(result, "rollback") >= 1
    assert result["in_transaction_after"] is False
    assert _user_version(db_path) == 21
    conn = sqlite3.connect(db_path)
    try:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE name = 'idx_thought_cycle_id'"
            )
        }
    finally:
        conn.close()
    assert indexes == set()


# ---------------------------------------------------------------------------
# Rollback-journal mode: a peer holds the file exclusively (a spilled cache)
# ---------------------------------------------------------------------------

_FTS_PROBE = "SELECT 1 FROM sqlite_master WHERE type='table' AND name='thought_fts'"

#: Where the opener is held, and so where the peer's exclusive lock meets it.
_FACTORY_POINTS = [
    pytest.param("PRAGMA synchronous", id="connection-pragma"),
    pytest.param("PRAGMA user_version", id="first-version-read"),
    pytest.param(_FTS_PROBE, id="fts-probe"),
]


async def _create_head(path: Path) -> None:
    """Create a head database in rollback-journal mode."""
    async with aiosqlite.connect(path) as db:
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA journal_mode=delete")
        await SqliteEngravaCore(db).ensure_schema()


def _journal_mode(path: Path) -> str:
    conn = sqlite3.connect(path)
    try:
        return str(conn.execute("PRAGMA journal_mode").fetchone()[0])
    finally:
        conn.close()


@pytest.mark.parametrize("hold_at", _FACTORY_POINTS)
def test_the_factory_retries_while_a_peer_holds_the_file_exclusively(
    tmp_path: Path, hold_at: str
) -> None:
    db_path = tmp_path / "factory.db"
    asyncio.run(_create_head(db_path))
    config = tmp_path / "engrava.yaml"
    config.write_text(f"database:\n  path: {db_path}\n  wal_mode: false\n", encoding="utf-8")

    result = run_against_peer_lock(
        ChildSpec(
            "factory",
            str(db_path),
            config_path=str(config),
            busy_seconds=_BUSY_SECONDS,
            hold_statements=(hold_at,),
            trace=True,
        ),
        db_path,
        tmp_path,
        peer_statements=("BEGIN EXCLUSIVE",),
        hold_seconds=_HOLD_SECONDS,
    )

    assert result["error"] is None, result["error"]
    # The statement met the peer's lock, gave up, and was issued again.
    assert _count(result, hold_at) >= 2
    assert _user_version(db_path) == _HEAD
    assert _journal_mode(db_path) == "delete"


def test_cli_migrate_retries_its_wal_switch_while_a_peer_holds_the_file_exclusively(
    tmp_path: Path,
) -> None:
    """``migrate`` switches to WAL before it reads anything, so the switch meets the lock."""
    db_path = tmp_path / "cli.db"
    asyncio.run(_create_head(db_path))

    result = run_against_peer_lock(
        ChildSpec(
            "cli",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            hold_statements=("PRAGMA journal_mode = WAL",),
            trace=True,
        ),
        db_path,
        tmp_path,
        peer_statements=("BEGIN EXCLUSIVE",),
        hold_seconds=_HOLD_SECONDS,
    )

    assert result["error"] is None, result["error"]
    assert result["exit_code"] == 0, result["output"]
    assert _count(result, "PRAGMA journal_mode = WAL") >= 2
    assert _user_version(db_path) == _HEAD
    assert _journal_mode(db_path) == "wal"


def test_cli_migrate_waits_out_a_peer_write_lock_and_migrates(tmp_path: Path) -> None:
    db_path = tmp_path / "cli-begin.db"
    asyncio.run(_create(db_path, 21, "delete"))

    result = run_against_peer_lock(
        ChildSpec(
            "cli",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            hold_statements=_BEGIN,
            trace=True,
        ),
        db_path,
        tmp_path,
        peer_statements=_BEGIN,
        hold_seconds=_HOLD_SECONDS,
    )

    assert result["error"] is None, result["error"]
    assert result["exit_code"] == 0, result["output"]
    assert _count(result, "BEGIN IMMEDIATE") >= 2
    assert _user_version(db_path) == _HEAD


def test_cli_migrate_fails_with_the_typed_error_when_a_peer_outlasts_the_budget(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cli-budget.db"
    asyncio.run(_create(db_path, 21, "delete"))

    result = run_against_peer_lock(
        ChildSpec(
            "cli",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            budget_seconds=1.0,
            hold_statements=_BEGIN,
        ),
        db_path,
        tmp_path,
        peer_statements=_BEGIN,
        hold_seconds=3.0,
    )

    assert result["exit_code"] == 1, result["output"]
    assert "core migration to schema version 22" in result["output"]
    assert _user_version(db_path) == 21


# ---------------------------------------------------------------------------
# One budget per open: the connection setup hands its remainder to ensure_schema
# ---------------------------------------------------------------------------


def _record_budgets(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, str]]:
    """Record ``(budget identity, step)`` for every operation run under a budget."""
    from engrava.infrastructure.sqlite.contention import ContentionBudget

    seen: list[tuple[int, str]] = []
    original = ContentionBudget.run

    async def _run(self: ContentionBudget, step: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        seen.append((id(self), step))
        return await original(self, step, *args, **kwargs)

    monkeypatch.setattr(ContentionBudget, "run", _run)
    return seen


async def test_the_factory_runs_its_setup_and_the_schema_open_under_one_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "engrava.yaml"
    config.write_text(f"database:\n  path: {tmp_path / 'one.db'}\n", encoding="utf-8")
    seen = _record_budgets(monkeypatch)

    store = await SqliteEngravaCore.from_config(config)
    await store.close()

    steps = {step for _budget, step in seen}
    assert {"connection setup", "schema setup", "core schema bootstrap"} <= steps
    assert len({budget for budget, _step in seen}) == 1


def test_cli_migrate_runs_its_setup_and_the_schema_open_under_one_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from click.testing import CliRunner

    from engrava.cli.main import cli

    seen = _record_budgets(monkeypatch)

    outcome = CliRunner().invoke(cli, ["--db", str(tmp_path / "cli-one.db"), "migrate"])

    assert outcome.exit_code == 0, outcome.output
    steps = {step for _budget, step in seen}
    assert {"connection setup", "schema setup", "core schema bootstrap"} <= steps
    assert len({budget for budget, _step in seen}) == 1


# ---------------------------------------------------------------------------
# EngravaManager without a base configuration opens its own connection
# ---------------------------------------------------------------------------

#: The pragmas the manager's own connection setup runs before ensure_schema.
_MANAGER_POINTS = [
    pytest.param("PRAGMA synchronous", id="synchronous-pragma"),
    pytest.param("PRAGMA journal_mode=WAL", id="wal-switch"),
]


@pytest.mark.parametrize("hold_at", _MANAGER_POINTS)
def test_the_manager_retries_its_connection_pragmas_while_a_peer_holds_the_file_exclusively(
    tmp_path: Path, hold_at: str
) -> None:
    db_path = tmp_path / "svc.db"
    asyncio.run(_create_head(db_path))

    result = run_against_peer_lock(
        ChildSpec(
            "manager",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            hold_statements=(hold_at,),
            trace=True,
        ),
        db_path,
        tmp_path,
        peer_statements=("BEGIN EXCLUSIVE",),
        hold_seconds=_HOLD_SECONDS,
    )

    assert result["error"] is None, result["error"]
    assert _count(result, hold_at) >= 2
    assert _user_version(db_path) == _HEAD
    assert _journal_mode(db_path) == "wal"


def test_the_manager_fails_with_the_typed_error_naming_the_setup_when_a_peer_outlasts_the_budget(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "svc.db"
    asyncio.run(_create_head(db_path))

    result = run_against_peer_lock(
        ChildSpec(
            "manager",
            str(db_path),
            busy_seconds=_BUSY_SECONDS,
            budget_seconds=1.0,
            hold_statements=("PRAGMA journal_mode=WAL",),
        ),
        db_path,
        tmp_path,
        peer_statements=("BEGIN EXCLUSIVE",),
        hold_seconds=3.0,
    )

    assert result["error"]["type"] == "WriteContentionError"
    assert "connection setup" in result["error"]["message"]
    assert _journal_mode(db_path) == "delete"
    assert _user_version(db_path) == _HEAD


async def test_the_manager_runs_its_setup_and_the_schema_open_under_one_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from engrava.infrastructure.service_manager import EngravaManager

    seen = _record_budgets(monkeypatch)

    async with EngravaManager(data_dir=tmp_path) as manager:
        await manager.get_store("svc")

    steps = {step for _budget, step in seen}
    assert {"connection setup", "schema setup", "core schema bootstrap"} <= steps
    assert len({budget for budget, _step in seen}) == 1


# ---------------------------------------------------------------------------
# SQLite's own wait is part of the budget, and the connection gets its timeout back
# ---------------------------------------------------------------------------

#: A reader's snapshot, which in rollback-journal mode delays a writer's COMMIT.
_READER = ("BEGIN", "SELECT COUNT(*) FROM thought")


def _thought_columns(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        return {row[1] for row in conn.execute("PRAGMA table_info(thought)")}
    finally:
        conn.close()


def _index_exists(path: Path, name: str) -> bool:
    conn = sqlite3.connect(path)
    try:
        return (
            conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone()
            is not None
        )
    finally:
        conn.close()


def _open_with_absorbed_waits(tmp_path: Path, name: str) -> tuple[dict[str, Any], Path, float]:
    """Open v19 -> v22 while a reader delays each commit by 0.25 s, under a 0.4 s budget.

    SQLite's busy handler absorbs each delay inside the ``COMMIT`` and raises
    nothing, so only a bound on that wait keeps the sum inside the budget. The
    open's own busy wait is five seconds; the first delay fits the budget, the
    second does not.
    """
    db_path = tmp_path / name
    asyncio.run(_create(db_path, 19, "delete"))
    budget_seconds = 0.4
    result = run_against_peer_lock(
        ChildSpec(
            "core",
            str(db_path),
            busy_seconds=5.0,
            budget_seconds=budget_seconds,
            hold_statements=_BEGIN,
            hold_every=True,
        ),
        db_path,
        tmp_path,
        peer_statements=_READER,
        hold_seconds=0.25,
        max_holds=3,
    )
    return result, db_path, budget_seconds


def test_waits_that_sqlite_absorbs_count_against_the_budget(tmp_path: Path) -> None:
    """Commits that each succeed after a delay still end the open when their sum is too long."""
    result, db_path, _budget = _open_with_absorbed_waits(tmp_path, "absorbed.db")

    assert result["error"]["type"] == "WriteContentionError", result
    assert "core migration to schema version" in result["error"]["message"]
    assert result["in_transaction_after"] is False
    # A consistent committed version: a prefix of the steps, and nothing of the rest.
    version = _user_version(db_path)
    assert 19 <= version < _HEAD
    columns = _thought_columns(db_path)
    assert ("archived_at" in columns) is (version >= 20)
    assert ("revision" in columns) is (version >= 21)
    assert _index_exists(db_path, "idx_thought_cycle_id") is False


def test_a_contended_open_ends_within_the_budget_plus_one_attempt(tmp_path: Path) -> None:
    """The whole call, less the time the test held it, is the budget and a little more."""
    result, _db_path, budget_seconds = _open_with_absorbed_waits(tmp_path, "wall-time.db")

    assert result["ensure_schema_seconds"] <= budget_seconds + 0.2


async def _read_busy_timeout(conn: aiosqlite.Connection) -> int:
    row = await (await conn.execute("PRAGMA busy_timeout")).fetchone()
    assert row is not None
    return int(row[0])


def _hold_reader(path: Path) -> sqlite3.Connection:
    reader = sqlite3.connect(path, timeout=0, isolation_level=None)
    for statement in _READER:
        reader.execute(statement).fetchall()
    return reader


@pytest.mark.parametrize("how_it_ends", ["succeeds", "raises", "is_cancelled"])
async def test_the_connections_busy_timeout_is_back_when_the_open_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how_it_ends: str
) -> None:
    from engrava.domain.exceptions import WriteContentionError
    from engrava.infrastructure.sqlite import contention
    from tests._migration_race_support import record_statements

    db_path = tmp_path / f"restore-{how_it_ends}.db"
    await _create(db_path, 21, "delete")
    # Small enough that the budget, not the connection's five seconds, is the bound.
    monkeypatch.setattr(
        contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", 2.0 if how_it_ends == "succeeds" else 0.3
    )
    reader = _hold_reader(db_path)
    loop = asyncio.get_running_loop()
    release = loop.call_later(0.3 if how_it_ends == "succeeds" else 3.0, reader.execute, "ROLLBACK")
    statements = record_statements(monkeypatch)
    try:
        async with aiosqlite.connect(db_path, timeout=5.0) as db:
            db.row_factory = aiosqlite.Row
            assert await _read_busy_timeout(db) == 5000
            opening = asyncio.ensure_future(SqliteEngravaCore(db).ensure_schema())
            if how_it_ends == "succeeds":
                await asyncio.wait_for(opening, 30.0)
            elif how_it_ends == "raises":
                with pytest.raises(WriteContentionError):
                    await asyncio.wait_for(opening, 30.0)
            else:
                await asyncio.sleep(0.15)
                opening.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await opening

            assert db.in_transaction is False
            assert await _read_busy_timeout(db) == 5000
            cuts = [
                int(text.partition("=")[2])
                for text in statements
                if text.startswith("PRAGMA busy_timeout=")
            ]
            # The budget did cut the timeout while it waited, then put 5000 back last.
            assert any(cut < 5000 for cut in cuts)
            assert cuts[-1] == 5000
    finally:
        release.cancel()
        reader.close()


async def test_a_store_opened_through_the_factory_has_its_busy_timeout_after_a_contended_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from engrava.infrastructure.sqlite import contention

    db_path = tmp_path / "factory-restore.db"
    await _create(db_path, 21, "delete")
    config = tmp_path / "engrava.yaml"
    config.write_text(f"database:\n  path: {db_path}\n  wal_mode: false\n", encoding="utf-8")
    monkeypatch.setattr(contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", 2.0)
    reader = _hold_reader(db_path)
    release = asyncio.get_running_loop().call_later(0.3, reader.execute, "ROLLBACK")
    try:
        store = await asyncio.wait_for(SqliteEngravaCore.from_config(config), 30.0)
    finally:
        release.cancel()
        reader.close()
    try:
        assert await _read_busy_timeout(store._db) == 5000
        assert _user_version(db_path) == _HEAD
    finally:
        await store.close()


async def test_a_step_body_runs_with_the_connections_own_busy_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the budgeted attempts are bound; a body's own waits are not cut to the budget."""
    from engrava.infrastructure.sqlite import contention
    from engrava.infrastructure.sqlite.contention import ContentionBudget

    monkeypatch.setattr(contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", 2.0)
    seen: list[int] = []
    async with aiosqlite.connect(tmp_path / "body.db", timeout=5.0) as db:
        budget = ContentionBudget()

        async def _body() -> None:
            seen.append(await _read_busy_timeout(db))

        await budget.write_unit(db, "step", _body)

        assert seen == [5000]
        # The commit that followed was bound again, and the open puts 5000 back.
        assert await _read_busy_timeout(db) < 5000
        await budget.restore()
        assert await _read_busy_timeout(db) == 5000


async def test_an_extension_runner_with_a_budget_of_its_own_puts_the_timeout_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from engrava.infrastructure.sqlite import contention
    from engrava.infrastructure.sqlite.extension_migrations import (
        ExtensionMigrationRunner,
    )
    from tests.test_migration_race_extensions import _create as _create_ext
    from tests.test_migration_race_extensions import _manifest, _migrations

    files = _migrations(tmp_path)
    db_path = tmp_path / "runner-restore.db"
    await _create_ext(db_path, "delete", files[:2])
    monkeypatch.setattr(contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", 2.0)
    reader = _hold_reader(db_path)
    release = asyncio.get_running_loop().call_later(0.3, reader.execute, "ROLLBACK")
    try:
        async with aiosqlite.connect(db_path, timeout=5.0) as db:
            db.row_factory = aiosqlite.Row
            await asyncio.wait_for(
                ExtensionMigrationRunner().apply_pending(_manifest(files), db), 30.0
            )
            assert await _read_busy_timeout(db) == 5000
    finally:
        release.cancel()
        reader.close()


async def test_a_migrator_driven_on_its_own_puts_the_timeout_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from engrava.infrastructure.sqlite import contention

    db_path = tmp_path / "migrator-restore.db"
    await _create(db_path, 21, "delete")
    monkeypatch.setattr(contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", 2.0)
    reader = _hold_reader(db_path)
    release = asyncio.get_running_loop().call_later(0.3, reader.execute, "ROLLBACK")
    try:
        async with aiosqlite.connect(db_path, timeout=5.0) as db:
            db.row_factory = aiosqlite.Row
            await asyncio.wait_for(SqliteEngravaCore(db)._migrator.ensure_core(), 30.0)
            assert await _read_busy_timeout(db) == 5000
            assert _user_version(db_path) == _HEAD
    finally:
        release.cancel()
        reader.close()


# ---------------------------------------------------------------------------
# Every statement outside a transaction is a budgeted attempt of its own
# ---------------------------------------------------------------------------

#: The three reads of the extension fast path, in order; each is delayed in turn.
_FAST_PATH_READS = (
    "SELECT name FROM sqlite_master WHERE type='table' AND name IN",
    "SELECT migration_index, migration_file, checksum",
    "SELECT version FROM extension_schema_versions",
)

#: The reads that look up how many migrations are recorded, for a manifest with none.
_RECORDED_COUNT_READS = (
    "SELECT name FROM sqlite_master WHERE type='table' AND name IN",
    "SELECT COUNT(*) FROM extension_schema_migrations",
    "SELECT version FROM extension_schema_versions",
)


def _delayed_reads(tmp_path: Path, reads: tuple[str, ...], *, with_migrations: bool) -> Any:  # noqa: ANN401
    """Open a current extension database while a reader's lock delays each of ``reads``.

    The open's own busy wait is five seconds and its budget 0.4 s; the peer holds
    the file exclusively for 0.25 s at each read. Every delay is absorbed inside
    SQLite and fails nothing, so the budget is only kept if each statement is
    bounded by what is left of it.
    """
    from tests.test_migration_race_extensions import _NAME, _migrations
    from tests.test_migration_race_extensions import _create as _create_ext

    files = _migrations(tmp_path)
    db_path = tmp_path / "delayed-reads.db"
    asyncio.run(_create_ext(db_path, "delete", files))
    return run_against_peer_lock(
        ChildSpec(
            "extension",
            str(db_path),
            busy_seconds=5.0,
            budget_seconds=0.4,
            hold_statements=reads,
            hold_every=True,
            extension_name=_NAME,
            extension_files=tuple(str(path) for path in files) if with_migrations else (),
        ),
        db_path,
        tmp_path,
        peer_statements=("BEGIN EXCLUSIVE",),
        hold_seconds=0.25,
        max_holds=3,
    )


def test_the_waits_inside_the_extension_fast_path_add_up_against_the_budget(
    tmp_path: Path,
) -> None:
    result = _delayed_reads(tmp_path, _FAST_PATH_READS, with_migrations=True)

    assert result["error"]["type"] == "WriteContentionError", result
    assert "extension migration setup for" in result["error"]["message"]
    # The first delay fits the budget, the second does not: the third read is never made.
    assert result["held_count"] == 2
    assert result["ensure_schema_seconds"] <= 0.4 + 0.2


def test_the_waits_inside_the_recorded_count_add_up_against_the_budget(tmp_path: Path) -> None:
    """A manifest that ships no migrations reads how many are recorded, one statement at a time."""
    result = _delayed_reads(tmp_path, _RECORDED_COUNT_READS, with_migrations=False)

    assert result["error"]["type"] == "WriteContentionError", result
    assert "extension migration setup for" in result["error"]["message"]
    assert result["held_count"] == 2
    assert result["ensure_schema_seconds"] <= 0.4 + 0.2


# ---------------------------------------------------------------------------
# A cancellation while the cut is applied still leaves the timeout restored
# ---------------------------------------------------------------------------


def _cancel_the_first_cut(db: aiosqlite.Connection) -> list[str]:
    """After the first timeout cut has run on the worker, deliver a cancellation to its await.

    The statement is applied, as it is when the caller is cancelled while the
    worker thread is already running it; the cancellation then reaches the caller.
    """
    real_execute = db.execute
    applied: list[str] = []

    async def _execute(sql: str, *args: object, **kwargs: object) -> object:
        result = await real_execute(sql, *args, **kwargs)
        if sql.startswith("PRAGMA busy_timeout=") and not applied and int(sql[20:]) < 5000:
            applied.append(sql)
            raise asyncio.CancelledError
        return result

    db.execute = _execute  # type: ignore[method-assign]
    return applied


async def _open_through(entry: str, db: aiosqlite.Connection, tmp_path: Path) -> None:
    """Open ``db`` through one of the three entry points that own a budget."""
    from engrava.infrastructure.sqlite.extension_migrations import (
        ExtensionMigrationRunner,
    )
    from tests.test_migration_race_extensions import _manifest, _migrations

    store = SqliteEngravaCore(db)
    if entry == "ensure_schema":
        await store.ensure_schema()
    elif entry == "migrator":
        await store._migrator.ensure_core()
    else:
        await ExtensionMigrationRunner().apply_pending(_manifest(_migrations(tmp_path)), db)


@pytest.mark.parametrize("entry", ["ensure_schema", "migrator", "extension_runner"])
async def test_a_cancellation_while_the_timeout_is_cut_leaves_it_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    from engrava.infrastructure.sqlite import contention

    # Small enough that the very first attempt is cut below the connection's 5000 ms.
    monkeypatch.setattr(contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", 0.1)
    async with aiosqlite.connect(tmp_path / f"{entry}.db", timeout=5.0) as db:
        db.row_factory = aiosqlite.Row
        real_execute = db.execute
        applied = _cancel_the_first_cut(db)

        with pytest.raises(asyncio.CancelledError):
            await _open_through(entry, db, tmp_path)

        db.execute = real_execute  # type: ignore[method-assign]
        assert applied, "the cut must have reached the connection"
        assert await _read_busy_timeout(db) == 5000


# ---------------------------------------------------------------------------
# A backoff that the event loop resumes late is charged for what it took
# ---------------------------------------------------------------------------


async def test_an_open_whose_backoff_resumes_late_gets_no_wait_on_its_next_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blocked event loop is time the open spent waiting, and the budget counts it.

    The budget is 0.2 s and the connection's timeout 0.1 s. The first
    ``BEGIN IMMEDIATE`` fails after 0.1 s; during the 50 ms backoff that follows
    a callback blocks the loop for 0.3 s. Charged for the 50 ms it asked for, the
    open would have 50 ms left and wait for the peer, which lets go 20 ms after
    the loop wakes, so it would succeed. Charged for what the backoff took, the
    budget is spent and the second attempt has no wait: it raises.
    """
    import contextlib
    import sqlite3 as sqlite
    import time

    from engrava.domain.exceptions import WriteContentionError
    from engrava.infrastructure.sqlite import contention

    db_path = tmp_path / "late-backoff.db"
    await _create(db_path, 21, "wal")
    monkeypatch.setattr(contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", 0.2)
    peer = sqlite.connect(db_path, timeout=0, isolation_level=None)
    peer.execute("BEGIN IMMEDIATE")
    loop = asyncio.get_running_loop()
    handles: list[asyncio.TimerHandle] = []

    def _block_the_loop() -> None:
        time.sleep(0.3)
        handles.append(loop.call_later(0.02, peer.execute, "ROLLBACK"))

    original = aiosqlite.Connection._execute
    blocked = False

    async def _execute(self: aiosqlite.Connection, fn: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal blocked
        try:
            return await original(self, fn, *args, **kwargs)
        except sqlite.OperationalError:
            if not blocked and args and str(args[0]).strip() == "BEGIN IMMEDIATE":
                blocked = True
                # Runs before the backoff's timer is looked at: the delay lands inside it.
                loop.call_soon(_block_the_loop)
            raise

    monkeypatch.setattr(aiosqlite.Connection, "_execute", _execute)
    try:
        async with aiosqlite.connect(db_path, timeout=0.1) as db:
            db.row_factory = aiosqlite.Row
            with pytest.raises(WriteContentionError) as raised:
                await asyncio.wait_for(SqliteEngravaCore(db).ensure_schema(), 30.0)
            assert db.in_transaction is False
    finally:
        for handle in handles:
            handle.cancel()
        with contextlib.suppress(sqlite.OperationalError):  # the loop already ended it
            peer.execute("ROLLBACK")
        peer.close()

    assert blocked
    assert raised.value.attempts == 2
    assert "core migration to schema version 22" in str(raised.value)
    assert _user_version(db_path) == 21
