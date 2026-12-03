"""A revision-guarded update that fails busy is retried within the busy timeout.

The four guarded updates (``update_thought``, ``restore_thought``, ``update_edge``,
``update_action``) run their guarded ``UPDATE`` through one helper. A busy failure
there can come at once, with no wait: reporting it as contention invites a retry of
the whole call, and a caller without ``expected_revision`` would overwrite the
winner's edit. The helper runs the same statement again, with the same guard, until
the connection's busy timeout is spent, so a loser whose winner has committed sees
``StaleDataError``.

Cases: the injected busy failure and the winner's commit between two attempts, the
read snapshot a failed attempt can leave behind, the time budget, the caller's own
transaction and ``suspend_auto_commit()`` window (one attempt there), and a failure
that is not contention. Every call that could wait runs under a watchdog.
"""

from __future__ import annotations

import asyncio
import faulthandler
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from engrava import (
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    StaleDataError,
    VerificationStatus,
    WriteContentionError,
)
from tests._token_entity_support import seed_graph
from tests._token_support import connect as open_connection

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
    from pathlib import Path

    import aiosqlite

WATCHDOG_SECONDS = 3.0
BUSY_TIMEOUT_MS = 300
#: Hard limit per test, independent of the event loop: a test whose call, watchdog
#: or cleanup does not finish by then ends the process with a traceback.
PROCESS_TIMEOUT_SECONDS = 60.0


@pytest.fixture(autouse=True)
def _process_timeout() -> Iterator[None]:
    faulthandler.dump_traceback_later(PROCESS_TIMEOUT_SECONDS, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def busy_error(code: int = 5) -> sqlite3.OperationalError:
    """An ``OperationalError`` carrying a busy result code, as the driver raises it."""
    exc = sqlite3.OperationalError("database is locked")
    exc.sqlite_errorcode = code  # type: ignore[attr-defined]
    exc.sqlite_errorname = "SQLITE_BUSY"  # type: ignore[attr-defined]
    return exc


def is_guarded(sql: str) -> bool:
    """True for the guarded ``UPDATE`` of any of the four paths (it bumps ``revision``)."""
    return sql.lstrip().upper().startswith("UPDATE") and "revision" in sql


class Executes:
    """Wrap a connection's ``execute``: record statements and fail guarded ones on demand.

    ``fail`` decides, from the 1-based number of the guarded attempt, whether it raises
    a busy error instead of running. ``before_attempt`` is awaited before a guarded
    attempt that does run, which is where a competing connection commits.
    """

    def __init__(
        self,
        conn: aiosqlite.Connection,
        *,
        fail: Callable[[int], BaseException | None],
        before_attempt: Callable[[int], Awaitable[None]] | None = None,
    ) -> None:
        self.statements: list[str] = []
        self.guarded_attempts = 0
        self._original = conn.execute
        self._fail = fail
        self._before = before_attempt
        conn.execute = self._execute  # type: ignore[method-assign,assignment]

    def _execute(self, sql: str, *args: object, **kwargs: object) -> object:
        self.statements.append(sql)
        if not is_guarded(sql):
            return self._original(sql, *args, **kwargs)
        self.guarded_attempts += 1
        number = self.guarded_attempts
        error = self._fail(number)
        if error is not None:
            raise error
        return self._run(number, sql, args, kwargs)

    async def _run(self, number: int, sql: str, args: object, kwargs: object) -> object:
        if self._before is not None:
            await self._before(number)
        return await self._original(sql, *args, **kwargs)


@dataclass(frozen=True)
class Case:
    """One guarded path: its seed, its call, and how a winner changes its row."""

    name: str
    table: str
    id_column: str
    row_id: str
    winner_column: str
    winner_value: str
    call: Callable[[SqliteEngravaCore], Awaitable[object]]
    check: str


async def _update_thought(store: SqliteEngravaCore) -> object:
    return await store.update_thought("t-1", essence="loser")


async def _restore_thought(store: SqliteEngravaCore) -> object:
    return await store.restore_thought("t-1")


async def _update_edge(store: SqliteEngravaCore) -> object:
    return await store.update_edge("e-1", weight=0.75)


async def _update_action(store: SqliteEngravaCore) -> object:
    return await store.update_action("a-1", verification_status=VerificationStatus.PARTIAL)


CASES = [
    Case(
        "update_thought",
        "thought",
        "thought_id",
        "t-1",
        "essence",
        "winner",
        _update_thought,
        "essence",
    ),
    Case(
        "restore_thought",
        "thought",
        "thought_id",
        "t-1",
        "essence",
        "winner",
        _restore_thought,
        "lifecycle_status",
    ),
    Case("update_edge", "edge", "edge_id", "e-1", "weight", "0.9", _update_edge, "weight"),
    Case(
        "update_action",
        "action",
        "action_id",
        "a-1",
        "intent",
        "winner",
        _update_action,
        "verification_status",
    ),
]
BY_NAME = {case.name: case for case in CASES}
PARAMS = [pytest.param(case, id=case.name) for case in CASES]


@dataclass
class Rig:
    """A file-backed store, a second connection on the same file, and the path."""

    store: SqliteEngravaCore
    db: aiosqlite.Connection
    other: aiosqlite.Connection

    async def set_busy_timeout(self, milliseconds: int) -> None:
        await self.db.execute(f"PRAGMA busy_timeout = {milliseconds}")

    async def winner_commits(self, case: Case) -> None:
        """The second connection changes the row, bumps its revision and commits."""
        await self.other.execute(
            f"UPDATE {case.table} SET {case.winner_column} = ?, revision = revision + 1 "  # noqa: S608
            f"WHERE {case.id_column} = ?",
            (_typed(case.winner_value), case.row_id),
        )
        await self.other.commit()

    async def column(self, case: Case, column: str) -> object:
        cursor = await self.other.execute(
            f"SELECT {column} FROM {case.table} WHERE {case.id_column} = ?",  # noqa: S608
            (case.row_id,),
        )
        row = await cursor.fetchone()
        assert row is not None
        return row[0]


def _typed(value: str) -> object:
    return float(value) if re.fullmatch(r"\d+\.\d+", value) else value


@pytest.fixture
async def rig(tmp_path: Path) -> AsyncIterator[Rig]:
    path = str(tmp_path / "guarded.db")
    db = await open_connection(path, wal=True)
    other = await open_connection(path, wal=True)
    try:
        await SqliteEngravaCore(db).ensure_schema()
        store = SqliteEngravaCore(db, journal_enabled=True)
        await seed_graph(store)
        await store.update_thought("t-1", lifecycle_status=LifecycleStatus.ARCHIVED)
        yield Rig(store, db, other)
    finally:
        if other.in_transaction:
            await other.rollback()
        await other.close()
        await db.close()


async def guarded(awaitable: Awaitable[object]) -> object:
    """Run a call under the watchdog: expiry fails the test and cancels the call.

    The call stays in the caller's task, as ``asyncio.timeout`` runs it. Python 3.11's
    ``asyncio.wait_for`` runs it in a task of its own, and inside ``suspend_auto_commit()``
    that task would wait on a write lock the caller's task holds.
    """
    async with asyncio.timeout(WATCHDOG_SECONDS):
        return await awaitable


class TestInjectedBusyThenWinnerCommits:
    """Criterion: the retry runs the same statement, and the guard still compares."""

    @pytest.mark.parametrize("case", PARAMS)
    async def test_a_winner_that_commits_between_attempts_makes_the_loser_stale(
        self, rig: Rig, case: Case
    ) -> None:
        async def winner(number: int) -> None:
            if number == 2:
                await rig.winner_commits(case)

        probe = Executes(
            rig.db, fail=lambda n: busy_error() if n == 1 else None, before_attempt=winner
        )
        with pytest.raises(StaleDataError):
            await guarded(case.call(rig.store))
        assert probe.guarded_attempts == 2
        assert await rig.column(case, case.winner_column) == _typed(case.winner_value)
        assert not rig.db.in_transaction

    @pytest.mark.parametrize("case", PARAMS)
    async def test_control_without_a_winner_the_second_attempt_succeeds(
        self, rig: Rig, case: Case
    ) -> None:
        before = await rig.column(case, case.check)
        probe = Executes(rig.db, fail=lambda n: busy_error() if n == 1 else None)
        await guarded(case.call(rig.store))
        assert probe.guarded_attempts == 2
        assert await rig.column(case, case.check) != before
        assert not rig.db.in_transaction

    @pytest.mark.parametrize("code", [5, 261, 517, 773])
    async def test_every_busy_code_is_retried(self, rig: Rig, code: int) -> None:
        probe = Executes(rig.db, fail=lambda n: busy_error(code) if n == 1 else None)
        await guarded(_update_thought(rig.store))
        assert probe.guarded_attempts == 2


class TestAStaleSnapshotIsNotReused:
    """A failed attempt can leave the unit holding a snapshot older than the winner's commit."""

    @pytest.mark.parametrize("case", PARAMS)
    async def test_the_retry_starts_from_a_fresh_snapshot(self, rig: Rig, case: Case) -> None:
        await rig.set_busy_timeout(BUSY_TIMEOUT_MS)
        original = rig.store._execute_revision_guarded_write
        fired: list[int] = []

        async def take_snapshot_then_lose(*args: object, **kwargs: object) -> object:
            if not fired:
                fired.append(1)
                async with rig.db.execute(
                    f"SELECT revision FROM {case.table} WHERE {case.id_column} = ?",  # noqa: S608
                    (case.row_id,),
                ) as cursor:
                    await cursor.fetchall()
                await rig.winner_commits(case)
            return await original(*args, **kwargs)

        rig.store._execute_revision_guarded_write = take_snapshot_then_lose  # type: ignore[method-assign]
        with pytest.raises(StaleDataError):
            await guarded(case.call(rig.store))
        assert fired
        assert await rig.column(case, case.winner_column) == _typed(case.winner_value)
        assert not rig.db.in_transaction


class Span:
    """Start and end of the guarded-write helper, measured around it."""

    def __init__(self, store: SqliteEngravaCore) -> None:
        self.start = 0.0
        self.end = 0.0
        original = store._execute_revision_guarded_write

        async def timed(*args: object, **kwargs: object) -> object:
            self.start = time.monotonic()
            try:
                return await original(*args, **kwargs)
            finally:
                self.end = time.monotonic()

        store._execute_revision_guarded_write = timed  # type: ignore[method-assign]

    @property
    def seconds(self) -> float:
        return self.end - self.start


class TestTheBudget:
    """One budget, the connection's busy timeout; the helper never changes it."""

    async def test_no_attempt_starts_once_the_budget_is_spent(self, rig: Rig) -> None:
        await rig.set_busy_timeout(BUSY_TIMEOUT_MS)
        starts: list[float] = []

        def fail(_number: int) -> BaseException:
            starts.append(time.monotonic())
            return busy_error()

        Executes(rig.db, fail=fail)
        with pytest.raises(WriteContentionError) as caught:
            await guarded(_update_thought(rig.store))
        assert len(starts) == caught.value.attempts > 1
        assert starts[-1] - starts[0] < BUSY_TIMEOUT_MS / 1000

    async def test_the_budget_is_the_timeout_in_force_at_the_first_attempt(self, rig: Rig) -> None:
        await rig.set_busy_timeout(BUSY_TIMEOUT_MS)
        original = rig.db.execute
        attempts: list[int] = []

        def execute(sql: str, *args: object, **kwargs: object) -> object:
            if not is_guarded(sql):
                return original(sql, *args, **kwargs)
            attempts.append(len(attempts) + 1)

            async def lose() -> object:
                if len(attempts) == 1:
                    await original("PRAGMA busy_timeout=0")
                raise busy_error()

            return lose()

        rig.db.execute = execute  # type: ignore[method-assign,assignment]
        span = Span(rig.store)
        with pytest.raises(WriteContentionError) as caught:
            await guarded(_update_thought(rig.store))
        assert caught.value.attempts == len(attempts) > 1
        assert span.seconds >= BUSY_TIMEOUT_MS / 1000

    async def test_a_retry_does_not_spend_the_recovery_deadline(self, tmp_path: Path) -> None:
        path = str(tmp_path / "recovery.db")
        db = await open_connection(path, wal=True)
        try:
            await SqliteEngravaCore(db).ensure_schema()
            store = SqliteEngravaCore(db, close_timeout_seconds=0.01)
            await seed_graph(store)
            async with db.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}"):
                pass
            probe = Executes(db, fail=lambda n: busy_error() if n <= 3 else None)
            await guarded(_update_thought(store))
            assert probe.guarded_attempts == 4
            assert not db.in_transaction
            await guarded(_update_thought(store))
        finally:
            await db.close()

    async def test_attempts_that_all_fail_at_once_run_for_the_busy_timeout(self, rig: Rig) -> None:
        await rig.set_busy_timeout(BUSY_TIMEOUT_MS)
        span = Span(rig.store)
        probe = Executes(rig.db, fail=lambda _n: busy_error())
        with pytest.raises(WriteContentionError) as caught:
            await guarded(_update_thought(rig.store))
        assert BUSY_TIMEOUT_MS / 1000 <= span.seconds < 2 * BUSY_TIMEOUT_MS / 1000
        assert caught.value.attempts > 1
        assert caught.value.attempts == probe.guarded_attempts
        assert caught.value.operation == "update_thought"
        assert not any(re.search(r"busy_timeout\s*=", s, re.IGNORECASE) for s in probe.statements)
        async with rig.db.execute("PRAGMA busy_timeout") as cursor:
            row = await cursor.fetchone()
        assert row is not None
        assert row[0] == BUSY_TIMEOUT_MS
        assert not rig.db.in_transaction

    async def test_a_second_attempt_that_waits_ends_the_call_with_its_own_wait(
        self, rig: Rig
    ) -> None:
        await rig.set_busy_timeout(BUSY_TIMEOUT_MS)
        await rig.other.execute("BEGIN IMMEDIATE")
        await rig.other.execute("UPDATE thought SET priority = priority WHERE thought_id = 't-2'")
        span = Span(rig.store)
        probe = Executes(rig.db, fail=lambda n: busy_error() if n == 1 else None)
        started = time.monotonic()
        with pytest.raises(WriteContentionError) as caught:
            await guarded(_update_thought(rig.store))
        assert time.monotonic() - started < 2 * BUSY_TIMEOUT_MS / 1000 + 0.2
        assert span.seconds >= BUSY_TIMEOUT_MS / 1000
        assert caught.value.attempts == 2
        assert probe.guarded_attempts == 2

    async def test_a_zero_timeout_makes_one_attempt(self, rig: Rig) -> None:
        await rig.set_busy_timeout(0)
        probe = Executes(rig.db, fail=lambda _n: busy_error())
        started = time.monotonic()
        with pytest.raises(WriteContentionError) as caught:
            await guarded(_update_thought(rig.store))
        assert time.monotonic() - started < 0.2
        assert caught.value.attempts == 1
        assert probe.guarded_attempts == 1

    async def test_a_reader_on_the_same_connection_never_sees_a_lowered_timeout(
        self, rig: Rig
    ) -> None:
        await rig.set_busy_timeout(BUSY_TIMEOUT_MS)
        Executes(rig.db, fail=lambda _n: busy_error())
        seen: list[int] = []
        stop = asyncio.Event()

        async def reader() -> None:
            while not stop.is_set():
                async with rig.db.execute("PRAGMA busy_timeout") as cursor:
                    row = await cursor.fetchone()
                assert row is not None
                seen.append(int(row[0]))
                await asyncio.sleep(0.005)

        task = asyncio.create_task(reader())
        try:
            with pytest.raises(WriteContentionError):
                await guarded(_update_thought(rig.store))
        finally:
            stop.set()
            await asyncio.wait_for(task, timeout=WATCHDOG_SECONDS)
        assert len(seen) >= 3
        assert set(seen) == {BUSY_TIMEOUT_MS}


class TestTheCallersTransactionAndWindow:
    """The transaction is the caller's there: one attempt, and nothing of it is unwound."""

    async def test_the_first_write_of_a_window_is_attempted_once(self, rig: Rig) -> None:
        probe = Executes(rig.db, fail=lambda _n: busy_error())
        with pytest.raises(WriteContentionError) as caught:
            async with rig.store.suspend_auto_commit():
                await guarded(_update_thought(rig.store))
        assert caught.value.attempts == 1
        assert probe.guarded_attempts == 1
        assert not rig.db.in_transaction

    async def test_a_write_after_an_earlier_pending_write_is_attempted_once(self, rig: Rig) -> None:
        probe = Executes(rig.db, fail=lambda n: busy_error() if n == 2 else None)
        async with rig.store.suspend_auto_commit():
            await rig.store.update_thought("t-1", priority=Priority.P1)
            with pytest.raises(WriteContentionError) as caught:
                await guarded(rig.store.update_thought("t-1", essence="second"))
            assert caught.value.attempts == 1
            assert probe.guarded_attempts == 2
            assert rig.db.in_transaction
            stored = await rig.store.get_thought("t-1")
            assert stored is not None
            assert stored.priority == Priority.P1

    async def test_a_callers_own_transaction_is_attempted_once_and_kept(self, rig: Rig) -> None:
        await rig.db.execute("BEGIN")
        await rig.db.execute("UPDATE thought SET priority = 'P1' WHERE thought_id = 't-2'")
        probe = Executes(rig.db, fail=lambda _n: busy_error())
        try:
            with pytest.raises(WriteContentionError) as caught:
                await guarded(_update_thought(rig.store))
            assert caught.value.attempts == 1
            assert probe.guarded_attempts == 1
            assert rig.db.in_transaction
            async with rig.db.execute("SELECT priority FROM thought WHERE thought_id = 't-2'") as c:
                row = await c.fetchone()
            assert row is not None
            assert row[0] == "P1"
        finally:
            await rig.db.rollback()


class TestAFailureThatIsNotContention:
    async def test_a_non_busy_error_propagates_on_the_first_attempt(self, rig: Rig) -> None:
        io_error = sqlite3.OperationalError("disk I/O error")
        io_error.sqlite_errorcode = 10  # type: ignore[attr-defined]
        probe = Executes(rig.db, fail=lambda _n: io_error)
        with pytest.raises(sqlite3.OperationalError) as caught:
            await guarded(_update_thought(rig.store))
        assert caught.value is io_error
        assert probe.guarded_attempts == 1
        assert not rig.db.in_transaction
