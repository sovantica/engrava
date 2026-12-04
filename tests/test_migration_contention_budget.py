"""The retry budget behind a migrating open: what it retries, what it never re-runs.

:class:`~engrava.infrastructure.sqlite.contention.ContentionBudget` retries
``BEGIN IMMEDIATE``, ``COMMIT`` and statements outside a transaction while
SQLite reports ``SQLITE_BUSY``, up to one cumulative budget per open, and then
raises ``WriteContentionError`` naming the step. The first group below drives
it with a fake clock and a fake sleep, so the arithmetic is exact and nothing
waits. The second group drives it against a real database file and a real
peer connection in both journal modes.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava.domain.exceptions import WriteContentionError
from engrava.infrastructure.sqlite import contention
from engrava.infrastructure.sqlite.contention import ContentionBudget, is_busy_error
from engrava.infrastructure.sqlite.engrava_core import _is_busy_error as _core_is_busy_error

if TYPE_CHECKING:
    from pathlib import Path

#: Upper bound on any single wait in this module; a hang must fail, not wedge.
_BOUND_SECONDS = 20.0


def _error(code: int, name: str = "database is locked") -> sqlite3.OperationalError:
    """Build an ``OperationalError`` that carries a SQLite result code."""
    exc = sqlite3.OperationalError(name)
    exc.sqlite_errorcode = code
    return exc


class _FakeTime:
    """A clock that only moves when a fake sleep or a fake operation moves it."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        #: Seconds a sleep resumes after the time it was asked for, as a busy event loop does.
        self.sleep_lateness = 0.0

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds + self.sleep_lateness

    def budget(self, seconds: float) -> ContentionBudget:
        return ContentionBudget(seconds, clock=self.clock, sleep=self.sleep)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", [5, 261, 517, 773])
def test_a_busy_code_and_its_extended_forms_are_contention(code: int) -> None:
    assert is_busy_error(_error(code)) is True


@pytest.mark.parametrize("code", [6, 1, 8, 262])
def test_a_locked_table_or_another_error_is_not_contention(code: int) -> None:
    """``SQLITE_LOCKED`` (6) is a shared-cache lock, not a peer holding the file."""
    assert is_busy_error(_error(code)) is False


def test_the_message_alone_does_not_make_an_error_busy() -> None:
    assert is_busy_error(sqlite3.OperationalError("database is locked")) is False


def test_an_error_of_another_type_is_not_contention() -> None:
    assert is_busy_error(ValueError("database is locked")) is False
    assert is_busy_error(RuntimeError()) is False


@pytest.mark.parametrize("code", [5, 6, 261, 517, 773, 1, 0])
def test_the_budget_classifies_like_the_store_does_for_its_busy_codes(code: int) -> None:
    """One definition of contention across the dedup window and the upgrade."""
    assert is_busy_error(_error(code)) is _core_is_busy_error(_error(code))


# ---------------------------------------------------------------------------
# The retry loop, with a fake clock
# ---------------------------------------------------------------------------


async def test_an_operation_that_succeeds_is_run_once_and_costs_its_own_time() -> None:
    fake = _FakeTime()
    budget = fake.budget(10.0)
    calls = 0

    async def operation() -> str:
        nonlocal calls
        calls += 1
        fake.now += 1.5
        return "done"

    assert await budget.run("step", operation, db=None) == "done"
    assert calls == 1
    assert budget.spent == pytest.approx(1.5)
    assert budget.remaining == pytest.approx(8.5)
    assert fake.sleeps == []


async def test_a_busy_operation_is_issued_again_until_it_succeeds() -> None:
    fake = _FakeTime()
    budget = fake.budget(10.0)
    outcomes: list[BaseException | str] = [_error(5), _error(517), "ok"]

    async def operation() -> str:
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    assert await budget.run("step", operation, db=None) == "ok"
    assert outcomes == []
    assert fake.sleeps == [0.05, 0.1]


async def test_the_delay_doubles_to_a_cap() -> None:
    fake = _FakeTime()
    budget = fake.budget(100.0)
    remaining_failures = 7

    async def operation() -> None:
        nonlocal remaining_failures
        if remaining_failures:
            remaining_failures -= 1
            raise _error(5)

    await budget.run("step", operation, db=None)
    assert fake.sleeps == [0.05, 0.1, 0.2, 0.4, 0.5, 0.5, 0.5]


async def test_a_spent_budget_raises_the_typed_error_naming_the_step() -> None:
    fake = _FakeTime()
    budget = fake.budget(1.0)
    calls = 0

    async def operation() -> None:
        nonlocal calls
        calls += 1
        fake.now += 0.4  # what SQLite's own busy wait would have cost
        raise _error(5)

    with pytest.raises(WriteContentionError) as raised:
        await budget.run("core migration to schema version 13", operation, db=None)

    assert raised.value.operation == "core migration to schema version 13"
    assert raised.value.attempts == calls
    assert isinstance(raised.value.__cause__, sqlite3.OperationalError)
    assert budget.remaining == 0.0
    assert budget.spent >= 1.0


async def test_the_budget_is_cumulative_across_operations() -> None:
    """A second operation inherits what the first one spent."""
    fake = _FakeTime()
    budget = fake.budget(1.0)

    async def slow_success() -> None:
        fake.now += 0.9

    async def always_busy() -> None:
        fake.now += 0.05
        raise _error(5)

    await budget.run("first", slow_success, db=None)
    with pytest.raises(WriteContentionError) as raised:
        await budget.run("second", always_busy, db=None)

    assert raised.value.operation == "second"
    assert raised.value.attempts <= 3


async def test_an_exhausted_budget_still_lets_an_uncontended_operation_through() -> None:
    fake = _FakeTime()
    budget = fake.budget(0.0)

    async def operation() -> str:
        return "fine"

    assert await budget.run("step", operation, db=None) == "fine"


async def test_an_error_that_is_not_busy_propagates_at_once() -> None:
    fake = _FakeTime()
    budget = fake.budget(10.0)
    calls = 0

    async def operation() -> None:
        nonlocal calls
        calls += 1
        raise _error(1, "no such table: thought")

    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        await budget.run("step", operation, db=None)

    assert calls == 1
    assert fake.sleeps == []


async def test_an_error_of_another_type_propagates_at_once() -> None:
    budget = _FakeTime().budget(10.0)

    async def operation() -> None:
        msg = "not a database error"
        raise ValueError(msg)

    with pytest.raises(ValueError, match="not a database error"):
        await budget.run("step", operation, db=None)


async def test_a_busy_failure_is_raised_when_the_operation_cannot_be_resumed() -> None:
    """A commit whose transaction is gone must not be reported as a success."""
    fake = _FakeTime()
    budget = fake.budget(10.0)
    calls = 0

    async def operation() -> None:
        nonlocal calls
        calls += 1
        raise _error(5)

    with pytest.raises(sqlite3.OperationalError, match="locked"):
        await budget.run("step", operation, db=None, resumable=lambda: False)

    assert calls == 1
    assert fake.sleeps == []


async def test_the_default_budget_is_the_module_constant_read_at_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ContentionBudget().remaining == contention.MIGRATION_CONTENTION_BUDGET_SECONDS
    assert contention.MIGRATION_CONTENTION_BUDGET_SECONDS == 60.0
    monkeypatch.setattr(contention, "MIGRATION_CONTENTION_BUDGET_SECONDS", 7.0)
    assert ContentionBudget().remaining == 7.0


# ---------------------------------------------------------------------------
# Against a real file and a real peer, in both journal modes
# ---------------------------------------------------------------------------

#: SQLite's own busy wait on the connection under test. Short, so one attempt
#: gives up well inside the time a peer holds on for, which is what makes the
#: budget's retry (not SQLite's busy handler) the thing that has to succeed.
_BUSY_INTERVAL_SECONDS = 0.05

#: How long a peer keeps its lock, past one busy interval and well within the
#: budget of the tests that expect success.
_PEER_HOLD_SECONDS = 0.4

_JOURNAL_MODES = ["wal", "delete"]


def _create(path: Path, journal_mode: str) -> None:
    """Create a database file in ``journal_mode`` with one empty table."""
    conn = sqlite3.connect(path)
    try:
        conn.execute(f"PRAGMA journal_mode={journal_mode}")
        conn.execute("CREATE TABLE item (value TEXT)")
        conn.commit()
    finally:
        conn.close()


def _peer(path: Path) -> sqlite3.Connection:
    """A second connection in autocommit mode, so it controls its own transactions."""
    return sqlite3.connect(path, isolation_level=None, timeout=0)


def _rows(path: Path) -> list[str]:
    """What a fresh connection sees in ``item``."""
    conn = sqlite3.connect(path)
    try:
        return [row[0] for row in conn.execute("SELECT value FROM item")]
    finally:
        conn.close()


async def _connect(path: Path) -> aiosqlite.Connection:
    return await aiosqlite.connect(path, timeout=_BUSY_INTERVAL_SECONDS)


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
async def test_begin_immediate_waits_out_a_peer_that_holds_the_write_lock(
    tmp_path: Path, journal_mode: str
) -> None:
    path = tmp_path / "begin.db"
    _create(path, journal_mode)
    peer = _peer(path)
    peer.execute("BEGIN IMMEDIATE")
    loop = asyncio.get_running_loop()
    release = loop.call_later(_PEER_HOLD_SECONDS, peer.execute, "ROLLBACK")
    db = await _connect(path)
    try:
        budget = ContentionBudget(_BOUND_SECONDS)
        await asyncio.wait_for(budget.begin_immediate(db, "step"), _BOUND_SECONDS)

        assert db.in_transaction is True
        assert budget.spent >= _PEER_HOLD_SECONDS * 0.5
        await db.rollback()
    finally:
        release.cancel()
        await db.close()
        peer.close()


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
async def test_begin_immediate_names_the_step_when_a_peer_outlasts_the_budget(
    tmp_path: Path, journal_mode: str
) -> None:
    path = tmp_path / "begin-timeout.db"
    _create(path, journal_mode)
    peer = _peer(path)
    peer.execute("BEGIN IMMEDIATE")
    db = await _connect(path)
    try:
        budget = ContentionBudget(0.3)
        with pytest.raises(WriteContentionError) as raised:
            await asyncio.wait_for(
                budget.write_unit(db, "core migration to schema version 13", _unreachable),
                _BOUND_SECONDS,
            )

        assert raised.value.operation == "core migration to schema version 13"
        assert db.in_transaction is False
    finally:
        await db.close()
        peer.execute("ROLLBACK")
        peer.close()


async def _unreachable() -> None:
    msg = "the body must not run without the lock"
    raise AssertionError(msg)


async def test_a_busy_commit_is_retried_on_the_same_transaction_and_the_body_runs_once(
    tmp_path: Path,
) -> None:
    """A reader's snapshot blocks a rollback-journal commit; releasing it lets the same one land."""
    path = tmp_path / "commit.db"
    _create(path, "delete")
    reader = _peer(path)
    reader.execute("BEGIN")
    reader.execute("SELECT value FROM item").fetchall()
    release = asyncio.get_running_loop().call_later(_PEER_HOLD_SECONDS, reader.execute, "ROLLBACK")
    db = await _connect(path)
    runs: list[int] = []

    async def body() -> str:
        runs.append(1)
        await db.execute("INSERT INTO item VALUES ('written once')")
        return "result"

    try:
        budget = ContentionBudget(_BOUND_SECONDS)
        result = await asyncio.wait_for(budget.write_unit(db, "step", body), _BOUND_SECONDS)

        assert runs == [1]
        assert _rows(path) == ["written once"]
        assert db.in_transaction is False
        assert result == "result"
        assert budget.spent >= _PEER_HOLD_SECONDS * 0.5
    finally:
        release.cancel()
        await db.close()
        reader.close()


async def test_a_commit_that_stays_busy_past_the_budget_rolls_back_and_is_typed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "commit-timeout.db"
    _create(path, "delete")
    reader = _peer(path)
    reader.execute("BEGIN")
    reader.execute("SELECT value FROM item").fetchall()
    db = await _connect(path)

    async def body() -> None:
        await db.execute("INSERT INTO item VALUES ('never lands')")

    try:
        budget = ContentionBudget(0.3)
        with pytest.raises(WriteContentionError) as raised:
            await asyncio.wait_for(
                budget.write_unit(db, "core migration to schema version 14", body),
                _BOUND_SECONDS,
            )

        assert db.in_transaction is False
        reader.execute("ROLLBACK")
        assert _rows(path) == []
        assert raised.value.operation == "core migration to schema version 14"
    finally:
        await db.close()
        reader.close()


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
async def test_a_failing_body_is_rolled_back_and_its_error_propagates(
    tmp_path: Path, journal_mode: str
) -> None:
    path = tmp_path / "failing.db"
    _create(path, journal_mode)
    db = await _connect(path)

    async def body() -> None:
        await db.execute("INSERT INTO item VALUES ('undone')")
        msg = "the body failed"
        raise RuntimeError(msg)

    try:
        budget = ContentionBudget(_BOUND_SECONDS)
        with pytest.raises(RuntimeError, match="the body failed"):
            await budget.write_unit(db, "step", body)

        assert db.in_transaction is False
        assert _rows(path) == []
        # The lock is gone too: a peer takes it at once.
        peer = _peer(path)
        try:
            peer.execute("BEGIN IMMEDIATE")
            peer.execute("ROLLBACK")
        finally:
            peer.close()
    finally:
        await db.close()


async def test_a_cancellation_inside_the_body_leaves_no_transaction(tmp_path: Path) -> None:
    path = tmp_path / "cancelled.db"
    _create(path, "wal")
    db = await _connect(path)
    started = asyncio.Event()

    async def body() -> None:
        await db.execute("INSERT INTO item VALUES ('undone')")
        started.set()
        await asyncio.sleep(_BOUND_SECONDS)

    try:
        budget = ContentionBudget(_BOUND_SECONDS)
        task = asyncio.ensure_future(budget.write_unit(db, "step", body))
        await asyncio.wait_for(started.wait(), _BOUND_SECONDS)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, _BOUND_SECONDS)

        assert db.in_transaction is False
        assert _rows(path) == []
    finally:
        await db.close()


class _FakeCursor:
    """The one row a ``PRAGMA busy_timeout`` read returns."""

    def __init__(self, value: int) -> None:
        self._value = value

    async def fetchone(self) -> tuple[int]:
        return (self._value,)


class _FakeConnection:
    """A connection with a busy timeout, a ``COMMIT`` that is busy once, and a transaction flag."""

    def __init__(self, *, in_transaction: bool = True, busy_timeout_ms: int = 5000) -> None:
        self.in_transaction = in_transaction
        self.busy_timeout_ms = busy_timeout_ms
        self.timeouts_set: list[int] = []
        self.commits = 0

    async def execute(self, sql: str) -> _FakeCursor:
        if sql.startswith("PRAGMA busy_timeout="):
            self.busy_timeout_ms = int(sql.partition("=")[2])
            self.timeouts_set.append(self.busy_timeout_ms)
        else:
            assert sql == "PRAGMA busy_timeout", sql
        return _FakeCursor(self.busy_timeout_ms)

    async def commit(self) -> None:
        self.commits += 1
        if self.commits == 1:
            raise _error(5)


async def test_a_commit_whose_transaction_has_ended_is_not_reported_as_committed() -> None:
    """Retrying a commit on a connection with no transaction would silently succeed."""
    fake = _FakeConnection(in_transaction=False)

    with pytest.raises(sqlite3.OperationalError, match="locked"):
        await _FakeTime().budget(10.0).commit(fake, "step")  # type: ignore[arg-type]

    assert fake.commits == 1


async def test_a_commit_whose_transaction_is_still_open_is_issued_again() -> None:
    fake = _FakeConnection(in_transaction=True)

    await _FakeTime().budget(10.0).commit(fake, "step")  # type: ignore[arg-type]

    assert fake.commits == 2


# ---------------------------------------------------------------------------
# SQLite's own wait is bounded by the budget too
# ---------------------------------------------------------------------------


async def test_the_busy_timeout_is_cut_to_the_remaining_budget_not_above_the_original() -> None:
    fake = _FakeTime()
    db = _FakeConnection(busy_timeout_ms=5000)
    budget = fake.budget(8.0)

    async def spends_four_seconds() -> None:
        fake.now += 4.0

    await budget.run("a", spends_four_seconds, db=db)  # type: ignore[arg-type]
    assert db.timeouts_set == []  # 8 s left is more than the 5 s the connection had

    await budget.run("b", spends_four_seconds, db=db)  # type: ignore[arg-type]
    assert db.timeouts_set == [4000]  # 4 s left

    await budget.run("c", spends_four_seconds, db=db)  # type: ignore[arg-type]
    assert db.timeouts_set == [4000, 0]  # nothing left: no wait at all


async def test_a_spent_budget_gives_the_next_attempt_no_wait_and_contention_raises_at_once() -> (
    None
):
    fake = _FakeTime()
    db = _FakeConnection(busy_timeout_ms=5000)
    budget = fake.budget(1.0)
    attempts = 0

    async def spends_the_budget() -> None:
        fake.now += 1.0

    async def contended() -> None:
        nonlocal attempts
        attempts += 1
        raise _error(5)

    await budget.run("first", spends_the_budget, db=db)  # type: ignore[arg-type]
    with pytest.raises(WriteContentionError) as raised:
        await budget.run("second", contended, db=db)  # type: ignore[arg-type]

    assert raised.value.operation == "second"
    assert attempts == 1
    assert fake.sleeps == []
    assert db.busy_timeout_ms == 0


async def test_a_timeout_reset_by_someone_else_is_cut_again_before_the_next_attempt() -> None:
    fake = _FakeTime()
    db = _FakeConnection(busy_timeout_ms=5000)
    budget = fake.budget(2.0)

    async def noop() -> None:
        return None

    await budget.run("a", noop, db=db)  # type: ignore[arg-type]
    assert db.busy_timeout_ms == 2000
    db.busy_timeout_ms = 5000  # a pragma elsewhere in the open sets it back
    await budget.run("b", noop, db=db)  # type: ignore[arg-type]

    assert db.busy_timeout_ms == 2000


async def test_a_connection_with_no_busy_timeout_is_left_alone() -> None:
    fake = _FakeTime()
    db = _FakeConnection(busy_timeout_ms=0)
    budget = fake.budget(0.5)

    async def noop() -> None:
        return None

    await budget.run("a", noop, db=db)  # type: ignore[arg-type]

    assert db.timeouts_set == []


async def test_a_body_runs_with_the_original_timeout_and_the_next_attempt_cuts_it_again() -> None:
    fake = _FakeTime()
    db = _FakeConnection(busy_timeout_ms=5000)
    budget = fake.budget(2.0)

    async def noop() -> None:
        return None

    await budget.run("begin", noop, db=db)  # type: ignore[arg-type]
    assert db.busy_timeout_ms == 2000
    await budget.release_wait(db)  # type: ignore[arg-type]
    assert db.busy_timeout_ms == 5000
    await budget.run("commit", noop, db=db)  # type: ignore[arg-type]
    assert db.busy_timeout_ms == 2000


async def test_restore_puts_the_original_timeout_back_and_does_nothing_when_it_was_never_cut() -> (
    None
):
    fake = _FakeTime()
    cut = _FakeConnection(busy_timeout_ms=5000)
    untouched = _FakeConnection(busy_timeout_ms=5000)
    budget = fake.budget(2.0)

    async def noop() -> None:
        return None

    await budget.run("a", noop, db=cut)  # type: ignore[arg-type]
    big = fake.budget(60.0)
    await big.run("b", noop, db=untouched)  # type: ignore[arg-type]
    assert cut.busy_timeout_ms == 2000

    await budget.restore()
    await big.restore()

    assert cut.busy_timeout_ms == 5000
    assert untouched.timeouts_set == []


# ---------------------------------------------------------------------------
# Every attempt is bounded, not only the first
# ---------------------------------------------------------------------------

#: The connection's own busy timeout, in the tests below: long enough that one
#: unbounded attempt overshoots the budget by far more than the slack.
_ORIGINAL_TIMEOUT_SECONDS = 1.0

#: A budget larger than the original timeout, so the first attempt is not cut.
_LARGER_BUDGET_SECONDS = 1.5

#: What a call may take beyond the budget: well under the original timeout, so a
#: later attempt that kept the full timeout cannot hide in it.
_SLACK_SECONDS = 0.3


@pytest.mark.parametrize("journal_mode", _JOURNAL_MODES)
async def test_every_attempt_of_one_call_is_bounded_by_what_is_left_of_the_budget(
    tmp_path: Path, journal_mode: str
) -> None:
    """The first attempt waits the full original timeout; the next one only the remainder.

    The budget (1.5 s) is larger than the connection's timeout (1 s), so the first
    attempt is not cut and spends 1 s inside SQLite. The second must be cut to the
    0.45 s that is left. If it kept the full second the call would run to about
    two seconds, past the budget by more than the slack.
    """
    path = tmp_path / "every-attempt.db"
    _create(path, journal_mode)
    peer = _peer(path)
    peer.execute("BEGIN IMMEDIATE")
    db = await aiosqlite.connect(path, timeout=_ORIGINAL_TIMEOUT_SECONDS)
    try:
        budget = ContentionBudget(_LARGER_BUDGET_SECONDS)
        started = time.monotonic()
        with pytest.raises(WriteContentionError) as raised:
            await asyncio.wait_for(budget.begin_immediate(db, "step"), _BOUND_SECONDS)
        elapsed = time.monotonic() - started

        assert raised.value.operation == "step"
        assert raised.value.attempts >= 2
        assert elapsed <= _LARGER_BUDGET_SECONDS + _SLACK_SECONDS
        assert db.in_transaction is False
    finally:
        await db.close()
        peer.execute("ROLLBACK")
        peer.close()


async def test_every_attempt_of_a_busy_commit_is_bounded_by_what_is_left_of_the_budget(
    tmp_path: Path,
) -> None:
    path = tmp_path / "every-commit.db"
    _create(path, "delete")
    reader = _peer(path)
    reader.execute("BEGIN")
    reader.execute("SELECT value FROM item").fetchall()
    db = await aiosqlite.connect(path, timeout=_ORIGINAL_TIMEOUT_SECONDS)

    async def body() -> None:
        await db.execute("INSERT INTO item VALUES ('never lands')")

    try:
        budget = ContentionBudget(_LARGER_BUDGET_SECONDS)
        started = time.monotonic()
        with pytest.raises(WriteContentionError) as raised:
            await asyncio.wait_for(budget.write_unit(db, "step", body), _BOUND_SECONDS)
        elapsed = time.monotonic() - started

        assert raised.value.operation == "step"
        assert raised.value.attempts >= 2
        assert elapsed <= _LARGER_BUDGET_SECONDS + _SLACK_SECONDS
        assert db.in_transaction is False
    finally:
        await db.close()
        reader.execute("ROLLBACK")
        reader.close()
    assert _rows(path) == []


class _CancelledRelease(_FakeConnection):
    """A connection whose put-back of the original timeout is cancelled before it applies."""

    cancel_release = True

    async def execute(self, sql: str) -> _FakeCursor:
        if self.cancel_release and sql == "PRAGMA busy_timeout=5000":
            raise asyncio.CancelledError
        return await super().execute(sql)


async def test_a_cancellation_that_interrupts_the_release_still_leaves_the_restore_to_do() -> None:
    """If the put-back never applied, the open's restore must still find the cut to undo."""
    fake = _FakeTime()
    db = _CancelledRelease(busy_timeout_ms=5000)
    budget = fake.budget(2.0)

    async def noop() -> None:
        return None

    await budget.run("begin", noop, db=db)  # type: ignore[arg-type]
    assert db.busy_timeout_ms == 2000
    with pytest.raises(asyncio.CancelledError):
        await budget.release_wait(db)  # type: ignore[arg-type]
    assert db.busy_timeout_ms == 2000

    db.cancel_release = False
    await budget.restore()

    assert db.busy_timeout_ms == 5000


async def test_a_backoff_that_resumes_late_is_charged_for_the_time_it_really_took() -> None:
    """The pause asked for is 50 ms; the loop gives the task back two seconds later."""
    fake = _FakeTime()
    fake.sleep_lateness = 2.0
    db = _FakeConnection(busy_timeout_ms=5000)
    budget = fake.budget(1.0)
    timeouts_seen: list[int] = []

    async def contended() -> None:
        timeouts_seen.append(db.busy_timeout_ms)
        raise _error(5)

    with pytest.raises(WriteContentionError) as raised:
        await budget.run("step", contended, db=db)  # type: ignore[arg-type]

    # The second attempt runs with the budget spent: no wait at all, and it ends the call.
    assert raised.value.attempts == 2
    assert timeouts_seen == [1000, 0]
    assert budget.spent >= 1.0


async def test_time_lost_while_the_timeout_is_being_cut_is_charged_to_the_attempt() -> None:
    """A loop that is slow to give the task back during the cut is time the open spent."""
    fake = _FakeTime()

    class _SlowCut(_FakeConnection):
        async def execute(self, sql: str) -> _FakeCursor:
            if sql.startswith("PRAGMA busy_timeout="):
                fake.now += 3.0
            return await super().execute(sql)

    db = _SlowCut(busy_timeout_ms=5000)
    budget = fake.budget(2.0)

    async def noop() -> None:
        return None

    await budget.run("step", noop, db=db)  # type: ignore[arg-type]

    assert budget.spent >= 3.0


async def test_a_stall_inside_the_cut_overshoots_by_at_most_the_timeout_it_was_given() -> None:
    """The documented bound: one attempt keeps the timeout it was given, then none is left.

    The timeout is worked out when the attempt starts (2 s of a 2 s budget). The
    loop is then held for 3 s before the statement runs, so SQLite still waits the
    2 s it was given before it gives up. That attempt is charged for all of it (so
    the call overshoots the budget, and by no more than that one timeout beyond
    the stall) and the attempt that follows is given no wait at all.
    """
    fake = _FakeTime()
    stall_seconds = 3.0

    class _StalledCut(_FakeConnection):
        async def execute(self, sql: str) -> _FakeCursor:
            if sql.startswith("PRAGMA busy_timeout="):
                fake.now += stall_seconds
            return await super().execute(sql)

    db = _StalledCut(busy_timeout_ms=5000)
    budget = fake.budget(2.0)
    waits_given: list[int] = []

    async def contended() -> None:
        given_ms = db.busy_timeout_ms
        waits_given.append(given_ms)
        fake.now += given_ms / 1000  # SQLite waits the whole timeout, then gives up
        raise _error(5)

    with pytest.raises(WriteContentionError) as first:
        await budget.run("first", contended, db=db)  # type: ignore[arg-type]

    # The wait was bounded by the timeout the attempt was given, and it is all charged.
    assert waits_given == [2000]
    assert first.value.attempts == 1
    assert budget.spent == pytest.approx(stall_seconds + 2.0)

    with pytest.raises(WriteContentionError) as second:
        await budget.run("second", contended, db=db)  # type: ignore[arg-type]

    # The attempt after it has no wait, and ends at once.
    assert waits_given == [2000, 0]
    assert second.value.attempts == 1
    assert second.value.operation == "second"
