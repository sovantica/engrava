"""Bounded waiting on a busy database for the schema upgrade of one open.

Several processes can open the same database at once, and the first open after
an upgrade migrates it. SQLite's busy handler (``PRAGMA busy_timeout``) waits
for a lock once and then gives up, with no fairness between waiters. This
module adds the retries the upgrade needs, at the points where a retry is safe:

* ``BEGIN IMMEDIATE`` that fails with ``SQLITE_BUSY``: nothing was read or
  written yet, so it is simply issued again.
* ``COMMIT`` that fails with ``SQLITE_BUSY`` (for example a reader that holds a
  snapshot in rollback-journal mode): the transaction stays open, so the same
  ``COMMIT`` is issued again. The work inside the transaction is never re-run.
* A statement outside any transaction that meets ``SQLITE_BUSY`` (the connection
  pragmas of a migrating open, its first version read, the FTS probe).

A step body is never retried. All of these retries draw on one cumulative
:class:`ContentionBudget` per open. When it runs out the unit that holds a
transaction rolls it back and the open raises
:class:`~engrava.domain.exceptions.WriteContentionError`, naming the step it
was in. SQLite gives no fairness: a peer that commits and takes the lock again
many times can use up the budget across several steps of one open, so success
is promised only when the opener's cumulative wait fits the budget. A later
open converges in any case.

**SQLite's own wait counts too.** A wait that SQLite's busy handler absorbs
inside one statement raises nothing, so counting only the attempts that failed
would let a string of individually successful waits run past the budget. Before
each budgeted attempt the connection's ``PRAGMA busy_timeout`` is therefore cut
to what is left of the budget, never above the value the connection had when
the budget first met it. Once the budget is spent the next attempt runs with a
timeout of zero, so contention fails at once and the open raises. A step body
is not an attempt: it runs with the connection's own timeout, as it always did.
The open puts the original timeout back when it ends, whatever way that is
(:meth:`ContentionBudget.restore`).

**A documented bound.** The budget is applied when each attempt starts. If the
event loop is held by other code between that point and the statement, that one
attempt can still wait up to the timeout it was given; the time is charged, and
the next attempt gets none.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeVar

from engrava.domain.exceptions import WriteContentionError
from engrava.infrastructure.sqlite.core._cleanup import _run_cleanup_step_quietly

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import aiosqlite

_T = TypeVar("_T")

#: Cumulative seconds one open may spend waiting out lock contention across all
#: of its retried operations: the connection setup, the first version read, each
#: ``BEGIN IMMEDIATE`` and ``COMMIT`` of the upgrade, the FTS probe, and the
#: ``BEGIN IMMEDIATE`` and ``COMMIT`` of the sqlite-vec index preparation that
#: follows it, and the reads that decide it. The time a step body spends doing
#: its own work is not counted, nor is a wait SQLite makes inside it while the
#: lock is held (in rollback-journal mode, for readers when it spills its cache);
#: that wait is bounded by the connection's own busy timeout.
MIGRATION_CONTENTION_BUDGET_SECONDS: Final = 60.0

#: Names the connection pragmas of a migrating open in the error raised when the
#: budget runs out.
CONNECTION_SETUP_STEP: Final = "connection setup"

#: Names the reads an open makes outside any transaction (the first version
#: read, the FTS probe) in the same error.
SCHEMA_SETUP_STEP: Final = "schema setup"

#: Names the write unit that makes the sqlite-vec index current (it rebuilds an
#: index that is behind, and otherwise adds the rows the index lacks and drops its
#: orphans), in the same error.
VECTOR_INDEX_REBUILD_STEP: Final = "sqlite-vec index rebuild"

#: Names what an open does before that write unit (the read that tells whether the
#: database counts index currency, the commit that ends a transaction the caller
#: left open), in the same error.
VECTOR_INDEX_SETUP_STEP: Final = "sqlite-vec index setup"

#: Delay before the second attempt of a retried operation, doubling per attempt
#: up to :data:`_RETRY_DELAY_CAP_SECONDS`. Each attempt has already waited out
#: ``PRAGMA busy_timeout`` inside SQLite, so this only keeps a hot loop from
#: spinning when the busy timeout is short or zero.
_RETRY_DELAY_START_SECONDS: Final = 0.05

#: A remainder of the budget below this is spent: ``PRAGMA busy_timeout`` counts
#: whole milliseconds, so an attempt could not be given less than none.
_MIN_WAIT_SECONDS: Final = 0.001

#: Longest delay between two attempts of a retried operation.
_RETRY_DELAY_CAP_SECONDS: Final = 0.5

#: The primary result code ``SQLITE_BUSY``; its extended forms (recovery,
#: snapshot, timeout) carry it in the low byte.
_SQLITE_BUSY: Final = getattr(sqlite3, "SQLITE_BUSY", 5)

#: Mask that reduces an extended result code to its primary code.
_PRIMARY_CODE_MASK: Final = 0xFF


@dataclass
class _BusyWait:
    """A connection whose busy timeout the budget bounds, and what it must put back.

    Attributes:
        db: The connection.
        original_ms: Its ``PRAGMA busy_timeout`` when the budget first met it.
        lowered: Whether the budget has set a lower timeout that is still in effect.

    """

    db: aiosqlite.Connection
    original_ms: int
    lowered: bool = False


def is_busy_error(exc: BaseException) -> bool:
    """Return ``True`` when *exc* is ``SQLITE_BUSY`` or one of its extended forms.

    Classified by result code, never by message text, which is locale and
    driver dependent. A locked schema (``SQLITE_LOCKED``) or any other
    ``OperationalError`` is not contention that a retry would clear.

    Args:
        exc: The exception a statement raised.

    Returns:
        ``True`` for lock contention, ``False`` for anything else.

    """
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    return isinstance(code, int) and code & _PRIMARY_CODE_MASK == _SQLITE_BUSY


class ContentionBudget:
    """The cumulative wait one open may spend on a busy database.

    One instance is created at the start of a migrating open and handed from
    the connection setup into ``ensure_schema``, so a single bound covers every
    retried operation of that open. The time spent in an attempt that met
    contention, in an attempt that eventually succeeded after waiting, and in
    the delays between attempts all count; the time a step body spends on its
    own work does not, because it is never run inside a retried operation.

    The budget also bounds SQLite's own busy wait: before each attempt that goes
    through :meth:`run` with a connection, that connection's busy timeout is cut
    to the remaining budget (see the module docstring). The cut is applied when
    the attempt starts: if the event loop is held by other code between that
    point and the statement, that one attempt can still wait up to the timeout it
    was given; the time is charged and the next attempt gets none. The caller
    that ends the open calls :meth:`restore`.

    Args:
        seconds: The budget. ``None`` reads
            :data:`MIGRATION_CONTENTION_BUDGET_SECONDS` when the instance is
            created.
        clock: A monotonic clock in seconds, injectable for tests.
        sleep: An awaitable sleep, injectable for tests.

    """

    def __init__(
        self,
        seconds: float | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._limit = MIGRATION_CONTENTION_BUDGET_SECONDS if seconds is None else seconds
        self._spent = 0.0
        self._clock = clock
        self._sleep = sleep
        self._waits: list[_BusyWait] = []

    @property
    def spent(self) -> float:
        """Seconds of the budget used so far."""
        return self._spent

    @property
    def remaining(self) -> float:
        """Seconds of the budget left, never below zero."""
        return max(self._limit - self._spent, 0.0)

    async def run(
        self,
        step: str,
        operation: Callable[[], Awaitable[_T]],
        *,
        db: aiosqlite.Connection | None,
        resumable: Callable[[], bool] | None = None,
    ) -> _T:
        """Run *operation*, issuing it again while it meets ``SQLITE_BUSY``.

        Only a busy error is retried; any other exception propagates at once.
        The operation must be safe to issue again: a statement outside a
        transaction, a ``BEGIN IMMEDIATE`` that did not start, or a ``COMMIT``
        that left its transaction open.

        Args:
            step: Names the work, for the error raised when the budget is spent.
            operation: Builds and returns the awaitable for one attempt.
            db: The connection *operation* runs on. Before each attempt its busy
                timeout is cut to the remaining budget, so SQLite's own wait
                cannot run past it; a spent budget leaves the attempt no wait
                at all. ``None`` for an operation on no connection (a test).
            resumable: Consulted after a busy failure. When it returns ``False``
                the failure is raised instead of retried; a ``COMMIT`` passes
                "the transaction is still open" here, since a retry against a
                connection that has no transaction would report success for a
                commit that never happened.

        Returns:
            What the successful attempt returned.

        Raises:
            WriteContentionError: When the budget is spent and the last attempt
                was still busy. The busy error is chained as the cause.

        """
        attempts = 0
        delay = _RETRY_DELAY_START_SECONDS
        while True:
            attempts += 1
            # The attempt is timed from before its busy timeout is cut, so that a
            # late resumption of the event loop during the cut is charged too.
            started = self._clock()
            if db is not None:
                await self._bound_wait(db)
            try:
                result = await operation()
            except sqlite3.OperationalError as exc:
                if not is_busy_error(exc):
                    raise
                self._spent += self._clock() - started
                if resumable is not None and not resumable():
                    raise
                if self.remaining < _MIN_WAIT_SECONDS:
                    raise WriteContentionError(operation=step, attempts=attempts) from exc
                pause = min(delay, self.remaining)
                # Charge the time the backoff really took, not the pause asked for:
                # the event loop may resume the task late, and every second of that
                # is time the open spent waiting.
                slept_from = self._clock()
                await self._sleep(pause)
                self._spent += self._clock() - slept_from
                delay = min(delay * 2, _RETRY_DELAY_CAP_SECONDS)
            else:
                self._spent += self._clock() - started
                return result

    async def _wait_for(self, db: aiosqlite.Connection) -> _BusyWait:
        """Return the record for *db*, reading its busy timeout the first time."""
        for wait in self._waits:
            if wait.db is db:
                return wait
        cursor = await db.execute("PRAGMA busy_timeout")
        row = await cursor.fetchone()
        wait = _BusyWait(db, int(row[0]) if row else 0)
        self._waits.append(wait)
        return wait

    async def _bound_wait(self, db: aiosqlite.Connection) -> None:
        """Cut *db*'s busy timeout to the remaining budget, never above its original.

        Nothing is issued while the budget is larger than the original timeout,
        which is every attempt of a normal open. Once it is smaller, the pragma
        is issued before every attempt rather than only when the value changes,
        so a timeout reset by someone else in between cannot undo the bound.

        The connection is marked as needing :meth:`restore` *before* the pragma
        is awaited. A cancellation delivered during that await can leave the cut
        applied (the statement runs on the connection's worker thread whether or
        not the caller is still waiting for it), and restoring a connection that
        was not cut is harmless.
        """
        wait = await self._wait_for(db)
        target = min(wait.original_ms, int(self.remaining * 1000))
        if target < wait.original_ms:
            wait.lowered = True
            await db.execute(f"PRAGMA busy_timeout={target}")

    async def release_wait(self, db: aiosqlite.Connection) -> None:
        """Put *db*'s original busy timeout back for work that is not a budgeted attempt.

        A step body runs under the write lock with the connection's own timeout.
        The next budgeted attempt cuts it again. Nothing is issued unless the
        budget has lowered it. The connection stays marked as needing
        :meth:`restore` until the pragma has completed, so a cancellation that
        interrupts it leaves nothing for the open to miss.

        Args:
            db: The connection.

        """
        for wait in self._waits:
            if wait.db is db and wait.lowered:
                await db.execute(f"PRAGMA busy_timeout={wait.original_ms}")
                wait.lowered = False

    async def restore(self) -> None:
        """Put every bound connection's original busy timeout back, ending the open.

        Called when the open ends, whatever way it ends, so that the store's
        runtime behaviour is what it was configured to be. A failure to restore
        is logged and does not replace the error already propagating; a
        cancellation delivered to the restore itself is raised.

        Raises:
            asyncio.CancelledError: If one was delivered while restoring.

        """
        for wait in self._waits:
            if not wait.lowered:
                continue

            async def _put_back(target: _BusyWait = wait) -> None:
                await target.db.execute(f"PRAGMA busy_timeout={target.original_ms}")

            cancelled = await _run_cleanup_step_quietly(_put_back, "restoring PRAGMA busy_timeout")
            wait.lowered = False
            if cancelled is not None:
                raise cancelled

    async def begin_immediate(self, db: aiosqlite.Connection, step: str) -> None:
        """Take the write lock with ``BEGIN IMMEDIATE``, retrying while it is busy.

        Args:
            db: The connection to open the transaction on.
            step: Names the work, for the error raised when the budget is spent.

        Raises:
            WriteContentionError: When the budget is spent and the lock is
                still held by a peer.

        """
        await self.run(step, lambda: db.execute("BEGIN IMMEDIATE"), db=db)

    async def commit(self, db: aiosqlite.Connection, step: str) -> None:
        """Commit the open transaction, retrying the same ``COMMIT`` while it is busy.

        Args:
            db: The connection whose transaction to commit.
            step: Names the work, for the error raised when the budget is spent.

        Raises:
            WriteContentionError: When the budget is spent and the commit is
                still busy. The transaction is left open for the caller to
                roll back.

        """
        await self.run(step, db.commit, db=db, resumable=lambda: db.in_transaction)

    async def commit_or_roll_back(self, db: aiosqlite.Connection, step: str) -> None:
        """Commit the open transaction under the budget, or end it when that fails.

        For a caller that holds a transaction it did not open and needs the
        connection free before it takes a unit of its own. :meth:`commit` leaves
        the transaction open when the budget runs out; this rolls it back after a
        failure of any kind, a cancellation included. A rollback that itself
        fails is logged.

        Args:
            db: The connection whose transaction to commit.
            step: Names the work, for the error raised when the budget is spent.

        Raises:
            WriteContentionError: When the budget is spent and the commit is
                still busy; the transaction has been rolled back.

        """
        try:
            await self.commit(db, step)
        except BaseException as exc:
            cancelled = await _roll_back_quietly(db, step)
            if cancelled is not None:
                raise cancelled from exc
            raise

    async def write_unit(
        self,
        db: aiosqlite.Connection,
        step: str,
        body: Callable[[], Awaitable[_T]],
    ) -> _T:
        """Run *body* in its own write transaction, taken and ended under the budget.

        ``BEGIN IMMEDIATE`` takes the write lock before *body* reads anything,
        so every decision *body* makes is made from a state no peer can change
        until the commit. *body* runs once. A failure of any kind, a
        cancellation included, and a commit that stays busy until the budget
        is spent, roll the transaction back before the error propagates, so no
        transaction or lock is left on the connection.

        Args:
            db: The connection to open the transaction on. It must have no
                transaction open.
            step: Names the work, for the error raised when the budget is spent.
            body: The work to do under the lock. It must not commit or roll back.

        Returns:
            What *body* returned.

        Raises:
            WriteContentionError: When the budget is spent before the lock is
                taken or the commit lands.

        """
        try:
            await self.begin_immediate(db, step)
            await self.release_wait(db)
            result = await body()
            await self.commit(db, step)
        except BaseException as exc:
            # ``BaseException``: a cancellation delivered inside the unit must
            # also leave no transaction behind. A cancellation delivered to the
            # rollback itself outranks the error that was propagating.
            cancelled = await _roll_back_quietly(db, step)
            if cancelled is not None:
                raise cancelled from exc
            raise
        return result


async def _roll_back_quietly(db: aiosqlite.Connection, step: str) -> asyncio.CancelledError | None:
    """End the open transaction of *step*, logging rather than raising a failure.

    The driver-level rollback is tried first. If it fails and the connection
    still reports a transaction, the transaction is ended with the statement
    itself, so that a failure of the driver call alone does not leave the
    transaction (and the write lock) open.

    Args:
        db: The connection whose transaction to end.
        step: Names the work, for the log line of a failed cleanup.

    Returns:
        The ``CancelledError`` delivered to the cleanup itself, if any.

    """
    cancelled = await _run_cleanup_step_quietly(db.rollback, f"rolling back {step}")
    if cancelled is None and db.in_transaction:
        cancelled = await _run_cleanup_step_quietly(
            lambda: db.execute("ROLLBACK"), f"ending the transaction of {step}"
        )
    return cancelled
