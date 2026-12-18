"""A failed runtime ``COMMIT`` ends its own transaction, one way or another.

``suspend_auto_commit``'s clean-exit commit and the plain ``_maybe_commit``
call both commit through ``SqliteEngravaCore._commit_or_recover``. ``COMMIT``
can fail on its own account -- most concretely, a concurrent connection still
holding a read lock when ``busy_timeout`` expires, reported as
``SQLITE_BUSY`` -- while the write transaction stays open on the connection
in that case. Left alone, a later, unrelated
write on the *same* connection would then commit the failed operation's
changes right alongside its own -- exercised below, on a real file-backed
database, with nothing more exotic than one blocking reader.

When the commit itself fails, ``_commit_or_recover`` attempts a rollback of
the now-known-bad transaction, and quarantines the connection via the
existing ``_quarantine_connection`` mechanism when that rollback also cannot
be trusted -- mirroring ``_write_readback_savepoint``'s own unwind-failure
handling for the same reason: a caller must never be able to reach a commit
that could flush an indeterminate transaction.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import ConnectionQuarantinedError, SqliteEngravaCore
from tests._aiosqlite_worker import settle_quarantined_connection
from tests.test_partial_field_updates import _thought

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine
    from pathlib import Path

# ---------------------------------------------------------------------------
# Fixtures + helpers -- real cross-connection contention
# ---------------------------------------------------------------------------


@pytest.fixture
async def db_path(tmp_path: Path) -> str:
    """A real on-disk database file in rollback-journal mode (not WAL).

    Non-WAL is required: only in rollback-journal mode can a concurrent
    reader's own lock make the *writer's* ``COMMIT`` itself fail with
    ``SQLITE_BUSY`` once ``busy_timeout`` elapses. In WAL mode a reader never
    blocks a writer's commit this way, so a failed commit could not be
    reproduced through it.
    """
    path = str(tmp_path / "failed-commit.db")
    async with aiosqlite.connect(path) as conn:
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA foreign_keys=ON")
        bootstrap = SqliteEngravaCore(conn)
        await bootstrap.ensure_schema()
    return path


async def _open_store(
    db_path: str, *, busy_timeout_ms: int
) -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
    """Open a fresh connection + store against *db_path* with a given busy timeout.

    Deliberately small ``busy_timeout_ms`` so a real busy failure surfaces in
    milliseconds instead of production's default seconds.
    """
    conn = await aiosqlite.connect(db_path)
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys=ON")
    await conn.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
    return conn, SqliteEngravaCore(conn)


async def _open_blocking_reader(db_path: str) -> aiosqlite.Connection:
    """Open a second connection holding a read transaction (a SHARED lock).

    A small write transaction stays buffered in the writer's page cache and
    only needs to escalate to an ``EXCLUSIVE`` lock at ``COMMIT`` time -- which
    this reader's own ``SHARED`` lock blocks until the writer's
    ``busy_timeout`` gives up.
    """
    reader = await aiosqlite.connect(db_path)
    await reader.execute("BEGIN")
    cursor = await reader.execute("SELECT thought_id FROM thought")
    await cursor.fetchall()
    return reader


async def _stored_thought_ids(db_path: str) -> set[str]:
    """Read back every ``thought_id`` from a fresh, independent connection."""
    conn = await aiosqlite.connect(db_path)
    try:
        cursor = await conn.execute("SELECT thought_id FROM thought")
        return {row[0] for row in await cursor.fetchall()}
    finally:
        await conn.close()


# ---------------------------------------------------------------------------
# 1. A busy COMMIT does not become durable via a later, unrelated write
# ---------------------------------------------------------------------------


class TestABusyCommitDoesNotSurviveViaALaterWrite:
    """A failed commit's write is not published by a later, unrelated commit."""

    async def test_standalone_write_busy_commit_is_not_published_later(self, db_path: str) -> None:
        """The plain ``_maybe_commit`` path (a single ``create_thought``)."""
        reader = await _open_blocking_reader(db_path)
        conn, store = await _open_store(db_path, busy_timeout_ms=200)
        try:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                await store.create_thought(_thought("t-should-not-land"))

            # The failed commit must not leave the transaction open for a
            # later, unrelated commit on this same connection to inherit.
            assert store._db.in_transaction is False

            # Remove the reader and perform an unrelated write.
            await reader.close()
            await store.create_thought(_thought("t-unrelated"))
        finally:
            # ``reader.close()`` is idempotent (a no-op once already closed),
            # so closing it here unconditionally -- even on the success path,
            # where it was already closed above -- never double-fails, and it
            # tears down the reader's own connection worker thread even when
            # an assertion above fails first.
            await reader.close()
            await conn.close()

        # Reopen independently: only the unrelated write is durable.
        assert await _stored_thought_ids(db_path) == {"t-unrelated"}

    async def test_outermost_suspend_auto_commit_busy_commit_is_not_published_later(
        self, db_path: str
    ) -> None:
        """The outermost ``suspend_auto_commit`` / ``bulk_store`` path."""
        reader = await _open_blocking_reader(db_path)
        conn, store = await _open_store(db_path, busy_timeout_ms=200)
        try:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                await store.bulk_store([_thought("t-batch-1"), _thought("t-batch-2")])

            assert store._db.in_transaction is False

            await reader.close()
            await store.create_thought(_thought("t-unrelated"))
        finally:
            await reader.close()
            await conn.close()

        assert await _stored_thought_ids(db_path) == {"t-unrelated"}


# ---------------------------------------------------------------------------
# 2. A commit failure rolls back rather than leaving the transaction open
# ---------------------------------------------------------------------------


async def _in_memory_store() -> SqliteEngravaCore:
    """A schema-bootstrapped store over its own ``:memory:`` connection.

    Callers that do **not** expect this scenario to quarantine the connection
    must close ``store._db`` themselves once done (see the two fixture-free
    ``db``/``store`` helpers elsewhere in this suite for the pattern) --
    otherwise nothing in the test stops aiosqlite's connection worker thread,
    and a non-daemon worker keeps the test process from exiting at interpreter
    shutdown. A test that
    *does* quarantine the connection does not call ``close()``:
    ``_quarantine_connection`` already schedules the real connection's own close.
    It waits for that close instead, with ``settle_quarantined_connection``.
    """
    db = await aiosqlite.connect(":memory:")
    db.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(db, embedding_provider=None, auto_embed=False)
    await store.ensure_schema()
    return store


class TestFailedCommitRollsBackTheTransaction:
    """A commit failure is unwound, not merely re-raised over an open transaction."""

    async def test_maybe_commit_path_rolls_back_on_commit_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _in_memory_store()
        commit_error = sqlite3.OperationalError("database is locked")

        async def failing_commit() -> None:
            raise commit_error

        monkeypatch.setattr(store._db, "commit", failing_commit)

        try:
            with pytest.raises(sqlite3.OperationalError) as excinfo:
                await store.create_thought(_thought("t-1"))

            assert excinfo.value is commit_error
            assert store._db.in_transaction is False
            assert store._connection_quarantined is False
        finally:
            await store._db.close()

    async def test_suspend_auto_commit_path_rolls_back_on_commit_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _in_memory_store()
        commit_error = sqlite3.OperationalError("database is locked")

        async def failing_commit() -> None:
            raise commit_error

        async def _write_then_break_commit() -> None:
            async with store.suspend_auto_commit():
                await store.create_thought(_thought("t-1"))
                monkeypatch.setattr(store._db, "commit", failing_commit)

        try:
            with pytest.raises(sqlite3.OperationalError) as excinfo:
                await _write_then_break_commit()

            assert excinfo.value is commit_error
            assert store._db.in_transaction is False
            assert store._connection_quarantined is False
        finally:
            await store._db.close()


# ---------------------------------------------------------------------------
# 3. A failed rollback after a failed commit quarantines the connection
# ---------------------------------------------------------------------------


class TestFailedRollbackAfterFailedCommitQuarantines:
    """When the compensating rollback itself cannot be trusted either.

    Quarantining schedules the real connection's own close and returns without
    waiting for it, so each test here waits for that close and for the worker to
    exit before it ends (``settle_quarantined_connection``): a worker still
    answering when the test's event loop closes dies on aiosqlite 0.20.
    """

    async def test_quarantines_and_chains_both_failures(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _in_memory_store()
        conn = store._db
        commit_error = sqlite3.OperationalError("database is locked")
        rollback_error = sqlite3.OperationalError("disk I/O error")

        async def failing_commit() -> None:
            raise commit_error

        async def failing_rollback() -> None:
            raise rollback_error

        monkeypatch.setattr(store._db, "commit", failing_commit)
        monkeypatch.setattr(store._db, "rollback", failing_rollback)

        try:
            with pytest.raises(sqlite3.OperationalError) as excinfo:
                await store.create_thought(_thought("t-1"))

            assert excinfo.value is commit_error
            assert excinfo.value.__cause__ is rollback_error
            assert store._connection_quarantined is True
        finally:
            await settle_quarantined_connection(store, conn)

    async def test_quarantined_connection_refuses_further_writes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _in_memory_store()
        conn = store._db
        commit_error_message = "database is locked"
        rollback_error_message = "disk I/O error"

        async def failing_commit() -> None:
            raise sqlite3.OperationalError(commit_error_message)

        async def failing_rollback() -> None:
            raise sqlite3.OperationalError(rollback_error_message)

        monkeypatch.setattr(store._db, "commit", failing_commit)
        monkeypatch.setattr(store._db, "rollback", failing_rollback)

        try:
            with pytest.raises(sqlite3.OperationalError):
                await store.create_thought(_thought("t-1"))

            with pytest.raises(ConnectionQuarantinedError):
                await store.create_thought(_thought("t-unrelated-after-quarantine"))
        finally:
            await settle_quarantined_connection(store, conn)


# ---------------------------------------------------------------------------
# 4. Cancellation during the commit, or during its recovery
# ---------------------------------------------------------------------------


class TestCancellationDuringCommit:
    """Cancellation is caught alongside every other exception, and unwound."""

    async def test_cancellation_during_commit_still_rolls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _in_memory_store()

        async def cancelling_commit() -> None:
            raise asyncio.CancelledError

        monkeypatch.setattr(store._db, "commit", cancelling_commit)

        try:
            with pytest.raises(asyncio.CancelledError):
                await store.create_thought(_thought("t-1"))

            assert store._db.in_transaction is False
            assert store._connection_quarantined is False
        finally:
            await store._db.close()

    async def test_cancellation_during_the_rollback_wins_over_the_commit_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cancellation raised by the unwind itself outranks the error it unwinds.

        Mirrors ``_write_readback_savepoint``'s own rule for the identical
        shape: the commit failed for an ordinary reason, but the rollback
        attempting to recover from it is what actually gets cancelled -- the
        caller must see that cancellation, not the original commit error, and
        the connection must still be quarantined since the transaction's real
        state was never confirmed. Does not close the connection explicitly --
        quarantining already schedules that -- but waits for it (see
        ``_in_memory_store``'s docstring).
        """
        store = await _in_memory_store()
        conn = store._db
        commit_error_message = "database is locked"

        async def failing_commit() -> None:
            raise sqlite3.OperationalError(commit_error_message)

        async def cancelling_rollback() -> None:
            raise asyncio.CancelledError

        monkeypatch.setattr(store._db, "commit", failing_commit)
        monkeypatch.setattr(store._db, "rollback", cancelling_rollback)

        try:
            with pytest.raises(asyncio.CancelledError):
                await store.create_thought(_thought("t-1"))

            assert store._connection_quarantined is True
        finally:
            await settle_quarantined_connection(store, conn)


# ---------------------------------------------------------------------------
# 5. A cancellation on TTL cleanup's final commit
# ---------------------------------------------------------------------------

_EXPIRED = "2000-01-01T00:00:00+00:00"
_WAIT_SECONDS = 10.0


class TestCancellationOnTheFinalCommitOfTtlCleanup:
    """The two outcomes of a cancellation that lands on the outermost window's commit.

    ``docs/error-handling.md`` (``suspend_auto_commit``) and ``docs/upgrade.md`` (the 0.7
    notes on ``suspend_auto_commit``) call a cancellation that lands while the outermost
    window's own ``commit()`` is in flight *indeterminate*: the commit runs after the body
    has returned, outside the rollback branch, and may or may not have completed by the time
    the cancellation propagates. These are controlled injections of the two ends of that
    window, not a claim that the real race is reproducible: the commit is replaced by a gate
    the test cancels at, and the gate either never calls the real commit (the transaction is
    rolled back) or awaits it first (the transaction has ended and the cancellation
    propagates unchanged).

    The task runs ``cleanup_expired()`` inside ``suspend_auto_commit()``: a bare call
    commits at window depth 0 through ``_maybe_commit``, not through the window's final
    commit.
    """

    @staticmethod
    @contextlib.asynccontextmanager
    async def _delete_store(db_path: str) -> AsyncIterator[SqliteEngravaCore]:
        """A store with the delete strategy and one committed expired thought, closed on exit.

        The connection is closed on any failure of the setup too.
        """
        conn = await aiosqlite.connect(db_path)
        try:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA foreign_keys=ON")
            store = SqliteEngravaCore(conn, ttl_strategy="delete")
            await store.create_thought(
                _thought("t-expired").model_copy(update={"expires_at": _EXPIRED})
            )
            await conn.commit()
            assert await _stored_thought_ids(db_path) == {"t-expired"}
            yield store
        finally:
            await conn.close()

    async def _run_cancelled_at_the_gate(
        self, store: SqliteEngravaCore, *, commit_first: bool
    ) -> tuple[list[int], Callable[[], Coroutine[Any, Any, None]]]:
        """Cancel the cleanup at a gate that stands in for the window's commit.

        Returns the window depths the gate saw and the real commit, to be put back.
        """
        real_commit = store._db.commit
        depths: list[int] = []
        reached = asyncio.Event()
        hold = asyncio.Event()

        async def gate() -> None:
            depths.append(store._skip_auto_commit_depth)
            if commit_first:
                await real_commit()
            reached.set()
            await hold.wait()

        store._db.commit = gate  # type: ignore[method-assign]

        async def cleanup_in_a_window() -> None:
            async with store.suspend_auto_commit():
                await store.cleanup_expired()

        task = asyncio.ensure_future(cleanup_in_a_window())
        gate_waiter = asyncio.ensure_future(reached.wait())
        try:
            done, _ = await asyncio.wait(
                {task, gate_waiter}, timeout=_WAIT_SECONDS, return_when=asyncio.FIRST_COMPLETED
            )
            if task in done:
                task.result()  # a failure before the gate surfaces as itself
                pytest.fail("the cleanup finished without reaching the commit gate")
            assert gate_waiter in done, "the commit gate was never reached"
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=_WAIT_SECONDS)
            assert done, "the cancelled cleanup never settled"
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            hold.set()  # the gate is never left closed on the way out
            gate_waiter.cancel()
            await asyncio.wait({gate_waiter}, timeout=_WAIT_SECONDS)
            if not task.done():
                task.cancel()
                await asyncio.wait({task}, timeout=_WAIT_SECONDS)
            assert task.done(), "the cleanup task is still running; its connection stays in use"
            if not task.cancelled():
                task.exception()  # retrieve the outcome, so the loop does not report it
        return depths, real_commit

    async def test_a_cancellation_before_the_real_commit_rolls_the_cleanup_back(
        self, db_path: str
    ) -> None:
        async with self._delete_store(db_path) as store:
            depths, real_commit = await self._run_cancelled_at_the_gate(store, commit_first=False)

            assert depths == [1]
            assert await _stored_thought_ids(db_path) == {"t-expired"}
            assert store._db.in_transaction is False
            assert store._connection_quarantined is False
            assert store._skip_auto_commit_depth == 0

            store._db.commit = real_commit  # type: ignore[method-assign]
            await store.create_thought(_thought("t-follow-up"))
            assert await _stored_thought_ids(db_path) == {"t-expired", "t-follow-up"}

    async def test_a_cancellation_after_the_real_commit_keeps_the_cleanup_committed(
        self, db_path: str
    ) -> None:
        async with self._delete_store(db_path) as store:
            depths, real_commit = await self._run_cancelled_at_the_gate(store, commit_first=True)

            assert depths == [1]
            assert await _stored_thought_ids(db_path) == set()
            assert store._db.in_transaction is False
            assert store._connection_quarantined is False
            assert store._skip_auto_commit_depth == 0

            store._db.commit = real_commit  # type: ignore[method-assign]
            await store.create_thought(_thought("t-follow-up"))
            assert await _stored_thought_ids(db_path) == {"t-follow-up"}
