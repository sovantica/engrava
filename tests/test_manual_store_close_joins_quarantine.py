"""A caller-managed store's ``close()`` waits for the physical close a quarantine started.

Quarantine closes the store's connection even when the caller built the store on its
own connection (the manual constructor): it hands the real connection's close to a
detached task. On aiosqlite 0.22 a second ``close()`` of that connection that overlaps
the first never returns, so a caller who followed the documented shutdown (close the
store, then the connection) could hang for good. ``close()`` on such a store therefore
joins the detached close, under ``close_timeout_seconds``, as an owned store's ``close()``
does.

The overlap is forced the way a slow disk would force it: the physical close is held
inside the worker thread, on the raw sqlite3 handle, so no ``close`` method is replaced
and both closes run aiosqlite's own code. Every wait below is bounded, so a regression
fails instead of hanging, and every connection and worker is released in ``finally``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import threading
import time
from typing import TYPE_CHECKING, Any, Self

import aiosqlite
import pytest

from engrava import ConnectionQuarantinedError, CorruptRecordError, SqliteEngravaCore
from tests._aiosqlite_worker import stop_worker, wait_for_worker_exit

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path
    from types import TracebackType

_CORE_LOGGER = "engrava.infrastructure.sqlite.engrava_core"
#: Seconds a test waits for something that must happen promptly.
_BOUND = 5.0
#: Seconds a test waits for a caller's own ``conn.close()``, which only ever hangs outright.
_CALLER_BOUND = 2.0
#: A gated worker step that its test never released gives up after this long.
_WORKER_SAFETY = 20.0


class _GatedHandle:
    """Stands in for the raw sqlite3 handle the connection's worker thread holds.

    Its ``close`` runs on the worker thread. It counts the call, tells the test it has
    started, waits for the test to release it, then closes the real handle, so the
    worker always ends. With ``fail_with`` set it then raises, the way a close that
    went wrong would. Every other attribute is the real handle's.
    """

    def __init__(self, real: sqlite3.Connection) -> None:
        self._real = real
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.fail_with: str | None = None

    def close(self) -> None:
        self.calls += 1
        self.entered.set()
        self.release.wait(timeout=_WORKER_SAFETY)
        self._real.close()
        if self.fail_with is not None:
            raise sqlite3.OperationalError(self.fail_with)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 -- the real handle's attributes
        return getattr(self._real, name)


class _Rig:
    """A manual-constructor store over the caller's own connection, with a gated close.

    It exists from the moment the connection is open, so that the scope can release it when
    building the store fails; ``store`` is set once the store and its schema are ready.
    """

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self.conn = conn
        self.handle = _GatedHandle(conn._connection)  # type: ignore[arg-type]
        self._store: SqliteEngravaCore | None = None

    @property
    def store(self) -> SqliteEngravaCore:
        assert self._store is not None, "the rig's store was never built"
        return self._store

    def gate_close(self) -> None:
        """Put the gated handle where the connection's worker thread will find it."""
        self.conn._connection = self.handle  # type: ignore[assignment]

    @property
    def quarantine_close_task(self) -> asyncio.Task[None] | None:
        """The close quarantine started, if the store got far enough to have one."""
        return None if self._store is None else self._store._quarantine_close_task

    @property
    def detached_close(self) -> asyncio.Task[None]:
        """The physical-close task quarantine started."""
        task = self.quarantine_close_task
        assert task is not None, "the store never started a physical close"
        return task


class _Scope:
    """Owns what a test starts, and ends it all in ``__aexit__``.

    Releases every gated close, waits for the tasks the test spawned, cancels the ones
    still pending, and stops every worker thread, so a failed assertion never leaves
    a non-daemon worker or a pending task behind.
    """

    def __init__(self) -> None:
        self.rigs: list[_Rig] = []
        self.tasks: list[asyncio.Future[Any]] = []
        self.holds: list[threading.Event] = []

    async def open(self, path: Path, **store_kwargs: Any) -> _Rig:  # noqa: ANN401 -- store options
        """Open a connection at *path* and build the manual store on it."""
        conn = await aiosqlite.connect(str(path))
        return await self.arm(conn, **store_kwargs)

    async def arm(self, conn: aiosqlite.Connection, **store_kwargs: Any) -> _Rig:  # noqa: ANN401 -- store options
        """Track *conn* at once, build the manual store on it, and gate its physical close."""
        rig = _Rig(conn)
        self.rigs.append(rig)
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn, **store_kwargs)
        await store.ensure_schema()
        rig._store = store
        rig.gate_close()
        return rig

    async def hold_worker(self, rig: _Rig) -> threading.Event:
        """Block *rig*'s worker thread until the returned event is set (or this scope ends)."""
        held = threading.Event()
        release = threading.Event()

        def hold() -> None:
            held.set()
            release.wait(timeout=_WORKER_SAFETY)

        self.holds.append(release)
        self.spawn(rig.conn._execute(hold))
        await _wait_until(held.is_set, "the worker thread to be held")
        return release

    def spawn(self, awaitable: Awaitable[Any]) -> asyncio.Future[Any]:
        """Run *awaitable* as a task this scope ends."""
        task = asyncio.ensure_future(awaitable)
        self.tasks.append(task)
        return task

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        for rig in self.rigs:
            rig.handle.release.set()
        for release in self.holds:
            release.set()
        await self._end_tasks()
        for rig in self.rigs:
            await self._release(rig)

    async def _release(self, rig: _Rig) -> None:
        """End *rig*'s connection: wait for a detached close, or else close it; stop its worker."""
        try:
            detached = rig.quarantine_close_task
            if detached is not None:
                if not detached.done():
                    await asyncio.wait({detached}, timeout=_BOUND)
            elif rig.conn._connection is not None:
                # No detached close: the test left a healthy connection open. Closing it also
                # closes the sqlite handle, which stopping the worker alone does not before
                # aiosqlite 0.22.
                closing = asyncio.ensure_future(rig.conn.close())
                await asyncio.wait({closing}, timeout=_BOUND)
                if not closing.done():
                    closing.cancel()
                    await asyncio.wait({closing}, timeout=_BOUND)
                if closing.done() and not closing.cancelled():
                    closing.exception()  # observed: a close failure is not an unretrieved one
        finally:
            await stop_worker(rig.conn)

    async def _end_tasks(self) -> None:
        """Wait for the spawned tasks, cancel what is still pending, observe every failure."""
        pending = [task for task in self.tasks if not task.done()]
        if pending:
            await asyncio.wait(pending, timeout=_BOUND)
        for task in self.tasks:
            if not task.done():
                task.cancel()
        if self.tasks:
            await asyncio.wait(self.tasks, timeout=_BOUND)
        for task in self.tasks:
            if task.done() and not task.cancelled():
                task.exception()  # observed: a failed task is never an unretrieved one


async def _wait_until(condition: Callable[[], bool], what: str) -> None:
    """Poll *condition* for at most ``_BOUND`` seconds; fail naming *what* when it never holds."""
    deadline = time.monotonic() + _BOUND
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.005)


async def _quarantine_by_failed_rollback(rig: _Rig) -> str:
    """Quarantine the store through engrava's own unwind path; return the reason it recorded.

    A window body fails and the rollback that should undo it fails too, so the write
    unit cannot say what state the connection is in. The detached close is then held
    on the gated handle before this returns.
    """

    async def _failing_rollback() -> None:
        msg = "rollback failed (test)"
        raise RuntimeError(msg)

    async def _failing_window() -> None:
        async with rig.store.suspend_auto_commit():
            await rig.store.remember("written inside a window that then fails")
            msg = "window body failed (test)"
            raise ValueError(msg)

    conn = rig.conn
    original = conn.rollback
    conn.rollback = _failing_rollback  # type: ignore[method-assign]
    try:
        with pytest.raises(ValueError, match="window body failed"):
            await _failing_window()
    finally:
        conn.rollback = original  # type: ignore[method-assign]
    assert rig.store._connection_quarantined, "the failed rollback did not quarantine the store"
    reason = rig.store._quarantine_reason
    assert reason is not None
    await _wait_until(rig.handle.entered.is_set, "the detached close to reach the raw handle")
    assert not rig.detached_close.done()
    return reason


async def _release_after(rig: _Rig, seconds: float) -> None:
    """Let the gated physical close finish *seconds* from now."""
    await asyncio.sleep(seconds)
    rig.handle.release.set()


async def _finished(task: asyncio.Future[Any], seconds: float) -> bool:
    """Wait at most *seconds* for *task*; return whether it finished. Never cancels it."""
    done, _ = await asyncio.wait({task}, timeout=seconds)
    return bool(done)


# ---------------------------------------------------------------------------
# The join: close() returns once quarantine's close has finished
# ---------------------------------------------------------------------------


async def test_the_callers_own_close_returns_after_the_store_close(tmp_path: Path) -> None:
    """After ``store.close()``, ``conn.close()`` is not a second close racing the first.

    The detached close is held in the worker while ``store.close()`` starts, and let go
    part-way through the wait. A ``store.close()`` that returned at once would leave the
    caller's ``conn.close()`` queued behind the detached one, and on aiosqlite 0.22 that
    second close never returns.
    """
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "join.db")
        await _quarantine_by_failed_rollback(rig)
        scope.spawn(_release_after(rig, 0.15))

        closing = scope.spawn(rig.store.close())
        assert await _finished(closing, _BOUND), "store.close() was still waiting after the bound"
        closing.result()

        caller_close = scope.spawn(rig.conn.close())
        assert await _finished(caller_close, _CALLER_BOUND), (
            "the caller's conn.close() did not return after store.close() had returned"
        )
        caller_close.result()
        assert rig.conn._connection is None
        assert rig.handle.calls == 1


async def test_leaving_the_connection_context_returns_after_the_store_close(
    tmp_path: Path,
) -> None:
    """The exit of ``async with aiosqlite.connect(...)`` closes the connection after the store."""
    async with _Scope() as scope:

        async def shutdown() -> None:
            async with aiosqlite.connect(str(tmp_path / "context.db")) as conn:
                rig = await scope.arm(conn)
                await _quarantine_by_failed_rollback(rig)
                scope.spawn(_release_after(rig, 0.15))
                await rig.store.close()

        running = scope.spawn(shutdown())
        assert await _finished(running, _BOUND), (
            "leaving `async with aiosqlite.connect(...)` after store.close() never returned"
        )
        running.result()
        assert scope.rigs[0].conn._connection is None
        assert scope.rigs[0].handle.calls == 1


async def test_close_waits_until_the_quarantine_close_has_finished(tmp_path: Path) -> None:
    """``close()`` stays pending while the detached close runs, and returns when it ends."""
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "waits.db")
        await _quarantine_by_failed_rollback(rig)

        closing = scope.spawn(rig.store.close())
        assert not await _finished(closing, 0.2), (
            "close() returned while quarantine's physical close was still in flight"
        )
        assert not rig.detached_close.done()

        rig.handle.release.set()
        assert await _finished(closing, _BOUND), "close() did not return once the close finished"
        closing.result()
        assert rig.detached_close.done()
        assert rig.conn._connection is None
        assert rig.handle.calls == 1


async def test_a_manual_store_with_no_quarantine_closes_nothing(tmp_path: Path) -> None:
    """Without a quarantine there is no close to join: ``close()`` leaves the connection open."""
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "healthy.db")

        closing = scope.spawn(rig.store.close())
        assert await _finished(closing, _BOUND), "close() on a healthy manual store did not return"
        closing.result()

        assert rig.store._quarantine_close_task is None
        assert rig.handle.calls == 0
        assert rig.conn._connection is not None
        cursor = await rig.conn.execute("SELECT 1")
        assert (await cursor.fetchone()) is not None
        thought = await rig.store.remember("written after close() on a healthy manual store")
        assert (await rig.store.get_thought(thought.thought_id)) is not None
        rig.handle.release.set()
        await rig.conn.close()
        assert rig.handle.calls == 1


# ---------------------------------------------------------------------------
# The bound: a close that does not finish raises, and never starts a second close
# ---------------------------------------------------------------------------


async def test_close_raises_when_the_quarantine_close_outlasts_the_bound(tmp_path: Path) -> None:
    """A detached close that never finishes ends ``close()`` with the typed error, once.

    The wait is bounded by ``close_timeout_seconds``, the reason quarantine recorded is
    kept, no second physical close is started, and the detached close is left running.
    """
    bound = 0.3
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "bound.db", close_timeout_seconds=bound)
        reason = await _quarantine_by_failed_rollback(rig)

        started = time.monotonic()
        closing = scope.spawn(rig.store.close())
        assert await _finished(closing, _BOUND), (
            f"close() was still waiting {_BOUND}s after a {bound}s bound"
        )
        elapsed = time.monotonic() - started
        with pytest.raises(ConnectionQuarantinedError) as raised:
            closing.result()

        assert 0.9 * bound <= elapsed < _BOUND
        assert reason in str(raised.value)
        assert rig.store._quarantine_reason == reason
        assert rig.handle.calls == 1
        assert not rig.detached_close.done()
        assert not rig.detached_close.cancelled()


async def test_a_second_close_after_the_bound_expired_waits_its_own_bound(tmp_path: Path) -> None:
    """The expiry leaves the store as it was: a later ``close()`` joins the same close.

    It raises the same error after its own bound, starts no second physical close, and
    keeps the first reason. Once the detached close has finished, ``close()`` returns.
    """
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "again.db", close_timeout_seconds=0.3)
        reason = await _quarantine_by_failed_rollback(rig)
        detached = rig.detached_close

        for attempt in ("first", "second"):
            closing = scope.spawn(rig.store.close())
            assert await _finished(closing, _BOUND), f"the {attempt} close() never returned"
            with pytest.raises(ConnectionQuarantinedError):
                closing.result()
            assert rig.handle.calls == 1
            assert rig.store._quarantine_reason == reason
            assert rig.store._quarantine_close_task is detached

        rig.handle.release.set()
        assert await _finished(detached, _BOUND)
        for _ in range(2):
            closing = scope.spawn(rig.store.close())
            assert await _finished(closing, _BOUND), "close() after the detached close ended hung"
            closing.result()
        assert rig.handle.calls == 1
        assert rig.conn._connection is None


async def test_a_cancelled_close_that_meets_the_bound_raises_the_cancellation(
    tmp_path: Path,
) -> None:
    """A cancellation outranks the expiry it runs into, and the store keeps its reason."""
    bound = 0.4
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "outranks.db", close_timeout_seconds=bound)
        reason = await _quarantine_by_failed_rollback(rig)

        closing = scope.spawn(rig.store.close())
        assert not await _finished(closing, 0.1), "close() returned before its bound"
        closing.cancel()
        assert await _finished(closing, _BOUND), "the cancelled close() never ended"
        assert closing.cancelled()

        assert rig.handle.calls == 1
        assert rig.store._quarantine_reason == reason
        assert not rig.detached_close.done()


# ---------------------------------------------------------------------------
# A quarantine that close() itself causes, and a close that fails or is cancelled
# ---------------------------------------------------------------------------


async def test_a_flush_that_quarantines_inside_close_is_waited_for(tmp_path: Path) -> None:
    """The quarantine the access-buffer flush causes is joined by the same ``close()`` call.

    The worker is held, so the flush cannot settle its ``UPDATE`` and quarantines the
    store; the detached close then queues behind the held worker. The worker is let go
    after the quarantine and well inside the join's bound, and the physical close is
    let finish a moment later. When ``close()`` has returned the connection is closed.
    """
    bound = 0.5
    async with _Scope() as scope:
        rig = await scope.open(
            tmp_path / "flush.db", access_tracking_enabled=True, close_timeout_seconds=bound
        )
        thought = await rig.store.remember("read back, so the access buffer holds an event")
        await rig.store.get_thought(thought.thought_id)
        assert len(rig.store._access_buffer) > 0
        unhold = await scope.hold_worker(rig)

        closing = scope.spawn(rig.store.close())
        await _wait_until(lambda: rig.store._connection_quarantined, "the flush to quarantine")
        assert "flush_access_buffer could not settle its UPDATE" in str(
            rig.store._quarantine_reason
        )
        unhold.set()
        assert not await _finished(closing, 0.1), (
            "close() returned while the close the flush's quarantine started was still pending"
        )

        rig.handle.release.set()
        assert await _finished(closing, _BOUND), "close() did not return once the close finished"
        closing.result()
        assert rig.detached_close.done()
        assert rig.conn._connection is None
        assert rig.handle.calls == 1


async def test_a_failing_quarantine_close_is_not_raised_by_a_manual_stores_close(
    tmp_path: Path,
) -> None:
    """The failure belongs to quarantine's close; the call that only waited for it returns.

    The raw handle fails once the test lets the close go, which is after ``close()`` has
    started waiting, so a ``close()`` that treated the close as its own would raise it.
    """
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "failing.db")
        rig.handle.fail_with = "disk I/O error (test)"
        await _quarantine_by_failed_rollback(rig)

        closing = scope.spawn(rig.store.close())
        assert not await _finished(closing, 0.1), (
            "close() returned before the physical close had ended"
        )
        rig.handle.release.set()
        assert await _finished(closing, _BOUND), "close() did not return after the release"
        assert closing.result() is None

        failure = rig.detached_close.exception()
        assert isinstance(failure, sqlite3.OperationalError), "the close did not fail"
        assert rig.conn._connection is None
        assert rig.handle.calls == 1

        again = scope.spawn(rig.store.close())
        assert await _finished(again, _BOUND), "a later close() did not return"
        assert again.result() is None


async def test_a_cancelled_close_leaves_the_quarantine_close_to_finish(tmp_path: Path) -> None:
    """Cancelling ``close()`` while it waits raises the cancellation and spares the close.

    The physical close is shielded from the caller's cancellation: it is not cancelled,
    and it ends normally once it is let go.
    """
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "cancel.db")
        await _quarantine_by_failed_rollback(rig)
        detached = rig.detached_close

        closing = scope.spawn(rig.store.close())
        assert not await _finished(closing, 0.2), "close() returned before the physical close"
        closing.cancel()
        assert not detached.cancelled()

        rig.handle.release.set()
        assert await _finished(closing, _BOUND), "the cancelled close() never ended"
        with pytest.raises(asyncio.CancelledError):
            closing.result()
        assert await _finished(detached, _BOUND), "the detached close never finished"
        assert not detached.cancelled()
        assert detached.exception() is None
        assert rig.conn._connection is None
        assert rig.handle.calls == 1


# ---------------------------------------------------------------------------
# Shutdown after an expired join: the shape the documentation gives
# ---------------------------------------------------------------------------


async def _close_store_then_connection(rig: _Rig) -> None:
    """The helper ``docs/deployment.md`` gives: the store first, then the connection.

    A ``ConnectionQuarantinedError`` means quarantine's close may still be running, so the
    connection is left to it. Any other error ``close()`` raises comes after its wait has
    finished, so the connection is closed before the error propagates. A cancellation says
    nothing about a quarantine, so ``close()`` is called once more: that call joins a close
    in flight and does nothing on a store with none, the connection is closed or left on
    the same rule, and the cancellation is raised in every case.
    """
    try:
        await rig.store.close()
    except ConnectionQuarantinedError:
        raise
    except Exception:
        await rig.conn.close()
        raise
    except asyncio.CancelledError:
        close_connection = True
        try:
            await rig.store.close()
        except ConnectionQuarantinedError:
            close_connection = False
        except Exception:  # noqa: BLE001, S110 -- the cancellation is what propagates
            pass
        if close_connection:
            with contextlib.suppress(Exception):
                await rig.conn.close()
        raise
    await rig.conn.close()


async def _documented_shutdown(
    rig: _Rig, work: Callable[[], Awaitable[None]], reported: list[str]
) -> None:
    """The shutdown shape ``docs/deployment.md`` gives for a manual store, around *work*.

    A failure of *work* stays the error that propagates; what the cleanup meets is
    *reported*.
    """
    try:
        await work()
    except BaseException:
        try:
            await _close_store_then_connection(rig)
        except Exception as exc:  # noqa: BLE001 -- never replace the real error
            reported.append(f"failed to close the store or its connection: {exc}")
        raise
    else:
        await _close_store_then_connection(rig)


@pytest.mark.parametrize("body_fails", [False, True], ids=["body returns", "body fails"])
async def test_the_documented_shutdown_leaves_the_connection_to_an_unfinished_close(
    tmp_path: Path, body_fails: bool
) -> None:
    """When the join expires, the documented shape does not close the connection.

    ``store.close()`` raises ``ConnectionQuarantinedError`` after its bound. The shape
    then returns or raises at once, with the connection and the detached close left as
    they were; it never queues a second close behind the one still running. When the
    body failed, its own error is the one that propagates.
    """
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "shape.db", close_timeout_seconds=0.3)
        reason = await _quarantine_by_failed_rollback(rig)

        async def work() -> None:
            if body_fails:
                msg = "the work failed (test)"
                raise RuntimeError(msg)

        reported: list[str] = []
        shutdown = scope.spawn(_documented_shutdown(rig, work, reported))
        assert await _finished(shutdown, _BOUND), (
            "the documented shutdown neither returned nor raised within the bound"
        )
        expected = RuntimeError if body_fails else ConnectionQuarantinedError
        with pytest.raises(expected):
            shutdown.result()
        assert len(reported) == (1 if body_fails else 0)
        assert all(reason in message for message in reported)

        assert rig.conn._connection is not None, "the shutdown closed the connection"
        assert rig.handle.calls == 1
        assert not rig.detached_close.done()

        rig.handle.release.set()
        assert await _finished(rig.detached_close, _BOUND), "the detached close never finished"
        assert rig.conn._connection is None
        assert rig.handle.calls == 1


@pytest.mark.skipif(
    issubclass(aiosqlite.Connection, threading.Thread),
    reason="before aiosqlite 0.22 both of two overlapping closes return",
)
async def test_leaving_the_connection_context_after_an_expired_join_still_hangs(
    tmp_path: Path,
) -> None:
    """The residual the documentation names: that exit stays pending, so the docs avoid it.

    ``async with aiosqlite.connect(...)`` closes the connection unconditionally. After a
    join that expired the quarantine's close is still running, and on aiosqlite 0.22 that
    second close never returns, even once the first has finished. This is aiosqlite's
    behaviour and not a defect of ``close()``: the test pins it so that the page that
    tells a caller to leave the connection alone stays true.
    """
    async with _Scope() as scope:
        expired = asyncio.Event()

        async def shutdown() -> None:
            async with aiosqlite.connect(str(tmp_path / "residual.db")) as conn:
                rig = await scope.arm(conn, close_timeout_seconds=0.3)
                await _quarantine_by_failed_rollback(rig)
                try:
                    await rig.store.close()
                except ConnectionQuarantinedError:
                    # Setting the event does not yield: the exit below queues its close
                    # before anything else runs, behind the one quarantine started.
                    expired.set()

        running = scope.spawn(shutdown())
        await _wait_until(expired.is_set, "store.close() to raise after its bound")
        rig = scope.rigs[0]
        rig.handle.release.set()

        assert not await _finished(running, _CALLER_BOUND), (
            "the exit of `async with aiosqlite.connect(...)` returned after an expired join"
        )
        assert await _finished(rig.detached_close, _BOUND), "the detached close never finished"


# ---------------------------------------------------------------------------
# A non-quarantine error from close(): the wait has finished, so the connection is closed
# ---------------------------------------------------------------------------


def _flush_finds_a_damaged_record(
    store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
) -> CorruptRecordError:
    """Make the store's access-buffer flush read a damaged record; return that error."""
    error = CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))

    async def _flush() -> int:
        raise error

    monkeypatch.setattr(store, "flush_access_buffer", _flush)
    return error


async def test_a_damaged_record_from_the_flush_is_raised_only_after_the_join(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one error ``close()`` raises besides the quarantine ones comes after the wait.

    The flush reads a damaged record while quarantine's close is in flight. ``close()``
    keeps that error until the join has finished and only then raises it, so a caller
    that sees it may close its own connection: nothing it could overlap is running.
    """
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "damaged.db", access_tracking_enabled=True)
        error = _flush_finds_a_damaged_record(rig.store, monkeypatch)
        await _quarantine_by_failed_rollback(rig)

        closing = scope.spawn(rig.store.close())
        assert not await _finished(closing, 0.2), "close() raised before the join had finished"
        assert not rig.detached_close.done()

        rig.handle.release.set()
        assert await _finished(closing, _BOUND), "close() did not return once the close finished"
        assert closing.exception() is error
        assert rig.detached_close.done()
        assert rig.conn._connection is None


async def test_an_expired_join_outranks_a_damaged_record_from_the_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the join expires the damaged record is not raised: the typed error is.

    That is the case a caller must leave the connection alone in, and it is the only
    case in which the join has not finished.
    """
    async with _Scope() as scope:
        rig = await scope.open(
            tmp_path / "outranked.db", access_tracking_enabled=True, close_timeout_seconds=0.3
        )
        _flush_finds_a_damaged_record(rig.store, monkeypatch)
        await _quarantine_by_failed_rollback(rig)

        closing = scope.spawn(rig.store.close())
        assert await _finished(closing, _BOUND), "close() was still waiting after the bound"
        assert isinstance(closing.exception(), ConnectionQuarantinedError)
        assert rig.conn._connection is not None
        assert not rig.detached_close.done()


@pytest.mark.parametrize("body_fails", [False, True], ids=["body returns", "body fails"])
async def test_the_documented_shutdown_closes_the_connection_after_a_non_quarantine_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body_fails: bool
) -> None:
    """An error from ``store.close()`` that is not the quarantine's does not strand the connection.

    The store is healthy and its flush reads a damaged record, so ``close()`` raises
    that record's error after its wait, with no close in flight. The shape closes the
    connection, then lets the error propagate (or reports it, when the body failed and
    its own error is the one to see). The worker is gone afterwards.
    """
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "other.db", access_tracking_enabled=True)
        error = _flush_finds_a_damaged_record(rig.store, monkeypatch)
        rig.handle.release.set()

        async def work() -> None:
            if body_fails:
                msg = "the work failed (test)"
                raise RuntimeError(msg)

        reported: list[str] = []
        shutdown = scope.spawn(_documented_shutdown(rig, work, reported))
        assert await _finished(shutdown, _BOUND), "the documented shutdown did not finish"
        if body_fails:
            assert isinstance(shutdown.exception(), RuntimeError)
            assert reported == [f"failed to close the store or its connection: {error}"]
        else:
            assert shutdown.exception() is error
            assert reported == []

        assert rig.conn._connection is None, "the shutdown left the connection open"
        assert await wait_for_worker_exit(rig.conn), "the connection's worker is still running"
        assert rig.handle.calls == 1


async def test_a_flush_quarantine_and_a_stuck_close_take_three_bounds(
    tmp_path: Path,
) -> None:
    """Three waits run in turn, each up to ``close_timeout_seconds``, on a manual store too.

    The worker never answers: the flush waits one bound, the cancelled flush waits one
    more for its queued ``UPDATE`` and quarantines the store, and the join waits a third
    for the close that quarantine started. This is the figure ``docs/deployment.md`` gives.
    """
    bound = 0.3
    async with _Scope() as scope:
        rig = await scope.open(
            tmp_path / "three.db", access_tracking_enabled=True, close_timeout_seconds=bound
        )
        thought = await rig.store.remember("read back, so the access buffer holds an event")
        await rig.store.get_thought(thought.thought_id)
        await scope.hold_worker(rig)

        started = time.monotonic()
        closing = scope.spawn(rig.store.close())
        assert await _finished(closing, 3 * bound + _BOUND), "close() never gave up"
        elapsed = time.monotonic() - started

        assert isinstance(closing.exception(), ConnectionQuarantinedError)
        assert "flush_access_buffer could not settle its UPDATE" in str(
            rig.store._quarantine_reason
        )
        assert 2.7 * bound <= elapsed < 3 * bound + _BOUND


# ---------------------------------------------------------------------------
# A cancelled shutdown: a cancellation does not say whether a quarantine close is running
# ---------------------------------------------------------------------------


async def _no_work() -> None:
    """The body of a shutdown that has nothing to do."""


async def test_a_shutdown_cancelled_during_a_healthy_flush_still_closes_the_connection(
    tmp_path: Path,
) -> None:
    """A cancellation is not a quarantine: nothing is running, and the connection is closed.

    The worker is held while ``close()`` flushes the access buffer, the shutdown is
    cancelled, and the worker is let go before the cancelled flush gives up. The store
    never quarantines, so no close of the connection is in flight, and the shutdown has
    to close it itself before the cancellation propagates.
    """
    async with _Scope() as scope:
        rig = await scope.open(
            tmp_path / "healthy-cancel.db", access_tracking_enabled=True, close_timeout_seconds=5.0
        )
        rig.handle.release.set()
        thought = await rig.store.remember("read back, so the access buffer holds an event")
        await rig.store.get_thought(thought.thought_id)
        unhold = await scope.hold_worker(rig)

        shutdown = scope.spawn(_documented_shutdown(rig, _no_work, []))
        await _wait_until(lambda: len(rig.store._access_buffer) == 0, "the flush to take its batch")
        shutdown.cancel()
        await asyncio.sleep(0.05)
        unhold.set()

        assert await _finished(shutdown, _BOUND), "the cancelled shutdown never ended"
        assert shutdown.cancelled()
        assert not rig.store._connection_quarantined
        assert rig.store._quarantine_close_task is None
        assert rig.conn._connection is None, "the cancelled shutdown left the connection open"
        assert await wait_for_worker_exit(rig.conn), "the connection's worker is still running"
        assert rig.handle.calls == 1


async def test_a_failing_connection_close_does_not_replace_the_cancellation(
    tmp_path: Path,
) -> None:
    """The cancellation is what propagates even when closing the connection then fails."""
    async with _Scope() as scope:
        rig = await scope.open(
            tmp_path / "cancel-fail.db", access_tracking_enabled=True, close_timeout_seconds=5.0
        )
        rig.handle.release.set()
        rig.handle.fail_with = "disk I/O error (test)"
        thought = await rig.store.remember("read back, so the access buffer holds an event")
        await rig.store.get_thought(thought.thought_id)
        unhold = await scope.hold_worker(rig)

        shutdown = scope.spawn(_documented_shutdown(rig, _no_work, []))
        await _wait_until(lambda: len(rig.store._access_buffer) == 0, "the flush to take its batch")
        shutdown.cancel()
        await asyncio.sleep(0.05)
        unhold.set()

        assert await _finished(shutdown, _BOUND), "the cancelled shutdown never ended"
        assert shutdown.cancelled(), f"the cancellation was replaced by {shutdown.exception()!r}"
        assert rig.handle.calls == 1


async def test_a_shutdown_cancelled_while_a_quarantine_close_runs_joins_it_then_closes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The retry joins the close quarantine started, and the connection is closed after it.

    The shutdown is cancelled while ``close()`` waits for the held physical close, and the
    first ``close()`` gives up at its bound with the cancellation. The physical close is
    let go only once that has happened, during the retry's own wait: the shutdown must
    still be pending until then, and must not queue a second close of the connection.
    """
    caplog.set_level(logging.WARNING, logger=_CORE_LOGGER)
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "joins.db", close_timeout_seconds=0.6)
        await _quarantine_by_failed_rollback(rig)

        shutdown = scope.spawn(_documented_shutdown(rig, _no_work, []))
        assert not await _finished(shutdown, 0.1), "the shutdown ended before its bound"
        shutdown.cancel()
        await _wait_until(
            lambda: any("while a cancellation was already pending" in m for m in caplog.messages),
            "the first close() to give up on its bound",
        )
        assert not shutdown.done(), "the shutdown ended without waiting for the close in flight"

        rig.handle.release.set()
        assert await _finished(shutdown, _BOUND), "the cancelled shutdown never ended"
        assert shutdown.cancelled()
        assert rig.detached_close.done()
        assert rig.conn._connection is None
        assert await wait_for_worker_exit(rig.conn), "the connection's worker is still running"
        assert rig.handle.calls == 1


async def test_a_shutdown_cancelled_while_the_join_never_finishes_leaves_the_connection(
    tmp_path: Path,
) -> None:
    """When the retry's join expires too, the connection is left to the close still running.

    The cancellation is the error that propagates, after the retry has waited its own
    bound. The connection stays open, with no second close queued behind the first.
    """
    bound = 0.3
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "never.db", close_timeout_seconds=bound)
        await _quarantine_by_failed_rollback(rig)

        started = time.monotonic()
        shutdown = scope.spawn(_documented_shutdown(rig, _no_work, []))
        assert not await _finished(shutdown, 0.1), "the shutdown ended before its bound"
        shutdown.cancel()
        assert await _finished(shutdown, _BOUND), "the cancelled shutdown never ended"
        elapsed = time.monotonic() - started

        assert shutdown.cancelled()
        assert elapsed >= 1.8 * bound, "the shutdown did not retry the close"
        assert rig.conn._connection is not None, "the shutdown closed a connection still in use"
        assert rig.handle.calls == 1
        assert not rig.detached_close.done()


# ---------------------------------------------------------------------------
# The scope itself: a failed setup, or a test that fails, leaves nothing open
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure", ["constructor", "schema"])
async def test_a_failed_setup_still_releases_the_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """The connection is tracked from the moment it is open, so a setup error leaks nothing."""
    opened: list[aiosqlite.Connection] = []
    real_connect = aiosqlite.connect

    def _recording_connect(*args: Any, **kwargs: Any) -> aiosqlite.Connection:  # noqa: ANN401
        connection = real_connect(*args, **kwargs)
        opened.append(connection)
        return connection

    async def _failing_schema(self: SqliteEngravaCore) -> None:
        msg = "the schema could not be applied (test)"
        raise RuntimeError(msg)

    def _failing_constructor(self: SqliteEngravaCore, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        msg = "the store could not be built (test)"
        raise RuntimeError(msg)

    monkeypatch.setattr(aiosqlite, "connect", _recording_connect)
    if failure == "schema":
        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _failing_schema)
    else:
        monkeypatch.setattr(SqliteEngravaCore, "__init__", _failing_constructor)

    async with _Scope() as scope:
        with pytest.raises(RuntimeError, match="could not be"):
            await scope.open(tmp_path / "setup.db")

    assert len(opened) == 1
    try:
        assert opened[0]._connection is None, "the failed setup left the connection open"
        assert await wait_for_worker_exit(opened[0]), "the failed setup left its worker running"
    finally:
        # Whatever the scope left behind must not outlive this test: the worker is not a daemon.
        await stop_worker(opened[0])


async def test_the_scope_closes_a_connection_a_failing_test_left_open(tmp_path: Path) -> None:
    """A healthy connection a test never closed is closed, not only its worker stopped.

    Before aiosqlite 0.22, stopping the worker ends the thread but leaves the sqlite handle
    open, so the scope closes the connection first.
    """
    async with _Scope() as scope:
        rig = await scope.open(tmp_path / "left-open.db")
        assert rig.conn._connection is not None

    try:
        assert rig.conn._connection is None, "the scope left a healthy connection open"
        assert await wait_for_worker_exit(rig.conn)
        assert rig.handle.calls == 1
    finally:
        await stop_worker(rig.conn)
