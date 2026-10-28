"""The physical-close task's outcome is observed on every path through ``close()``.

``close()`` drains the task that performs the physical close under a shield, so
a cancellation of the awaiting caller never reaches the task itself. When that
cancellation arrives during the drain and the physical close then fails, the
task's exception must still be retrieved: asyncio reports "Task exception was
never retrieved" when such a task is collected unobserved. Observing the failure
is not the same as raising it: the caller's cancellation outranks anything the
cleanup discovers about itself, so the failure is logged and the cancellation
is what propagates.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import time
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import SqliteEngravaCore

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_LOGGER_NAME = "engrava.infrastructure.sqlite.engrava_core"
_FAILURE_LOG = "close() failed while a cancellation was already pending"


class _LoopErrors:
    """Collect what the running loop's exception handler is asked to report."""

    def __init__(self) -> None:
        self.messages: list[str] = []

    def __call__(self, _loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        self.messages.append(str(context.get("message", "")))

    def unretrieved(self) -> list[str]:
        return [m for m in self.messages if "never retrieved" in m]


@pytest.fixture
async def loop_errors() -> AsyncIterator[_LoopErrors]:
    """Route the running loop's unhandled-error reports into a list."""
    loop = asyncio.get_running_loop()
    errors = _LoopErrors()
    loop.set_exception_handler(errors)
    try:
        yield errors
    finally:
        loop.set_exception_handler(None)


class _GatedClose:
    """A stand-in for the connection's ``close`` that waits for a release.

    It performs the real close once released, so the worker thread always
    stops, and then optionally fails the way a close that went wrong would.
    """

    def __init__(self, conn: aiosqlite.Connection, *, fail_message: str | None) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0
        self._real_close = conn.close
        self._fail_message = fail_message

    async def __call__(self) -> None:
        self.calls += 1
        self.started.set()
        await self.release.wait()
        await self._real_close()
        if self._fail_message is not None:
            raise RuntimeError(self._fail_message)


async def _make_store(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_message: str | None,
    access_tracking: bool = False,
) -> tuple[SqliteEngravaCore, aiosqlite.Connection, _GatedClose]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn, access_tracking_enabled=access_tracking)
    store._owns_connection = True
    await store.ensure_schema()
    gate = _GatedClose(conn, fail_message=fail_message)
    monkeypatch.setattr(conn, "close", gate)
    return store, conn, gate


async def _worker_stopped(conn: aiosqlite.Connection) -> bool:
    """Wait briefly for the connection's worker thread to exit, then report it."""
    deadline = time.monotonic() + 2.0
    while conn._thread.is_alive() and time.monotonic() < deadline:  # noqa: ASYNC110
        await asyncio.sleep(0.01)
    return not conn._thread.is_alive()


async def _stop_worker(conn: aiosqlite.Connection) -> None:
    """Never leave a non-daemon worker thread running past a test."""
    if conn._thread.is_alive():
        stopped = conn.stop()
        if stopped is not None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stopped, timeout=5)
        conn._thread.join(timeout=5)


async def _let_go_of_the_close_task(store: SqliteEngravaCore) -> None:
    """Drop the store's reference to the close task, as a finished caller does.

    Once the last reference goes, asyncio reports the task's exception if
    nobody retrieved it. The report comes from the task's finalizer, so the
    loop is given a few turns to release its own callbacks and the cycles a
    finished ``close()`` leaves behind are collected right after.
    """
    assert store._quarantine_close_task is not None
    store._quarantine_close_task = None
    for _ in range(3):
        await asyncio.sleep(0)
    for _ in range(3):
        gc.collect()


async def _cancel_close_during_the_drain(
    store: SqliteEngravaCore,
    gate: _GatedClose,
    *,
    cancellations: int = 1,
) -> None:
    """Cancel ``close()`` while it drains the physical close, then let that finish.

    Returns normally only when ``close()`` ended with ``CancelledError``; any
    other outcome fails the calling test.
    """
    task = asyncio.ensure_future(store.close())
    await gate.started.wait()
    for _ in range(cancellations):
        task.cancel()
        await asyncio.sleep(0)
    gate.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task


def _failure_logs(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == _LOGGER_NAME and _FAILURE_LOG in r.getMessage()]


# ---------------------------------------------------------------------------
# The capture itself
# ---------------------------------------------------------------------------


async def test_the_capture_reports_a_task_failure_nobody_retrieved(
    loop_errors: _LoopErrors,
) -> None:
    """Self-check: the capture used below does see an unobserved task failure."""

    async def _fails() -> None:
        msg = "nobody reads this"
        raise RuntimeError(msg)

    task = asyncio.ensure_future(_fails())
    await asyncio.sleep(0)
    assert task.done()
    del task
    for _ in range(3):
        gc.collect()

    assert len(loop_errors.unretrieved()) == 1


# ---------------------------------------------------------------------------
# A cancellation arriving while close() drains the physical close
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cancellations", [1, 3])
async def test_a_close_failure_under_a_drain_cancellation_is_logged_not_raised(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loop_errors: _LoopErrors,
    cancellations: int,
) -> None:
    """The reviewer's sequence: cancel during the drain, then the close fails.

    The cancellation is what ``close()`` raises; the failure is retrieved from
    the task, so asyncio has nothing to report, and it is logged with its
    exception because that log line is the only trace of it.
    """
    store, conn, gate = await _make_store(monkeypatch, fail_message="physical close failed")
    try:
        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            await _cancel_close_during_the_drain(store, gate, cancellations=cancellations)
        await _let_go_of_the_close_task(store)

        assert loop_errors.unretrieved() == []
        records = _failure_logs(caplog)
        assert len(records) == 1
        assert records[0].exc_info is not None
        assert isinstance(records[0].exc_info[1], RuntimeError)
        assert str(records[0].exc_info[1]) == "physical close failed"
        assert gate.calls == 1
        assert await _worker_stopped(conn)
    finally:
        await _stop_worker(conn)


async def test_a_clean_close_under_a_drain_cancellation_logs_nothing(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loop_errors: _LoopErrors,
) -> None:
    """Control: observing a successful close adds no noise, and the cancellation wins."""
    store, conn, gate = await _make_store(monkeypatch, fail_message=None)
    try:
        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            await _cancel_close_during_the_drain(store, gate)
        await _let_go_of_the_close_task(store)

        assert loop_errors.unretrieved() == []
        assert _failure_logs(caplog) == []
        assert gate.calls == 1
        assert await _worker_stopped(conn)
    finally:
        await _stop_worker(conn)


async def test_a_close_failure_under_a_flush_and_a_drain_cancellation_is_logged_not_raised(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loop_errors: _LoopErrors,
) -> None:
    """A cancellation deferred from the flush does not stop the drain's one being observed."""
    store, conn, gate = await _make_store(
        monkeypatch, fail_message="physical close failed", access_tracking=True
    )
    flush_started = asyncio.Event()

    async def _flush_stalls_forever() -> int:
        flush_started.set()
        await asyncio.sleep(10)
        return 0

    monkeypatch.setattr(store, "flush_access_buffer", _flush_stalls_forever)
    try:
        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            task = asyncio.ensure_future(store.close())
            await flush_started.wait()
            task.cancel()  # lands in the flush: deferred, the close still runs
            await gate.started.wait()
            task.cancel()  # lands in the drain of the physical close
            await asyncio.sleep(0)
            gate.release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            del task
        await _let_go_of_the_close_task(store)

        assert loop_errors.unretrieved() == []
        assert len(_failure_logs(caplog)) == 1
        assert gate.calls == 1
        assert await _worker_stopped(conn)
    finally:
        await _stop_worker(conn)


# ---------------------------------------------------------------------------
# Controls: the paths that already observed the task keep doing so
# ---------------------------------------------------------------------------


async def test_a_close_failure_with_no_cancellation_still_raises(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loop_errors: _LoopErrors,
) -> None:
    """Control: with nothing outranking it, the caller's own close failure is raised."""
    store, conn, gate = await _make_store(monkeypatch, fail_message="physical close failed")
    gate.release.set()
    try:
        with (
            caplog.at_level(logging.WARNING, logger=_LOGGER_NAME),
            pytest.raises(RuntimeError, match="physical close failed"),
        ):
            await store.close()
        await _let_go_of_the_close_task(store)

        assert loop_errors.unretrieved() == []
        assert _failure_logs(caplog) == []
        assert await _worker_stopped(conn)
    finally:
        await _stop_worker(conn)


async def test_a_close_failure_under_a_flush_cancellation_is_logged_not_raised(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loop_errors: _LoopErrors,
) -> None:
    """Control: the deferred-cancellation path logs the failure and raises the cancellation."""
    store, conn, gate = await _make_store(
        monkeypatch, fail_message="physical close failed", access_tracking=True
    )
    gate.release.set()
    flush_started = asyncio.Event()

    async def _flush_stalls_forever() -> int:
        flush_started.set()
        await asyncio.sleep(10)
        return 0

    monkeypatch.setattr(store, "flush_access_buffer", _flush_stalls_forever)
    try:
        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            task = asyncio.ensure_future(store.close())
            await flush_started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            del task
        await _let_go_of_the_close_task(store)

        assert loop_errors.unretrieved() == []
        assert len(_failure_logs(caplog)) == 1
        assert await _worker_stopped(conn)
    finally:
        await _stop_worker(conn)


async def test_a_call_that_does_not_own_the_close_task_does_not_report_its_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loop_errors: _LoopErrors,
) -> None:
    """Control: a call piggybacking on a quarantine's close leaves the report to its owner.

    The quarantine consumes the task's outcome itself, so a second caller that
    is cancelled while it waits has nothing of its own to log.
    """
    store, conn, gate = await _make_store(monkeypatch, fail_message="physical close failed")
    try:
        await store._quarantine_connection("indeterminate")
        await gate.started.wait()
        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            task = asyncio.ensure_future(store.close())
            await asyncio.sleep(0)  # close() is now draining the quarantine's task
            task.cancel()
            await asyncio.sleep(0)
            gate.release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            del task
        await _let_go_of_the_close_task(store)

        assert loop_errors.unretrieved() == []
        assert _failure_logs(caplog) == []
        assert gate.calls == 1
        assert await _worker_stopped(conn)
    finally:
        await _stop_worker(conn)
