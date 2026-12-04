"""The aiosqlite worker helper reads and stops the worker on both connection shapes.

Up to aiosqlite 0.21 a ``Connection`` is itself a thread, told to stop with a
private method; from 0.22 it owns a thread on ``_thread`` and has a public
``stop()``. Only one of them is installed in a given environment, so the two
shapes are also covered with stand-ins that mimic each, and the installed one
is covered with a real connection.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
import types
from typing import Any

import aiosqlite
import pytest

from tests._aiosqlite_worker import (
    settle_quarantined_connection,
    stop_worker,
    wait_for_worker_exit,
    worker_is_alive,
    worker_thread,
)

_STOP = object()


class _ThreadShapedConnection(threading.Thread):
    """Stands in for aiosqlite up to 0.21: the connection is the worker thread."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self._tx: queue.SimpleQueue[object] = queue.SimpleQueue()
        self.stop_requests = 0

    def run(self) -> None:
        while self._tx.get() is not _STOP:
            pass

    def _stop_running(self) -> None:
        self.stop_requests += 1
        self._tx.put(_STOP)


class _OwnedThreadConnection:
    """Stands in for aiosqlite from 0.22: a worker on ``_thread`` and a public ``stop()``."""

    def __init__(self, *, stop_returns_future: bool) -> None:
        self._tx: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._stop_returns_future = stop_returns_future
        self.stop_requests = 0

    def _work(self) -> None:
        while self._tx.get() is not _STOP:
            pass

    def stop(self) -> asyncio.Future[None] | None:
        self.stop_requests += 1
        self._tx.put(_STOP)
        if not self._stop_returns_future:
            return None
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        future.set_result(None)
        return future


async def test_a_thread_shaped_connection_is_stopped_through_its_stop_method() -> None:
    conn = _ThreadShapedConnection()
    conn.start()
    try:
        assert worker_thread(conn) is conn
        assert worker_is_alive(conn)

        await stop_worker(conn)

        assert not worker_is_alive(conn)
        assert conn.stop_requests == 1
    finally:
        conn._stop_running()
        conn.join(timeout=5)


@pytest.mark.parametrize("stop_returns_future", [True, False])
async def test_an_owned_thread_connection_is_stopped_through_its_public_stop(
    *, stop_returns_future: bool
) -> None:
    conn = _OwnedThreadConnection(stop_returns_future=stop_returns_future)
    conn._thread.start()
    try:
        assert worker_thread(conn) is conn._thread
        assert worker_is_alive(conn)

        await stop_worker(conn)

        assert not worker_is_alive(conn)
        assert conn.stop_requests == 1
    finally:
        conn.stop()
        conn._thread.join(timeout=5)


async def test_a_worker_that_already_stopped_is_left_alone() -> None:
    thread_shaped = _ThreadShapedConnection()
    thread_shaped.start()
    thread_shaped._stop_running()
    thread_shaped.join(timeout=5)
    owned = _OwnedThreadConnection(stop_returns_future=True)
    owned._thread.start()
    owned.stop()
    owned._thread.join(timeout=5)
    thread_shaped_requests = thread_shaped.stop_requests
    owned_requests = owned.stop_requests

    await stop_worker(thread_shaped)
    await stop_worker(owned)

    assert not worker_is_alive(thread_shaped)
    assert not worker_is_alive(owned)
    assert thread_shaped.stop_requests == thread_shaped_requests
    assert owned.stop_requests == owned_requests


def test_an_object_with_no_worker_thread_is_refused() -> None:
    bare: Any = object()

    with pytest.raises(AssertionError, match="no worker thread found on object"):
        worker_thread(bare)
    with pytest.raises(AssertionError, match="no worker thread found on object"):
        worker_is_alive(bare)


async def test_the_installed_aiosqlite_connection_is_read_and_stopped() -> None:
    conn = await aiosqlite.connect(":memory:")
    try:
        assert worker_is_alive(conn)

        await stop_worker(conn)

        assert not worker_is_alive(conn)
    finally:
        await stop_worker(conn)


async def test_a_worker_that_exits_a_moment_after_the_stop_is_waited_for() -> None:
    conn = _ThreadShapedConnection()
    conn.start()
    try:
        timer = threading.Timer(0.2, conn._stop_running)
        timer.start()

        assert worker_is_alive(conn)
        started = time.monotonic()
        exited = await wait_for_worker_exit(conn, wait_seconds=5.0)

        assert exited
        assert not worker_is_alive(conn)
        assert time.monotonic() - started >= 0.15
    finally:
        conn._stop_running()
        conn.join(timeout=5)


async def test_a_worker_that_never_exits_is_reported_after_the_wait() -> None:
    conn = _ThreadShapedConnection()
    conn.start()
    try:
        exited = await wait_for_worker_exit(conn, wait_seconds=0.1)

        assert not exited
        assert worker_is_alive(conn)
    finally:
        conn._stop_running()
        conn.join(timeout=5)


async def test_settling_waits_for_the_detached_close_and_then_the_worker_exit() -> None:
    conn = _ThreadShapedConnection()
    conn.start()

    async def _close_the_connection_later() -> None:
        await asyncio.sleep(0.1)
        conn._stop_running()

    close_task = asyncio.ensure_future(_close_the_connection_later())
    store = types.SimpleNamespace(_quarantine_close_task=close_task)
    try:
        assert worker_is_alive(conn)

        await settle_quarantined_connection(store, conn)

        assert close_task.done()
        assert not worker_is_alive(conn)
    finally:
        await close_task
        conn.join(timeout=5)


async def test_settling_without_a_close_task_still_waits_for_the_worker_exit() -> None:
    conn = _OwnedThreadConnection(stop_returns_future=False)
    conn._thread.start()
    store = types.SimpleNamespace(_quarantine_close_task=None)
    timer = threading.Timer(0.1, conn.stop)
    timer.start()
    try:
        await settle_quarantined_connection(store, conn)

        assert not worker_is_alive(conn)
    finally:
        timer.join(timeout=5)
        conn._thread.join(timeout=5)


async def test_settling_fails_and_stops_a_worker_that_never_exits() -> None:
    conn = _ThreadShapedConnection()
    conn.start()
    store = types.SimpleNamespace(_quarantine_close_task=None)

    with pytest.raises(AssertionError, match="still running"):
        await settle_quarantined_connection(store, conn, wait_seconds=0.1)

    assert not worker_is_alive(conn)
    assert conn.stop_requests == 1
