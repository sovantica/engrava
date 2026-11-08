"""Read and stop the worker thread behind an aiosqlite connection, on either aiosqlite shape.

Tests that prove a close left no thread behind need the connection's worker.
aiosqlite has no public handle on it, and the handle differs by version:

* up to 0.21, ``Connection`` is itself a ``threading.Thread``; a running
  worker is told to stop with the private ``_stop_running()``;
* from 0.22, ``Connection`` owns a ``Thread`` on ``_thread`` and offers a
  public ``stop()`` that returns a future (or ``None``).

The declared floor is ``aiosqlite>=0.20.0``, so a test that touched ``_thread``
or ``stop()`` directly could not run at the floor. Every such test goes through
this module instead, so the version difference is handled in one place.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from typing import Any, cast

_DEFAULT_WAIT_SECONDS = 5.0


def worker_thread(conn: Any) -> threading.Thread:  # noqa: ANN401 -- an aiosqlite connection of either shape
    """Return the thread that runs *conn*'s queries.

    Fails loudly when the connection has neither shape, so a future aiosqlite
    that moves the worker again turns the test red instead of passing without
    having looked at a thread.
    """
    if isinstance(conn, threading.Thread):
        return conn
    found = getattr(conn, "_thread", None)
    if isinstance(found, threading.Thread):
        return found
    msg = f"no worker thread found on {type(conn).__name__}: neither a Thread nor one on `_thread`"
    raise AssertionError(msg)


def worker_is_alive(conn: Any) -> bool:  # noqa: ANN401 -- an aiosqlite connection of either shape
    """Return whether *conn*'s worker thread is still running."""
    return worker_thread(conn).is_alive()


async def wait_for_worker_exit(
    conn: Any,  # noqa: ANN401 -- an aiosqlite connection of either shape
    *,
    wait_seconds: float = 2.0,
) -> bool:
    """Wait up to *wait_seconds* for *conn*'s worker thread to exit; return whether it has.

    ``close()`` returns before the worker has finished on every aiosqlite shape:
    up to 0.21 it only queues the stop, and from 0.22 it returns once the worker
    has acknowledged it, a hair before the thread ends. A test that asserts the
    worker is gone right after a close waits here instead of racing that exit.
    """
    deadline = time.monotonic() + wait_seconds
    while worker_is_alive(conn) and time.monotonic() < deadline:  # noqa: ASYNC110
        await asyncio.sleep(0.01)
    return not worker_is_alive(conn)


async def stop_worker(
    conn: Any,  # noqa: ANN401 -- an aiosqlite connection of either shape
    *,
    wait_seconds: float = _DEFAULT_WAIT_SECONDS,
) -> None:
    """Stop *conn*'s worker thread if it is running, then join it.

    A test whose close was deliberately broken calls this so the non-daemon
    worker cannot outlive it and block interpreter shutdown. Does nothing when
    the worker has already stopped. Waits at most *wait_seconds* for the stop
    to be acknowledged and at most *wait_seconds* more for the thread to exit.
    """
    thread = worker_thread(conn)
    if not thread.is_alive():
        return
    if isinstance(conn, threading.Thread):
        # ``_stop_running`` exists only on aiosqlite's own ``Thread`` subclass (up to 0.21),
        # which the ``isinstance`` check above cannot tell a type checker from a plain one.
        cast("Any", conn)._stop_running()
    else:
        stopped = conn.stop()
        if stopped is not None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stopped, timeout=wait_seconds)
    thread.join(timeout=wait_seconds)


async def settle_quarantined_connection(
    store: Any,  # noqa: ANN401 -- a store that may have quarantined its connection
    conn: Any,  # noqa: ANN401 -- the aiosqlite connection the store held before quarantine
    *,
    wait_seconds: float = _DEFAULT_WAIT_SECONDS,
) -> None:
    """Let a quarantined store's detached close finish and its worker exit.

    Quarantine hands the real connection's close to a background task and
    returns, so a test that ends right after it can close its event loop with
    that close still in flight. The worker then reports its result to a loop
    that is gone. aiosqlite up to 0.21 does not guard that report, and the
    worker thread dies with ``RuntimeError: Event loop is closed``. Awaiting
    the close here, then the worker's exit, leaves nothing in flight when the
    loop closes.

    *conn* is the connection the store held before it was quarantined: after
    quarantine the store's own handle is a refusing stand-in. A worker that has
    not exited within *wait_seconds* is stopped, and the test fails.
    """
    task = store._quarantine_close_task
    if task is not None:
        await asyncio.wait({task}, timeout=wait_seconds)
    if await wait_for_worker_exit(conn, wait_seconds=wait_seconds):
        return
    await stop_worker(conn, wait_seconds=wait_seconds)
    msg = "the quarantined connection's worker was still running; its close never finished"
    raise AssertionError(msg)
