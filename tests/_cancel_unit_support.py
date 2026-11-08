"""Hold aiosqlite's worker so one statement stays queued, then let a test cancel the caller.

aiosqlite runs each statement on a single worker thread, from a FIFO queue. A task that is
cancelled while its statement is still queued stops waiting at once, but the worker runs the
statement later. The tests in this family reproduce that with a controller:

* ``QueuedStatement`` wraps the connection's ``_execute``. Just before the chosen statement is
  queued it queues a blocking job first, so the worker is busy and the statement waits behind
  it. It then sets ``queued``.
* The test cancels the calling task (once or more), then releases the gate. Nothing here
  injects a cancellation into a statement or sleeps for a duration chosen to be long enough:
  the test controller decides every ordering.

The gate waits on a ``threading.Event`` with a bound, so a test that fails without releasing it
cannot keep the worker thread, and with it the interpreter, alive.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

#: A bound on every wait, so a broken implementation fails a test instead of hanging it.
GUARD_SECONDS = 10.0

#: How long a gate blocks the worker if the test never releases it.
_GATE_BOUND_SECONDS = 30.0


def thought(thought_id: str, *, content: str | None = None) -> ThoughtRecord:
    """Build a minimal ACTIVE thought."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence of {thought_id}",
        content=content if content is not None else f"content of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        source_type=KnowledgeSource.EXPERIENCE,
    )


def edge(edge_id: str = "e-1", from_id: str = "t-1", to_id: str = "t-2") -> EdgeRecord:
    """Build an edge between two thoughts."""
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=from_id,
        to_thought_id=to_id,
        edge_type=EdgeType.ASSOCIATED,
        weight=0.5,
        created_cycle=0,
        source=KnowledgeSource.EXPERIENCE,
    )


def label_of(fn: object, args: tuple[object, ...]) -> str:
    """Name a job queued on the worker: its SQL text, or the method it runs (``commit``)."""
    if args and isinstance(args[0], str):
        return args[0]
    return str(getattr(fn, "__name__", fn))


def starts(prefix: str) -> Callable[[str], bool]:
    """Match a statement whose text starts with *prefix*, ignoring case."""
    return lambda label: label.upper().startswith(prefix.upper())


def is_job(name: str) -> Callable[[str], bool]:
    """Match a queued job by the method it runs, such as ``rollback`` or ``commit``."""
    return lambda label: label == name


class QueuedStatement:
    """Park the worker right before the *nth* statement that matches, so it stays queued.

    Args:
        conn: The store's connection.
        match: Whether a queued job, named by :func:`label_of`, is the one to hold back.
        nth: Which match to hold back.
        then_hold: Also queue a second blocking job right after that statement. The worker
            runs the statement once the first gate opens and then blocks on the second
            gate, which stands for another coroutine's long read.
    """

    def __init__(
        self,
        conn: aiosqlite.Connection,
        match: Callable[[str], bool],
        *,
        nth: int = 1,
        then_hold: bool = False,
    ) -> None:
        self.queued = asyncio.Event()
        self.labels: list[str] = []
        self._conn: Any = conn
        self._match = match
        self._nth = nth
        self._seen = 0
        self._then_hold = then_hold
        self._gate = threading.Event()
        self._hold = threading.Event()
        self._tasks: list[asyncio.Task[Any]] = []
        self._real = self._conn._execute
        self._conn._execute = self._spy

    async def _spy(self, fn: Callable[..., object], *args: object, **kwargs: object) -> object:
        label = label_of(fn, args)
        self.labels.append(label)
        if not self.queued.is_set() and self._match(label):
            self._seen += 1
            if self._seen == self._nth:
                loop = asyncio.get_running_loop()
                self._tasks.append(
                    loop.create_task(self._real(self._gate.wait, _GATE_BOUND_SECONDS))
                )
                await asyncio.sleep(0)
                if self._then_hold:
                    # The held statement first, then a second blocking job: the worker
                    # blocks on it once the statement has run.
                    inner = loop.create_task(self._real(fn, *args, **kwargs))
                    later = loop.create_task(self._real(self._hold.wait, _GATE_BOUND_SECONDS))
                    self._tasks.extend([inner, later])
                    await asyncio.sleep(0)
                    self.queued.set()
                    return await inner
                self.queued.set()
        return await self._real(fn, *args, **kwargs)

    async def wait_queued(self, task: asyncio.Future[Any] | None = None) -> None:
        """Wait, bounded, until the held statement is queued behind the gate.

        Args:
            task: The task running the call under test. When it ends first, the call failed
                before reaching its statement, and that fails the test with what it raised
                instead of leaving the test waiting for a statement that will never come.

        """
        waiter = asyncio.ensure_future(self.queued.wait())
        watched: set[asyncio.Future[Any]] = {waiter} if task is None else {waiter, task}
        try:
            await asyncio.wait(watched, timeout=GUARD_SECONDS, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
        if self.queued.is_set():
            return
        if task is not None and task.done():
            ended = "was cancelled" if task.cancelled() else f"raised {task.exception()!r}"
            pytest.fail(f"the call ended before its statement was queued: it {ended}")
        pytest.fail(f"the statement was not queued within {GUARD_SECONDS} seconds")

    def release(self) -> None:
        """Open the gate: the worker runs the held statement and what is behind it."""
        self._gate.set()

    def release_hold(self) -> None:
        """Open the second gate, the long read queued after the held statement."""
        self._hold.set()

    async def close(self) -> None:
        """Open both gates, put the connection's own ``_execute`` back, and end the spy's tasks.

        Every task the spy started is cancelled and awaited, so none outlives the block that
        installed the spy. The worker still runs the jobs it was given; only the spy's wait for
        them ends.
        """
        self._gate.set()
        self._hold.set()
        self._conn._execute = self._real
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)


@contextlib.asynccontextmanager
async def parked(
    conn: aiosqlite.Connection,
    match: Callable[[str], bool],
    *,
    nth: int = 1,
    then_hold: bool = False,
) -> AsyncIterator[QueuedStatement]:
    """Install a :class:`QueuedStatement` for the block, then open its gates and end its tasks."""
    watch = QueuedStatement(conn, match, nth=nth, then_hold=then_hold)
    try:
        yield watch
    finally:
        await watch.close()


async def waited(event: asyncio.Event, seconds: float = GUARD_SECONDS) -> None:
    """Wait for *event*, and fail the test if it is not set within *seconds*."""
    try:
        await asyncio.wait_for(event.wait(), seconds)
    except TimeoutError:
        pytest.fail(f"the event was not set within {seconds} seconds")


async def finished(task: asyncio.Future[Any], seconds: float = GUARD_SECONDS) -> Any:  # noqa: ANN401 -- the task's result
    """Wait for *task* without cancelling it, and return what it returned (or raise what it raised).

    ``await task`` under ``asyncio.timeout`` is no guard for a task that keeps waiting through a
    cancellation, as a write unit does while its statement is queued: the timeout cancels the task,
    which carries on, and the wait never ends. This waits on the side and fails the test instead.
    """
    done, _ = await asyncio.wait({task}, timeout=seconds)
    if not done:
        pytest.fail(f"the task was still running after {seconds} seconds")
    return task.result()


async def outcome_of(task: asyncio.Future[Any]) -> BaseException | None:
    """Wait for *task* and return what it raised, or ``None`` when it returned."""
    done, _ = await asyncio.wait({task}, timeout=GUARD_SECONDS)
    if not done:
        pytest.fail(f"the task was still running after {GUARD_SECONDS} seconds")
    try:
        task.result()
    except BaseException as exc:  # noqa: BLE001 -- the test asserts on it
        return exc
    return None


async def cancel_while_queued(
    task: asyncio.Task[Any], watch: QueuedStatement, *, cancels: int = 1
) -> bool:
    """Cancel *task* once its statement is queued, then open the gate.

    Args:
        task: The task running the call under test.
        watch: The held statement.
        cancels: How many ``cancel()`` requests to make before the gate opens.

    Returns:
        Whether the task had finished before the gate opened. A call that stops waiting
        at the cancellation does; a call that settles its statement first does not.

    """
    await watch.wait_queued(task)
    for _ in range(cancels):
        task.cancel()
        await asyncio.sleep(0)
    finished = task.done()
    watch.release()
    return finished


async def drain(conn: aiosqlite.Connection) -> None:
    """Wait until the worker has run everything queued before this call."""
    probe: Any = conn
    async with asyncio.timeout(GUARD_SECONDS):
        await probe._execute(lambda: None)


async def open_store(
    path: Path,
    **kwargs: Any,  # noqa: ANN401 -- forwarded to the store
) -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
    """Open a file-backed store with its schema, over a connection the caller closes."""
    conn = await aiosqlite.connect(str(path))
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn, embedding_provider=None, auto_embed=False, **kwargs)
    await store.ensure_schema()
    return conn, store


def durable_rows(path: Path, sql: str) -> list[tuple[Any, ...]]:
    """Read committed rows through a connection of its own."""
    conn = sqlite3.connect(str(path), timeout=0)
    try:
        return [tuple(row) for row in conn.execute(sql).fetchall()]
    finally:
        conn.close()


def another_connection_can_take_the_write_lock(path: Path) -> bool:
    """Whether a second connection can ``BEGIN IMMEDIATE`` on the file at once."""
    other = sqlite3.connect(str(path), timeout=0, isolation_level=None)
    try:
        try:
            other.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            return False
        other.execute("ROLLBACK")
        return True
    finally:
        other.close()


@contextlib.asynccontextmanager
async def store_on_file(
    path: Path,
    **kwargs: Any,  # noqa: ANN401 -- forwarded to the store
) -> AsyncIterator[tuple[aiosqlite.Connection, SqliteEngravaCore]]:
    """A file-backed store whose connection is closed, quarantined or not, on exit."""
    conn, store = await open_store(path, **kwargs)
    try:
        yield conn, store
    finally:
        if store._connection_quarantined:
            task = store._quarantine_close_task
            if task is not None:
                await asyncio.wait({task}, timeout=GUARD_SECONDS)
        else:
            await conn.close()


def _retrieve(task: asyncio.Future[Any]) -> None:
    """Mark a finished task's exception as retrieved, so nothing is reported as lost."""
    if not task.cancelled():
        task.exception()


def run_in_task(coro: Awaitable[Any]) -> asyncio.Task[Any]:
    """Start *coro* as a task the test can cancel; its outcome is retrieved when it ends."""
    task = asyncio.ensure_future(coro)
    task.add_done_callback(_retrieve)
    return task
