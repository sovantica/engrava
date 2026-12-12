"""Shared pieces of the tests for how a store, a manager and the CLI close an embedding provider.

Every HTTP client a provider builds is routed to an ``httpx.MockTransport``; nothing here opens a
socket. :class:`Probe` stands in for a provider's ``aclose()`` so a test can make it fail, block,
and see whether it was cancelled. :class:`_ChildRun` runs a test's cancelled close in a child
process under deadlines the test enforces, for a close the event loop could otherwise wait on
forever.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import gc
import logging
import multiprocessing
import os
import queue
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

import httpx

from engrava import EmbeddingConfig, EngravaConfig
from engrava.infrastructure.sqlite.core import _cleanup

if TYPE_CHECKING:
    from collections.abc import Callable
    from multiprocessing.connection import Connection

    import pytest

KINDS = ("ollama", "openai-compatible")
VECTOR = [0.1, 0.2, 0.3]

#: The longest a blocked ``aclose()`` of a :class:`Probe` waits for its release.
BLOCK_LIMIT_S = 6.0

#: The most a bounded wait may take, measured from where the provider close started. It is a
#: hang guard only: far above any bound a test sets, so a loaded host does not fail it, and
#: below BLOCK_LIMIT_S, so a wait that is never bounded does. It cannot tell one bound from
#: ten; :func:`record_provider_wait_timeouts` does.
WITHIN_S = BLOCK_LIMIT_S - 1.0


def record_provider_wait_timeouts(monkeypatch: pytest.MonkeyPatch) -> list[float | None]:
    """Record the timeout of every ``asyncio.wait`` that waits for a provider close.

    The deadline a wait is armed with is what makes it one bound, and, unlike a wall-clock
    measurement, it does not depend on how late the host runs the test. A wait is a provider
    close's when the task it waits for is one of the running provider closes.

    Args:
        monkeypatch: Replaces ``asyncio.wait`` with a recording wrapper that delegates to it.

    Returns:
        The list the timeouts are appended to, in the order the waits begin.

    """
    timeouts: list[float | None] = []
    real_wait = asyncio.wait

    async def recording_wait(
        tasks: Any,  # noqa: ANN401
        *,
        timeout: float | None = None,  # noqa: ASYNC109 -- mirrors the signature of asyncio.wait
        **kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        if any(task in _cleanup._RUNNING_PROVIDER_CLOSES for task in tasks):
            timeouts.append(timeout)
        return await real_wait(tasks, timeout=timeout, **kwargs)

    monkeypatch.setattr(asyncio, "wait", recording_wait)
    return timeouts


async def eventually(condition: Callable[[], bool], *, within_s: float = 5.0) -> None:
    """Wait until *condition* holds, polling the loop, or fail after *within_s* seconds."""
    deadline = time.monotonic() + within_s
    while not condition():
        assert time.monotonic() < deadline, "the condition never held"
        await asyncio.sleep(0.005)


class CancelTarget:
    """Cancels, when called, the future that the test sets on it once it has one."""

    def __init__(self) -> None:
        self.future: asyncio.Future[Any] | None = None

    def __call__(self) -> None:
        assert self.future is not None
        self.future.cancel()


class CancelOnLog(logging.Handler):
    """Requests the cancellation of a task, from inside the log call that reports a failed close.

    ``Task.cancel()`` called while the task runs synchronously is delivered only at its next
    suspension point: the situation of a cancellation that arrives during a log call.

    Args:
        task: The task to cancel when a record about the embedding provider is emitted.

    """

    def __init__(self, task: asyncio.Task[Any] | None) -> None:
        super().__init__(level=logging.WARNING)
        self._task = task
        self.cancelled_at_log = 0

    def emit(self, record: logging.LogRecord) -> None:
        if self._task is not None and "embedding provider" in record.getMessage():
            self.cancelled_at_log += 1
            self._task.cancel()


class Http:
    """Every ``httpx.AsyncClient`` built while the routing is active, over a mock transport."""

    def __init__(self) -> None:
        self.clients: list[httpx.AsyncClient] = []
        self.kwargs: list[dict[str, Any]] = []
        self.requests: list[httpx.Request] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        """Answer in the body shape of both remote providers."""
        self.requests.append(request)
        return httpx.Response(
            200, json={"embeddings": [VECTOR], "data": [{"index": 0, "embedding": VECTOR}]}
        )


def route_to_mock_transport(monkeypatch: pytest.MonkeyPatch) -> Http:
    """Make every ``httpx.AsyncClient`` built from now on talk to a mock transport."""
    world = Http()
    real_init = httpx.AsyncClient.__init__

    def init(self: httpx.AsyncClient, *args: object, **kwargs: object) -> None:
        world.kwargs.append(dict(kwargs))
        real_init(self, *args, **{**kwargs, "transport": httpx.MockTransport(world.answer)})
        world.clients.append(self)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    return world


def engrava_config(kind: str) -> EngravaConfig:
    """A configuration whose embeddings section names the remote provider *kind*."""
    return EngravaConfig(
        embeddings=EmbeddingConfig(provider=kind, auto_embed=False, api_key="sk-test")
    )


class Probe:
    """A stand-in for a provider's ``aclose()``: it can fail or block, and records what happened.

    Args:
        real: The provider's own ``aclose``, run last so the real client is closed too.
        failure: Raised after the optional block, before the real close.
        block: When true, ``aclose()`` waits on :attr:`release` first, for at most
            :data:`BLOCK_LIMIT_S`.
        on_start: Called, synchronously, when ``aclose()`` begins. A test that cancels the
            caller from here needs no controller to be rescheduled in time: the caller is
            by then waiting for this close, whatever the load on the host.

    Attributes:
        started: Set when ``aclose()`` begins.
        release: Set by a test to let a blocked ``aclose()`` go on.
        cancelled: Whether ``aclose()`` ever received a ``CancelledError``.
        finished: Whether ``aclose()`` ran to the end without failing.
        calls: How many times it was called.
        started_at: ``time.monotonic()`` when the first call began, or ``None``. The wait for
            the provider close starts no earlier than this, so a time measured from it
            cannot come out shorter than that wait because a controller was rescheduled late.

    """

    def __init__(
        self,
        real: Any,  # noqa: ANN401 -- a bound ``aclose`` of any provider
        *,
        failure: BaseException | None = None,
        block: bool = False,
        on_start: Callable[[], object] | None = None,
    ) -> None:
        self._real = real
        self._on_start = on_start
        self._failure = failure
        self._block = block
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False
        self.finished = False
        self.calls = 0
        self.started_at: float | None = None

    async def __call__(self) -> None:
        self.calls += 1
        if self.started_at is None:
            self.started_at = time.monotonic()
        self.started.set()
        if self._on_start is not None:
            self._on_start()
        try:
            if self._block:
                # Bounded, so a close that wrongly waits for it fails its test on timing
                # instead of hanging the run.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.release.wait(), BLOCK_LIMIT_S)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        if self._failure is not None:
            raise self._failure
        await self._real()
        self.finished = True


#: How long the child may take, from just before it is launched, to reach the gated close: the
#: launch, interpreter start-up, imports and opening the store, on a loaded host. Nothing the
#: test claims is timed by it.
_SETUP_ALLOWANCE_S = 60.0
#: How long the child may take from the gated close, where the operation is cancelled, until its
#: event loop runner has shut down. An operation that keeps running after its cancellation fails
#: the test here instead of hanging it.
_CLOSE_WATCHDOG_S = 20.0
#: How long the parent waits for a child to exit on its own after its outcome, for a child it
#: ends, and for the thread that reads the child's pipe.
_REAP_S = 10.0
#: How long, once a deadline has passed with nothing on the queue, the parent still waits for a
#: message to arrive. Once per run, so a child that keeps sending cannot extend it.
_DELIVERY_S = 5.0
#: How long the child, after its operation, waits in all for its other threads to end. A thread
#: still running after that is recorded as a failure. Below :data:`_REAP_S`, the time the parent
#: gives the child to exit after its outcome.
_THREADS_S = 5.0


class _Report:
    """The child's end of the pipe: each fact as soon as it is known, then the outcome.

    The two events the parent's deadlines are judged on carry the child's ``time.monotonic()``,
    the system-wide monotonic clock on Linux, so a parent that reads them late judges them by
    when they happened, not by when it read them.
    """

    def __init__(self, pipe: Connection) -> None:
        self._pipe = pipe

    def fact(self, key: str, value: object) -> None:
        self._pipe.send(("fact", (key, value)))

    def close_started(self) -> None:
        self._pipe.send(("close_started", time.monotonic()))

    def runner_done(self) -> None:
        self._pipe.send(("runner_done", time.monotonic()))

    def outcome(self, outcome: dict[str, object]) -> None:
        self._pipe.send(("outcome", outcome))

    def unhandled(self, exceptions: list[str]) -> None:
        self._pipe.send(("unhandled", exceptions))


def _join_the_other_threads(within_s: float) -> list[threading.Thread]:
    """Join every thread but this one, all of them within *within_s* seconds.

    Returns:
        The threads still running after that.

    """
    deadline = time.monotonic() + within_s
    others = [
        thread for thread in threading.enumerate() if thread is not threading.current_thread()
    ]
    for thread in others:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return [thread for thread in others if thread.is_alive()]


def _record(records: list[str], marker: str, render: Callable[..., str], *subjects: object) -> None:
    """Append *marker* to *records*, then add ``render(*subjects)`` to it if rendering works.

    The marker is stored before anything about the exception is rendered, so an exception whose
    ``__str__`` or an object whose ``__repr__`` fails still leaves its record.
    """
    records.append(marker)
    index = len(records) - 1
    with contextlib.suppress(Exception):
        records[index] = f"{marker}: {render(*subjects)}"


def _report_from_a_child(
    operation: Callable[..., None],
    pipe: Connection,
    args: tuple[object, ...],
) -> None:
    """Run *operation* in the child with a :class:`_Report` on *pipe*, then end the child.

    From here until the process exits, every exception that no code handled, in any thread
    (``threading.excepthook``) or where it cannot be raised, such as in a finalizer
    (``sys.unraisablehook``), is recorded. After the operation, the other threads get
    :data:`_THREADS_S` to end, and one still running is recorded too; a collection runs the
    pending finalizers; then the records, an empty list when there are none, are sent and the
    pipe is closed. The child then runs its exit callbacks and a last collection and exits with
    status 1 if anything was recorded after the report, else 0. The parent fails a run whose
    child reported a record or exited with another status than 0, whatever the operation
    reported.
    """
    report = _Report(pipe)
    unhandled: list[str] = []
    real_threading_hook = threading.excepthook
    real_unraisable_hook = sys.unraisablehook

    def record_in_a_thread(hook_args: threading.ExceptHookArgs) -> None:
        marker = "threading.excepthook"
        with contextlib.suppress(Exception):
            marker = f"{marker}: {hook_args.exc_type.__qualname__}"
        _record(unhandled, marker, "in {}: {}".format, hook_args.thread, hook_args.exc_value)
        real_threading_hook(hook_args)

    def record_unraisable(hook_args: sys.UnraisableHookArgs) -> None:
        marker = "sys.unraisablehook"
        with contextlib.suppress(Exception):
            marker = f"{marker}: {hook_args.exc_type.__qualname__}"
        _record(
            unhandled,
            marker,
            "{} {!r}: {}".format,
            hook_args.err_msg,
            hook_args.object,
            hook_args.exc_value,
        )
        real_unraisable_hook(hook_args)

    threading.excepthook = record_in_a_thread
    sys.unraisablehook = record_unraisable
    try:
        try:
            operation(report, *args)
        finally:
            for alive in _join_the_other_threads(_THREADS_S):
                _record(unhandled, "a thread still running after the operation", repr, alive)
            gc.collect()
            report.unhandled(list(unhandled))
    finally:
        pipe.close()
    reported = len(unhandled)
    atexit._run_exitfuncs()
    gc.collect()
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os._exit(1 if len(unhandled) > reported else 0)


class _ChildRun:
    """A child process that runs one operation, the pipe from it and its deadlines, in one place.

    The operation reports facts, the start of the close it gates (``close_started``), the end of
    its event loop runner (``runner_done``) and its outcome. A reader thread does every blocking
    receive and queues what arrives, so a writer that stalls in the middle of a message holds
    that thread, never the test. The test's thread takes messages off the queue against two
    deadlines, each judged on the child's own timestamps: :data:`_SETUP_ALLOWANCE_S` from just
    before the launch until the close started, then :data:`_CLOSE_WATCHDOG_S` until the runner
    was done. At a deadline, whatever has already arrived is taken before anything is decided.
    A child with an outcome gets :data:`_REAP_S` to exit on its own; only a child without one,
    or one that does not exit, is ended. Then the reader is joined (the child's exit closes the
    last writer, so the reader sees the end of the pipe), the pipe is closed, and what had
    already arrived is still taken. When a deadline passes with nothing on the queue, the queue
    gets :data:`_DELIVERY_S`, once per run, for a message to arrive, so an outcome that was sent
    in time is not lost to the parent's own delay; the deadlines are still judged on the child's
    timestamps. :meth:`finished_outcome` passes only a run that met both deadlines,
    whose child exited by itself with status 0 and reported no unhandled exception.
    """

    def __init__(self, operation: Callable[..., None], *args: object) -> None:
        context = multiprocessing.get_context("spawn")
        self._receiver, self._sender = context.Pipe(duplex=False)
        self._child = context.Process(
            target=_report_from_a_child, args=(operation, self._sender, args), daemon=True
        )
        self._messages: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._reader = threading.Thread(target=self._read, name="child-run-pipe", daemon=True)
        self._launched_at = 0.0
        self._pipe_ended = False
        self.facts: dict[str, object] = {}
        self.close_started_at: float | None = None
        self.runner_done_at: float | None = None
        self.outcome: dict[str, object] | None = None
        self.unhandled: list[str] | None = None
        self.expired_in: str | None = None
        self.ended_by_the_test = False
        self.exitcode: int | None = None
        self.reader_error: str | None = None
        self.reader_stuck = False

    def run(self) -> None:
        """Run the child to its outcome or a deadline, then reap it and its pipe."""
        self._launched_at = time.monotonic()  # the launch itself counts against the allowance
        try:
            try:
                # ``start()`` writes the child's preparation data to a pipe before returning;
                # here it is small and fixed, far below the pipe's capacity, so it cannot block.
                self._child.start()
            finally:
                self._sender.close()  # the child has its own copy; the parent must not keep one
            self._reader.start()
            self._supervise()
        finally:
            self._reap()

    def finished_outcome(self) -> dict[str, object]:
        """Return the outcome of a run that met both deadlines and exited by itself, or fail."""
        assert self.outcome is not None, f"the child reported no outcome: {self.describe()}"
        assert self.close_started_at is not None, f"no close started: {self.describe()}"
        assert self.close_started_at - self._launched_at <= _SETUP_ALLOWANCE_S, (
            f"the close started after the setup allowance: {self.describe()}"
        )
        assert self.runner_done_at is not None, f"the runner never finished: {self.describe()}"
        assert self.runner_done_at - self.close_started_at <= _CLOSE_WATCHDOG_S, (
            f"the runner finished after the watchdog: {self.describe()}"
        )
        assert not self.ended_by_the_test, f"the child had to be ended: {self.describe()}"
        assert self.exitcode == 0, f"the child did not exit cleanly: {self.describe()}"
        assert not self.reader_stuck, f"the pipe reader did not finish: {self.describe()}"
        assert self.unhandled == [], f"the child had unhandled exceptions: {self.describe()}"
        return self.outcome

    def describe(self) -> str:
        def since_launch(moment: float | None) -> str:
            return "never" if moment is None else f"{moment - self._launched_at:.2f} s"

        return (
            f"deadline expired in: {self.expired_in}; close started at "
            f"{since_launch(self.close_started_at)} and runner done at "
            f"{since_launch(self.runner_done_at)} after the launch; child "
            f"ended by the test: {self.ended_by_the_test}; exit code: {self.exitcode}; reader "
            f"error: {self.reader_error}; reader stuck: {self.reader_stuck}; unhandled "
            f"exceptions: {self.unhandled}; facts: {self.facts}; outcome: {self.outcome}"
        )

    def _read(self) -> None:
        error: str | None = None
        try:
            while True:
                self._messages.put(self._receiver.recv())
        except EOFError:
            pass
        except Exception as exc:  # noqa: BLE001 -- reported through the queue
            error = repr(exc)
        finally:
            self._messages.put(("pipe_ended", error))

    def _stage(self) -> str:
        if self.close_started_at is None:
            return "the launch and setup up to the gated close"
        return "the cancelled close through the runner's shutdown"

    def _deadline(self) -> float:
        if self.close_started_at is None:
            return self._launched_at + _SETUP_ALLOWANCE_S
        return self.close_started_at + _CLOSE_WATCHDOG_S

    def _supervise(self) -> None:
        delivery_ends: float | None = None
        while self.outcome is None and not self._pipe_ended:
            remaining = self._deadline() - time.monotonic()
            if remaining <= 0:
                if self._drain():
                    continue  # something had already arrived: judge the deadline again with it
                if delivery_ends is None:
                    delivery_ends = time.monotonic() + _DELIVERY_S
                window = delivery_ends - time.monotonic()
                if window > 0:
                    try:
                        message = self._messages.get(timeout=window)
                    except queue.Empty:
                        pass
                    else:
                        self._take(message)
                        continue
                self.expired_in = self._stage()
                return
            try:
                message = self._messages.get(timeout=remaining)
            except queue.Empty:
                continue
            self._take(message)

    def _drain(self) -> bool:
        took = False
        while True:
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                return took
            self._take(message)
            took = True

    def _take(self, message: tuple[str, Any]) -> None:
        kind, payload = message
        if kind == "fact":
            key, value = payload
            self.facts[key] = value
        elif kind == "close_started":
            self.close_started_at = payload
        elif kind == "runner_done":
            self.runner_done_at = payload
        elif kind == "outcome":
            self.outcome = payload
        elif kind == "unhandled":
            self.unhandled = payload
        elif kind == "pipe_ended":
            self._pipe_ended = True
            self.reader_error = payload

    def _reap(self) -> None:
        if self._child.pid is not None:
            self._drain()
            self._child.join(timeout=_REAP_S if self.outcome is not None else 0)
            if self._child.is_alive():
                self.ended_by_the_test = True
                self._child.terminate()
                self._child.join(timeout=_REAP_S)
            if self._child.is_alive():
                self._child.kill()
                self._child.join(timeout=_REAP_S)
            self.exitcode = self._child.exitcode
        if self._reader.ident is not None:
            self._reader.join(timeout=_REAP_S)
            self.reader_stuck = self._reader.is_alive()
        self._receiver.close()
        self._drain()
