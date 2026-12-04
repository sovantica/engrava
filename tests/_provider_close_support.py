"""Shared pieces of the tests for how a store, a manager and the CLI close an embedding provider.

Every HTTP client a provider builds is routed to an ``httpx.MockTransport``; nothing here opens a
socket. :class:`Probe` stands in for a provider's ``aclose()`` so a test can make it fail, block,
and see whether it was cancelled.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any

import httpx

from engrava import EmbeddingConfig, EngravaConfig
from engrava.infrastructure.sqlite.core import _cleanup

if TYPE_CHECKING:
    from collections.abc import Callable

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
