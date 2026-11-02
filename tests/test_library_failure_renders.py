"""The library logs a failure as a description and a frame-only stack, never through ``exc_info``.

Fourteen library log calls sit in a handler that has decided not to raise (one logs and then
re-raises). Each used to pass ``exc_info=True`` (or call ``logger.exception``), which asks the
standard traceback formatter to render the exception and its chain a second time through the
exception's own ``__str__``. That formatter wraps each render in a bare ``except``, so a
``KeyboardInterrupt`` raised there is absorbed. Each call now carries the guarded description
and a frame-only stack, in one message shape.

Every site is driven through its own handler. A few handlers are static or private functions
whose only caller needs a contrived fixture; those are called directly, and the table says which.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import (
    CoreThoughtRecord,
    DefaultEngravaHooks,
    DerivedRecord,
    DeriveGates,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
)
from engrava.infrastructure import extension_discovery, service_manager
from engrava.infrastructure.exception_text import _STR_RAISED
from engrava.infrastructure.sqlite import engrava_core as core_module
from engrava.infrastructure.sqlite import vector_sqlite_vec
from engrava.infrastructure.sqlite.core._cleanup import _run_cleanup_step_quietly

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Sequence
    from pathlib import Path

    from engrava.domain.models.thought import ThoughtRecord
    from engrava.domain.protocols.derived_records import DeriveContext

_CORE = "engrava.infrastructure.sqlite.engrava_core"
_MANAGER = "engrava.infrastructure.service_manager"
_VECTOR = "engrava.infrastructure.sqlite.vector_sqlite_vec"
_DISCOVERY = "engrava.infrastructure.extension_discovery"

_STACK = re.compile(
    r"; stack \(file:line in function, not a full exception-chain rendering\):\n"
    r"(?:  \S+:\d+ in \S+\n?)+\Z"
)


class _StrRaises(Exception):  # noqa: N818 -- a deliberately hostile test double
    """An exception whose own ``__str__`` raises an ordinary exception."""

    def __str__(self) -> str:
        msg = "str() exploded"
        raise RuntimeError(msg)


class _StrInterrupts(Exception):  # noqa: N818 -- a deliberately hostile test double
    """An exception whose own ``__str__`` raises ``KeyboardInterrupt``, like a Ctrl-C mid-read."""

    def __str__(self) -> str:
        raise KeyboardInterrupt


class _Producer(DefaultEngravaHooks):
    """A derived-records producer that returns one child, or raises ``error``."""

    def __init__(self, error: Exception | None = None) -> None:
        self._error = error

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        if self._error is not None:
            raise self._error
        return [
            DerivedRecord(
                content="child", thought_type=ThoughtType.OBSERVATION, priority=Priority.P3
            )
        ]


class _Env:
    """What a driver needs: stores it can open, and a guaranteed close of every one."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self._stores: list[SqliteEngravaCore] = []

    async def store(self, producer: DefaultEngravaHooks | None = None) -> SqliteEngravaCore:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(
            conn,
            hooks=producer,
            derive_gates=DeriveGates(enabled=False, on_error="log"),
        )
        store._owns_connection = True
        await store.ensure_schema()
        self._stores.append(store)
        return store

    async def aclose(self) -> None:
        for store in self._stores:
            for name in ("close", "_persist_derived_child"):
                store.__dict__.pop(name, None)
            store._connection_quarantined = False
            with contextlib.suppress(Exception):
                await store.close()


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[_Env]:
    """An environment whose stores are always closed, including after a failed assertion."""
    environment = _Env(tmp_path)
    try:
        yield environment
    finally:
        await environment.aclose()


async def _cancelled_midway(coro: Coroutine[Any, Any, object], release: asyncio.Event) -> object:
    """Run ``coro`` to its first suspension, cancel it there, let the awaited work finish, resume.

    The coroutine is stepped by hand rather than wrapped in a task: a ``KeyboardInterrupt`` raised
    inside a task would be re-raised into the event loop itself, and a test that needs to see one
    propagate out of a handler must not do that to the loop that runs the test.
    """
    waiting = coro.send(None)
    waiting.cancel()
    pending = coro.throw(asyncio.CancelledError)
    release.set()
    await asyncio.wait({pending})
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    return None


def _source() -> CoreThoughtRecord:
    return CoreThoughtRecord(
        thought_id="src-1",
        thought_type=ThoughtType.NOTE,
        essence="source essence",
        content="Body.",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.CREATED,
        created_cycle=0,
        updated_cycle=0,
        source="test-suite",
    )


class _ClosesWith:
    """A connection whose ``close()`` raises ``error`` once ``release`` is set."""

    def __init__(self, error: Exception, release: asyncio.Event | None = None) -> None:
        self._error = error
        self._release = release

    async def close(self) -> None:
        if self._release is not None:
            await self._release.wait()
        raise self._error


async def _close_quietly_ordinary(env: _Env, error: Exception) -> None:
    await core_module._close_quietly(_ClosesWith(error))  # type: ignore[arg-type]


async def _close_quietly_cancelled(env: _Env, error: Exception) -> None:
    release = asyncio.Event()
    coro = core_module._close_quietly(_ClosesWith(error, release))  # type: ignore[arg-type]
    with pytest.raises(asyncio.CancelledError):
        await _cancelled_midway(coro, release)


async def _aexit(env: _Env, error: Exception) -> None:
    store = await env.store()

    async def _failing_close() -> None:
        raise error

    store.close = _failing_close  # type: ignore[method-assign]
    body = "the body failed"
    with pytest.raises(ValueError, match=body):
        async with store:
            raise ValueError(body)


async def _close_over_pending_cancellation(env: _Env, error: Exception) -> None:
    """Calls the static handler directly: the cancellation-drain path needs a gated close."""

    async def _fails() -> None:
        raise error

    task = asyncio.ensure_future(_fails())
    await asyncio.wait({task})
    SqliteEngravaCore._log_close_failure_over_pending_cancellation(task)


async def _derivation_quarantine(env: _Env, error: Exception) -> None:
    """Drives ``derive_existing``; the child's persistence is replaced by one that quarantines."""
    store = await env.store(_Producer())
    await store.create_thought(_source())

    async def _quarantining_persist(*_: object) -> bool:
        store._connection_quarantined = True
        raise error

    store._persist_derived_child = _quarantining_persist  # type: ignore[method-assign,assignment]
    try:
        await store.derive_existing("src-1")
    except type(error):
        pass
    else:
        pytest.fail("the quarantine branch logs and then re-raises")


async def _derivation_child(env: _Env, error: Exception) -> None:
    """Drives ``derive_existing``; the child's persistence is replaced by one that fails."""
    store = await env.store(_Producer())
    await store.create_thought(_source())

    async def _failing_persist(*_: object) -> bool:
        raise error

    store._persist_derived_child = _failing_persist  # type: ignore[method-assign,assignment]
    await store.derive_existing("src-1")


async def _derivation_producer(env: _Env, error: Exception) -> None:
    store = await env.store(_Producer(error))
    await store.create_thought(_source())
    await store.derive_existing("src-1")


async def _cleanup_step_ordinary(env: _Env, error: Exception) -> None:
    async def _step() -> None:
        raise error

    assert await _run_cleanup_step_quietly(_step, "rolling back the transaction") is None


async def _cleanup_step_cancelled(env: _Env, error: Exception) -> None:
    release = asyncio.Event()

    async def _step() -> None:
        await release.wait()
        raise error

    outcome = await _cancelled_midway(
        _run_cleanup_step_quietly(_step, "rolling back the transaction"), release
    )
    assert isinstance(outcome, asyncio.CancelledError)


async def _vector_rollback(env: _Env, error: Exception) -> None:
    class _Db:
        async def rollback(self) -> None:
            raise error

    await vector_sqlite_vec._roll_back_quietly(_Db())  # type: ignore[arg-type]


class _FakeStore:
    """A store whose ``close()`` raises ``error``."""

    def __init__(self, error: Exception) -> None:
        self._error = error
        self._owns_connection = False

    async def close(self) -> None:
        raise self._error


async def _manager_close_all(env: _Env, error: Exception) -> None:
    manager = service_manager.EngravaManager(env.tmp_path)
    manager._stores["svc"] = _FakeStore(error)  # type: ignore[assignment]
    await manager.close_all()


async def _manager_finished_creation(env: _Env, error: Exception) -> None:
    """Drives ``close_all`` over an in-flight creation that finished with a failure."""
    manager = service_manager.EngravaManager(env.tmp_path)
    creation: asyncio.Future[SqliteEngravaCore] = asyncio.get_running_loop().create_future()
    creation.set_exception(error)
    manager._creating["svc"] = creation
    await manager.close_all()


async def _manager_unpublished(env: _Env, error: Exception) -> None:
    """Calls the static handler directly: an unpublished store needs a failed publication."""
    await service_manager.EngravaManager._close_unpublished_store(
        "svc",
        _FakeStore(error),  # type: ignore[arg-type]
    )


async def _discovery(env: _Env, error: Exception) -> None:
    class _EntryPoint:
        name = "broken"

        def load(self) -> object:
            raise error

    def _entry_points(*, group: str) -> list[_EntryPoint]:
        return [_EntryPoint()]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(extension_discovery, "entry_points", _entry_points)
        assert extension_discovery.discover_manifests("some.group") == []


@dataclass(frozen=True)
class _Site:
    """One library log call: where it logs, what its message starts with, and how to drive it."""

    name: str
    logger: str
    leading: str
    level: int
    run: Callable[[_Env, Exception], Awaitable[None]]


_SITES = [
    _Site(
        "close-after-cancellation",
        _CORE,
        "Error closing connection during cleanup",
        logging.WARNING,
        _close_quietly_cancelled,
    ),
    _Site(
        "close-after-failure",
        _CORE,
        "Error closing connection during cleanup",
        logging.WARNING,
        _close_quietly_ordinary,
    ),
    _Site(
        "aexit",
        _CORE,
        "Error closing connection in __aexit__ while the context body's exception was propagating",
        logging.WARNING,
        _aexit,
    ),
    _Site(
        "close-over-pending-cancellation",
        _CORE,
        "close() failed while a cancellation was already pending",
        logging.WARNING,
        _close_over_pending_cancellation,
    ),
    _Site(
        "derivation-quarantine",
        _CORE,
        "derived-record persistence quarantined the connection for source src-1; "
        "aborting remaining children",
        logging.ERROR,
        _derivation_quarantine,
    ),
    _Site(
        "derivation-child",
        _CORE,
        "derived-record persistence failed for source src-1; continuing",
        logging.WARNING,
        _derivation_child,
    ),
    _Site(
        "derivation-producer",
        _CORE,
        "derive_records failed for source src-1; skipping derivation",
        logging.WARNING,
        _derivation_producer,
    ),
    _Site(
        "cleanup-step-after-cancellation",
        _CORE,
        "Error rolling back the transaction during cleanup",
        logging.WARNING,
        _cleanup_step_cancelled,
    ),
    _Site(
        "cleanup-step-after-failure",
        _CORE,
        "Error rolling back the transaction during cleanup",
        logging.WARNING,
        _cleanup_step_ordinary,
    ),
    _Site(
        "vector-rollback",
        _VECTOR,
        "Rolling back the sqlite-vec index update failed",
        logging.WARNING,
        _vector_rollback,
    ),
    _Site(
        "manager-close-all",
        _MANAGER,
        "Error closing store 'svc'",
        logging.WARNING,
        _manager_close_all,
    ),
    _Site(
        "manager-finished-creation",
        _MANAGER,
        "Error awaiting in-flight creation of service 'svc'",
        logging.WARNING,
        _manager_finished_creation,
    ),
    _Site(
        "manager-unpublished-store",
        _MANAGER,
        "Error closing unpublished store for service 'svc'",
        logging.WARNING,
        _manager_unpublished,
    ),
    _Site(
        "extension-discovery",
        _DISCOVERY,
        "Failed to load extension manifest 'broken' from group 'some.group'",
        logging.WARNING,
        _discovery,
    ),
]


def _site_records(caplog: pytest.LogCaptureFixture, site: _Site) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == site.logger and record.getMessage().startswith(site.leading)
    ]


def test_the_table_covers_all_fourteen_sites() -> None:
    assert len(_SITES) == 14
    assert len({site.name for site in _SITES}) == 14


@pytest.mark.parametrize("site", _SITES, ids=lambda site: site.name)
async def test_an_exception_whose_str_raises_logs_a_description_and_a_stack(
    site: _Site,
    env: _Env,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with caplog.at_level(logging.DEBUG, logger=site.logger):
        await site.run(env, _StrRaises("boom"))

    (record,) = _site_records(caplog, site)
    assert record.levelno == site.level
    assert record.exc_info is None
    assert "Logging error" not in capsys.readouterr().err
    message = record.getMessage()
    assert message.startswith(f"{site.leading}: _StrRaises: {_STR_RAISED}")
    assert _STACK.search(message), message


@pytest.mark.parametrize("site", _SITES, ids=lambda site: site.name)
async def test_an_ordinary_exception_is_described_by_type_and_text(
    site: _Site, env: _Env, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger=site.logger):
        await site.run(env, ValueError("boom"))

    (record,) = _site_records(caplog, site)
    assert record.exc_info is None
    assert record.getMessage().startswith(f"{site.leading}: ValueError: boom; stack (file:line")


@pytest.mark.parametrize("site", _SITES, ids=lambda site: site.name)
async def test_a_keyboard_interrupt_raised_by_the_str_propagates(
    site: _Site, env: _Env, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger=site.logger), pytest.raises(KeyboardInterrupt):
        await site.run(env, _StrInterrupts("boom"))

    assert _site_records(caplog, site) == []
