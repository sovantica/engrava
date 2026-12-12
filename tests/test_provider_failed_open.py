"""A failed open closes the provider it resolved from configuration, and only that one.

The builder behind ``from_config`` and ``open_store``, and both branches of ``EngravaManager``
(with and without a ``base_config``), resolve a provider before the store is complete. When a
later step fails, the connection and the resolved provider are closed by the one bounded rule
``close()`` uses, and the original exception object propagates: a failure of the provider close,
or a provider close that blocks, does not replace it. A provider the caller passed in is never
closed by a failed open.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from engrava import (
    ConfigError,
    CorruptRecordError,
    EngravaConfig,
    OllamaProvider,
    SqliteEngravaCore,
    open_store,
)
from engrava.infrastructure import service_manager as service_manager_module
from engrava.infrastructure.service_manager import EngravaManager
from engrava.infrastructure.sqlite.core import _cleanup
from engrava.infrastructure.sqlite.core._logging import CORE_LOGGER_NAME
from tests._aiosqlite_worker import stop_worker, wait_for_worker_exit, worker_is_alive
from tests._provider_close_support import (
    _SETUP_ALLOWANCE_S,
    WITHIN_S,
    CancelOnLog,
    CancelTarget,
    Http,
    Probe,
    _ChildRun,
    eventually,
    record_provider_wait_timeouts,
    route_to_mock_transport,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    import aiosqlite

    from tests._provider_close_support import _Report

BOUND = 0.4
WAIT_S = 5.0
SENTINEL = ConfigError("the open failed after the provider was resolved")


@pytest.fixture(autouse=True)
def http(monkeypatch: pytest.MonkeyPatch) -> Http:
    """Route every client a provider builds to a mock transport, and record each one."""
    monkeypatch.setattr(service_manager_module, "_CLOSE_TIMEOUT_SECONDS", BOUND)
    return route_to_mock_transport(monkeypatch)


class _Spy(OllamaProvider):
    """A real provider that counts how often ``aclose()`` is called."""

    def __init__(self) -> None:
        super().__init__(dimension=3)
        self.aclose_calls = 0

    async def aclose(self) -> None:
        self.aclose_calls += 1
        await super().aclose()


async def _embedded_provider(**probe_kwargs: Any) -> tuple[OllamaProvider, Probe]:  # noqa: ANN401
    """A provider that has embedded, so it holds a client, with a probe on its ``aclose``."""
    provider = OllamaProvider(dimension=3)
    await provider.embed("hello")
    probe = Probe(provider.aclose, **probe_kwargs)
    provider.aclose = probe  # type: ignore[method-assign]
    return provider, probe


def _fail_before_the_store_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(**_kwargs: object) -> None:
        raise SENTINEL

    monkeypatch.setattr(
        SqliteEngravaCore, "_require_provider_to_match_vector_dimension", staticmethod(refuse)
    )


def _fail_after_the_store_exists(
    monkeypatch: pytest.MonkeyPatch,
    connections: list[aiosqlite.Connection] | None = None,
    closes: _ConnectionCloses | None = None,
) -> None:
    """Fail the open at ``ensure_schema``; *connections*, when given, gains the store's connection.

    The connection is taken when the open fails, not when it is closed, so a cleanup that
    never closes it is still known to the test. *closes*, when given, adopts that connection
    just before the failure, so only the store's own connection gets its replacement close.
    """

    async def refuse(self: SqliteEngravaCore, *_args: object, **_kwargs: object) -> None:
        if connections is not None:
            connections.append(self._db)
        if closes is not None:
            closes.adopt(self._db)
        raise SENTINEL

    monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", refuse)


FAILURES: dict[str, Callable[[pytest.MonkeyPatch], None]] = {
    "before_the_store_exists": _fail_before_the_store_exists,
    "after_the_store_exists": _fail_after_the_store_exists,
}


async def _open_store_entry(tmp_path: Path, **_kwargs: object) -> None:
    async with open_store(tmp_path / "a.db", close_timeout_seconds=BOUND):
        pass


async def _manager_with_base_config_entry(tmp_path: Path, **_kwargs: object) -> None:
    manager = EngravaManager(data_dir=tmp_path / "svc", base_config=EngravaConfig())
    try:
        await manager.get_store("one")
    finally:
        await manager.close_all()


async def _manager_without_base_config_entry(tmp_path: Path, **_kwargs: object) -> None:
    manager = EngravaManager(data_dir=tmp_path / "svc")
    try:
        await manager.get_store("one")
    finally:
        await manager.close_all()


ENTRIES = {
    "open_store": _open_store_entry,
    "manager_with_base_config": _manager_with_base_config_entry,
    "manager_without_base_config": _manager_without_base_config_entry,
}


def _resolve_to(monkeypatch: pytest.MonkeyPatch, provider: object) -> None:
    """Make every place that resolves a provider from configuration resolve *provider*."""
    monkeypatch.setattr("engrava.config.resolve_embedding_provider", lambda _config: provider)
    monkeypatch.setattr(service_manager_module, "resolve_embedding_provider", lambda _c: provider)


def _provider_close_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "embedding provider" in r.getMessage()]


@pytest.mark.parametrize("failure", list(FAILURES))
@pytest.mark.parametrize("entry", list(ENTRIES))
class TestAFailedOpen:
    async def test_the_resolved_provider_is_closed_and_the_original_error_propagates(
        self, entry: str, failure: str, tmp_path: Path, http: Http, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider, probe = await _embedded_provider()
        _resolve_to(monkeypatch, provider)
        FAILURES[failure](monkeypatch)

        with pytest.raises(ConfigError) as raised:
            await ENTRIES[entry](tmp_path)

        assert raised.value is SENTINEL
        assert probe.calls == 1
        assert probe.finished is True
        assert http.clients[0].is_closed is True
        assert await provider.embed("again") == [0.1, 0.2, 0.3]

    async def test_a_failing_provider_close_does_not_replace_the_error(
        self,
        entry: str,
        failure: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=CORE_LOGGER_NAME)
        provider, probe = await _embedded_provider(failure=RuntimeError("provider close failed"))
        _resolve_to(monkeypatch, provider)
        FAILURES[failure](monkeypatch)

        with pytest.raises(ConfigError) as raised:
            await ENTRIES[entry](tmp_path)

        assert raised.value is SENTINEL
        assert probe.calls == 1
        records = _provider_close_records(caplog)
        assert len(records) == 1
        assert records[0].exc_info is None

    async def test_a_blocked_provider_close_costs_one_bound_and_is_kept_and_observed(
        self,
        entry: str,
        failure: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=CORE_LOGGER_NAME)
        provider, probe = await _embedded_provider(
            block=True, failure=RuntimeError("late provider failure")
        )
        _resolve_to(monkeypatch, provider)
        FAILURES[failure](monkeypatch)
        timeouts = record_provider_wait_timeouts(monkeypatch)

        with pytest.raises(ConfigError) as raised:
            await ENTRIES[entry](tmp_path)
        assert probe.started_at is not None
        waited = time.monotonic() - probe.started_at

        assert raised.value is SENTINEL
        assert timeouts == [BOUND]
        assert BOUND * 0.9 <= waited < WITHIN_S
        assert probe.cancelled is False
        assert _provider_close_records(caplog) == []
        assert len(_cleanup._RUNNING_PROVIDER_CLOSES) == 1

        probe.release.set()
        await eventually(lambda: len(_provider_close_records(caplog)) == 1)
        await eventually(lambda: len(_cleanup._RUNNING_PROVIDER_CLOSES) == 0)

    async def test_a_cancellation_during_the_provider_wait_outranks_the_open_error(
        self, entry: str, failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = CancelTarget()
        provider, probe = await _embedded_provider(block=True, on_start=target)
        _resolve_to(monkeypatch, provider)
        FAILURES[failure](monkeypatch)
        timeouts = record_provider_wait_timeouts(monkeypatch)

        opening = asyncio.ensure_future(ENTRIES[entry](tmp_path))
        target.future = opening
        with pytest.raises(asyncio.CancelledError):
            await opening
        assert probe.started_at is not None
        waited = time.monotonic() - probe.started_at

        assert timeouts == [BOUND]
        assert BOUND * 0.9 <= waited < WITHIN_S
        assert probe.cancelled is False
        assert probe.finished is False
        probe.release.set()
        await eventually(lambda: probe.finished)

    @pytest.mark.parametrize("kind", ["an_ordinary_failure", "a_damaged_record"])
    async def test_a_cancellation_requested_while_the_close_is_logged_ends_the_open_cancelled(
        self, entry: str, failure: str, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raised_by_aclose: BaseException = (
            CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))
            if kind == "a_damaged_record"
            else RuntimeError("provider close failed")
        )
        provider, probe = await _embedded_provider(failure=raised_by_aclose)
        _resolve_to(monkeypatch, provider)
        FAILURES[failure](monkeypatch)
        handler = CancelOnLog(asyncio.current_task())
        logging.getLogger(CORE_LOGGER_NAME).addHandler(handler)

        try:
            with pytest.raises(asyncio.CancelledError):
                await ENTRIES[entry](tmp_path)
        finally:
            logging.getLogger(CORE_LOGGER_NAME).removeHandler(handler)
            task = asyncio.current_task()
            assert task is not None
            while task.cancelling():
                task.uncancel()

        assert probe.calls == 1
        assert handler.cancelled_at_log == 1


@pytest.mark.parametrize("failure", list(FAILURES))
class TestAProviderThatWasPassedIn:
    async def test_open_store_does_not_close_it(
        self, failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spy = _Spy()
        await spy.embed("hello")
        FAILURES[failure](monkeypatch)

        with pytest.raises(ConfigError) as raised:
            async with open_store(tmp_path / "a.db", embedding_provider=spy):
                pass

        assert raised.value is SENTINEL
        assert spy.aclose_calls == 0

    @pytest.mark.parametrize("with_base_config", [True, False])
    async def test_a_manager_factory_provider_is_not_closed(
        self, failure: str, with_base_config: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spy = _Spy()
        await spy.embed("hello")
        FAILURES[failure](monkeypatch)
        manager = EngravaManager(
            data_dir=tmp_path / "svc",
            base_config=EngravaConfig() if with_base_config else None,
            embedding_provider_factory=lambda _name: spy,
        )

        with pytest.raises(ConfigError) as raised:
            await manager.get_store("one")
        await manager.close_all()

        assert raised.value is SENTINEL
        assert spy.aclose_calls == 0


def _file_database_config(tmp_path: Path) -> Path:
    """A YAML naming a file database, for a ``from_config`` that has a connection to close."""
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(f"database:\n  path: {tmp_path / 'open.db'}\n", encoding="utf-8")
    return config_path


def _fail_the_open_and_record_its_connection(
    monkeypatch: pytest.MonkeyPatch,
    closes: _ConnectionCloses,
) -> list[aiosqlite.Connection]:
    """Fail the open after the store exists; the returned list gains the store's connection.

    *closes* adopts that connection as the open fails.
    """
    connections: list[aiosqlite.Connection] = []
    _fail_after_the_store_exists(monkeypatch, connections, closes)
    return connections


async def _settle(tasks: list[asyncio.Task[None]]) -> bool:
    """Wait for *tasks* under one bound, read every outcome that is in, and say whether all are."""
    pending = {task for task in tasks if not task.done()}
    if pending:
        _, pending = await asyncio.wait(pending, timeout=WAIT_S)
    for task in tasks:
        if task.done() and not task.cancelled():
            task.exception()  # retrieve the outcome, so the loop does not report it
    return not pending


class _ConnectionCloses:
    """Every close of the connections adopted here, each run as an inner task kept here.

    :meth:`adopt` gives one named connection a replacement ``close``; every other connection
    keeps aiosqlite's own. The replacement is a coroutine function, as aiosqlite's own is, so the
    code under test wraps it in a task itself. Its inner close waits on :attr:`gate` (open from
    the start unless *gated*), then closes the connection, then raises *then_raise* when one is
    given. Whether a close is still in flight is read off the kept tasks in this one place, so
    the teardown never starts a second close of a connection while an earlier one is running.
    """

    def __init__(self, *, gated: bool = False, then_raise: Exception | None = None) -> None:
        self._real_closes: dict[aiosqlite.Connection, Callable[[], Coroutine[Any, Any, None]]] = {}
        self._then_raise = then_raise
        self._tasks: list[asyncio.Task[None]] = []
        self._released = False
        self.started = asyncio.Event()
        self.gate = asyncio.Event()
        if not gated:
            self.gate.set()
        self.calls: list[aiosqlite.Connection] = []
        self.closed: list[aiosqlite.Connection] = []

    def adopt(self, conn: aiosqlite.Connection) -> None:
        """Replace the ``close`` of *conn*, and of no other connection, with the recording one."""
        self._real_closes[conn] = conn.close

        async def close() -> None:
            self.calls.append(conn)
            if self._released:
                msg = "a connection was closed again after the test released it"
                raise RuntimeError(msg)
            await self._track(self._close(conn))

        conn.close = close  # type: ignore[method-assign]

    def _track(self, close: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.ensure_future(close)
        self._tasks.append(task)
        return task

    async def _close(self, conn: aiosqlite.Connection) -> None:
        self.started.set()
        await self.gate.wait()
        await self._real_closes[conn]()
        self.closed.append(conn)
        if self._then_raise is not None:
            raise self._then_raise

    async def release(self, connections: list[aiosqlite.Connection]) -> bool:
        """Open the gate and leave no worker behind, each wait bounded.

        A close still in flight gets a bounded wait and is never joined by a second one: a
        connection whose worker is alive is closed again only once every earlier close has
        settled, a close asked for after this point is refused, and a worker still alive after
        that is stopped.

        Returns:
            Whether every close had settled.

        """
        self._released = True
        self.gate.set()
        settled = await _settle(self._tasks)
        if settled:
            retries = [
                self._track(self._real_closes[conn]())
                for conn in connections
                if worker_is_alive(conn)
            ]
            settled = await _settle(retries)
        for conn in connections:
            if worker_is_alive(conn):
                await stop_worker(conn, wait_seconds=WAIT_S)
        return settled


async def _release_leftovers(
    connections: list[aiosqlite.Connection],
    closes: _ConnectionCloses,
    *,
    task: asyncio.Future[None] | None = None,
) -> None:
    """Settle the open task and every connection close, boundedly; fail on what has not settled.

    The task gets a bounded wait first, so the outcome of a run that is still closing is kept;
    the closes are released next (see :meth:`_ConnectionCloses.release`), then what is still
    pending of the task is cancelled under a final bound.
    """
    closes.gate.set()
    if task is not None and not task.done():
        await asyncio.wait({task}, timeout=WAIT_S)
    closes_settled = await closes.release(connections)
    if task is not None:
        if not task.done():
            task.cancel()
            await asyncio.wait({task}, timeout=WAIT_S)
        if not task.done():
            msg = "the open task has not settled after it was cancelled"
            raise AssertionError(msg)
        if not task.cancelled():
            task.exception()  # retrieve the outcome, so the loop does not report it
    if not closes_settled:
        msg = "a connection close had not settled; its worker was stopped instead of a second close"
        raise AssertionError(msg)


async def _cancel_the_open_at_the_gated_close(
    tmp_path: Path,
    opened: list[aiosqlite.Connection],
    closes: _ConnectionCloses,
    report: _Report,
) -> None:
    """Cancel a failed ``from_config`` once its connection close has started, and report.

    Whether the close had finished is read where the cancellation reaches the caller.
    """

    async def open_it() -> None:
        try:
            await SqliteEngravaCore.from_config(_file_database_config(tmp_path))
        except asyncio.CancelledError:
            report.fact("closed_when_the_cancellation_reached_the_caller", bool(closes.closed))
            raise

    task = asyncio.ensure_future(open_it())
    try:
        close_started = asyncio.ensure_future(closes.started.wait())
        try:
            done, _ = await asyncio.wait(
                {task, close_started},
                timeout=_SETUP_ALLOWANCE_S,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            close_started.cancel()
            await asyncio.wait({close_started}, timeout=WAIT_S)
        if task in done:
            failure = None if task.cancelled() else task.exception()
            report.fact("ended_before_the_close", repr(failure))  # surfaces as itself
            return
        if close_started not in done:
            report.fact("close_never_started", True)
            return
        report.close_started()
        task.cancel()
        # Let the cancellation reach the open before the close is released.
        await asyncio.wait({task}, timeout=0.1)
        closes.gate.set()
        _, pending = await asyncio.wait({task}, timeout=WAIT_S)
        report.fact("settled", not pending)
        if pending:
            report.fact("cancellation_escape", "not observed: the open had not settled")
            return
        report.fact("cancelled", task.cancelled())
        report.fact("connections_opened", len(opened))
        report.fact("one_close_of_the_opened_connection", closes.calls == opened)
        report.fact("worker_exited", bool(opened) and await wait_for_worker_exit(opened[0]))
    finally:
        try:
            await _release_leftovers(opened, closes, task=task)
        except AssertionError as failure:
            report.fact("teardown_failure", str(failure))
            raise


def _the_cancelled_open_in_a_child(report: _Report, tmp_path: str) -> None:
    """Run the cancelled failed open in its own event loop; the parent bounds all of it."""
    monkeypatch = pytest.MonkeyPatch()
    outcome: dict[str, object] = {"error": None}
    try:
        closes = _ConnectionCloses(gated=True)
        opened = _fail_the_open_and_record_its_connection(monkeypatch, closes)
        try:
            asyncio.run(_cancel_the_open_at_the_gated_close(Path(tmp_path), opened, closes, report))
        finally:
            report.runner_done()
    except BaseException as error:  # noqa: BLE001 -- reported to the parent, not handled
        outcome["error"] = repr(error)
    finally:
        monkeypatch.undo()
        report.outcome(outcome)


class TestAFailedConfiguredOpenWhoseConnectionCloseMisbehaves:
    """``from_config`` closes the connection of an open that failed, and the open error stands."""

    async def test_a_failing_connection_close_is_logged_and_the_open_error_propagates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=CORE_LOGGER_NAME)
        # The real close runs first, so no worker thread outlives the test.
        closes = _ConnectionCloses(then_raise=OSError("the connection close failed"))
        opened = _fail_the_open_and_record_its_connection(monkeypatch, closes)

        try:
            with pytest.raises(ConfigError) as raised:
                await SqliteEngravaCore.from_config(_file_database_config(tmp_path))

            assert raised.value is SENTINEL
            assert len(opened) == 1
            assert closes.closed == opened
            records = [
                r
                for r in caplog.records
                if "Error closing connection during cleanup" in r.getMessage()
            ]
            assert len(records) == 1
            assert records[0].levelno == logging.WARNING
            assert records[0].name == CORE_LOGGER_NAME
            assert await wait_for_worker_exit(opened[0]) is True
        finally:
            await _release_leftovers(opened, closes)

    def test_a_cancellation_waits_for_the_connection_close_to_finish(self, tmp_path: Path) -> None:
        """A cancellation met during the connection close reaches the caller after the close.

        It runs in a child process the test can end: a close that resists cancellation would
        otherwise hold the event loop runner's shutdown, and pytest with it, past every bound
        the test sets inside the loop.
        """
        run = _ChildRun(_the_cancelled_open_in_a_child, str(tmp_path))
        run.run()

        outcome = run.finished_outcome()
        assert outcome["error"] is None, run.describe()
        assert run.facts == {
            "closed_when_the_cancellation_reached_the_caller": True,
            "settled": True,
            "cancelled": True,
            "connections_opened": 1,
            "one_close_of_the_opened_connection": True,
            "worker_exited": True,
        }, run.describe()
