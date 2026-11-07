"""``close()`` closes an owned provider by one bounded, shielded rule, and stays ``close()``.

The store closes the provider it built after the physical close, also when that close failed or
quarantined. The provider close runs as a task of its own and is awaited for at most
``close_timeout_seconds``: a failure of it is logged and changes nothing; a task still running at
the bound is not cancelled and is observed when it ends; a cancellation of the caller, once or
repeatedly, neither cancels it nor cuts the wait short and is raised at the end.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import sys
import time
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from engrava import CorruptRecordError, HuggingFaceProvider, SqliteEngravaCore
from engrava.domain.exceptions import ConnectionQuarantinedError
from engrava.infrastructure.sqlite.core import _cleanup
from engrava.infrastructure.sqlite.core._logging import CORE_LOGGER_NAME
from tests._provider_close_support import (
    WITHIN_S,
    CancelOnLog,
    CancelTarget,
    Http,
    Probe,
    eventually,
    record_provider_wait_timeouts,
    route_to_mock_transport,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

BOUND = 0.4


@pytest.fixture(autouse=True)
def http(monkeypatch: pytest.MonkeyPatch) -> Http:
    """Route every client a provider builds to a mock transport, and record each one."""
    return route_to_mock_transport(monkeypatch)


async def _owned_store(tmp_path: Path, bound: float = BOUND) -> SqliteEngravaCore:
    """A store whose provider it built from configuration, and that provider has embedded."""
    path = tmp_path / "engrava.yaml"
    path.write_text(
        yaml.dump(
            {
                "database": {"path": str(tmp_path / "a.db")},
                "embeddings": {"provider": "ollama", "auto_embed": False},
            }
        ),
        encoding="utf-8",
    )
    store = await SqliteEngravaCore.from_config(path, close_timeout_seconds=bound)
    assert store._embedding_provider is not None
    await store._embedding_provider.embed("hello")
    return store


def _probe(
    store: SqliteEngravaCore,
    *,
    failure: BaseException | None = None,
    block: bool = False,
    on_start: Callable[[], object] | None = None,
) -> Probe:
    provider: Any = store._embedding_provider
    probe = Probe(provider.aclose, failure=failure, block=block, on_start=on_start)
    provider.aclose = probe
    return probe


def _waited_since_probe_started(probe: Probe) -> float:
    """Seconds from the start of the provider close, which the wait for it cannot precede."""
    assert probe.started_at is not None
    return time.monotonic() - probe.started_at


async def _turns(count: int = 3) -> None:
    """Let the event loop run *count* iterations, so a cancellation requested is delivered."""
    for _ in range(count):
        await asyncio.sleep(0)


def _provider_close_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "embedding provider" in r.getMessage()]


def _hang_connection_close(store: SqliteEngravaCore) -> asyncio.Event:
    """Make the physical close wait for the returned event, then close for real."""
    gate = asyncio.Event()
    real_close = store._db.close

    async def hang() -> None:
        await gate.wait()
        await real_close()

    store._db.close = hang  # type: ignore[method-assign]
    return gate


class TestAFailingClose:
    async def test_a_failing_aclose_does_not_fail_close(
        self, tmp_path: Path, http: Http, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=CORE_LOGGER_NAME)
        store = await _owned_store(tmp_path)
        connection = store._db
        _probe(store, failure=RuntimeError("provider close failed"))

        await store.close()

        assert connection._connection is None
        records = _provider_close_records(caplog)
        assert len(records) == 1
        assert records[0].exc_info is None
        assert "RuntimeError" in records[0].getMessage()

    async def test_a_failing_aclose_is_logged_once_by_a_second_close(
        self, tmp_path: Path, http: Http, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=CORE_LOGGER_NAME)
        store = await _owned_store(tmp_path)
        probe = _probe(store, failure=RuntimeError("provider close failed"))

        await store.close()
        await store.close()

        assert probe.calls == 2
        assert len(_provider_close_records(caplog)) == 2

    async def test_a_cancelled_error_raised_by_aclose_is_its_failure_not_the_callers(
        self, tmp_path: Path, http: Http, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=CORE_LOGGER_NAME)
        store = await _owned_store(tmp_path)
        _probe(store, failure=asyncio.CancelledError())

        await store.close()

        assert len(_provider_close_records(caplog)) == 1

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), SystemExit(3)])
    async def test_an_interrupt_from_aclose_propagates(
        self, interrupt: BaseException, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        connection = store._db
        _probe(store, failure=interrupt)

        with pytest.raises(type(interrupt)) as raised:
            await store.close()

        assert raised.value is interrupt
        assert connection._connection is None

    async def test_a_damaged_record_met_by_aclose_is_raised_after_the_close_ran(
        self, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        connection = store._db
        damaged = CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))
        _probe(store, failure=damaged)

        with pytest.raises(CorruptRecordError) as raised:
            await store.close()

        assert raised.value is damaged
        assert connection._connection is None

    async def test_a_damaged_record_does_not_replace_a_quarantine(
        self, tmp_path: Path, http: Http, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=CORE_LOGGER_NAME)
        store = await _owned_store(tmp_path)
        gate = _hang_connection_close(store)
        damaged = CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))
        _probe(store, failure=damaged)

        try:
            with pytest.raises(ConnectionQuarantinedError):
                await store.close()
        finally:
            gate.set()
            await asyncio.wait_for(asyncio.shield(store._quarantine_close_task), 5)

        assert len(_provider_close_records(caplog)) == 1


class TestABlockedClose:
    async def test_close_waits_one_bound_and_leaves_the_task_running(
        self, tmp_path: Path, http: Http, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _owned_store(tmp_path)
        connection = store._db
        probe = _probe(store, block=True)
        timeouts = record_provider_wait_timeouts(monkeypatch)

        await store.close()
        waited = _waited_since_probe_started(probe)

        assert timeouts == [BOUND]
        assert connection._connection is None
        assert BOUND * 0.9 <= waited < WITHIN_S
        assert probe.started.is_set()
        assert probe.cancelled is False
        assert probe.finished is False
        assert http.clients[-1].is_closed is False
        assert len(_cleanup._RUNNING_PROVIDER_CLOSES) == 1

        probe.release.set()
        await eventually(lambda: len(_cleanup._RUNNING_PROVIDER_CLOSES) == 0)
        assert probe.finished is True
        assert http.clients[-1].is_closed is True

    async def test_a_late_failure_is_logged_once_and_never_left_unretrieved(
        self, tmp_path: Path, http: Http, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        unretrieved: list[dict[str, Any]] = []
        asyncio.get_running_loop().set_exception_handler(lambda _loop, ctx: unretrieved.append(ctx))
        store = await _owned_store(tmp_path)
        probe = _probe(store, block=True, failure=RuntimeError("late provider failure"))

        await store.close()
        assert _provider_close_records(caplog) == []

        probe.release.set()
        await eventually(lambda: len(_provider_close_records(caplog)) == 1)
        await eventually(lambda: len(_cleanup._RUNNING_PROVIDER_CLOSES) == 0)
        gc.collect()
        await _turns()

        records = _provider_close_records(caplog)
        assert len(records) == 1
        assert records[0].exc_info is None
        assert "RuntimeError" in records[0].getMessage()
        assert unretrieved == []
        assert [r for r in caplog.records if "never retrieved" in r.getMessage()] == []
        assert len(_cleanup._RUNNING_PROVIDER_CLOSES) == 0

    @pytest.mark.parametrize("cancellations", [1, 3])
    async def test_a_cancelled_caller_still_waits_the_whole_bound(
        self, cancellations: int, tmp_path: Path, http: Http, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _owned_store(tmp_path)
        connection = store._db
        target = CancelTarget()
        probe = _probe(store, block=True, on_start=target)
        timeouts = record_provider_wait_timeouts(monkeypatch)

        closing = asyncio.ensure_future(store.close())
        target.future = closing
        await asyncio.wait_for(probe.started.wait(), 5)
        for _ in range(cancellations - 1):
            await _turns()
            closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        waited = _waited_since_probe_started(probe)

        assert timeouts == [BOUND]
        assert connection._connection is None
        assert BOUND * 0.9 <= waited < WITHIN_S
        assert probe.cancelled is False
        assert probe.finished is False
        assert len(_cleanup._RUNNING_PROVIDER_CLOSES) == 1
        probe.release.set()
        await eventually(lambda: probe.finished)

    async def test_a_cancellation_during_the_provider_wait_outranks_a_quarantine(
        self, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        gate = _hang_connection_close(store)
        target = CancelTarget()
        probe = _probe(store, block=True, on_start=target)

        closing = asyncio.ensure_future(store.close())
        target.future = closing
        await asyncio.wait_for(probe.started.wait(), 5)
        try:
            with pytest.raises(asyncio.CancelledError):
                await closing
        finally:
            gate.set()
            probe.release.set()
            await asyncio.wait_for(asyncio.shield(store._quarantine_close_task), 5)
            await eventually(lambda: probe.finished)

        assert probe.cancelled is False


class TestTheDatabasePhase:
    async def test_a_cancellation_from_the_database_phase_is_raised_after_the_provider_closed(
        self, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path, bound=5.0)
        real_close = store._db.close
        entered = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow_close() -> None:
            entered.set()
            await cancelled.wait()
            await real_close()

        store._db.close = slow_close  # type: ignore[method-assign]
        probe = _probe(store)

        closing = asyncio.ensure_future(store.close())
        await asyncio.wait_for(entered.wait(), 5)
        closing.cancel()
        await _turns()
        cancelled.set()
        with pytest.raises(asyncio.CancelledError):
            await closing

        assert probe.calls == 1
        assert probe.finished is True
        assert http.clients[-1].is_closed is True

    async def test_a_quarantined_close_still_closes_the_owned_provider(
        self, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        gate = _hang_connection_close(store)
        probe = _probe(store)

        try:
            with pytest.raises(ConnectionQuarantinedError):
                await store.close()
        finally:
            gate.set()
            await asyncio.wait_for(asyncio.shield(store._quarantine_close_task), 5)

        assert probe.finished is True
        assert http.clients[-1].is_closed is True

    async def test_a_failed_connection_close_still_closes_the_owned_provider(
        self, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        real_close = store._db.close

        async def failing_close() -> None:
            await real_close()
            message = "the connection close failed"
            raise RuntimeError(message)

        store._db.close = failing_close  # type: ignore[method-assign]
        probe = _probe(store)

        with pytest.raises(RuntimeError, match="the connection close failed"):
            await store.close()

        assert probe.finished is True
        assert http.clients[-1].is_closed is True


class TestWhatIsNotOwned:
    async def test_a_provider_the_store_does_not_own_is_not_asked_to_close(
        self, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        probe = _probe(store)
        store._owns_embedding_provider = False

        await store.close()

        assert probe.calls == 0
        assert http.clients[-1].is_closed is False

    async def test_a_provider_without_aclose_is_ignored(self, tmp_path: Path) -> None:
        store = await _owned_store(tmp_path)
        store._embedding_provider = object()  # type: ignore[assignment]

        await store.close()

        assert store._db._connection is None

    async def test_the_huggingface_provider_is_closed_through_the_same_rule(
        self, tmp_path: Path
    ) -> None:
        closed: list[bool] = []

        class _Client:
            def close(self) -> None:
                closed.append(True)

        store = await _owned_store(tmp_path)
        provider = HuggingFaceProvider(dimension=3)
        provider._client = _Client()
        store._embedding_provider = provider

        await store.close()

        assert closed == [True]


def _uncancel() -> None:
    """Forget the cancellation requests the test itself made on its own task."""
    task = asyncio.current_task()
    assert task is not None
    while task.cancelling():
        task.uncancel()


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="before 3.12 wait_for runs the flush in a task of its own, which hands an interrupt "
    "to the event loop instead of to close()",
)
class TestAnInterruptedFlush:
    @staticmethod
    def _interrupting_flush(store: SqliteEngravaCore, interrupt: BaseException) -> None:
        async def flush() -> None:
            raise interrupt

        store._access_tracking_enabled = True
        store.flush_access_buffer = flush  # type: ignore[method-assign]

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), SystemExit(3)])
    async def test_an_interrupt_from_the_flush_still_closes_the_owned_provider(
        self, interrupt: BaseException, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        probe = _probe(store)
        self._interrupting_flush(store, interrupt)

        try:
            with pytest.raises(type(interrupt)) as raised:
                await store.close()
            assert raised.value is interrupt
            assert probe.calls == 1
            assert probe.finished is True
            assert http.clients[-1].is_closed is True
        finally:
            store._access_tracking_enabled = False
            await store.close()

    async def test_an_interrupt_outranks_a_cancellation_that_arrives_during_the_provider_wait(
        self, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        probe = _probe(store, block=True)
        interrupt = KeyboardInterrupt()
        self._interrupting_flush(store, interrupt)
        caller = asyncio.current_task()
        assert caller is not None

        async def cancel_the_caller() -> None:
            await probe.started.wait()
            caller.cancel()

        canceller = asyncio.ensure_future(cancel_the_caller())
        try:
            with pytest.raises(KeyboardInterrupt) as raised:
                await store.close()
            _uncancel()
            assert raised.value is interrupt
            assert probe.cancelled is False
        finally:
            canceller.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await canceller
            probe.release.set()
            store._access_tracking_enabled = False
            await store.close()


class TestACancellationRequestedWhileTheCloseIsLogged:
    """A cancel() that lands during a log call needs a suspension point to be delivered at."""

    @staticmethod
    def _damaged() -> CorruptRecordError:
        return CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))

    @pytest.mark.parametrize(
        "failure",
        [RuntimeError("provider close failed"), "damaged"],
        ids=["an_ordinary_failure", "a_damaged_record"],
    )
    async def test_a_quarantined_close_ends_cancelled(
        self, failure: BaseException | str, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        gate = _hang_connection_close(store)
        _probe(store, failure=self._damaged() if failure == "damaged" else failure)  # type: ignore[arg-type]
        handler = CancelOnLog(asyncio.current_task())
        logging.getLogger(CORE_LOGGER_NAME).addHandler(handler)

        try:
            with pytest.raises(asyncio.CancelledError):
                await store.close()
            _uncancel()
        finally:
            logging.getLogger(CORE_LOGGER_NAME).removeHandler(handler)
            gate.set()
            await asyncio.wait_for(asyncio.shield(store._quarantine_close_task), 5)

        assert handler.cancelled_at_log == 1

    async def test_a_second_damaged_record_ends_the_close_cancelled(
        self, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        connection = store._db
        first = self._damaged()

        async def flush() -> None:
            raise first

        store._access_tracking_enabled = True
        store.flush_access_buffer = flush  # type: ignore[method-assign]
        _probe(store, failure=self._damaged())
        handler = CancelOnLog(asyncio.current_task())
        logging.getLogger(CORE_LOGGER_NAME).addHandler(handler)

        try:
            with pytest.raises(asyncio.CancelledError):
                await store.close()
            _uncancel()
        finally:
            logging.getLogger(CORE_LOGGER_NAME).removeHandler(handler)

        assert handler.cancelled_at_log == 1
        assert connection._connection is None

    async def test_without_a_cancellation_the_first_damaged_record_is_raised(
        self, tmp_path: Path, http: Http
    ) -> None:
        store = await _owned_store(tmp_path)
        first = self._damaged()

        async def flush() -> None:
            raise first

        store._access_tracking_enabled = True
        store.flush_access_buffer = flush  # type: ignore[method-assign]
        _probe(store, failure=self._damaged())

        with pytest.raises(CorruptRecordError) as raised:
            await store.close()

        assert raised.value is first


class TestALateOutcome:
    """What the completion callback does with the outcome of a close nobody waits for."""

    @staticmethod
    async def _finished(failure: BaseException) -> Any:  # noqa: ANN401
        async def aclose() -> None:
            raise failure

        task = asyncio.ensure_future(_cleanup._run_to_outcome(aclose))
        await asyncio.wait({task})
        return task

    async def test_an_ordinary_failure_is_logged_once(self) -> None:
        reported: list[BaseException] = []
        failure = RuntimeError("late provider failure")

        _cleanup._observe_late_provider_close(await self._finished(failure), report=reported.append)

        assert reported == [failure]

    async def test_a_damaged_record_is_logged_not_raised(self) -> None:
        reported: list[BaseException] = []
        damaged = CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))

        _cleanup._observe_late_provider_close(await self._finished(damaged), report=reported.append)

        assert reported == [damaged]

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), SystemExit(3)])
    async def test_an_interrupt_is_re_raised_and_not_logged(self, interrupt: BaseException) -> None:
        reported: list[BaseException] = []
        task = await self._finished(interrupt)

        with pytest.raises(type(interrupt)) as raised:
            _cleanup._observe_late_provider_close(task, report=reported.append)

        assert raised.value is interrupt
        assert reported == []
