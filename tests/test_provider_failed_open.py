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


def _fail_after_the_store_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    async def refuse(self: SqliteEngravaCore, *_args: object, **_kwargs: object) -> None:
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
