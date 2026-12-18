"""``restore --re-embed`` closes the provider the CLI resolved for itself, on every exit.

The CLI has no store to close it, so ``restore`` closes it by the same bounded, shielded rule a
store uses, with the store's default bound: on success, on a failed import and when the close
raises, and it returns within about one bound when the close blocks. The provider is resolved
through ``resolve_embedding_provider`` in ``engrava.cli.main``, which these tests replace with a
spy over a real provider whose HTTP client talks to a ``httpx.MockTransport``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava import (
    LifecycleStatus,
    OllamaProvider,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.cli.main import cli
from engrava.infrastructure.service_manager import EngravaManager
from tests._aiosqlite_worker import stop_worker, wait_for_worker_exit, worker_is_alive
from tests._provider_close_support import (
    _SETUP_ALLOWANCE_S,
    WITHIN_S,
    Http,
    Probe,
    _ChildRun,
    record_provider_wait_timeouts,
    route_to_mock_transport,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from tests._provider_close_support import _Report

BOUND = 0.4
WAIT_S = 5.0
CLI_LOGGER = "engrava.cli.main"


@pytest.fixture(autouse=True)
def http(monkeypatch: pytest.MonkeyPatch) -> Http:
    """Route every client a provider builds to a mock transport, and record each one."""
    monkeypatch.setattr("engrava.cli.main._CLOSE_TIMEOUT_SECONDS", BOUND)
    return route_to_mock_transport(monkeypatch)


def _snapshot(tmp_path: Path) -> Path:
    """Write a snapshot of a database that holds one thought."""
    source = tmp_path / "source.db"

    async def seed() -> None:
        async with aiosqlite.connect(str(source)) as conn:
            conn.row_factory = aiosqlite.Row
            store = SqliteEngravaCore(conn)
            await store.ensure_schema()
            await store.create_thought(
                ThoughtRecord(
                    thought_id="t-1",
                    essence="essence",
                    content="content",
                    thought_type=ThoughtType.OBSERVATION,
                    source="test",
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    priority=Priority.P2,
                    created_cycle=1,
                    updated_cycle=1,
                )
            )
            await conn.commit()

    asyncio.run(seed())
    snapshot = tmp_path / "snapshot.jsonl"
    result = CliRunner().invoke(cli, ["--db", str(source), "snapshot", "-o", str(snapshot)])
    assert result.exit_code == 0, result.output
    return snapshot


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "engrava.yaml"
    path.write_text(
        f"database:\n  path: {tmp_path / 'target.db'}\nembeddings:\n  provider: ollama\n",
        encoding="utf-8",
    )
    return path


def _resolver(
    monkeypatch: pytest.MonkeyPatch,
    *,
    failure: BaseException | None = None,
    block: bool = False,
) -> tuple[Probe, list[Any]]:
    """Replace the CLI's resolver with one that returns a provider with a probe on ``aclose``."""
    provider = OllamaProvider(dimension=3)
    probe = Probe(provider.aclose, failure=failure, block=block)
    provider.aclose = probe  # type: ignore[method-assign]
    resolved: list[Any] = []

    def resolve(config: Any) -> OllamaProvider:  # noqa: ANN401
        resolved.append(config)
        return provider

    monkeypatch.setattr("engrava.cli.main.resolve_embedding_provider", resolve)
    return probe, resolved


def _restore(tmp_path: Path, snapshot: Path, *flags: str) -> Any:  # noqa: ANN401
    arguments = [
        "--db",
        str(tmp_path / "target.db"),
        "--config",
        str(_config(tmp_path)),
        "restore",
        "-i",
        str(snapshot),
        *flags,
    ]
    return CliRunner().invoke(cli, arguments)


def test_restore_closes_the_provider_it_resolved(
    tmp_path: Path, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, resolved = _resolver(monkeypatch)

    result = _restore(tmp_path, _snapshot(tmp_path), "--re-embed")

    assert result.exit_code == 0, result.output
    assert len(resolved) == 1
    assert probe.calls == 1
    assert probe.finished is True
    assert http.requests
    assert http.clients[-1].is_closed is True


def test_restore_closes_the_provider_after_a_failed_import(
    tmp_path: Path, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, _ = _resolver(monkeypatch)
    snapshot = tmp_path / "bad.jsonl"
    snapshot.write_text("this is not a snapshot record\n", encoding="utf-8")

    result = _restore(tmp_path, snapshot, "--re-embed")

    assert result.exit_code != 0
    assert probe.calls == 1
    assert probe.finished is True


def test_restore_resolves_and_closes_nothing_without_re_embed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, resolved = _resolver(monkeypatch)

    result = _restore(tmp_path, _snapshot(tmp_path), "--skip-embeddings")

    assert result.exit_code == 0, result.output
    assert resolved == []
    assert probe.calls == 0


def test_a_failing_provider_close_does_not_fail_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=CLI_LOGGER)
    probe, _ = _resolver(monkeypatch, failure=RuntimeError("provider close failed"))

    result = _restore(tmp_path, _snapshot(tmp_path), "--re-embed")

    assert result.exit_code == 0, result.output
    assert probe.calls == 1
    records = [r for r in caplog.records if "embedding provider" in r.getMessage()]
    assert len(records) == 1
    assert records[0].name == CLI_LOGGER
    assert records[0].exc_info is None
    assert "RuntimeError" in records[0].getMessage()


def test_a_failing_provider_close_does_not_replace_the_import_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, _ = _resolver(monkeypatch, failure=RuntimeError("provider close failed"))
    snapshot = tmp_path / "bad.jsonl"
    snapshot.write_text("this is not a snapshot record\n", encoding="utf-8")

    result = _restore(tmp_path, snapshot, "--re-embed")

    assert result.exit_code == 1
    assert probe.calls == 1
    assert "provider close failed" not in result.output


def test_a_blocked_provider_close_costs_restore_one_bound_and_the_runner_then_cancels_it(
    tmp_path: Path,
    http: Http,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The one-shot command cannot keep the late close: the runner cancels it when it returns."""
    caplog.set_level(logging.WARNING, logger=CLI_LOGGER)
    probe, _ = _resolver(monkeypatch, block=True)
    snapshot = _snapshot(tmp_path)
    timeouts = record_provider_wait_timeouts(monkeypatch)

    result = _restore(tmp_path, snapshot, "--re-embed")
    assert probe.started_at is not None
    waited = time.monotonic() - probe.started_at

    assert result.exit_code == 0, result.output
    assert timeouts == [BOUND]
    assert BOUND * 0.9 <= waited < WITHIN_S
    # What happens at runner shutdown: the close that outlasted the bound is cancelled, so it
    # never ran to its end, its client stays open until the process exits, and it is logged.
    assert probe.cancelled is True
    assert probe.finished is False
    assert http.clients[-1].is_closed is False
    records = [r for r in caplog.records if "embedding provider" in r.getMessage()]
    assert len(records) == 1
    assert "CancelledError" in records[0].getMessage()


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    """The snapshot, built before the test's event loop runs (its helper starts its own)."""
    return _snapshot(tmp_path)


#: How long the gated close is held after the cancellation, to see the command still waiting.
_HOLD_S = 0.3


async def _settle(tasks: list[asyncio.Task[None]]) -> bool:
    """Wait for *tasks* under one bound, read every outcome that is in, and say whether all are."""
    pending = {task for task in tasks if not task.done()}
    if pending:
        _, pending = await asyncio.wait(pending, timeout=WAIT_S)
    for task in tasks:
        if task.done() and not task.cancelled():
            task.exception()  # retrieve the outcome, so the loop does not report it
    return not pending


class _TargetConnection:
    """The service store's connection as opened, and every close of it.

    ``EngravaManager.get_store`` is wrapped so that the first store's connection gets a
    ``close()`` that waits on :attr:`gate` before it closes the connection. Like aiosqlite's
    own, it is a coroutine function: the store wraps the coroutine in a task itself. Each call
    runs its close as an inner task kept here, so whether a close is still in flight is known
    in this one place: a quarantine swaps the store's handle but closes this same connection
    object, so its close is kept here too. ``close_all`` awaits the store's close before the
    store protects its connection close against a cancellation, so the gate is on the
    connection, not the store.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.manager: EngravaManager | None = None
        self.store: SqliteEngravaCore | None = None
        self.conn: aiosqlite.Connection | None = None
        self.started = asyncio.Event()
        self.gate = asyncio.Event()
        self.finished = False
        self._real_close: Callable[[], Coroutine[Any, Any, None]] | None = None
        self._closes: list[asyncio.Task[None]] = []
        self._released = False
        real_get_store = EngravaManager.get_store

        async def get_store(manager: EngravaManager, name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            store = await real_get_store(manager, name, *args, **kwargs)
            if self.conn is None:
                self._adopt(manager, store)
            return store

        monkeypatch.setattr(EngravaManager, "get_store", get_store)

    def _adopt(self, manager: EngravaManager, store: SqliteEngravaCore) -> None:
        self.manager = manager
        self.store = store  # kept with its original connection, which a quarantine replaces
        conn = store._db
        self.conn = conn
        self._real_close = conn.close
        conn.close = self._close  # type: ignore[method-assign]

    def _track(self, close: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.ensure_future(close)
        self._closes.append(task)
        return task

    async def _close(self) -> None:
        if self._released:
            msg = "the connection was closed again after the test released it"
            raise RuntimeError(msg)
        await self._track(self._gated_close())

    async def _gated_close(self) -> None:
        assert self._real_close is not None
        self.started.set()
        await self.gate.wait()
        await self._real_close()
        self.finished = True

    async def release(self) -> bool:
        """Open the gate and leave no worker behind, each wait bounded.

        A close still in flight gets a bounded wait and is never joined by a second one: the
        connection is closed again only once every earlier close has settled, a close asked
        for after this point is refused, and a worker still alive after that is stopped.

        Returns:
            Whether every close of the connection had settled.

        """
        self._released = True
        self.gate.set()
        if self.conn is None or self._real_close is None:
            return True
        settled = await _settle(self._closes)
        if settled and worker_is_alive(self.conn):
            settled = await _settle([self._track(self._real_close())])
        if worker_is_alive(self.conn):
            await stop_worker(self.conn, wait_seconds=WAIT_S)
        return settled


async def _cancel_the_command_at_the_gated_close(
    command: Coroutine[Any, Any, Any],
    target: _TargetConnection,
    report: _Report,
) -> None:
    """Run the command as a task, cancel it at the gated close and report what became of it.

    Whether the connection close had finished is read where the cancellation reaches the
    command's caller, not later: a close that finishes after that moment must not count.
    """

    async def call_the_command() -> None:
        try:
            await command
        except asyncio.CancelledError:
            report.fact("closed_when_the_cancellation_reached_the_caller", target.finished)
            raise

    task = asyncio.ensure_future(call_the_command())
    close_started = asyncio.ensure_future(target.started.wait())
    try:
        done, _ = await asyncio.wait(
            {task, close_started}, timeout=_SETUP_ALLOWANCE_S, return_when=asyncio.FIRST_COMPLETED
        )
        if task in done:
            failure = None if task.cancelled() else task.exception()
            report.fact("ended_before_the_close", repr(failure))
            return
        if close_started not in done:
            report.fact("close_never_started", True)
            return
        report.close_started()
        task.cancel()
        await asyncio.wait({task}, timeout=_HOLD_S)
        report.fact("pending_while_the_close_is_held", not task.done())
        target.gate.set()
        _, pending = await asyncio.wait({task}, timeout=WAIT_S)
        report.fact("settled", not pending)
        if pending:
            # Nothing is read off a task that is still running, so whether the cancellation
            # would have escaped the command is not known either.
            report.fact("cancellation_escape", "not observed: the command had not settled")
            return
        report.fact("cancelled", task.cancelled())
        if target.manager is not None:
            report.fact("stores", sorted(target.manager._stores))
        assert target.conn is not None  # the gated close started, so the connection is known
        report.fact("worker_exited", await wait_for_worker_exit(target.conn))
        task.result()  # raises the cancellation the command ended with
    finally:
        close_started.cancel()
        target.gate.set()
        if not task.done():
            task.cancel()
            await asyncio.wait({task}, timeout=WAIT_S)
        if task.done() and not task.cancelled():
            task.exception()  # retrieve the outcome, so the loop does not report it
        if not await target.release():
            report.fact("close_unsettled", True)


def _the_restore_in_a_child(report: _Report, tmp_path: str, snapshot: str) -> None:
    """Run the service ``restore`` command with its task cancelled at the gated close.

    Facts go back through *report* as soon as they are known, then the outcome of the
    invocation. The parent bounds all of it, runner shutdown included.
    """
    monkeypatch = pytest.MonkeyPatch()
    outcome: dict[str, object] = {"escaped": False, "exit_code": None, "output": "", "error": None}
    arguments = [
        "--db",
        str(Path(tmp_path) / "target.db"),
        "restore",
        "-i",
        snapshot,
        "--service",
        "one",
        "--skip-embeddings",
    ]
    try:
        monkeypatch.setattr("engrava.cli.main._CLOSE_TIMEOUT_SECONDS", BOUND)
        target = _TargetConnection(monkeypatch)
        real_run = asyncio.run

        def run_and_cancel_at_the_gate(coro: Any, **_kwargs: Any) -> None:  # noqa: ANN401
            try:
                real_run(_cancel_the_command_at_the_gated_close(coro, target, report))
            finally:
                report.runner_done()

        monkeypatch.setattr(asyncio, "run", run_and_cancel_at_the_gate)
        try:
            result = CliRunner().invoke(cli, arguments, catch_exceptions=False)
            outcome["exit_code"] = result.exit_code
            outcome["output"] = result.output
        except asyncio.CancelledError:
            outcome["escaped"] = True
    except BaseException as error:  # noqa: BLE001 -- reported to the parent, not handled
        outcome["error"] = repr(error)
    finally:
        monkeypatch.undo()
        report.outcome(outcome)


def test_a_cancelled_service_restore_finishes_closing_the_store_and_is_still_cancelled(
    tmp_path: Path, snapshot: Path
) -> None:
    """The cancellation reaches the caller of the command only after the store is closed.

    The real command runs through ``CliRunner.invoke`` and the real ``_run_command`` in a
    child process. Its ``asyncio.run`` is wrapped so that the command's task is cancelled once
    the store's connection close has started and held there; the cancellation must still
    escape the invocation, and only after the connection was physically closed. The parent
    ends the child when it does not finish in time, so a command that keeps running after its
    cancellation fails the test instead of hanging it.

    One service store is open, so this pins that the cancellation is raised once the close
    finished; it does not pin that a later store's close still runs after a cancellation
    met during an earlier one.
    """
    run = _ChildRun(_the_restore_in_a_child, str(tmp_path), str(snapshot))
    run.run()

    outcome = run.finished_outcome()
    assert outcome["error"] is None, run.describe()
    assert run.facts == {
        "pending_while_the_close_is_held": True,
        "closed_when_the_cancellation_reached_the_caller": True,
        "settled": True,
        "cancelled": True,
        "stores": [],
        "worker_exited": True,
    }, run.describe()
    assert outcome["escaped"] is True, f"the cancellation did not escape: {run.describe()}"
