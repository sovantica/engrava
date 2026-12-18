"""A cancelled wait on a shared creation leaves no ``asyncio`` record, on every Python.

``get_store``, ``delete_service`` and ``close_all`` wait on a creation another call
registered. On Python 3.14.0 to 3.14.8 an ``asyncio.shield`` checks whether the shielded future
is done at the moment its own done callback runs. When the waiter was cancelled and the future
is still pending then, the shield logs the exception the future later ends with through the
loop's exception handler, even when the code retrieves it afterwards. The creation's failure, or its
abandonment (a fresh ``_CreationAbandonedError``), would then be logged as an ``asyncio`` error
for a waiter that had already gone. The waits go through the private shield
(``_quiet_shield``), which does what ``asyncio.shield`` does on 3.11 to 3.13 and logs nothing.
Every outcome here is the one the stdlib ``shield`` gives on 3.11 to 3.13.

Each case holds the creation at an event it controls, so the order of events is fixed by the
test, not by timing. The log capture stays on until the loop's callbacks have run
(:func:`_let_callbacks_run`), and the creation is released only after the waiter's cancellation
has been delivered, which is when the shield registers its callback.

The creation is a stand-in for ``_create_store`` that waits at an event and then ends as the
case says, so no database is opened. The manager's own bookkeeping, locks and futures are real.
"""

from __future__ import annotations

import asyncio
import gc
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, TypeAlias

import pytest

from engrava.domain.exceptions import CorruptRecordError
from engrava.infrastructure import service_manager as service_manager_module
from engrava.infrastructure.service_manager import EngravaManager
from tests._frame_stack import split_logged_stack

if TYPE_CHECKING:
    from pathlib import Path

_NAME = "shared"
_MANAGER_LOGGER = service_manager_module.__name__
_BOUND_SECONDS = 5.0
_WAITERS = ["get_store", "delete_service", "close_all"]
_IN_FLIGHT_LEAD = "Error awaiting in-flight creation of service 'shared': "
_DAMAGED = CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))


class _PrivateStop(BaseException):
    """A private ``BaseException`` subclass, outside ``Exception`` and ``CancelledError``."""


class _FakeStore:
    """What ``_create_store`` returns: it counts its closes, and can hold one at a gate.

    ``close_started`` is set when a close begins; with a ``gate`` the close then waits for it.
    """

    def __init__(self, gate: asyncio.Event | None = None) -> None:
        self._owns_connection = False
        self.closed = 0
        self.close_started = asyncio.Event()
        self._gate = gate

    async def close(self) -> None:
        self.close_started.set()
        if self._gate is not None:
            await self._gate.wait()
        self.closed += 1


class _StoreEqualToAnyStore(_FakeStore):
    """A fake store that equals every fake store and is still an object of its own.

    A cache entry that is compared with ``==`` instead of ``is`` would then be taken for the
    store it replaced, so a test that asserts identity tells the two checks apart.
    """

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeStore)

    __hash__ = object.__hash__


class _HeldCreation:
    """A stand-in for ``_create_store``: the first call waits at ``release``, then ends as told.

    Later calls (the retry of a waiter whose creation was abandoned) return a store at once.
    """

    def __init__(
        self, outcome: Callable[[_FakeStore], _FakeStore], close_gate: asyncio.Event | None = None
    ) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0
        self.stores: list[_FakeStore] = []
        self._outcome = outcome
        self._close_gate = close_gate

    async def __call__(self, name: str, *, migrate: bool = True) -> _FakeStore:
        del name, migrate
        self.calls += 1
        store = _FakeStore(self._close_gate)
        self.stores.append(store)
        if self.calls == 1:
            self.started.set()
            await self.release.wait()
            return self._outcome(store)
        return store


def _creates(store: _FakeStore) -> _FakeStore:
    return store


def _fails_with(error: BaseException) -> Callable[[_FakeStore], _FakeStore]:
    def outcome(_: _FakeStore) -> _FakeStore:
        raise error

    return outcome


async def _let_callbacks_run() -> None:
    """Give every callback already scheduled on the loop, and the ones they schedule, a turn.

    Scheduler yields only: nothing here waits on the clock. A caller that finds the shared
    creation parks on it within its first turn, and a done callback runs one loop turn after
    the future it watches is resolved, so a few turns are enough and an assertion made before
    them could miss a record.
    """
    for _ in range(10):
        await asyncio.sleep(0)
    gc.collect()


async def _outcome_of(task: asyncio.Future[object]) -> object:
    """Return or raise what a task ends with, failing rather than hanging."""
    done, _ = await asyncio.wait({task}, timeout=_BOUND_SECONDS)
    if task not in done:
        pytest.fail("a caller never finished")
    return await task


def _records(caplog: pytest.LogCaptureFixture, name: str) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == name]


def _own_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name.startswith("engrava")]


@pytest.fixture(autouse=True)
def _capture_every_logger(caplog: pytest.LogCaptureFixture) -> None:
    """Capture WARNING and above from every logger, and every level from ``asyncio``.

    A test that asserts ``caplog.records`` lists exactly the records it expects therefore also
    fails on a second warning from any logger and on an ``asyncio`` record of any level.
    """
    caplog.set_level(logging.WARNING)
    caplog.set_level(logging.DEBUG, logger="asyncio")


class _WatchedPath:
    """A service database path that records, at each existence check, whether the lock is held.

    ``delete_service`` makes its recheck through ``_service_db_path(name).exists()``. The journal
    files it removes afterwards are made through ``with_suffix`` and are not watched.
    """

    def __init__(self, path: Path, lock: asyncio.Lock, checks: list[bool]) -> None:
        self._path = path
        self._lock = lock
        self._checks = checks

    def exists(self) -> bool:
        self._checks.append(self._lock.locked())
        return self._path.exists()

    def unlink(self) -> None:
        self._path.unlink()

    def with_suffix(self, suffix: str) -> Path:
        return self._path.with_suffix(suffix)

    def __str__(self) -> str:
        return str(self._path)


class _Scene:
    """A manager with one creation held, and the creator's ``get_store`` task.

    ``file_checks`` has one entry per existence check of the service's database file, true when
    the manager's lock was held at that check.
    """

    def __init__(
        self,
        mgr: EngravaManager,
        held: _HeldCreation,
        creator: asyncio.Future[object],
        pending: asyncio.Future[object],
        db_file: Path,
        *,
        file_checks: list[bool],
    ) -> None:
        self.mgr = mgr
        self.held = held
        self.creator = creator
        self.pending = pending
        self.db_file = db_file
        self.file_checks = file_checks

    def call(self, kind: str) -> Awaitable[object]:
        """Return the coroutine of a ``get_store``, ``delete_service`` or ``close_all`` call."""
        if kind == "get_store":
            return self.mgr.get_store(_NAME)
        if kind == "delete_service":
            return self.mgr.delete_service(_NAME)
        return self.mgr.close_all()

    def start(self, kind: str) -> asyncio.Future[object]:
        """Start a ``get_store``, ``delete_service`` or ``close_all`` call as a task."""
        return asyncio.ensure_future(self.call(kind))

    def start_in_a_handler(self, kind: str) -> asyncio.Future[object]:
        """Start the call as a task that makes it inside its own ``except ValueError``."""

        async def waiter() -> object:
            try:
                msg = "cleanup caller"
                raise ValueError(msg)  # noqa: TRY301 -- handled at once, to call in a handler
            except ValueError:
                return await self.call(kind)

        return asyncio.ensure_future(waiter())


_Build: TypeAlias = Callable[..., Awaitable[_Scene]]


@pytest.fixture
def scene_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Build:
    """Build a scene whose creation ends as the case says once it is released."""

    async def build(
        outcome: Callable[[_FakeStore], _FakeStore], close_gate: asyncio.Event | None = None
    ) -> _Scene:
        mgr = EngravaManager(data_dir=tmp_path)
        held = _HeldCreation(outcome, close_gate)
        monkeypatch.setattr(mgr, "_create_store", held)
        file_checks: list[bool] = []
        real_db_path = mgr._service_db_path
        monkeypatch.setattr(
            mgr,
            "_service_db_path",
            lambda name: _WatchedPath(real_db_path(name), mgr._lock, file_checks),
        )
        creator = asyncio.ensure_future(mgr.get_store(_NAME))
        await asyncio.wait_for(held.started.wait(), _BOUND_SECONDS)
        pending = mgr._creating[_NAME]
        return _Scene(
            mgr, held, creator, pending, tmp_path / f"{_NAME}.db", file_checks=file_checks
        )

    return build


def _assert_exception_was_retrieved(future: asyncio.Future[object]) -> None:
    """Check, before the test touches the future, that production retrieved its exception.

    A future that ends with an exception nobody retrieved logs it as "exception was never
    retrieved" when it is garbage-collected, and ``_log_traceback`` is true until someone does.
    The tests keep a reference to the future, so they could not see that log, and a test that
    called ``exception()`` itself would hide a missing retrieval.
    """
    assert future.done()
    assert not future._log_traceback, "the creation's exception was never retrieved"  # type: ignore[attr-defined]


def _the_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The manager's own records, as text, each checked to carry no ``exc_info`` or ``stack_info``.

    Every record the test captured, from any logger at any captured level, must be one of them.
    """
    records = _own_records(caplog)
    assert caplog.records == records, "a record from another logger, or from asyncio"
    assert all(record.name == _MANAGER_LOGGER for record in records)
    assert all(record.levelno == logging.WARNING for record in records)
    assert all(record.exc_info is None for record in records)
    assert all(record.stack_info is None for record in records)
    return [record.getMessage() for record in records]


class TestACancelledWaiterThenAFailingCreatorLogsNothingFromAsyncio:
    """The waiter is cancelled while the creation is held; then the creator fails."""

    @pytest.mark.parametrize("kind", _WAITERS)
    async def test_an_ordinary_failure(
        self, kind: str, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        failure = OSError("creation failed")
        scene = await scene_for(_fails_with(failure))
        waiter = scene.start(kind)
        await _let_callbacks_run()

        waiter.cancel()
        await _let_callbacks_run()
        if kind == "close_all":
            assert not waiter.done(), "close_all keeps waiting on the creation after a cancel"
        else:
            assert waiter.cancelled(), "a cancelled waiter ends at once"
        assert not scene.pending.done()
        assert scene.mgr._creating == {_NAME: scene.pending}

        scene.held.release.set()
        with pytest.raises(OSError, match="creation failed") as creator_failure:
            await _outcome_of(scene.creator)
        assert creator_failure.value is failure
        if kind == "close_all":
            with pytest.raises(asyncio.CancelledError):
                await _outcome_of(waiter)
        await _let_callbacks_run()

        _assert_exception_was_retrieved(scene.pending)
        assert scene.pending.exception() is failure
        assert scene.mgr._creating == {}
        assert scene.mgr._stores == {}
        assert _records(caplog, "asyncio") == []
        warnings = _the_warnings(caplog)
        if kind == "close_all":
            (warning,) = warnings
            description, frames = split_logged_stack(warning, _IN_FLIGHT_LEAD)
            assert description == "OSError: creation failed"
            assert frames
        else:
            assert warnings == []

    @pytest.mark.parametrize("kind", _WAITERS)
    async def test_a_creator_cancelled_instead_abandons_the_creation(
        self, kind: str, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_creates)
        waiter = scene.start(kind)
        await _let_callbacks_run()

        waiter.cancel()
        await _let_callbacks_run()
        if kind == "close_all":
            assert not waiter.done(), "close_all keeps waiting on the creation after a cancel"
        else:
            assert waiter.cancelled(), "a cancelled waiter ends at once"
        assert not scene.pending.done()
        assert scene.mgr._creating == {_NAME: scene.pending}

        scene.creator.cancel()
        with pytest.raises(asyncio.CancelledError):
            await _outcome_of(scene.creator)
        if kind == "close_all":
            with pytest.raises(asyncio.CancelledError):
                await _outcome_of(waiter)
        await _let_callbacks_run()

        _assert_exception_was_retrieved(scene.pending)
        abandoned = scene.pending.exception()
        assert type(abandoned) is service_manager_module._CreationAbandonedError
        assert scene.mgr._creating == {}
        assert scene.mgr._stores == {}
        assert _records(caplog, "asyncio") == []
        assert _the_warnings(caplog) == []


class TestACancelledWaiterAndASuccessfulCreation:
    """The waiter is cancelled while the creation is held; then the creator gets a store."""

    @pytest.mark.parametrize("kind", ["get_store", "delete_service"])
    async def test_a_cancelled_waiter_ends_at_once_and_the_creation_carries_on(
        self, kind: str, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_creates)
        waiter = scene.start(kind)
        await _let_callbacks_run()

        waiter.cancel()
        await _let_callbacks_run()
        assert waiter.cancelled()
        assert not scene.pending.done(), "the shared future is neither resolved nor cancelled"

        scene.held.release.set()
        store = await _outcome_of(scene.creator)
        await _let_callbacks_run()

        (made,) = scene.held.stores
        assert store is made
        assert scene.pending.result() is made
        assert scene.mgr._stores == {_NAME: made}
        assert scene.mgr._creating == {}
        assert made.closed == 0
        assert caplog.records == []

    async def test_a_cancelled_close_all_closes_and_evicts_the_store_then_raises_the_cancel(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_creates)
        closer = scene.start("close_all")
        await _let_callbacks_run()
        closer.cancel("closer stopped")
        await _let_callbacks_run()
        assert not closer.done()

        scene.held.release.set()
        await _outcome_of(scene.creator)
        with pytest.raises(asyncio.CancelledError) as raised:
            await _outcome_of(closer)
        await _let_callbacks_run()

        assert raised.value.args == ("closer stopped",)
        (made,) = scene.held.stores
        assert made.closed == 1
        assert scene.mgr._stores == {}
        assert caplog.records == []

    async def test_close_all_raises_the_last_of_two_cancellations(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Two cancellations on separate passes: it cleans up, then raises the second."""
        scene = await scene_for(_creates)
        closer = scene.start("close_all")
        await _let_callbacks_run()

        closer.cancel("first")
        await _let_callbacks_run()
        assert not closer.done()
        closer.cancel("second")
        await _let_callbacks_run()
        assert not closer.done()
        assert not scene.pending.done()

        scene.held.release.set()
        await _outcome_of(scene.creator)
        with pytest.raises(asyncio.CancelledError) as raised:
            await _outcome_of(closer)
        await _let_callbacks_run()

        assert raised.value.args == ("second",)
        (made,) = scene.held.stores
        assert made.closed == 1
        assert scene.mgr._stores == {}
        assert caplog.records == []

    async def test_a_cancelled_close_all_evicts_only_the_entry_it_closed(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A cache entry put under the same name while the close runs is not evicted."""
        gate = asyncio.Event()
        scene = await scene_for(_creates, close_gate=gate)
        closer = scene.start("close_all")
        await _let_callbacks_run()
        closer.cancel("closer stopped")
        await _let_callbacks_run()

        scene.held.release.set()
        await _outcome_of(scene.creator)
        (made,) = scene.held.stores
        await asyncio.wait_for(made.close_started.wait(), _BOUND_SECONDS)
        replacement = _StoreEqualToAnyStore()
        assert replacement == made
        assert replacement is not made
        scene.mgr._stores[_NAME] = replacement  # type: ignore[assignment]
        gate.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await _outcome_of(closer)
        await _let_callbacks_run()

        assert raised.value.args == ("closer stopped",)
        assert made.closed == 1
        assert replacement.closed == 0
        assert list(scene.mgr._stores) == [_NAME]
        assert scene.mgr._stores[_NAME] is replacement
        assert caplog.records == []


class TestASurvivingGetStore:
    async def test_it_returns_the_published_store_itself(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_creates)
        survivor = scene.start("get_store")
        await _let_callbacks_run()
        assert not survivor.done()

        scene.held.release.set()
        created = await _outcome_of(scene.creator)
        got = await _outcome_of(survivor)

        (made,) = scene.held.stores
        assert created is made
        assert got is made
        assert scene.held.calls == 1, "one creation is shared, not repeated"
        assert caplog.records == []

    async def test_it_raises_the_creators_failure(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        failure = OSError("creation failed")
        scene = await scene_for(_fails_with(failure))
        survivor = scene.start("get_store")
        await _let_callbacks_run()

        scene.held.release.set()
        with pytest.raises(OSError, match="creation failed") as from_creator:
            await _outcome_of(scene.creator)
        with pytest.raises(OSError, match="creation failed") as from_survivor:
            await _outcome_of(survivor)
        await _let_callbacks_run()

        assert from_creator.value is failure
        assert from_survivor.value is failure
        assert scene.held.calls == 1, "a failed creation is not retried"
        assert scene.mgr._creating == {}
        assert scene.mgr._stores == {}
        assert caplog.records == []

    async def test_it_starts_over_after_the_creator_was_cancelled(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_creates)
        survivor = scene.start("get_store")
        await _let_callbacks_run()

        scene.creator.cancel()
        with pytest.raises(asyncio.CancelledError):
            await _outcome_of(scene.creator)
        got = await _outcome_of(survivor)
        await _let_callbacks_run()

        assert scene.held.calls == 2, "the survivor made its own creation"
        assert got is scene.held.stores[1]
        assert scene.mgr._stores == {_NAME: scene.held.stores[1]}
        assert scene.mgr._creating == {}
        assert caplog.records == []

    async def test_a_private_base_exception_from_the_creator_propagates(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        stop = _PrivateStop("creator stopped")
        scene = await scene_for(_fails_with(stop))
        survivor = scene.start("get_store")
        await _let_callbacks_run()

        scene.held.release.set()
        with pytest.raises(_PrivateStop) as from_creator:
            await _outcome_of(scene.creator)
        with pytest.raises(_PrivateStop) as from_survivor:
            await _outcome_of(survivor)
        await _let_callbacks_run()

        assert from_creator.value is stop
        assert from_survivor.value is stop
        assert caplog.records == []


class TestASurvivingDeleteService:
    """A ``delete_service`` nobody cancelled rechecks the file under the lock afterwards."""

    async def test_it_closes_the_published_store_and_removes_the_file(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_creates)
        scene.db_file.write_bytes(b"")
        survivor = scene.start("delete_service")
        await _let_callbacks_run()
        assert not survivor.done()

        scene.held.release.set()
        await _outcome_of(scene.creator)
        await _outcome_of(survivor)

        (made,) = scene.held.stores
        assert made.closed == 1
        assert scene.mgr._stores == {}
        assert not scene.db_file.exists()
        assert scene.file_checks == [True], "one recheck, made under the lock"
        assert caplog.records == []

    @pytest.mark.parametrize("outcome", ["failed", "abandoned"])
    async def test_it_rechecks_the_file_after_a_creation_that_made_no_store(
        self, outcome: str, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_fails_with(OSError("creation failed")))
        survivor = scene.start("delete_service")
        await _let_callbacks_run()

        if outcome == "failed":
            scene.held.release.set()
            with pytest.raises(OSError, match="creation failed"):
                await _outcome_of(scene.creator)
        else:
            scene.creator.cancel()
            with pytest.raises(asyncio.CancelledError):
                await _outcome_of(scene.creator)
        with pytest.raises(FileNotFoundError):
            await _outcome_of(survivor)
        await _let_callbacks_run()

        assert scene.mgr._creating == {}
        assert scene.file_checks == [True], "one recheck, made under the lock"
        assert caplog.records == [], "the creation's failure belongs to its creator"

    async def test_it_removes_a_file_that_exists_when_the_creation_made_no_store(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_fails_with(OSError("creation failed")))
        scene.db_file.write_bytes(b"")
        survivor = scene.start("delete_service")
        await _let_callbacks_run()

        scene.held.release.set()
        with pytest.raises(OSError, match="creation failed"):
            await _outcome_of(scene.creator)
        await _outcome_of(survivor)

        assert not scene.db_file.exists()
        assert scene.file_checks == [True], "one recheck, made under the lock"
        assert caplog.records == []

    @pytest.mark.parametrize("file_appears", [True, False], ids=["appears", "disappears"])
    async def test_the_outcome_follows_the_files_state_at_the_recheck(
        self,
        file_appears: bool,
        scene_for: _Build,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The file changes while the creation is held, after the waiter started."""
        scene = await scene_for(_fails_with(OSError("creation failed")))
        if not file_appears:
            scene.db_file.write_bytes(b"")
        survivor = scene.start("delete_service")
        await _let_callbacks_run()
        if file_appears:
            scene.db_file.write_bytes(b"")
        else:
            scene.db_file.unlink()

        scene.held.release.set()
        with pytest.raises(OSError, match="creation failed"):
            await _outcome_of(scene.creator)
        if file_appears:
            await _outcome_of(survivor)
        else:
            with pytest.raises(FileNotFoundError):
                await _outcome_of(survivor)
        await _let_callbacks_run()

        assert not scene.db_file.exists()
        assert scene.file_checks == [True], "one recheck, made under the lock"
        assert caplog.records == []

    async def test_a_damaged_record_in_the_creation_keeps_its_fixed_text_warning(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_fails_with(_DAMAGED))
        scene.db_file.write_bytes(b"")
        survivor = scene.start("delete_service")
        await _let_callbacks_run()

        scene.held.release.set()
        with pytest.raises(CorruptRecordError):
            await _outcome_of(scene.creator)
        await _outcome_of(survivor)
        await _let_callbacks_run()

        assert not scene.db_file.exists()
        assert scene.file_checks == [True], "one recheck, made under the lock"
        assert _the_warnings(caplog) == [
            (
                "Creation of service 'shared' failed on a damaged record while deleting it: "
                f"{_DAMAGED}"
            )
        ]
        assert _records(caplog, "asyncio") == []

    async def test_a_private_base_exception_from_the_creator_propagates_before_the_recheck(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        stop = _PrivateStop("creator stopped")
        scene = await scene_for(_fails_with(stop))
        scene.db_file.write_bytes(b"")
        survivor = scene.start("delete_service")
        await _let_callbacks_run()

        scene.held.release.set()
        with pytest.raises(_PrivateStop):
            await _outcome_of(scene.creator)
        with pytest.raises(_PrivateStop) as raised:
            await _outcome_of(survivor)
        await _let_callbacks_run()

        assert raised.value is stop
        assert scene.file_checks == [], "the recheck never ran"
        assert scene.db_file.exists()
        assert caplog.records == []


class TestASurvivingCloseAll:
    """A ``close_all`` nobody cancelled reports each creation's outcome as it always did."""

    async def test_it_closes_and_evicts_the_published_store(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_creates)
        closer = scene.start("close_all")
        await _let_callbacks_run()
        assert not closer.done()

        scene.held.release.set()
        await _outcome_of(scene.creator)
        await _outcome_of(closer)

        (made,) = scene.held.stores
        assert made.closed == 1
        assert scene.mgr._stores == {}
        assert caplog.records == []

    async def test_an_ordinary_failure_is_one_warning_with_a_stack_of_frames_only(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_fails_with(OSError("creation failed")))
        closer = scene.start("close_all")
        await _let_callbacks_run()

        scene.held.release.set()
        with pytest.raises(OSError, match="creation failed"):
            await _outcome_of(scene.creator)
        await _outcome_of(closer)
        await _let_callbacks_run()

        (warning,) = _the_warnings(caplog)
        description, frames = split_logged_stack(warning, _IN_FLIGHT_LEAD)
        assert description == "OSError: creation failed"
        assert frames
        assert _records(caplog, "asyncio") == []

    async def test_a_damaged_record_is_one_fixed_text_warning(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_fails_with(_DAMAGED))
        closer = scene.start("close_all")
        await _let_callbacks_run()

        scene.held.release.set()
        with pytest.raises(CorruptRecordError):
            await _outcome_of(scene.creator)
        await _outcome_of(closer)
        await _let_callbacks_run()

        assert _the_warnings(caplog) == [
            f"In-flight creation of service 'shared' failed on a damaged record: {_DAMAGED}"
        ]
        assert _records(caplog, "asyncio") == []

    async def test_an_abandoned_creation_is_silent(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_creates)
        closer = scene.start("close_all")
        await _let_callbacks_run()

        scene.creator.cancel()
        with pytest.raises(asyncio.CancelledError):
            await _outcome_of(scene.creator)
        await _outcome_of(closer)
        await _let_callbacks_run()

        assert caplog.records == []

    async def test_a_private_base_exception_propagates_after_a_saved_cancellation(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        """It replaces the saved cancellation, and no cached store is closed first."""
        stop = _PrivateStop("creator stopped")
        scene = await scene_for(_fails_with(stop))
        cached = _FakeStore()
        scene.mgr._stores["cached"] = cached  # type: ignore[assignment]
        closer = scene.start("close_all")
        await _let_callbacks_run()
        closer.cancel("closer stopped")
        await _let_callbacks_run()
        assert not closer.done()

        scene.held.release.set()
        with pytest.raises(_PrivateStop):
            await _outcome_of(scene.creator)
        with pytest.raises(_PrivateStop) as raised:
            await _outcome_of(closer)
        await _let_callbacks_run()

        assert raised.value is stop
        assert cached.closed == 0, "the cleanup did not run"
        assert "cached" in scene.mgr._stores
        assert caplog.records == []


class TestASharedCreationThatSucceeds:
    async def test_every_caller_gets_the_one_store(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_creates)
        waiters = [scene.start("get_store"), scene.start("get_store")]
        cancelled = scene.start("get_store")
        await _let_callbacks_run()
        cancelled.cancel()
        await _let_callbacks_run()

        scene.held.release.set()
        created = await _outcome_of(scene.creator)
        got = [await _outcome_of(waiter) for waiter in waiters]
        await _let_callbacks_run()

        assert cancelled.cancelled()
        assert got == [created, created]
        assert scene.held.calls == 1
        assert scene.mgr._stores == {_NAME: created}
        assert caplog.records == []


class TestACreationThatIsAlreadyDone:
    """A registered creation that is done when a waiter reaches its wait is read at once.

    Normal publication removes the registration in the same step that settles the future, but
    the future can be settled from outside. The waiter must not suspend for it: a cancellation
    queued for the next loop turn would otherwise replace the outcome. The shield hands a done
    future back as it is, so the waiter reads it without a suspension point.
    """

    @staticmethod
    async def _call_with_a_cancellation_queued(
        call: Callable[[], Awaitable[object]],
    ) -> asyncio.Future[object]:
        async def caller() -> object:
            current = asyncio.current_task()
            assert current is not None
            asyncio.get_running_loop().call_soon(current.cancel, "waiter")
            return await call()

        task = asyncio.ensure_future(caller())
        await asyncio.wait({task})
        return task

    async def test_get_store_returns_the_store_and_the_queued_cancel_changes_nothing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        mgr = EngravaManager(data_dir=tmp_path)
        store = _FakeStore()
        settled: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        settled.set_result(store)
        mgr._creating[_NAME] = settled  # type: ignore[assignment]

        task = await self._call_with_a_cancellation_queued(lambda: mgr.get_store(_NAME))

        assert not task.cancelled()
        assert task.result() is store
        assert caplog.records == []

    @pytest.mark.parametrize("method", ["get_store", "delete_service"])
    async def test_a_private_base_exception_propagates_and_the_queued_cancel_changes_nothing(
        self, method: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        mgr = EngravaManager(data_dir=tmp_path)
        stop = _PrivateStop("settled from outside")
        settled: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        settled.set_exception(stop)
        mgr._creating[_NAME] = settled  # type: ignore[assignment]

        task = await self._call_with_a_cancellation_queued(lambda: getattr(mgr, method)(_NAME))

        assert not task.cancelled()
        assert task.exception() is stop
        assert caplog.records == []


class TestASharedFutureCancelledDirectly:
    """Nothing in engrava cancels a creation's shared future; if something did, this is the outcome.

    Every outcome here is the stdlib ``shield``'s on 3.11 to 3.13. The shield cancels its outer
    future with no message when the shared future is cancelled, so a surviving waiter gets a
    blank ``CancelledError``; a waiter cancelled after that keeps the blank one; and ``close_all``
    drops a cancellation that comes after, or with, the future's own, and returns.
    """

    @pytest.mark.parametrize("kind", ["get_store", "delete_service"])
    async def test_a_surviving_waiter_gets_a_blank_cancelled_error(
        self, kind: str, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_creates)
        survivor = scene.start(kind)
        await _let_callbacks_run()

        scene.pending.cancel("inner")
        with pytest.raises(asyncio.CancelledError) as raised:
            await _outcome_of(survivor)
        assert type(raised.value) is asyncio.CancelledError
        assert raised.value.args == ()

        scene.held.release.set()
        store = await _outcome_of(scene.creator)
        await _let_callbacks_run()
        (made,) = scene.held.stores
        assert store is made
        assert scene.mgr._stores == {_NAME: made}
        assert scene.mgr._creating == {}
        assert caplog.records == []

    @pytest.mark.parametrize("kind", ["get_store", "delete_service"])
    async def test_a_waiter_arriving_at_an_already_cancelled_future_gets_its_own_message(
        self, kind: str, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A future that is done is read as it is, with its own message: ``("inner",)``."""
        scene = await scene_for(_creates)
        scene.pending.cancel("inner")
        survivor = scene.start(kind)

        with pytest.raises(asyncio.CancelledError) as raised:
            await _outcome_of(survivor)
        assert type(raised.value) is asyncio.CancelledError
        assert raised.value.args == ("inner",)

        scene.held.release.set()
        store = await _outcome_of(scene.creator)
        await _let_callbacks_run()
        (made,) = scene.held.stores
        assert store is made
        assert caplog.records == []

    @pytest.mark.parametrize("kind", ["get_store", "delete_service"])
    async def test_a_waiter_cancelled_after_the_futures_cancellation_gets_a_blank_cancel(
        self, kind: str, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A done callback of the future cancels the waiter after the shield's outer was cancelled.

        The request finds the outer future done and only marks the waiter, which then sees the
        outer future's blank cancellation, not ``"caller"``.
        """
        scene = await scene_for(_creates)
        waiter = scene.start(kind)
        await _let_callbacks_run()

        scene.pending.add_done_callback(lambda _: waiter.cancel("caller"))
        scene.pending.cancel("inner")
        with pytest.raises(asyncio.CancelledError) as raised:
            await _outcome_of(waiter)
        assert type(raised.value) is asyncio.CancelledError
        assert raised.value.args == ()

        scene.held.release.set()
        await _outcome_of(scene.creator)
        await _let_callbacks_run()
        assert caplog.records == []

    async def test_a_close_all_cancelled_in_the_same_turn_returns_after_its_cleanup(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Both cancellations land in the same loop turn; the shield drops the closer's.

        The shield cannot tell the two apart, and ``_wait_out_creation`` ignores a cancel when
        the future is cancelled, so ``close_all`` runs its cleanup and returns.
        """
        scene = await scene_for(_creates)
        cached = _FakeStore()
        scene.mgr._stores["cached"] = cached  # type: ignore[assignment]
        closer = scene.start("close_all")
        await _let_callbacks_run()

        closer.cancel("closer stopped")
        scene.pending.cancel("inner")  # no turn in between: both land in the same loop turn
        assert await _outcome_of(closer) is None
        assert cached.closed == 1, "close_all ran its cleanup before it returned"
        assert "cached" not in scene.mgr._stores

        scene.held.release.set()
        store = await _outcome_of(scene.creator)
        await _let_callbacks_run()
        (made,) = scene.held.stores
        assert store is made
        assert made.closed == 0, "close_all had no creation's store to close"
        assert scene.mgr._stores == {_NAME: made}
        assert caplog.records == []

    async def test_a_close_all_cancelled_on_a_later_turn_returns_after_its_cleanup(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A done callback cancels ``close_all`` after the shield's outer was cancelled.

        The request only marks the closer, which then sees the outer future's blank cancellation
        and drops it, as it does in the same turn.
        """
        scene = await scene_for(_creates)
        cached = _FakeStore()
        scene.mgr._stores["cached"] = cached  # type: ignore[assignment]
        closer = scene.start("close_all")
        await _let_callbacks_run()

        scene.pending.add_done_callback(lambda _: closer.cancel("late closer"))
        scene.pending.cancel("inner")
        assert await _outcome_of(closer) is None
        assert cached.closed == 1, "close_all ran its cleanup before it returned"
        assert "cached" not in scene.mgr._stores

        scene.held.release.set()
        store = await _outcome_of(scene.creator)
        await _let_callbacks_run()
        (made,) = scene.held.stores
        assert store is made
        assert made.closed == 0, "close_all had no creation's store to close"
        assert scene.mgr._stores == {_NAME: made}
        assert caplog.records == []

    async def test_a_close_all_with_a_saved_cancellation_raises_the_first_after_its_cleanup(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An earlier cancellation is saved; the later one, with the future's, is dropped.

        ``close_all`` is cancelled with ``"first"`` and waits on. Then a done callback cancels it
        with ``"last"`` after the future's own cancellation. The shield drops the second, so the
        first is what ``close_all`` raises, after it closed and evicted the cached store.
        """
        scene = await scene_for(_creates)
        cached = _FakeStore()
        scene.mgr._stores["cached"] = cached  # type: ignore[assignment]
        closer = scene.start("close_all")
        await _let_callbacks_run()
        closer.cancel("first")
        await _let_callbacks_run()
        assert not closer.done()

        scene.pending.add_done_callback(lambda _: closer.cancel("last"))
        scene.pending.cancel("inner")
        with pytest.raises(asyncio.CancelledError) as raised:
            await _outcome_of(closer)
        assert raised.value.args == ("first",)
        assert cached.closed == 1, "close_all ran its cleanup before it raised"
        assert "cached" not in scene.mgr._stores

        scene.held.release.set()
        store = await _outcome_of(scene.creator)
        await _let_callbacks_run()
        (made,) = scene.held.stores
        assert store is made
        assert made.closed == 0
        assert caplog.records == []


class _FailsWhileHandling:
    """A creation that fails with an ``OSError`` raised while it handles a ``KeyError``.

    The ``KeyError`` is kept in ``handled``, so a test can name it by identity.
    """

    def __init__(self) -> None:
        self.handled: KeyError | None = None

    def __call__(self, _: _FakeStore) -> _FakeStore:
        try:
            msg = "source"
            self.handled = KeyError(msg)
            raise self.handled
        except KeyError:
            msg = "creation failed"
            raise OSError(msg)  # noqa: B904 -- the context is the point


class TestACreatorsFailureKeepsItsOwnContext:
    """A waiter that reads the failure inside its own handler leaves its ``__context__`` alone.

    The failure reaches the waiter through the shield's wakeup, which does not touch the
    exception. A direct read of the finished future inside the waiter's ``except`` would have
    Python give the creator's exception object the waiter's handled exception as its context.
    ``get_store`` is the exception: it raises that same object to its caller, inside the
    caller's handler, so Python chains it there, as it does for the stdlib ``shield``.
    """

    @pytest.mark.parametrize("kind", ["delete_service", "close_all"])
    async def test_the_creators_exception_keeps_the_context_it_had(
        self, kind: str, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        creation = _FailsWhileHandling()
        scene = await scene_for(creation)
        waiter = scene.start_in_a_handler(kind)
        await _let_callbacks_run()

        scene.held.release.set()
        with pytest.raises(OSError, match="creation failed") as from_creator:
            await _outcome_of(scene.creator)
        if kind == "delete_service":
            with pytest.raises(FileNotFoundError):
                await _outcome_of(waiter)
        else:
            await _outcome_of(waiter)
        await _let_callbacks_run()

        context = from_creator.value.__context__
        assert context is creation.handled, "the creator's own context object was replaced"
        assert type(context) is KeyError
        assert context.args == ("source",)

    async def test_a_surviving_get_store_raises_that_object_and_python_chains_it(
        self, scene_for: _Build, caplog: pytest.LogCaptureFixture
    ) -> None:
        scene = await scene_for(_FailsWhileHandling())
        waiter = scene.start_in_a_handler("get_store")
        await _let_callbacks_run()

        scene.held.release.set()
        with pytest.raises(OSError, match="creation failed") as from_creator:
            await _outcome_of(scene.creator)
        with pytest.raises(OSError, match="creation failed") as from_waiter:
            await _outcome_of(waiter)
        await _let_callbacks_run()

        assert from_waiter.value is from_creator.value
        context = from_creator.value.__context__
        assert type(context) is ValueError
        assert context.args == ("cleanup caller",)
