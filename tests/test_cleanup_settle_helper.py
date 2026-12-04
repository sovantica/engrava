"""The settle helper a write unit runs its boundary and unwind statements through.

aiosqlite runs a statement on a worker thread, from a FIFO queue. A task cancelled while its
statement is still queued stops waiting at once, but the statement still runs later, so a unit
that decides how to unwind from what it saw at the moment of the cancellation is wrong about
the connection. ``_Recovery.settle`` runs the statement as a task of its own and reports what
that statement did apart from the caller's cancellation, which it never raises.

Every test drives the ordering with an explicit gate that the test releases, never with a
sleep chosen to be long enough. The only waits on the clock are the deadline's own, and those
use a few hundredths of a second.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from engrava.infrastructure.sqlite.core._cleanup import _Recovery, _Settled, _StatementState
from tests._cancel_unit_support import finished, waited

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

#: A bound on every wait in this module, so a broken helper fails instead of hanging.
_GUARD_SECONDS = 5.0


class _Gate:
    """A statement that finishes only when the test says so."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.ended = asyncio.Event()
        self._open = asyncio.Event()
        self.finished = False
        self.runs = 0

    async def statement(self) -> str:
        self.runs += 1
        self.entered.set()
        await waited(self._open)
        self.finished = True
        self.ended.set()
        return "done"

    def release(self) -> None:
        self._open.set()


async def _settle_in_task(
    recovery: _Recovery, step: Callable[[], Awaitable[object]]
) -> asyncio.Task[_Settled]:
    """Start ``recovery.settle(step)`` as the task a test cancels, once it is waiting."""
    caller = asyncio.ensure_future(recovery.settle(step))
    await asyncio.sleep(0)
    return caller


class TestOutcomes:
    """What the statement did, as a value."""

    async def test_a_completed_statement_returns_its_value(self) -> None:
        async def statement() -> str:
            return "value"

        settled = await _Recovery(1.0).settle(statement)

        assert settled.state is _StatementState.COMPLETED
        assert settled.completed
        assert not settled.failed
        assert not settled.unfinished
        assert settled.value == "value"
        assert settled.failure is None
        assert settled.cancellation is None

    async def test_a_failed_statement_returns_its_exception_without_raising_it(self) -> None:
        error = RuntimeError("boom")

        async def statement() -> None:
            raise error

        settled = await _Recovery(1.0).settle(statement)

        assert settled.state is _StatementState.FAILED
        assert settled.failed
        assert settled.failure is error
        assert settled.value is None
        assert settled.cancellation is None

    @pytest.mark.parametrize(
        "error",
        [KeyboardInterrupt(), SystemExit(2), asyncio.CancelledError("its own")],
        ids=["keyboard-interrupt", "system-exit", "cancelled-error-of-its-own"],
    )
    async def test_a_statement_raising_a_base_exception_is_a_failure_not_a_propagation(
        self, error: BaseException
    ) -> None:
        async def statement() -> None:
            raise error

        settled = await _Recovery(1.0).settle(statement)

        assert settled.failed
        assert settled.failure is error
        # A CancelledError the statement raised is the statement's, not the caller's.
        assert settled.cancellation is None

    async def test_a_failure_raised_by_calling_the_step_is_a_failure_too(self) -> None:
        error = RuntimeError("raised before anything was scheduled")

        def step() -> Awaitable[object]:
            raise error

        settled = await _Recovery(1.0).settle(step)

        assert settled.failed
        assert settled.failure is error

    async def test_an_unfinished_statement_is_reported_at_the_deadline_and_left_running(
        self,
    ) -> None:
        gate = _Gate()
        recovery = _Recovery(0.05)
        recovery.observe()

        settled = await finished(asyncio.ensure_future(recovery.settle(gate.statement)))

        assert settled.state is _StatementState.UNFINISHED
        assert settled.unfinished
        assert settled.value is None
        assert settled.failure is None
        assert gate.finished is False
        # Nothing cancelled it: it finishes once the worker answers.
        gate.release()
        async with asyncio.timeout(_GUARD_SECONDS):
            await waited(gate.ended)

    async def test_a_deadline_that_has_passed_starts_nothing(self) -> None:
        loop = asyncio.get_running_loop()
        shift = 0.0
        recovery = _Recovery(1.0, clock=lambda: loop.time() + shift)
        recovery.observe()
        shift = 2.0
        gate = _Gate()

        settled = await finished(asyncio.ensure_future(recovery.settle(gate.statement)))

        assert settled.unfinished
        assert gate.runs == 0


class TestTheCallersCancellation:
    """Cancelling the caller never cancels the statement, and never raises out of the helper."""

    async def test_a_cancellation_is_returned_after_the_statement_finishes(self) -> None:
        gate = _Gate()
        recovery = _Recovery(_GUARD_SECONDS)
        caller = await _settle_in_task(recovery, gate.statement)
        await waited(gate.entered)

        caller.cancel()
        await asyncio.sleep(0)
        assert not caller.done(), "the helper stopped waiting for a statement still unfinished"
        assert gate.finished is False
        gate.release()
        settled = await finished(caller)

        assert settled.completed
        assert settled.value == "done"
        assert isinstance(settled.cancellation, asyncio.CancelledError)
        assert recovery.cancellation is settled.cancellation
        assert gate.finished is True

    async def test_repeated_cancellations_neither_abandon_the_wait_nor_end_it_early(self) -> None:
        gate = _Gate()
        recovery = _Recovery(_GUARD_SECONDS)
        caller = await _settle_in_task(recovery, gate.statement)
        await waited(gate.entered)

        for _ in range(3):
            caller.cancel()
            await asyncio.sleep(0)
            assert not caller.done()
        gate.release()
        settled = await finished(caller)

        assert settled.completed
        assert isinstance(settled.cancellation, asyncio.CancelledError)
        assert gate.runs == 1

    async def test_the_first_cancellation_starts_the_deadline(self) -> None:
        gate = _Gate()
        recovery = _Recovery(0.05)
        assert recovery.remaining() is None
        caller = await _settle_in_task(recovery, gate.statement)
        await waited(gate.entered)
        assert recovery.remaining() is None, "the deadline started before any cancellation"

        caller.cancel()
        settled = await finished(caller)

        assert settled.unfinished
        assert isinstance(settled.cancellation, asyncio.CancelledError)
        assert recovery.remaining() == 0.0
        gate.release()
        async with asyncio.timeout(_GUARD_SECONDS):
            await waited(gate.ended)

    async def test_a_statement_with_no_deadline_started_waits_as_long_as_it_takes(self) -> None:
        gate = _Gate()
        recovery = _Recovery(0.01)
        caller = await _settle_in_task(recovery, gate.statement)
        await waited(gate.entered)
        for _ in range(20):
            await asyncio.sleep(0)
        assert not caller.done(), "an unbounded wait ended without a cancellation or a failure"

        gate.release()
        settled = await finished(caller)

        assert settled.completed
        assert settled.cancellation is None

    async def test_a_cancellation_that_lands_just_after_the_statement_finishes_is_still_the_callers(
        self,
    ) -> None:
        caller_task: asyncio.Task[_Settled] | None = None

        async def statement() -> str:
            assert caller_task is not None
            caller_task.cancel()
            return "finished first"

        recovery = _Recovery(_GUARD_SECONDS)
        caller_task = asyncio.ensure_future(recovery.settle(statement))
        settled = await finished(caller_task)

        assert settled.completed
        assert settled.value == "finished first"
        assert isinstance(settled.cancellation, asyncio.CancelledError)

    async def test_a_cancelled_error_of_the_statements_own_is_told_from_the_callers(self) -> None:
        caller_task: asyncio.Task[_Settled] | None = None
        own = asyncio.CancelledError("the statement's own")

        async def statement() -> None:
            assert caller_task is not None
            caller_task.cancel()
            raise own

        recovery = _Recovery(_GUARD_SECONDS)
        caller_task = asyncio.ensure_future(recovery.settle(statement))
        settled = await finished(caller_task)

        assert settled.failure is own
        assert isinstance(settled.cancellation, asyncio.CancelledError)
        assert settled.cancellation is not own

    async def test_a_cancel_count_already_above_zero_is_not_read_as_a_cancellation(self) -> None:
        async def statement() -> None:
            raise asyncio.CancelledError

        settled = await finished(asyncio.ensure_future(_Recovery(1.0).settle(statement)))

        assert settled.failed
        assert settled.cancellation is None

    async def test_a_statement_task_cancelled_before_it_ran_is_a_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = asyncio.ensure_future

        def cancelled_first(awaitable: Awaitable[object]) -> asyncio.Future[object]:
            task = real(awaitable)
            task.cancel()
            return task

        ran = False

        async def statement() -> None:
            nonlocal ran
            ran = True

        monkeypatch.setattr(asyncio, "ensure_future", cancelled_first)
        try:
            settled = await _Recovery(1.0).settle(statement)
        finally:
            monkeypatch.undo()

        assert settled.failed
        assert isinstance(settled.failure, asyncio.CancelledError)
        assert settled.cancellation is None
        assert ran is False


class TestTheDeadline:
    """One bound for the whole of a unit's recovery."""

    def test_the_deadline_starts_once_and_a_repeat_does_not_renew_it(self) -> None:
        now = 0.0
        recovery = _Recovery(1.0, clock=lambda: now)
        assert recovery.remaining() is None

        recovery.observe()
        assert recovery.remaining() == pytest.approx(1.0)
        now = 0.6
        recovery.observe()

        assert recovery.remaining() == pytest.approx(0.4)

    def test_the_time_left_never_goes_below_zero(self) -> None:
        now = 0.0
        recovery = _Recovery(1.0, clock=lambda: now)
        recovery.observe()
        now = 7.0

        assert recovery.remaining() == 0.0

    def test_a_recovery_with_no_bound_never_runs_out(self) -> None:
        recovery = _Recovery(None)

        recovery.observe()

        assert recovery.remaining() is None

    async def test_every_statement_of_a_unit_settles_against_the_same_deadline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loop = asyncio.get_running_loop()
        shift = 0.0
        recovery = _Recovery(1.0, clock=lambda: loop.time() + shift)
        first = _Gate()
        first.release()
        recovery.observe()
        waits: list[float | None] = []
        real_wait = asyncio.wait

        async def recording_wait(
            tasks: set[asyncio.Task[tuple[object, BaseException | None]]],
            *,
            timeout: float | None = None,  # noqa: ASYNC109 -- mirrors asyncio.wait
        ) -> object:
            waits.append(timeout)
            return await real_wait(tasks, timeout=timeout)

        monkeypatch.setattr(asyncio, "wait", recording_wait)

        settled = await recovery.settle(first.statement)
        assert settled.completed
        # The first statement used up 0.9 of the second the unit was allowed.
        shift = 0.9
        waits.clear()
        second = _Gate()
        # The deadline has started, so this wait is bounded; `finished` is not used here
        # because it waits with the very `asyncio.wait` this test records.
        result = await recovery.settle(second.statement)

        assert result.unfinished
        # The second waits for what is left of the one deadline, not for one of its own.
        assert waits
        assert all(0.0 < wait <= 0.1 for wait in waits if wait is not None)
        second.release()
