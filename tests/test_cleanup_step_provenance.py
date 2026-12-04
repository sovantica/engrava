"""The cleanup helper tells a step's own cancellation from the caller's by where it came from.

``_run_cleanup_step_quietly`` runs one cleanup step and logs a failure instead of raising it. A
``CancelledError`` that the *step* raises is that step's failure: it is logged and the helper
returns ``None``, so a caller that runs several steps in sequence still runs the rest. A
``CancelledError`` delivered to the *caller's* await is the caller's cancellation: the helper keeps
waiting through every further request until the step has finished, then returns it.

The two cannot be told apart by ``current_task().cancelling()``. It counts the ``cancel()``
requests minus the ``uncancel()`` calls, so inside ``asyncio.timeout()`` or a ``TaskGroup`` it is
already above zero when a step raises a ``CancelledError`` of its own. Several cases here run
exactly there, with that count above zero, to pin it.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from engrava.infrastructure.sqlite.core._cleanup import _run_cleanup_step_quietly
from tests._cancel_unit_support import finished, waited

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

#: A bound on every wait, so a broken helper fails a test instead of hanging it.
_GUARD_SECONDS = 5.0


class _Steps:
    """Two cleanup steps run in sequence, as a caller with a rollback and a pragma restore does."""

    def __init__(self, first: Callable[[], Awaitable[object]]) -> None:
        self._first = first
        self.logged: list[BaseException] = []
        self.second_ran = False

    async def second(self) -> None:
        self.second_ran = True

    async def run(self) -> tuple[asyncio.CancelledError | None, asyncio.CancelledError | None]:
        """Run both steps; return what each returned."""
        first = await _run_cleanup_step_quietly(
            self._first, "the first step", log_failure=self.logged.append
        )
        second = await _run_cleanup_step_quietly(
            self.second, "the second step", log_failure=self.logged.append
        )
        return first, second


_OWN = "raised by the step itself"


async def _raises_its_own_cancellation() -> None:
    raise asyncio.CancelledError(_OWN)


class TestAStepsOwnCancellation:
    """A ``CancelledError`` raised by the step is the step's failure."""

    async def test_it_is_logged_and_the_next_step_runs(self) -> None:
        steps = _Steps(_raises_its_own_cancellation)

        first, second = await steps.run()

        assert steps.second_ran
        assert first is None
        assert second is None
        assert [str(error) for error in steps.logged] == [_OWN]

    async def test_it_is_logged_inside_an_expired_timeout_with_the_cancel_count_above_zero(
        self,
    ) -> None:
        loop = asyncio.get_running_loop()
        steps = _Steps(_raises_its_own_cancellation)
        counts: list[int] = []

        async with asyncio.timeout(_GUARD_SECONDS) as scope:
            # Expire the timeout now rather than after a wait: it cancels the task at its next
            # suspension point, and the cleanup below runs inside the scope.
            scope.reschedule(loop.time())
            try:
                await asyncio.sleep(_GUARD_SECONDS)
            except asyncio.CancelledError:
                task = asyncio.current_task()
                assert task is not None
                counts.append(task.cancelling())
                first, second = await steps.run()

        assert counts == [1], "the premise: the task's cancel count is already above zero"
        assert steps.second_ran
        assert first is None
        assert second is None
        assert len(steps.logged) == 1

    async def test_it_is_logged_in_a_parent_whose_group_child_failed_with_the_count_above_zero(
        self,
    ) -> None:
        steps = _Steps(_raises_its_own_cancellation)
        counts: list[int] = []
        results: list[tuple[object, object]] = []

        async def child() -> None:
            msg = "the child failed"
            raise ValueError(msg)

        async def parent() -> None:
            try:
                async with asyncio.TaskGroup() as group:
                    group.create_task(child())
                    try:
                        await asyncio.sleep(_GUARD_SECONDS)
                    except asyncio.CancelledError:
                        # The group cancelled this task because the child failed, and the
                        # parent's cleanup runs inside the group, before it exits.
                        task = asyncio.current_task()
                        assert task is not None
                        counts.append(task.cancelling())
                        results.append(await steps.run())
                        raise
            except* ValueError:
                pass

        await finished(asyncio.ensure_future(parent()))

        assert counts == [1], "the premise: the task's cancel count is already above zero"
        assert steps.second_ran
        assert results == [(None, None)]
        assert len(steps.logged) == 1


class TestTheCallersCancellation:
    """A ``CancelledError`` delivered to the caller's await is returned, after the step."""

    @pytest.mark.parametrize("requests", [1, 2], ids=["one-request", "two-requests"])
    async def test_it_waits_for_the_step_and_is_returned_after_it(self, requests: int) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        ran_to_the_end: list[bool] = []

        async def step() -> None:
            entered.set()
            await waited(release)
            ran_to_the_end.append(True)

        task = asyncio.ensure_future(_run_cleanup_step_quietly(step, "a held step"))
        async with asyncio.timeout(_GUARD_SECONDS):
            await waited(entered)
            for _ in range(requests):
                task.cancel()
                await asyncio.sleep(0)
            assert not task.done(), "the helper stopped waiting for a step still in flight"
            release.set()
        returned = await finished(task)

        assert ran_to_the_end == [True]
        assert isinstance(returned, asyncio.CancelledError)

    @pytest.mark.parametrize("step_outcome", ["returns", "raises its own cancellation"])
    async def test_a_cancellation_scheduled_just_as_the_step_finishes_is_still_the_callers(
        self, step_outcome: str
    ) -> None:
        logged: list[BaseException] = []
        parent: asyncio.Task[asyncio.CancelledError | None] | None = None

        async def step() -> None:
            assert parent is not None
            parent.cancel()
            if step_outcome != "returns":
                raise asyncio.CancelledError(_OWN)

        parent = asyncio.ensure_future(
            _run_cleanup_step_quietly(step, "a racing step", log_failure=logged.append)
        )
        returned = await finished(parent)

        assert isinstance(returned, asyncio.CancelledError)
        assert [str(error) for error in logged] == ([] if step_outcome == "returns" else [_OWN])

    async def test_the_callers_cancellation_and_the_steps_own_arrive_together(self) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        logged: list[BaseException] = []
        own = asyncio.CancelledError(_OWN)

        async def step() -> None:
            entered.set()
            await waited(release)
            raise own

        task = asyncio.ensure_future(
            _run_cleanup_step_quietly(step, "a held step", log_failure=logged.append)
        )
        async with asyncio.timeout(_GUARD_SECONDS):
            await waited(entered)
            task.cancel("the caller's")
            await asyncio.sleep(0)
            release.set()
        returned = await finished(task)

        assert logged == [own]
        assert isinstance(returned, asyncio.CancelledError)
        assert returned is not own
        assert returned.args == ("the caller's",)

    async def test_a_cancellation_requested_while_the_failure_is_logged_is_returned_too(
        self,
    ) -> None:
        parent: asyncio.Task[asyncio.CancelledError | None] | None = None
        failure = RuntimeError("an ordinary failure")

        async def step() -> None:
            raise failure

        def log_and_cancel(error: BaseException) -> None:
            assert parent is not None
            assert error is failure
            parent.cancel()

        parent = asyncio.ensure_future(
            _run_cleanup_step_quietly(step, "a failing step", log_failure=log_and_cancel)
        )
        returned = await finished(parent)

        assert isinstance(returned, asyncio.CancelledError)


class TestAnInterruptPropagates:
    """A ``KeyboardInterrupt`` or ``SystemExit`` from the step is not a failure to log."""

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    async def test_it_reaches_the_caller_unlogged(self, interrupt: type[BaseException]) -> None:
        logged: list[BaseException] = []
        raised = interrupt()

        async def step() -> None:
            raise raised

        with pytest.raises(interrupt) as caught:
            await _run_cleanup_step_quietly(step, "an interrupted step", log_failure=logged.append)

        assert caught.value is raised
        assert logged == []

    async def test_an_ordinary_failure_is_still_logged_and_swallowed(self) -> None:
        logged: list[BaseException] = []
        failure = OSError("disk")

        async def step() -> None:
            raise failure

        assert (
            await _run_cleanup_step_quietly(step, "a failing step", log_failure=logged.append)
            is None
        )
        assert logged == [failure]
