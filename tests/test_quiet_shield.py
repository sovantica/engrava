"""``_quiet_shield`` does what ``asyncio.shield`` does on Python 3.11 to 3.13, and logs nothing.

Each scenario waits on an inner future or task through a shield, with one of five inner
outcomes and one of four moments at which the waiter is cancelled, with the waiter inside an
``except`` block or not. The waiter's outcome (the exception object, its type, arguments and
``__context__``), the inner's state and whether its exception is marked retrieved are recorded.
An exception and its ``__context__`` are named by identity as well as by class and arguments:
the inner's failure, the error the caller was handling, the context the inner's failure already
had, or some other object. The inner's result is named the same way: a value that equals its
copies, so that only its identity tells the original from a copy.

On 3.11 to 3.13 and from 3.14.9 the record is compared with the one the stdlib ``shield``
gives for the same scenario; 3.14.0 to 3.14.8 are left out, as their ``shield`` logs. From 3.14
the stdlib leaves the inner's exception unmarked when the waiter's cancellation comes in the same
turn as the failure, and the helper does not: those eight scenarios are listed by name, and the
record differs in that one field. On every version the record is also compared with the values
written out in :func:`_expected`, which are what the stdlib ``shield`` gives on 3.11 to 3.13
(3.14.0 to 3.14.8 differ in the stdlib logging an inner's later failure, after the waiter was
cancelled, and also marking it retrieved, where the helper logs nothing and leaves it unretrieved
for its owner; all of 3.14 also differs by leaving an exception unmarked in that race). Every
scenario also checks that nothing was logged by ``asyncio``.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeAlias

import pytest

from engrava.infrastructure._quiet_shield import _quiet_shield

_Shield: TypeAlias = Callable[[Awaitable[Any]], Awaitable[Any]]
_Summary: TypeAlias = dict[str, Any]

_OUTCOMES = ["result", "exception", "own-cancel", "private-base", "already-done"]
_TIMINGS = [
    "none",
    "cancelled-while-pending",
    "cancelled-after-wakeup",
    "cancelled-in-the-same-turn",
]
#: A done inner leaves no moment to cancel the waiter before it reads it, except a cancel queued
#: for the next turn, which the inner's wakeup does not come into.
_SCENARIOS = [
    (outcome, timing)
    for outcome in _OUTCOMES
    for timing in _TIMINGS
    if outcome != "already-done" or timing in {"none", "cancelled-after-wakeup"}
]
_KINDS = ["future", "task"]
#: The scenarios in which the stdlib ``shield`` of Python 3.14 leaves the inner's exception
#: unmarked, and the helper marks it: the failure and the waiter's cancellation in one turn.
#: Each is ``(outcome, timing, kind, in_handler)``. A ninth difference is not among them, and
#: fails the comparison.
_UNMARKED_BY_THE_STDLIB = {
    ("exception", "cancelled-in-the-same-turn", "future", False),
    ("exception", "cancelled-in-the-same-turn", "future", True),
    ("exception", "cancelled-in-the-same-turn", "task", False),
    ("exception", "cancelled-in-the-same-turn", "task", True),
    ("private-base", "cancelled-in-the-same-turn", "future", False),
    ("private-base", "cancelled-in-the-same-turn", "future", True),
    ("private-base", "cancelled-in-the-same-turn", "task", False),
    ("private-base", "cancelled-in-the-same-turn", "task", True),
}
#: From 3.14 the awaited-by set exists; a missing export fails the tests that expect it.
_FROM_3_14 = sys.version_info >= (3, 14)
_PYTHON = sys.version_info[:3]


class _PrivateStop(BaseException):
    """A private ``BaseException`` subclass, outside ``Exception`` and ``CancelledError``."""


@dataclass(frozen=True)
class _Result:
    """A result that equals every copy of itself, so that a copy is told apart by identity."""

    text: str


def _context_of(
    error: BaseException, who: Callable[[BaseException], str]
) -> tuple[str, tuple[object, ...], str] | None:
    """Describe ``error.__context__``: its class, its arguments and which object it is."""
    context = error.__context__
    return None if context is None else (type(context).__name__, context.args, who(context))


def _inner_with(
    kind: str,
    ends_as: str,
    failure: BaseException,
    stop: BaseException,
    stopped: asyncio.CancelledError,
    *,
    result: _Result,
) -> tuple[asyncio.Future[_Result], Callable[[], object]]:
    """Make the inner future or task, and the call that lets it end as *ends_as*.

    A task ending as ``own-cancel`` raises *stopped* itself; a future is cancelled with a message.
    """
    if kind == "future":
        future: asyncio.Future[_Result] = asyncio.get_running_loop().create_future()

        def settle() -> None:
            if ends_as == "result":
                future.set_result(result)
            elif ends_as == "exception":
                future.set_exception(failure)
            elif ends_as == "own-cancel":
                future.cancel("inner stopped")
            else:
                future.set_exception(stop)

        return future, settle

    gate = asyncio.Event()

    async def body() -> _Result:
        await gate.wait()
        if ends_as == "result":
            return result
        if ends_as == "exception":
            raise failure
        if ends_as == "own-cancel":
            raise stopped
        raise stop

    return asyncio.ensure_future(body()), gate.set


def _awaited_by(future: asyncio.Future[Any]) -> set[Any]:
    """The futures and tasks listed as awaiting *future*, as a set (empty before 3.14)."""
    return set(getattr(future, "_asyncio_awaited_by", None) or ())


async def _turns(count: int) -> None:
    """Scheduler yields only: nothing here waits on the clock."""
    for _ in range(count):
        await asyncio.sleep(0)


async def _drive(
    task: asyncio.Future[_Result],
    inner: asyncio.Future[_Result],
    settle: Callable[[], object],
    timing: str,
) -> None:
    """Let the inner end, and cancel the waiter at the moment *timing* names."""
    await _turns(5)  # the waiter parks on the shield
    if timing == "none":
        settle()
    elif timing == "cancelled-while-pending":
        task.cancel("waiter")
        await _turns(5)
        settle()
    elif timing == "cancelled-in-the-same-turn":
        settle()
        task.cancel("racing")
    else:
        inner.add_done_callback(lambda _: task.cancel("late"))
        settle()


async def _record(
    shield: _Shield, kind: str, outcome: str, timing: str, *, in_handler: bool
) -> _Summary:
    """Run one scenario through *shield* and describe what the waiter and the inner saw."""
    failure = OSError("inner failed")
    stop = _PrivateStop("private")
    stopped = asyncio.CancelledError("inner stopped")
    # The inner's failures were raised while another error was being handled, and keep it.
    earlier = KeyError("earlier")
    failure.__context__ = earlier
    stop.__context__ = earlier
    caller_error = ValueError("handled")
    result = _Result("value")
    inner, settle = _inner_with(
        kind,
        "exception" if outcome == "already-done" else outcome,
        failure,
        stop,
        stopped,
        result=result,
    )
    if outcome == "already-done":
        settle()
        if kind == "task":
            await asyncio.wait({inner})

    async def waiter() -> _Result:
        if not in_handler:
            return await shield(inner)  # type: ignore[no-any-return]
        try:
            raise caller_error  # handled at once, to wait inside a handler
        except ValueError:
            return await shield(inner)  # type: ignore[no-any-return]

    task = asyncio.ensure_future(waiter())
    if outcome != "already-done":
        await _drive(task, inner, settle, timing)
    elif timing != "none":
        asyncio.get_running_loop().call_soon(task.cancel, "queued")
    await _turns(10)
    gc.collect()
    await asyncio.wait({task}, timeout=5)

    def who(error: object) -> str:
        known = {
            id(result): "inner result",
            id(failure): "inner failure",
            id(stop): "private stop",
            id(stopped): "inner stop",
            id(caller_error): "caller's error",
            id(earlier): "inner's own context",
        }
        return known.get(id(error), "other")

    try:
        seen: tuple[Any, ...] = ("returned", who(task.result()))
    except BaseException as error:  # noqa: BLE001 -- the waiter's outcome is the data
        seen = ("raised", type(error), error.args, _context_of(error, who), who(error))
    summary: _Summary = {
        "waiter": seen,
        "inner_done": inner.done(),
        "inner_cancelled": inner.cancelled(),
        "unretrieved": bool(inner._log_traceback),  # type: ignore[attr-defined]
    }
    # What the inner still delivers to a reader after the waiter has gone. Reading it also leaves
    # nothing for asyncio to report when the inner is collected.
    summary["inner_delivers"] = _observe(inner, who)
    return summary


def _observe(inner: asyncio.Future[_Result], who: Callable[[Any], str]) -> tuple[Any, ...]:
    """Read the inner's outcome: its class, arguments, context and which objects they are."""
    if not inner.done():
        return ("pending",)
    if inner.cancelled():
        try:
            inner.result()
        except asyncio.CancelledError as error:
            return ("cancelled", type(error), error.args, _context_of(error, who), who(error))
    error = inner.exception()
    if error is None:
        return ("result", who(inner.result()))
    return ("exception", type(error), error.args, _context_of(error, who), who(error))


#: The args of the cancellation a waiter sees when it was cancelled at each moment.
_CANCEL_ARGS = {
    "cancelled-while-pending": ("waiter",),
    "cancelled-in-the-same-turn": ("racing",),
}


#: The error the caller was handling, as ``_context_of`` describes it.
_CALLERS_ERROR = ("ValueError", ("handled",), "caller's error")
#: What an inner failure carries from the start, and keeps unless a handler's error replaces it.
_INNERS_OWN_CONTEXT = ("KeyError", ("earlier",), "inner's own context")
_Context: TypeAlias = tuple[str, tuple[object, ...], str] | None


def _expected_waiter(outcome: str, timing: str, handled: _Context) -> tuple[Any, ...]:
    """What the waiter sees, as the stdlib ``shield`` gives it on 3.11 to 3.13.

    Inside a handler, whatever is thrown into the waiter gets the caller's error as its context,
    replacing one it had. Outside one, an inner failure keeps its own context and a cancellation
    has none.
    """
    cancel = asyncio.CancelledError

    def raised(
        error_class: type[BaseException], args: tuple[object, ...], who: str = "other"
    ) -> tuple[Any, ...]:
        own = _INNERS_OWN_CONTEXT if who in {"inner failure", "private stop"} else None
        return ("raised", error_class, args, handled or own, who)

    if outcome == "already-done":
        return raised(OSError, ("inner failed",), "inner failure")
    if timing in _CANCEL_ARGS:
        return raised(cancel, _CANCEL_ARGS[timing])
    if timing == "cancelled-after-wakeup":
        return raised(cancel, () if outcome == "own-cancel" else ("late",))
    # No cancellation of the waiter: it sees the inner's outcome.
    by_outcome: dict[str, tuple[Any, ...]] = {
        "result": ("returned", "inner result"),
        "exception": raised(OSError, ("inner failed",), "inner failure"),
        "own-cancel": raised(cancel, ()),
        "private-base": raised(_PrivateStop, ("private",), "private stop"),
    }
    return by_outcome[outcome]


def _expected_inner(
    outcome: str,
    kind: str,
    waiter: tuple[Any, ...],
    handled: _Context,
) -> tuple[Any, ...]:
    """What the inner delivers to a reader after the waiter has gone.

    It carries the caller's error as its context only when the waiter was handed that very object
    inside a handler; otherwise it keeps the context it had. A task's own cancellation is its own
    object, with none.
    """
    handed_over = waiter[0] == "raised" and waiter[4] != "other"
    context = handled if handed_over and handled else _INNERS_OWN_CONTEXT
    if outcome == "result":
        return ("result", "inner result")
    if outcome == "own-cancel":
        return (
            "cancelled",
            asyncio.CancelledError,
            ("inner stopped",),
            None,
            "inner stop" if kind == "task" else "other",
        )
    if outcome == "private-base":
        return ("exception", _PrivateStop, ("private",), context, "private stop")
    return ("exception", OSError, ("inner failed",), context, "inner failure")


def _expected(outcome: str, timing: str, kind: str, *, in_handler: bool) -> _Summary:
    """What the stdlib ``shield`` gives on 3.11 to 3.13, written out."""
    handled = _CALLERS_ERROR if in_handler else None
    waiter = _expected_waiter(outcome, timing, handled)
    return {
        "waiter": waiter,
        "inner_done": True,
        "inner_cancelled": outcome == "own-cancel",
        # The inner's exception is nobody's to retrieve only when the waiter left before the
        # inner ended, because the shield's callback was already taken off the inner.
        "unretrieved": timing == "cancelled-while-pending"
        and outcome in {"exception", "private-base"},
        "inner_delivers": _expected_inner(outcome, kind, waiter, handled),
    }


def _asyncio_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == "asyncio"]


@pytest.fixture(autouse=True)
def _capture_asyncio(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="asyncio")


class TestTheHelperGivesTheWaiterWhatTheShieldGives:
    @pytest.mark.parametrize("in_handler", [False, True], ids=["plain", "in-handler"])
    @pytest.mark.parametrize("kind", _KINDS)
    @pytest.mark.parametrize(("outcome", "timing"), _SCENARIOS)
    async def test_the_outcome_is_the_one_written_out(
        self,
        outcome: str,
        timing: str,
        kind: str,
        in_handler: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        summary = await _record(_quiet_shield, kind, outcome, timing, in_handler=in_handler)

        assert summary == _expected(outcome, timing, kind, in_handler=in_handler)
        assert _asyncio_records(caplog) == []

    @pytest.mark.skipif(
        (3, 14, 0) <= _PYTHON < (3, 14, 9),
        reason="the shield of 3.14.0 to 3.14.8 logs a later failure, on purpose",
    )
    @pytest.mark.parametrize("in_handler", [False, True], ids=["plain", "in-handler"])
    @pytest.mark.parametrize("kind", _KINDS)
    @pytest.mark.parametrize(("outcome", "timing"), _SCENARIOS)
    async def test_the_outcome_is_asyncio_shields(
        self,
        outcome: str,
        timing: str,
        kind: str,
        in_handler: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        ours = await _record(_quiet_shield, kind, outcome, timing, in_handler=in_handler)
        stdlib = await _record(asyncio.shield, kind, outcome, timing, in_handler=in_handler)

        if _PYTHON >= (3, 14) and (outcome, timing, kind, in_handler) in _UNMARKED_BY_THE_STDLIB:
            # The stdlib's copying callback sees a cancelled waiter and returns without reading
            # the failure; the helper marks it retrieved, as 3.11 to 3.13 do.
            assert ours["unretrieved"] is False
            assert stdlib["unretrieved"] is True
            assert {k: v for k, v in ours.items() if k != "unretrieved"} == {
                k: v for k, v in stdlib.items() if k != "unretrieved"
            }
        else:
            assert ours == stdlib
        assert _asyncio_records(caplog) == []


class TestTheShieldsParts:
    async def test_a_done_awaitable_is_returned_as_it_is(self) -> None:
        done: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        done.set_result(1)

        assert _quiet_shield(done) is done

    async def test_the_inners_callback_is_taken_off_when_the_outer_ends_first(self) -> None:
        """The outer's done callback removes the callback that copies the inner's outcome."""
        inner: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        before = len(inner._callbacks or [])  # type: ignore[attr-defined]
        outer = _quiet_shield(inner)
        during = len(inner._callbacks)  # type: ignore[attr-defined]

        outer.cancel()
        await asyncio.sleep(0)  # the outer's done callbacks run on the next turn
        after = len(inner._callbacks or [])  # type: ignore[attr-defined]

        assert during == before + 1
        assert after == before

    @pytest.mark.parametrize("order", ["inner-first", "outer-first"])
    async def test_the_inners_exception_is_marked_retrieved_when_the_outer_is_cancelled_in_one_turn(
        self, order: str
    ) -> None:
        """The inner fails and the outer is cancelled in one turn, in either order.

        With the outer cancelled first, its callback finds the inner already done and leaves its
        callback alone; the copying callback sees a cancelled outer. With the inner failing
        first, the copying callback is still queued when the outer's cancellation lands. Either
        way the callback only marks the inner's exception retrieved, so asyncio never reports
        it as unretrieved when the inner is collected, and on 3.14 the entry in the inner's
        awaited-by set is gone once the callbacks have run.
        """
        inner: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        outer = _quiet_shield(inner)
        if _FROM_3_14:
            (listed,) = _awaited_by(inner)
            assert listed is outer

        if order == "inner-first":
            inner.set_exception(OSError("inner failed"))
            outer.cancel()  # before the callback that copies the outcome has run
        else:
            outer.cancel()
            inner.set_exception(OSError("inner failed"))
        await _turns(3)

        assert not inner._log_traceback  # type: ignore[attr-defined]
        assert _awaited_by(inner) == set()

    @pytest.mark.skipif(not _FROM_3_14, reason="the awaited-by set exists from Python 3.14")
    async def test_the_outer_is_listed_as_awaiting_the_inner_and_the_task_as_awaiting_the_outer(
        self,
    ) -> None:
        """The call graph reads inner <- outer <- the waiting task, while the wait lasts."""
        inner: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        made: list[asyncio.Future[int]] = []

        async def waiter() -> int:
            outer = _quiet_shield(inner)
            made.append(outer)
            return await outer

        task = asyncio.ensure_future(waiter())
        await _turns(3)
        (outer,) = made

        graph = asyncio.capture_call_graph(inner)

        assert graph is not None
        assert graph.future is inner
        (through_outer,) = graph.awaited_by
        assert through_outer.future is outer
        (through_task,) = through_outer.awaited_by
        assert through_task.future is task
        inner.set_result(1)
        assert await task == 1

    @pytest.mark.skipif(not _FROM_3_14, reason="the awaited-by set exists from Python 3.14")
    async def test_a_shield_made_outside_a_task_lists_the_outer_and_the_task_that_awaits_it(
        self,
    ) -> None:
        """From a plain loop callback there is no current task, and the outer is still listed."""
        loop = asyncio.get_running_loop()
        inner: asyncio.Future[int] = loop.create_future()
        made: asyncio.Future[tuple[asyncio.Future[int], set[object]]] = loop.create_future()

        def start() -> None:
            try:
                outer = _quiet_shield(inner)
            except BaseException as error:  # noqa: BLE001 -- handed to the test, not lost
                made.set_exception(error)
                return
            made.set_result((outer, _awaited_by(inner)))

        loop.call_soon(start)
        outer, listed_at_once = await made

        assert asyncio.current_task() is not None
        assert len(listed_at_once) == 1
        assert next(iter(listed_at_once)) is outer

        async def waiter() -> int:
            return await outer

        task = asyncio.ensure_future(waiter())
        await _turns(3)
        graph = asyncio.capture_call_graph(inner)

        assert graph is not None
        assert graph.future is inner
        (through_outer,) = graph.awaited_by
        assert through_outer.future is outer
        (through_task,) = through_outer.awaited_by
        assert through_task.future is task
        inner.set_result(1)
        assert await task == 1

    @pytest.mark.skipif(not _FROM_3_14, reason="the awaited-by set exists from Python 3.14")
    @pytest.mark.parametrize("shield", ["helper", "stdlib"])
    async def test_the_awaited_by_entry_never_outlives_the_wait_when_the_inner_ends_first(
        self, shield: str
    ) -> None:
        """The inner ends, the outer gets its result, and nothing is listed any more."""
        which = _quiet_shield if shield == "helper" else asyncio.shield
        inner: asyncio.Future[int] = asyncio.get_running_loop().create_future()

        async def waiter() -> int:
            return await which(inner)

        task = asyncio.ensure_future(waiter())
        await _turns(3)
        assert _awaited_by(inner) != set()

        inner.set_result(1)

        assert await task == 1
        assert _awaited_by(inner) == set()

    @pytest.mark.skipif(not _FROM_3_14, reason="the awaited-by set exists from Python 3.14")
    @pytest.mark.parametrize("shield", ["helper", "stdlib"])
    async def test_the_awaited_by_entry_goes_when_the_outer_ends_first_as_each_version_does_it(
        self, shield: str
    ) -> None:
        """What the inner's awaited-by set holds while the wait lasts, and when it lets go.

        The helper lists the outer future and drops it once the outer's done callback has run,
        on every 3.14. ``asyncio.shield`` is a version table: 3.14.0 to 3.14.7 list the task that
        called it and keep it until the inner ends; 3.14.8 to 3.14.10 list the task and drop it
        once the outer's done callback has run; 3.14.11 and later list the outer and drop it the
        same way. An edge is still visible right after ``outer.cancel()`` returns, and gone a turn
        later. A future CPython change shows up here as a failure that names the version.
        """
        which = _quiet_shield if shield == "helper" else asyncio.shield
        inner: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        made: list[asyncio.Future[int]] = []

        async def waiter() -> int:
            outer = which(inner)
            made.append(outer)
            return await outer

        task = asyncio.ensure_future(waiter())
        await _turns(3)
        (outer,) = made
        while_waiting = _awaited_by(inner)

        outer.cancel()
        right_after_cancel = _awaited_by(inner)
        await asyncio.sleep(0)
        one_turn_after_cancel = _awaited_by(inner)
        with pytest.raises(asyncio.CancelledError):
            await task
        await _turns(3)
        after_the_waiter_left = _awaited_by(inner)
        assert not inner.done()

        inner.set_result(1)
        await _turns(3)
        after_the_inner_ended = _awaited_by(inner)

        names_the_outer = shield == "helper" or _PYTHON >= (3, 14, 11)
        entry: object = outer if names_the_outer else task
        keeps_the_task_after_leaving = shield == "stdlib" and _PYTHON < (3, 14, 8)
        label = f"{shield} on {sys.version.split()[0]}"
        assert while_waiting == {entry}, label
        assert right_after_cancel == {entry}, label
        # The outer's done callback has run after one turn: only the stdlib up to 3.14.7 still
        # lists its entry, the helper and later versions have dropped it.
        assert one_turn_after_cancel == ({entry} if keeps_the_task_after_leaving else set()), label
        assert after_the_waiter_left == ({entry} if keeps_the_task_after_leaving else set()), label
        assert after_the_inner_ended == set(), label


class _FutureLikeWithoutGetLoop(asyncio.Future):  # type: ignore[type-arg]
    """A future ``asyncio.ensure_future`` accepts as it is: ``_loop``, but no ``get_loop``."""

    @property
    def get_loop(self) -> Any:  # noqa: ANN401 -- a missing attribute, as far as callers can tell
        message = "get_loop"
        raise AttributeError(message)


class _FutureLikeThatRecordsItsLoopReads(_FutureLikeWithoutGetLoop):
    """The same, and its ``_loop`` records the exception being handled whenever it is read."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(loop=loop)
        self.its_loop = loop
        self.handled_at_each_read: list[BaseException | None] = []

    @property
    def _loop(self) -> asyncio.AbstractEventLoop:  # type: ignore[override]
        self.handled_at_each_read.append(sys.exc_info()[1])
        return self.its_loop


class TestTheInnersLoopIsFoundAsTheShieldFindsIt:
    @pytest.mark.parametrize("ends_as", ["result", "exception"])
    @pytest.mark.parametrize("shield", ["helper", "stdlib"])
    async def test_a_future_like_without_get_loop_is_waited_on_through_its_loop(
        self, shield: str, ends_as: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """It has ``_loop`` and no ``get_loop``: the waiter waits, then gets the outcome."""
        which = _quiet_shield if shield == "helper" else asyncio.shield
        loop = asyncio.get_running_loop()
        inner = _FutureLikeWithoutGetLoop(loop=loop)
        assert asyncio.ensure_future(inner) is inner
        failure = OSError("inner failed")
        result = _Result("value")

        async def waiter() -> object:
            return await which(inner)

        task = asyncio.ensure_future(waiter())
        await _turns(5)
        assert not task.done(), "the waiter must wait for the inner"
        if ends_as == "result":
            inner.set_result(result)
        else:
            inner.set_exception(failure)
        await _turns(5)

        if ends_as == "result":
            assert task.result() is result
        else:
            assert task.exception() is failure
        assert _asyncio_records(caplog) == []

    @pytest.mark.parametrize("kind", ["future", "future-like-without-get-loop"])
    @pytest.mark.parametrize("shield", ["helper", "stdlib"])
    async def test_the_outer_belongs_to_the_inners_loop_not_the_running_one(
        self, shield: str, kind: str
    ) -> None:
        """An inner owned by a second loop gets an outer on that loop, not on the running one.

        The second loop is never run, so the only thing to check is whose loop the outer is on.
        """
        which = _quiet_shield if shield == "helper" else asyncio.shield
        running = asyncio.get_running_loop()
        owner = asyncio.new_event_loop()
        try:
            inner: asyncio.Future[int] = (
                owner.create_future() if kind == "future" else _FutureLikeWithoutGetLoop(loop=owner)
            )
            assert owner is not running
            assert asyncio.ensure_future(inner) is inner

            outer = which(inner)

            assert isinstance(outer, asyncio.Future)
            assert outer is not inner
            assert outer.get_loop() is owner
            assert outer.get_loop() is not running
        finally:
            owner.close()

    @pytest.mark.parametrize("in_handler", [False, True], ids=["plain", "in-handler"])
    @pytest.mark.parametrize("shield", ["helper", "stdlib"])
    async def test_reading_the_loop_leaves_the_callers_exception_state_as_it_is(
        self, shield: str, in_handler: bool
    ) -> None:
        """What the ``_loop`` read runs sees the caller's handled exception, and nothing else.

        Called inside a caller's ``except`` block it sees that exception object, not the
        ``AttributeError`` of the missing ``get_loop``; called outside any handler it sees none.
        """
        which = _quiet_shield if shield == "helper" else asyncio.shield
        inner = _FutureLikeThatRecordsItsLoopReads(asyncio.get_running_loop())
        caller_error = ValueError("caller")
        result = _Result("value")

        if in_handler:
            try:
                raise caller_error  # handled at once, to call the shield inside
            except ValueError:
                outer = which(inner)
        else:
            outer = which(inner)
        inner.set_result(result)

        assert await outer is result
        wanted = caller_error if in_handler else None
        assert inner.handled_at_each_read, "the loop must be read through _loop"
        assert all(seen is wanted for seen in inner.handled_at_each_read)


class _UnhashableLoop(asyncio.SelectorEventLoop):
    """An event loop that cannot be hashed, as nothing in ``asyncio.shield`` needs to."""

    __hash__ = None  # type: ignore[assignment]


class TestTheCurrentTaskIsLookedUpOnlyWhereItIsRegistered:
    @pytest.mark.parametrize(
        "shield",
        [
            "helper",
            pytest.param(
                "stdlib",
                marks=pytest.mark.skipif(
                    _FROM_3_14 and _PYTHON < (3, 14, 11),
                    reason=(
                        "3.14.0 to 3.14.10 look the current task up for the awaited-by set;"
                        " 3.14.11's shield registers the outer future instead"
                    ),
                ),
            ),
        ],
    )
    def test_a_loop_that_cannot_be_hashed_is_not_hashed(
        self, shield: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The shield never looks the current task up, and never hashes the loop.

        Before 3.14.11 a lookup is ``current_task(loop)``, which on 3.11 and 3.12 hashes the
        loop; on 3.14 it returns ``None`` here, so the lookup itself is made to raise. The loop
        is driven by callbacks only, with no task, so nothing else hashes it, and the shield is
        called from a callback with a native future on the loop.
        """

        def no_lookup(loop: object = None) -> None:
            message = "the current task must not be looked up"
            raise AssertionError(message)

        monkeypatch.setattr(asyncio, "current_task", no_lookup)
        which = _quiet_shield if shield == "helper" else asyncio.shield
        loop = _UnhashableLoop()
        try:
            inner = loop.create_future()
            done = loop.create_future()

            def start() -> None:
                try:
                    outer = which(inner)
                except BaseException as error:  # noqa: BLE001 -- handed to the test, not lost
                    done.set_exception(error)
                    return
                outer.add_done_callback(lambda finished: done.set_result(finished.result()))
                loop.call_soon(inner.set_result, 42)

            loop.call_soon(start)

            assert loop.run_until_complete(done) == 42
        finally:
            loop.close()
