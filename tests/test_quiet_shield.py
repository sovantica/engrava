"""``_quiet_shield`` does what ``asyncio.shield`` does on Python 3.11 to 3.13, and logs nothing.

Each scenario waits on an inner future or task through a shield, with one of five inner
outcomes and one of four moments at which the waiter is cancelled, with the waiter inside an
``except`` block or not. The waiter's outcome (the exception object, its type, arguments and
``__context__``), the inner's state and whether its exception is marked retrieved are recorded.
An exception and its ``__context__`` are named by identity as well as by class and arguments:
the inner's failure, the error the caller was handling, the context the inner's failure already
had, or some other object. The inner's result is named the same way: a value that equals its
copies, so that only its identity tells the original from a copy.

On 3.11 to 3.13 the record is compared with the one the stdlib ``shield`` gives for the same
scenario. On every version it is also compared with the values written out in :func:`_expected`,
which are what the stdlib ``shield`` gives on 3.11 to 3.13 (3.14's differs only by a log record,
and by leaving an exception unmarked in one race). Every scenario also checks that nothing was
logged by ``asyncio``.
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
        sys.version_info >= (3, 14),
        reason="3.14's shield logs, and leaves one exception unmarked, on purpose",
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

        # From 3.14 the waiting task is also registered, with a callback that discards it.
        registered = 1 if hasattr(asyncio, "future_add_to_awaited_by") else 0
        assert during == before + 1 + registered
        assert after == before + registered

    async def test_the_inners_exception_is_marked_retrieved_when_the_outer_was_cancelled_first(
        self,
    ) -> None:
        """The inner finishes, then the outer is cancelled before the copying callback runs.

        The callback sees a cancelled outer and only marks the inner's exception retrieved, so
        asyncio never reports it as unretrieved when the inner is collected.
        """
        inner: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        outer = _quiet_shield(inner)

        inner.set_exception(OSError("inner failed"))
        outer.cancel()  # before the callback that copies the outcome has run
        for _ in range(3):
            await asyncio.sleep(0)

        assert not inner._log_traceback  # type: ignore[attr-defined]

    @pytest.mark.skipif(
        not hasattr(asyncio, "future_add_to_awaited_by"),
        reason="the awaited-by set exists from Python 3.14",
    )
    @pytest.mark.parametrize("shield", ["helper", "stdlib"])
    async def test_the_waiter_stays_listed_as_awaiting_the_inner_until_the_inner_ends(
        self, shield: str
    ) -> None:
        """Listed while it waits, still listed after it was cancelled and left, gone at the end.

        ``asyncio.shield`` did the same up to Python 3.14.7. From 3.14.8 it drops the waiter as
        soon as the waiter leaves, so the stdlib case expects that there.
        """
        which = _quiet_shield if shield == "helper" else asyncio.shield
        inner: asyncio.Future[int] = asyncio.get_running_loop().create_future()

        async def waiter() -> int:
            return await which(inner)

        task = asyncio.ensure_future(waiter())
        await _turns(3)
        listed_while_waiting = set(inner._asyncio_awaited_by or ())  # type: ignore[attr-defined]

        task.cancel()
        await asyncio.wait({task})
        await _turns(3)
        listed_after_the_waiter_left = set(inner._asyncio_awaited_by or ())  # type: ignore[attr-defined]

        inner.set_result(1)
        await _turns(3)
        listed_after_the_inner_ended = set(inner._asyncio_awaited_by or ())  # type: ignore[attr-defined]

        assert listed_while_waiting == {task}
        if shield == "stdlib" and sys.version_info >= (3, 14, 8):
            assert listed_after_the_waiter_left == set()
        else:
            assert listed_after_the_waiter_left == {task}
        assert listed_after_the_inner_ended == set()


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
    @pytest.mark.skipif(
        hasattr(asyncio, "future_add_to_awaited_by"),
        reason="from Python 3.14 the waiting task is registered, and the lookup is made",
    )
    @pytest.mark.parametrize("shield", ["helper", "stdlib"])
    def test_a_loop_that_cannot_be_hashed_is_not_hashed(self, shield: str) -> None:
        """Before 3.14, ``current_task(loop)`` hashes the loop, which ``shield`` never does.

        The loop is driven by callbacks only, with no task, so nothing else hashes it, and the
        shield is called from a callback with a native future on the loop.
        """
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
