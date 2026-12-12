"""A cancelled ``_close_quietly`` wait leaves one log record, not two, on every Python.

On Python 3.14.0 to 3.14.8 an ``asyncio.shield`` checks whether the shielded task is done at
the moment its own done callback runs. When the waiter was cancelled and the task is still
pending then, the shield logs that task's later exception through the loop's exception
handler, even when the code retrieves it afterwards. A close that fails after its waiter was
cancelled would then write two records for one failure: engrava's own warning and an
``asyncio`` error with a traceback. ``_close_quietly`` waits through the private shield
(``_quiet_shield``) instead, which does what ``asyncio.shield`` does on 3.11 to 3.13 and logs
nothing. Every outcome here is the one the stdlib ``shield`` gives on 3.11 to 3.13.

Every case holds the close at an event it controls, so the order of events is fixed by the
test, not by timing. The log capture stays on until the loop's callbacks have run
(:func:`_let_callbacks_run`), and the close is released only after the waiter's cancellation
has been delivered, which is when the shield registers its callback.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import sys
from collections.abc import Awaitable, Callable, Generator
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias

import pytest

from engrava.cli import main as cli_main
from engrava.cli.main import _close_quietly as cli_close_quietly
from engrava.domain.exceptions import CorruptRecordError
from engrava.infrastructure.sqlite.core import _cleanup
from engrava.infrastructure.sqlite.engrava_core import _close_quietly as core_close_quietly
from tests._frame_stack import frame_lines, split_logged_stack

if TYPE_CHECKING:
    from types import ModuleType

_Close: TypeAlias = Callable[[object], Awaitable[None]]
_CORE_LOGGER = "engrava.infrastructure.sqlite.engrava_core"
_CLI_LOGGER = "engrava.cli.main"
_LEADING = "Error closing connection during cleanup: "
_CALLERS = [
    pytest.param(core_close_quietly, _CORE_LOGGER, id="core"),
    pytest.param(cli_close_quietly, _CLI_LOGGER, id="cli"),
]


class _PrivateStop(BaseException):
    """A private ``BaseException`` subclass, outside ``Exception`` and ``CancelledError``."""


class _MixedStop(asyncio.CancelledError, Exception):  # noqa: N818 -- both bases on purpose
    """An exception that is both a ``CancelledError`` and an ``Exception``."""


class _Sentinel(Exception):  # noqa: N818 -- stands for whatever a reporter raises
    """What a reporter raises, to see it reach the caller unchanged."""


class _HeldClose:
    """A connection whose ``close()`` waits at an event, then ends as ``finish`` says.

    ``started`` is set once the close is running and waiting; ``release`` lets it end;
    ``finished`` is set after ``finish`` ran, even when it raised; ``cancelled_inside`` is set
    when the close task itself was cancelled while waiting.
    """

    def __init__(self, finish: Callable[[], None]) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = False
        self.cancelled_inside = False
        self._finish = finish

    async def close(self) -> None:
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled_inside = True
            raise
        try:
            self._finish()
        finally:
            self.finished = True


def _fails_with(error: BaseException) -> Callable[[], None]:
    def finish() -> None:
        raise error

    return finish


def _succeeds() -> None:
    return None


async def _let_callbacks_run() -> None:
    """Give every callback already scheduled on the loop, and the ones they schedule, a turn.

    Scheduler yields only: nothing here waits on the clock. A done callback runs one loop
    turn after the task it watches ends, and the log it may write is made inside it, so a few
    turns are enough and an assertion made before them could miss the record.
    """
    for _ in range(10):
        await asyncio.sleep(0)
    gc.collect()


async def _cancel_while_held(
    close: _Close, conn: _HeldClose, message: str | None = None
) -> asyncio.Future[None]:
    """Start ``close(conn)`` as a task, cancel it while the close is held, and return it.

    On return the cancellation has been delivered, the waiter has entered its drain, and the
    close has not ended, so the task is not done yet.
    """
    task = asyncio.ensure_future(close(conn))
    await asyncio.wait_for(conn.started.wait(), 5)
    task.cancel(message)
    await _let_callbacks_run()
    assert not task.done(), "the cancelled caller must wait for the close to end"
    assert not conn.finished
    return task


def _records(caplog: pytest.LogCaptureFixture, name: str) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == name]


def _describe_the_warning(record: logging.LogRecord, logger_name: str) -> tuple[str, list[str]]:
    """Check that *record* is engrava's close warning and return its description and frames.

    The record comes from *logger_name* at WARNING. It describes the failure in its own text, as
    a description and a stack of frames only: it carries no ``exc_info`` and no ``stack_info``,
    so a formatter has nothing to render a second time.
    """
    assert record.name == logger_name
    assert record.levelno == logging.WARNING
    assert record.exc_info is None
    assert record.stack_info is None
    return split_logged_stack(record.getMessage(), _LEADING)


@pytest.fixture(autouse=True)
def _capture_every_logger(caplog: pytest.LogCaptureFixture) -> None:
    """Capture WARNING and above from every logger, and every level from ``asyncio``.

    A test that asserts ``caplog.records`` lists exactly the records it expects therefore also
    fails on a second warning from any logger and on an ``asyncio`` record of any level.
    """
    caplog.set_level(logging.WARNING)
    caplog.set_level(logging.DEBUG, logger="asyncio")


class TestACancelledCloseThatThenFailsLogsOneRecord:
    """The close is cancelled once while held, then fails: engrava's record only."""

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_one_warning_and_no_asyncio_record(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        conn = _HeldClose(_fails_with(OSError("close failed")))
        task = await _cancel_while_held(close, conn)

        conn.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert conn.finished, "the caller must get its cancellation only after the close ended"
        await _let_callbacks_run()

        assert _records(caplog, "asyncio") == []
        (record,) = caplog.records  # exactly engrava's one record, from every logger
        description, frames = _describe_the_warning(record, logger_name)
        assert description == "OSError: close failed"
        assert frames

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_the_record_count_holds_when_the_close_ends_before_the_caller_resumes(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A close that has ended by the time the cancelled waiter looks reports once, too."""
        conn = _HeldClose(_fails_with(OSError("close failed")))
        task = asyncio.ensure_future(close(conn))
        await asyncio.wait_for(conn.started.wait(), 5)

        conn.release.set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        assert _records(caplog, "asyncio") == []
        (record,) = caplog.records
        assert record.name == logger_name

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    @pytest.mark.parametrize(
        ("file_name", "function_name"),
        [
            ("a directory/cleanup.py", "fail"),
            (" leading.py", "fail"),
            ("module.py", "has some spaces"),
        ],
        ids=["space-in-file-name", "file-name-starts-with-space", "space-in-function-name"],
    )
    async def test_a_frame_whose_names_hold_spaces_is_one_frame_line(
        self,
        close: _Close,
        logger_name: str,
        file_name: str,
        function_name: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        namespace: dict[str, object] = {}
        source = "def fail():\n    raise OSError('close failed')\n"
        exec(compile(source, file_name, "exec"), namespace)  # noqa: S102
        fail = namespace["fail"]
        assert callable(fail)
        fail.__code__ = fail.__code__.replace(co_name=function_name)
        conn = _HeldClose(fail)
        task = await _cancel_while_held(close, conn)

        conn.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        (record,) = caplog.records
        description, frames = _describe_the_warning(record, logger_name)
        assert description == "OSError: close failed"
        assert any(
            line.startswith(f"  {file_name}:") and line.endswith(f" in {function_name}")
            for line in frames
        ), frames


class TestTheFrameCheck:
    """``frame_lines`` checks the rendered form, with non-empty file and function names."""

    @pytest.mark.parametrize(
        "line",
        [
            "  /src/module.py:12 in run",
            "  a directory/cleanup.py:3 in fail",
            "   leading.py:1 in <module>",
            "  module.py:1 in <generic parameters of C>",
            "  module.py:7 in has some spaces",
        ],
    )
    def test_a_frame_line_passes(self, line: str) -> None:
        assert frame_lines(line) == [line]

    @pytest.mark.parametrize(
        "stack",
        [
            "Traceback (most recent call last):",
            "this is not a frame",
            "  /src/module.py:12 in run\nTraceback (most recent call last):",
            "  /src/module.py:12 in run\nfree text",
            "  /src/module.py:12 in run\n",
            "\n  /src/module.py:12 in run",
            "  /src/module.py:12 in run\n\n  other.py:3 in run",
            "  /src/module.py:x in run",
            "/src/module.py:12 in run",
            "",
        ],
        ids=[
            "traceback-header",
            "free-text",
            "traceback-line-after-a-frame",
            "free-text-after-a-frame",
            "trailing-newline",
            "leading-blank-line",
            "blank-line-between",
            "no-line-number",
            "no-indent",
            "empty",
        ],
    )
    def test_anything_else_fails(self, stack: str) -> None:
        with pytest.raises(AssertionError):
            frame_lines(stack)


class TestACancelledCloseThatThenSucceedsReportsNothing:
    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_the_caller_is_cancelled_and_nothing_is_logged(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        conn = _HeldClose(_succeeds)
        task = await _cancel_while_held(close, conn)

        conn.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert conn.finished
        await _let_callbacks_run()

        assert caplog.records == []


class TestASecondCancellation:
    """The drain awaits the close task directly, so a second cancellation reaches the close."""

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_it_reaches_the_close_task_as_before(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        conn = _HeldClose(_succeeds)
        task = await _cancel_while_held(close, conn)

        task.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            assert conn.cancelled_inside, "the second cancellation must reach the close task"
            await _let_callbacks_run()
        finally:
            conn.release.set()

        assert caplog.records == []


class TestABaseExceptionFromTheCloseReachesTheCaller:
    """A ``BaseException`` outside ``Exception`` escapes unreported, cancelled caller or not."""

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    @pytest.mark.parametrize("cancel_first", [False, True], ids=["plain", "cancelled-first"])
    async def test_it_reaches_the_caller_and_nothing_is_logged(
        self,
        close: _Close,
        logger_name: str,
        cancel_first: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        stop = _PrivateStop("close stopped")
        conn = _HeldClose(_fails_with(stop))
        if cancel_first:
            task = await _cancel_while_held(close, conn)
        else:
            task = asyncio.ensure_future(close(conn))
            await asyncio.wait_for(conn.started.wait(), 5)

        conn.release.set()
        with pytest.raises(_PrivateStop) as raised:
            await asyncio.wait_for(task, 5)
        assert raised.value is stop
        await _let_callbacks_run()

        assert caplog.records == []


class _MixedStopAfterCallingTheCallerOff:
    """A close that cancels its caller when its own task ends, then ends in a ``_MixedStop``.

    The done callback of the close's task cancels ``caller`` with the message ``"late"``.
    """

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.caller: asyncio.Future[None] | None = None

    async def close(self) -> None:
        current = asyncio.current_task()
        assert current is not None
        current.add_done_callback(lambda _: self._cancel_the_caller())
        self.started.set()
        await self.release.wait()
        msg = "close stopped"
        raise _MixedStop(msg)

    def _cancel_the_caller(self) -> None:
        assert self.caller is not None
        self.caller.cancel("late")


class TestACloseThatEndsInAnExceptionThatIsAlsoACancelledError:
    """A close that is both a ``CancelledError`` and an ``Exception`` is reported and cancels.

    A task whose coroutine raises it ends cancelled, so the shield's outer future is cancelled
    and the caller takes the drain. The drain reads the close, catches the exception as an
    ordinary failure, reports it, and re-raises the cancellation it was handling. In each case
    below the caller gets a plain ``CancelledError`` or its own cancellation, never the close's
    ``_MixedStop``, and the one report is a WARNING with no ``exc_info``.
    """

    @staticmethod
    def _assert_reported_once(caplog: pytest.LogCaptureFixture, logger_name: str) -> None:
        (record,) = caplog.records
        description, frames = _describe_the_warning(record, logger_name)
        assert description == "_MixedStop: close stopped"
        assert frames

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_an_uncancelled_caller_gets_a_blank_cancelled_error_after_one_report(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The close's own ``_MixedStop`` is reported; the caller ends in a blank cancel.

        The helper's drain catches it as an ordinary failure and reports it, and the caller still
        ends cancelled. A version that went on to the checkpoint and returned would let the
        caller carry on as if the close had succeeded.
        """
        conn = _HeldClose(_fails_with(_MixedStop("close stopped")))
        task = asyncio.ensure_future(close(conn))
        await asyncio.wait_for(conn.started.wait(), 5)

        conn.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        assert type(raised.value) is asyncio.CancelledError
        assert raised.value.args == ()
        self._assert_reported_once(caplog, logger_name)

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_caller_cancelled_while_it_was_held_gets_its_own_cancellation(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        conn = _HeldClose(_fails_with(_MixedStop("close stopped")))
        task = await _cancel_while_held(close, conn, message="early")

        conn.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        assert type(raised.value) is asyncio.CancelledError
        assert raised.value.args == ("early",)
        self._assert_reported_once(caplog, logger_name)

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_caller_cancelled_after_the_close_queued_its_wakeup_gets_a_blank_cancel(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The cancellation request arrives after the outer future was already cancelled.

        The close's done callback cancels the caller after the shield copied the close's
        cancellation to its outer future, so the request only marks the caller, and the caller
        sees the outer future's blank cancellation, not ``"late"``.
        """
        conn = _MixedStopAfterCallingTheCallerOff()
        task = asyncio.ensure_future(close(conn))
        conn.caller = task
        await asyncio.wait_for(conn.started.wait(), 5)

        conn.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        assert type(raised.value) is asyncio.CancelledError
        assert raised.value.args == ()
        self._assert_reported_once(caplog, logger_name)


class TestACloseThatEndsInItsOwnCancelledErrorKeepsIt:
    """A close that ends cancelled is not the waiter's cancellation: its message survives."""

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_caller_that_was_not_cancelled_gets_the_close_exception(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        stopped = asyncio.CancelledError("close stopped")
        conn = _HeldClose(_fails_with(stopped))
        task = asyncio.ensure_future(close(conn))
        await asyncio.wait_for(conn.started.wait(), 5)

        conn.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(task, 5)
        assert raised.value is stopped, "the caller gets the close's own exception object"
        assert raised.value.args == ("close stopped",)
        await _let_callbacks_run()

        assert caplog.records == []

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_caller_cancelled_while_it_was_held_gets_the_close_tag(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        stopped = asyncio.CancelledError("close stopped")
        conn = _HeldClose(_fails_with(stopped))
        task = await _cancel_while_held(close, conn, message="caller stopped")

        conn.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(task, 5)
        assert raised.value is stopped, "the caller gets the close's own exception object"
        assert raised.value.args == ("close stopped",)
        await _let_callbacks_run()

        assert caplog.records == []


class _CancelsInItsHandler:
    """A connection whose ``close()`` suspends, then raises a ``CancelledError`` from a handler."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def close(self) -> None:
        self.started.set()
        await self.release.wait()
        try:
            msg = "underlying"
            raise OSError(msg)  # noqa: TRY301 -- handled at once, to give the next raise a context
        except OSError:
            msg = "close stopped"
            raise asyncio.CancelledError(msg)  # noqa: B904 -- the context is the point


class _CancelsAfterCallingTheCallerOff(_CancelsInItsHandler):
    """A close that cancels its caller when its own task ends, then ends in its own cancel.

    The done callback of the close's task cancels ``caller`` with the message ``"caller"``. The
    close then raises ``CancelledError("close stopped")`` from its ``OSError`` handler.
    """

    def __init__(self) -> None:
        super().__init__()
        self.caller: asyncio.Future[None] | None = None

    async def close(self) -> None:
        current = asyncio.current_task()
        assert current is not None
        current.add_done_callback(lambda _: self._cancel_the_caller())
        await super().close()

    def _cancel_the_caller(self) -> None:
        assert self.caller is not None
        self.caller.cancel("caller")


class TestACloseThatEndsInItsOwnCancelledErrorHasTheShieldsContext:
    """The close's exception reaches the caller with the shield's blank cancel as its context.

    A close that ends in its own ``CancelledError`` cancels the shield's outer future, so the
    helper's drain re-raises the close's exception inside the handler of that blank
    ``CancelledError()``. Its ``__context__`` is that blank one, not what the close was handling
    (its own ``OSError``), unless the helper is called inside a caller's handler: then the
    caller's handled exception is the context. The stdlib ``shield`` does the same.
    """

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_the_tag_reaches_the_caller_with_a_blank_cancel_as_context(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        conn = _CancelsInItsHandler()
        task = asyncio.ensure_future(close(conn))
        await asyncio.wait_for(conn.started.wait(), 5)

        conn.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        assert raised.value.args == ("close stopped",)
        context = raised.value.__context__
        assert type(context) is asyncio.CancelledError
        assert context.args == ()
        assert caplog.records == []

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_called_inside_an_exception_handler_the_context_is_what_it_handles(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Inside a caller's handler, Python gives the exception the handler's exception as context.

        The cleanup paths call the helper from such handlers (``peek_schema_version``, for one).
        An exception raised in a handler gets the exception being handled as its ``__context__``,
        so the context is the caller's, not the close's own. This is the same as the stdlib
        ``shield`` gives.
        """
        primary = ValueError("primary read")
        conn = _CancelsInItsHandler()

        async def caller() -> None:
            try:
                raise primary
            except ValueError:
                await close(conn)

        task = asyncio.ensure_future(caller())
        await asyncio.wait_for(conn.started.wait(), 5)

        conn.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        assert raised.value.args == ("close stopped",)
        assert raised.value.__context__ is primary
        assert caplog.records == []

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_caller_cancelled_after_the_close_ended_still_has_a_blank_cancel_as_context(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Called outside an exception handler, the context is still the shield's blank cancel.

        The close's own done callback cancels the caller with ``"caller"`` after the shield
        copied the close's cancellation to its outer future, so the request finds the outer
        future done and only marks the caller. The caller sees the outer future's blank
        ``CancelledError()``, and the close's exception is raised in the handler of that one.
        """
        conn = _CancelsAfterCallingTheCallerOff()
        task = asyncio.ensure_future(close(conn))
        conn.caller = task
        await asyncio.wait_for(conn.started.wait(), 5)

        conn.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        assert raised.value.args == ("close stopped",)
        context = raised.value.__context__
        assert type(context) is asyncio.CancelledError
        assert context.args == ()
        assert caplog.records == []

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_called_inside_a_handler_a_late_cancel_still_leaves_the_handled_exception(
        self, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Inside a caller's handler, the handled exception is the context, as at the freeze.

        The same close and late cancellation as above, with the helper awaited inside the
        caller's ``except``. Python gives an exception raised in a handler the exception being
        handled as its ``__context__``, so the close's context is the caller's ``ValueError``
        whatever cancelled the caller. This passes at the freeze too.
        """
        primary = ValueError("primary read")
        conn = _CancelsAfterCallingTheCallerOff()

        async def caller() -> None:
            try:
                raise primary
            except ValueError:
                await close(conn)

        task = asyncio.ensure_future(caller())
        conn.caller = task
        await asyncio.wait_for(conn.started.wait(), 5)

        conn.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        assert raised.value.args == ("close stopped",)
        assert raised.value.__context__ is primary
        assert caplog.records == []


_NEEDS_EAGER = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="asyncio.eager_task_factory exists from Python 3.12"
)
_DONE_KINDS = [
    pytest.param("done-task", id="done-task"),
    pytest.param("eager", id="eager", marks=_NEEDS_EAGER),
]


class _InnerStop(asyncio.CancelledError):
    """A ``CancelledError`` subclass: a close's own outcome that is not the caller's cancel."""


class _AsyncClose:
    """A connection whose ``close()`` is a coroutine that never suspends."""

    def __init__(self, body: Callable[[], Awaitable[None]]) -> None:
        self._body = body

    async def close(self) -> None:
        await self._body()


class _TaskClose:
    """A connection whose ``close()`` hands back a task that is already done."""

    def __init__(self, task: asyncio.Future[None]) -> None:
        self._task = task

    def close(self) -> asyncio.Future[None]:
        return self._task


async def _ends_ok() -> None:
    return None


async def _ends_failing() -> None:
    msg = "close failed"
    raise OSError(msg)


async def _ends_cancelled() -> None:
    msg = "inner"
    raise _InnerStop(msg)


class _CountingTask(asyncio.Task[None]):
    """A task that records every read of its outcome; ``created`` lists every one made.

    ``reads`` lists the kind of each read in order: ``"await"``, ``"result"`` or ``"exception"``.
    """

    created: ClassVar[list[_CountingTask]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 -- Task's own signature
        super().__init__(*args, **kwargs)
        self.reads: list[str] = []
        self.created.append(self)

    def __await__(self) -> Generator[Any, None, None]:
        self.reads.append("await")
        return super().__await__()

    def result(self) -> None:
        self.reads.append("result")
        return super().result()

    def exception(self) -> BaseException | None:
        self.reads.append("exception")
        return super().exception()


async def _run_with_a_done_close(
    kind: str,
    body: Callable[[], Awaitable[None]],
    caller: Callable[[object], Awaitable[None]],
    task_class: type[asyncio.Task[None]] | None = None,
) -> asyncio.Future[None]:
    """Run ``caller(conn)`` as a task, with a close that is already done when the helper looks.

    ``eager``: the close is a coroutine, and the loop's eager task factory finishes it as the
    helper starts it (Python 3.12 and later). ``done-task``: the close is a task that ended
    before the caller started, which gives the helper the same already-done close on every
    Python, 3.11 included. ``task_class`` makes the tasks of either kind instances of that class.
    """
    loop = asyncio.get_running_loop()
    if kind == "eager":
        previous = loop.get_task_factory()
        loop.set_task_factory(
            asyncio.eager_task_factory
            if task_class is None
            else asyncio.create_eager_task_factory(task_class)
        )
        try:
            task = asyncio.ensure_future(caller(_AsyncClose(body)))
        finally:
            loop.set_task_factory(previous)
    else:
        done = (task_class or asyncio.Task)(body(), loop=loop)
        await asyncio.wait({done})
        task = asyncio.ensure_future(caller(_TaskClose(done)))
    await asyncio.wait({task})
    return task


class _ContextDescribingError(Exception):
    """An exception whose text names its own ``__context__``, as it is when it is described."""

    def __str__(self) -> str:
        return f"context was {self.__context__!r}"


class _FailsWhileHandlingSomethingElse:
    """A held close that fails with a ``_ContextDescribingError`` raised in a handler.

    ``handled`` is the ``LookupError`` the close was handling when it failed: the object that
    is the failure's ``__context__``.
    """

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.handled: LookupError | None = None

    async def close(self) -> None:
        self.started.set()
        await self.release.wait()
        try:
            msg = "close cause"
            raise LookupError(msg)  # noqa: TRY301 -- handled at once, to give the next raise a context
        except LookupError as handled:
            self.handled = handled
            raise _ContextDescribingError  # noqa: B904 -- the context is the point


class TestAnOrdinaryFailureKeepsItsOwnContext:
    """The reporter gets the close's failure with the context the close gave it."""

    @pytest.mark.parametrize(
        ("close", "logger_name", "reporter_module"),
        [
            pytest.param(core_close_quietly, _CORE_LOGGER, _cleanup, id="core"),
            pytest.param(cli_close_quietly, _CLI_LOGGER, cli_main, id="cli"),
        ],
    )
    async def test_inside_a_callers_handler_the_report_names_the_closes_own_context(
        self,
        close: _Close,
        logger_name: str,
        reporter_module: ModuleType,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The failure is read through the shield's wakeup, which does not rewrite its context.

        The helper is called inside the caller's ``except ValueError``. A direct read of the
        finished close inside that handler would have Python give the failure the caller's
        ``ValueError`` as its ``__context__``, and a description that names the context would
        change. The stdlib ``shield`` keeps the close's own ``LookupError``, and so does this.

        The reporter is wrapped to note the failure's ``__context__`` at the moment it is
        called, so the test sees the context object itself, not only the text that names it.
        """
        conn = _FailsWhileHandlingSomethingElse()
        report = reporter_module._log_close_failure
        seen: list[tuple[BaseException, BaseException | None]] = []

        def noting_reporter(close_exc: Exception) -> None:
            seen.append((close_exc, close_exc.__context__))
            report(close_exc)

        monkeypatch.setattr(reporter_module, "_log_close_failure", noting_reporter)

        async def caller() -> None:
            try:
                msg = "primary read"
                raise ValueError(msg)  # noqa: TRY301 -- handled at once, to call the helper in a handler
            except ValueError:
                await close(conn)

        task = asyncio.ensure_future(caller())
        await asyncio.wait_for(conn.started.wait(), 5)

        conn.release.set()
        await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        assert conn.handled is not None
        ((failure, context),) = seen
        assert type(failure) is _ContextDescribingError
        assert context is conn.handled, "the close's own context object was replaced"
        (record,) = caplog.records
        description, frames = _describe_the_warning(record, logger_name)
        assert description == "_ContextDescribingError: context was LookupError('close cause')"
        assert frames


@pytest.mark.parametrize("kind", _DONE_KINDS)
class TestACloseThatIsAlreadyDone:
    """The close is done before the helper looks: it must not suspend for it."""

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_cancellation_queued_for_the_next_turn_does_not_replace_the_error(
        self, kind: str, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The helper returns without suspending, so the caller re-raises its own error.

        The caller queues its own cancellation for the next loop turn, then fails and closes.
        The close is done before the helper looks at it. A helper that waited for it anyway
        would suspend, and the queued cancellation would replace the error.
        """
        original = ValueError("the original failure")

        async def caller(conn: object) -> None:
            current = asyncio.current_task()
            assert current is not None
            asyncio.get_running_loop().call_soon(current.cancel)
            try:
                raise original
            except ValueError:
                await close(conn)
                raise

        task = await _run_with_a_done_close(kind, _ends_ok, caller)

        assert not task.cancelled()
        assert task.exception() is original
        assert caplog.records == []

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_successful_close_is_read_exactly_once(
        self, kind: str, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The helper reads the done close once, as a shield's done inner was read once.

        The one read is an ``await``, and there is no ``result()`` or ``exception()`` call. The
        caller's own task is left out: the test reads that one afterwards.
        """
        _CountingTask.created.clear()

        async def caller(conn: object) -> None:
            await close(conn)

        task = await _run_with_a_done_close(kind, _ends_ok, caller, task_class=_CountingTask)

        assert not task.cancelled()
        assert task.exception() is None
        assert [made.reads for made in _CountingTask.created if made is not task] == [["await"]]
        assert caplog.records == []

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_failure_is_reported_once_and_the_checkpoint_delivers_the_cancellation(
        self, kind: str, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The report is made before the cancellation is requested, so the checkpoint delivers it.

        The cancellation is requested by a callback queued for the next loop turn. It notes how
        many records exist when it runs. A failed close that the shield did not hand back as it
        is (one that went through a wait instead) would suspend first, the callback would run
        before the report, and the caller would take the drain.
        """
        records_when_requested: list[int] = []

        async def caller(conn: object) -> None:
            current = asyncio.current_task()
            assert current is not None

            def request_cancellation() -> None:
                records_when_requested.append(len(caplog.records))
                current.cancel()

            asyncio.get_running_loop().call_soon(request_cancellation)
            await close(conn)

        task = await _run_with_a_done_close(kind, _ends_failing, caller)

        assert records_when_requested == [1], "the report was not made before the cancel"
        assert task.cancelled()
        (record,) = caplog.records
        assert record.name == logger_name

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    async def test_a_cancelled_error_subclass_from_the_close_takes_the_drain_as_before(
        self, kind: str, close: _Close, logger_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The caller gets a plain ``CancelledError``, as it did when it was a shield's inner.

        A done task hands out its own ``CancelledError`` once. The helper's first read took the
        subclass instance and the drain read again for a fresh plain one, which is what the
        caller got. Reading the done close once, outside the drain, would hand the caller the
        subclass, and a caller catching it would take another branch.
        """

        async def caller(conn: object) -> None:
            await close(conn)

        task = await _run_with_a_done_close(kind, _ends_cancelled, caller)

        assert task.cancelled()
        with pytest.raises(asyncio.CancelledError) as raised:
            await task
        assert type(raised.value) is asyncio.CancelledError
        assert raised.value.args == ()
        assert caplog.records == []


class TestTheReporter:
    """What the reporter does reaches the caller exactly as it did before."""

    @staticmethod
    def _reporter_that(
        action: Callable[[Exception], None], seen: list[Exception]
    ) -> Callable[[Exception], None]:
        def report(close_exc: Exception) -> None:
            seen.append(close_exc)
            action(close_exc)

        return report

    async def test_a_reporter_exception_reaches_the_caller_on_the_ordinary_path(self) -> None:
        close_error = OSError("close failed")
        sentinel = _Sentinel("reporter failed")
        seen: list[Exception] = []

        def raise_sentinel(_: Exception) -> None:
            raise sentinel

        conn = _HeldClose(_fails_with(close_error))
        task = asyncio.ensure_future(
            _cleanup._close_quietly(conn, log_failure=self._reporter_that(raise_sentinel, seen))
        )
        await asyncio.wait_for(conn.started.wait(), 5)
        conn.release.set()

        with pytest.raises(_Sentinel) as raised:
            await asyncio.wait_for(task, 5)
        assert raised.value is sentinel
        assert seen == [close_error]

    async def test_a_reporter_exception_reaches_the_caller_in_the_drain(self) -> None:
        close_error = OSError("close failed")
        sentinel = _Sentinel("reporter failed")
        seen: list[Exception] = []

        def raise_sentinel(_: Exception) -> None:
            raise sentinel

        conn = _HeldClose(_fails_with(close_error))
        task = await _cancel_while_held(
            lambda c: _cleanup._close_quietly(
                c,  # type: ignore[arg-type]
                log_failure=self._reporter_that(raise_sentinel, seen),
            ),
            conn,
        )
        conn.release.set()

        with pytest.raises(_Sentinel) as raised:
            await asyncio.wait_for(task, 5)
        assert raised.value is sentinel
        assert seen == [close_error]

    @pytest.mark.parametrize(("close", "logger_name"), _CALLERS)
    @pytest.mark.parametrize("cancelled", [False, True], ids=["ordinary", "drain"])
    async def test_a_damaged_record_met_while_describing_the_close_error_is_logged_by_its_text(
        self,
        close: _Close,
        logger_name: str,
        cancelled: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The built-in reporters never raise it: they log it by its fixed text.

        Both the core's and the CLI's reporter describe the close error through
        ``_describe_for_log``, which writes a damaged record under the ``corrupt_record`` kind
        with the error's fixed text. The error does not reach the caller, on the ordinary path or
        in the drain, as before the change. (A reporter that raises does reach the caller: see
        the sentinel cases.)
        """
        damaged = CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))

        class _TextReadsADamagedRecord(Exception):  # noqa: N818 -- a test double
            def __str__(self) -> str:
                raise damaged

        conn = _HeldClose(_fails_with(_TextReadsADamagedRecord("close failed")))
        if cancelled:
            task = await _cancel_while_held(close, conn)
        else:
            task = asyncio.ensure_future(close(conn))
            await asyncio.wait_for(conn.started.wait(), 5)
        conn.release.set()

        if cancelled:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        else:
            await asyncio.wait_for(task, 5)
        await _let_callbacks_run()

        (record,) = caplog.records
        description, frames = _describe_the_warning(record, logger_name)
        assert description == f"corrupt_record: {damaged}"
        assert frames

    async def test_a_reporter_that_returns_leaves_the_callers_own_error_to_be_re_raised(
        self,
    ) -> None:
        close_error = OSError("close failed")
        original = ValueError("the original failure")
        seen: list[Exception] = []
        conn = _HeldClose(_fails_with(close_error))

        async def caller() -> None:
            try:
                raise original
            except ValueError:
                await _cleanup._close_quietly(
                    conn, log_failure=self._reporter_that(lambda _: None, seen)
                )
                raise

        task = asyncio.ensure_future(caller())
        await asyncio.wait_for(conn.started.wait(), 5)
        conn.release.set()

        with pytest.raises(ValueError, match="the original failure") as raised:
            await asyncio.wait_for(task, 5)
        assert raised.value is original
        assert seen == [close_error]

    async def test_a_reporter_that_requests_cancellation_delivers_it_at_the_checkpoint(
        self,
    ) -> None:
        seen: list[Exception] = []
        conn = _HeldClose(_fails_with(OSError("close failed")))

        async def caller() -> None:
            current = asyncio.current_task()
            assert current is not None
            await _cleanup._close_quietly(
                conn, log_failure=self._reporter_that(lambda _: current.cancel(), seen)
            )
            msg = "the checkpoint must have delivered the cancellation"
            raise AssertionError(msg)

        task = asyncio.ensure_future(caller())
        await asyncio.wait_for(conn.started.wait(), 5)
        conn.release.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert len(seen) == 1


class TestACloseThatFailsBeforeItReturnsAnAwaitable:
    async def test_it_is_reported_once_and_the_helper_returns(self) -> None:
        seen: list[Exception] = []
        close_error = OSError("close failed")

        class _RaisesAtOnce:
            def close(self) -> None:
                raise close_error

        await _cleanup._close_quietly(_RaisesAtOnce(), log_failure=seen.append)  # type: ignore[arg-type]

        assert seen == [close_error]
