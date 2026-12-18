"""Shared "run one cleanup step quietly" helpers for the core collaborators.

:func:`_run_cleanup_step_quietly` is used by
:class:`~engrava.infrastructure.sqlite.core.migrator.CoreSchemaMigrator`'s
FK-recreate and post-recreate-cleanup steps, and by the CLI layer, each of
which must run a rollback or a pragma restore without letting an ordinary
failure there replace whichever exception is already propagating through it.

:func:`_close_quietly` is the same technique for closing a connection. It is the
one implementation behind the store, the service manager, the benchmarks and the
CLI, which differ only in the logger their warning goes to.

:class:`_Recovery` is the settle helper a write unit runs its boundary and unwind
statements through. aiosqlite runs each statement on one worker thread, from a FIFO
queue, so a task cancelled while its statement is still queued stops waiting at once but
the statement runs later; the helper keeps the statement's outcome and the caller's
cancellation apart, so the unit can reconcile from what actually ran.
"""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import functools
import logging
from typing import TYPE_CHECKING, Any

from engrava.domain.exceptions import CorruptRecordError
from engrava.infrastructure._quiet_shield import _quiet_shield
from engrava.infrastructure.exception_text import _describe_for_log, _frame_only_stack
from engrava.infrastructure.sqlite.core._logging import CORE_LOGGER_NAME

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine

    import aiosqlite

logger = logging.getLogger(CORE_LOGGER_NAME)


def _log_close_failure(close_exc: Exception) -> None:
    """Log a failed close under the core logger, as a description and a frame-only stack."""
    logger.warning(
        "Error closing connection during cleanup: %s; stack (file:line "
        "in function, not a full exception-chain rendering):\n%s",
        _describe_for_log(close_exc),
        _frame_only_stack(close_exc),
    )


def _log_step_failure(description: str, step_exc: BaseException) -> None:
    """Log a failed cleanup step under the core logger, as a description and a frame-only stack."""
    logger.warning(
        "Error %s during cleanup: %s; stack (file:line in function, not a full "
        "exception-chain rendering):\n%s",
        description,
        _describe_for_log(step_exc),
        _frame_only_stack(step_exc),
    )


async def _close_quietly(
    conn: aiosqlite.Connection,
    *,
    log_failure: Callable[[Exception], None] | None = None,
) -> None:
    """Close *conn*, logging rather than raising if the close itself fails.

    Cleanup code that closes a connection while another exception -- or a
    cancellation -- is already propagating must not let a failure in the
    close itself replace what the caller actually needs to see: a bare
    ``raise`` after an unconditional ``await conn.close()`` only re-raises
    the original error when that close *succeeds*. If the close itself
    raises, its exception becomes the one that propagates and the original
    -- a ``ConfigError``, a ``JournalIntegrityError``, a
    ``sqlite3.DatabaseError``, an ``asyncio.CancelledError`` -- is lost. A
    close failure is real information, but it belongs logged underneath the
    original error, not raised in front of it. **Use this for cleanup that
    closes a connection while another exception -- or a cancellation -- is
    already propagating.** A close on the ordinary success path, where a
    close failure is the only thing there is to report, should propagate
    normally instead of coming through here -- routing it through this
    helper would silently turn a genuine close failure into a
    successful-looking outcome. The store, the service manager, the
    benchmarks and the CLI all call this one function.

    ``await conn.close()`` is itself a suspension point, so a bare
    ``try/except Exception`` around it has the identical gap this whole
    helper exists to close: a cancellation arriving while the close is
    in flight is a ``BaseException``, skips that handler, and can leave
    the close abandoned mid-way with aiosqlite's worker thread
    still alive. The close is run as its own task and shielded so that
    cancelling *this* coroutine does not also cancel the close itself.
    The shield is :func:`~engrava.infrastructure._quiet_shield._quiet_shield`,
    not :func:`asyncio.shield`: on Python 3.14.0 to 3.14.8 that logs a later failure of a
    close still pending when the cancelled waiter's callback runs, a record
    of its own besides whatever this function reports. The shield
    alone would not be enough, though, since it only stops the
    cancellation from reaching the close, not from being re-thrown into
    this coroutine before the close finishes running. So on cancellation
    this explicitly awaits the same task again -- cancellation-proof,
    since a second throw only happens on an explicit second
    ``cancel()`` -- to hold this coroutine (and so whatever awaits it,
    keeping the event loop alive) open until the real close has actually
    completed, before letting the cancellation propagate.

    **The warning does not pass ``exc_info=True``.** That would ask the
    standard library's traceback formatter to render the close exception
    through its own overridable ``__str__``, and that formatter wraps its
    own rendering in a bare ``except``, which absorbs a ``KeyboardInterrupt``
    or ``SystemExit`` raised during that render instead of propagating it.
    The warning carries :func:`~engrava.infrastructure.exception_text._describe_for_log`
    ("why": an ordinary ``PermissionError``, a full disk, a locked file) and
    :func:`~engrava.infrastructure.exception_text._frame_only_stack`
    ("where"), each a single, guarded, non-absorbing read, never a second
    render of anything.

    After an ordinary failure the function awaits ``asyncio.sleep(0)``. A
    real OS SIGINT delivered after the warning was logged would otherwise
    be absorbed instead of aborting. ``asyncio.run()``'s own SIGINT handler
    (see ``asyncio.runners.Runner``) does not raise anything into this
    coroutine: on the first Ctrl-C it only calls the main task's
    ``cancel()``, which *requests* a ``CancelledError`` but only actually
    throws one in at this coroutine's *next* suspension point. Nothing
    after the close suspends -- describing the exception and logging are
    synchronous -- so a synchronous function simply cannot observe a
    pending cancellation at all; without an ``await`` here, this function
    would return normally, the caller's ``raise`` would re-raise the
    original error object, and the request to cancel would be silently
    dropped once the task finishes. The ``await asyncio.sleep(0)`` is a
    real suspension point purely to give that pending cancellation
    somewhere to be delivered: it returns control to the event loop for one
    iteration, which is exactly when ``Task.__step`` checks for and throws
    in a cancellation that was requested while this coroutine was running
    synchronously.

    Args:
        conn: The aiosqlite connection to close.
        log_failure: Called with the close exception instead of the default
            warning, for a caller whose records must go to its own logger
            (the CLI's). The default logs under the core logger.

    """
    report = log_failure if log_failure is not None else _log_close_failure
    try:
        close_task = asyncio.ensure_future(conn.close())
        await _quiet_shield(close_task)
    except asyncio.CancelledError:
        try:
            await close_task
        except Exception as close_exc:  # noqa: BLE001
            report(close_exc)
        raise
    except Exception as close_exc:  # noqa: BLE001
        report(close_exc)
        await asyncio.sleep(0)


class _StatementState(enum.Enum):
    """What became of one statement run through :meth:`_Recovery.settle`."""

    COMPLETED = "completed"
    FAILED = "failed"
    UNFINISHED = "unfinished"


@dataclasses.dataclass(frozen=True, slots=True)
class _Settled:
    """The outcome of one settled statement, and the caller's cancellation, kept apart.

    Attributes:
        state: Whether the statement completed, failed, or had not finished by the
            deadline.
        value: What the statement returned. ``None`` unless it completed.
        failure: What the statement raised, including a ``KeyboardInterrupt``, a
            ``SystemExit`` or a ``CancelledError`` the statement raised itself. ``None``
            unless it failed.
        cancellation: The last ``CancelledError`` the caller's own await received while it
            waited for this statement, or ``None`` when no ``cancel()`` request arrived.
            It says nothing about the statement.

    """

    state: _StatementState
    value: object = None
    failure: BaseException | None = None
    cancellation: asyncio.CancelledError | None = None

    @property
    def completed(self) -> bool:
        """Whether the statement ran to completion."""
        return self.state is _StatementState.COMPLETED

    @property
    def failed(self) -> bool:
        """Whether the statement raised."""
        return self.state is _StatementState.FAILED

    @property
    def unfinished(self) -> bool:
        """Whether the statement had not finished when the deadline passed."""
        return self.state is _StatementState.UNFINISHED


async def _run_to_outcome(
    step: Callable[[], Awaitable[object]],
) -> tuple[object, BaseException | None]:
    """Run *step* and return what it did, never raising it.

    Everything the step raises is returned, a ``KeyboardInterrupt``, a ``SystemExit`` and
    a ``CancelledError`` included, so the task running this never ends in an exception
    that asyncio would otherwise hand to the event loop. A ``CancelledError`` that comes
    out of the step is the step's own: whether the caller was cancelled is decided only by
    the await that waits for this task.

    Args:
        step: Zero-argument callable returning the awaitable to run. Calling it is part of
            the step, so a failure raised by the call itself is returned too.

    Returns:
        The step's value and ``None``, or ``None`` and what the step raised.

    """
    try:
        return await step(), None
    except BaseException as failure:  # noqa: BLE001 -- the outcome is returned, never lost
        return None, failure


class _Recovery:
    """One write unit's recovery: a single deadline, and the caller's cancellation so far.

    A unit creates one of these and runs every boundary and unwind statement of its own
    through :meth:`settle`. The deadline starts when the unit first sees a cancellation or
    a failure (:meth:`observe`, or a cancellation arriving while :meth:`settle` waits) and
    is ``timeout_seconds`` from then. It is set once: a repeated cancellation does not
    restart it, and a later statement does not get a deadline of its own. A unit that sees
    neither runs as if this were not there.

    Args:
        timeout_seconds: How long recovery may take once it starts, or ``None`` for no
            bound.
        clock: Seconds on a monotonic clock. Defaults to the running loop's. A test passes
            its own to drive the deadline without waiting.

    Attributes:
        cancellation: The last ``CancelledError`` any settled statement received, or
            ``None``.

    """

    __slots__ = ("_clock", "_expires_at", "_timeout_seconds", "cancellation")

    def __init__(
        self, timeout_seconds: float | None, *, clock: Callable[[], float] | None = None
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._clock = clock
        self._expires_at: float | None = None
        self.cancellation: asyncio.CancelledError | None = None

    def _now(self) -> float:
        if self._clock is not None:
            return self._clock()
        return asyncio.get_running_loop().time()

    def observe(self) -> None:
        """Start the deadline, once; later calls change nothing."""
        if self._timeout_seconds is not None and self._expires_at is None:
            self._expires_at = self._now() + self._timeout_seconds

    def remaining(self) -> float | None:
        """Return the seconds left, or ``None`` while the wait is unbounded.

        Returns:
            ``None`` before the deadline starts and when there is no bound; otherwise the
            time left, never below zero.

        """
        if self._expires_at is None:
            return None
        return max(0.0, self._expires_at - self._now())

    async def settle(self, step: Callable[[], Awaitable[object]]) -> _Settled:
        """Run one statement as its own task and report what it did, without raising it.

        The statement runs in a task of its own, so cancelling the caller never cancels it.
        While it is unfinished this keeps waiting through every further ``cancel()`` of the
        caller, until it finishes or the deadline passes. A cancellation that arrives
        starts the deadline if it has not started, is recorded on :attr:`cancellation` and
        on the result, and is not raised: the unit decides when to propagate it. Whether
        the caller was cancelled is read only from what the waiting await receives, so it
        holds whether or not the statement has finished by then, and a ``CancelledError``
        the statement raises itself is a failure of the statement, not a cancellation of
        the caller.

        When the deadline passes first, the statement is left running. Nothing here
        cancels it, so a later close of the connection still queues behind it. A deadline
        that has already passed when this is called starts nothing: the result is
        unfinished at once.

        Args:
            step: Zero-argument callable returning the awaitable to run, for example
                ``lambda: db.execute("RELEASE sp")`` or ``db.rollback``.

        Returns:
            How the statement ended, and the cancellation that arrived while waiting.

        """
        remaining = self.remaining()
        if remaining is not None and remaining <= 0.0:
            return _Settled(_StatementState.UNFINISHED)
        task = asyncio.ensure_future(_run_to_outcome(step))
        seen: asyncio.CancelledError | None = None
        while not task.done():
            remaining = self.remaining()
            if remaining is not None and remaining <= 0.0:
                break
            try:
                if remaining is None:
                    await asyncio.shield(task)
                else:
                    await asyncio.wait({task}, timeout=remaining)
            except asyncio.CancelledError as cancelled:
                if task.cancelled():
                    # The shield re-raises a cancellation of the statement's own task, which
                    # was cancelled by something other than the caller.
                    break
                seen = cancelled
                self.cancellation = cancelled
                self.observe()
        if not task.done():
            return _Settled(_StatementState.UNFINISHED, cancellation=seen)
        if task.cancelled():
            # Cancelled before it ever ran: nothing was executed.
            return _Settled(
                _StatementState.FAILED, failure=asyncio.CancelledError(), cancellation=seen
            )
        value, failure = task.result()
        if failure is not None:
            return _Settled(_StatementState.FAILED, failure=failure, cancellation=seen)
        return _Settled(_StatementState.COMPLETED, value=value, cancellation=seen)


async def _run_cleanup_step_quietly(
    step: Callable[[], Coroutine[Any, Any, object]],
    description: str,
    *,
    log_failure: Callable[[BaseException], None] | None = None,
) -> asyncio.CancelledError | None:
    """Run one cleanup statement, logging rather than raising a failure of its own.

    Generalises :func:`_close_quietly`'s shield-then-redraw technique (see
    that function's docstring for the full rationale) to an arbitrary
    cleanup statement -- a transaction rollback, a pragma restore -- rather
    than specifically a connection close. A migration cleanup that must run
    more than one such step in sequence (rollback, then restore a pragma)
    needs the same "log a failure here, don't let it replace what is already
    propagating" treatment for each step, and this is that treatment,
    written once -- shared across the infrastructure and CLI layers rather
    than copied. ``step`` is a zero-argument callable rather than an
    already-created coroutine so that a synchronous failure -- raised by
    calling it, before anything is scheduled -- is also caught here rather
    than escaping before the step is even in place.

    **The step's own failure and the caller's cancellation are told apart by
    where each came from, never by counting.** The step runs in a task of its
    own (:meth:`_Recovery.settle`), inside a wrapper that returns whatever the
    step raised as a tagged result. A ``CancelledError`` the step raised itself
    is therefore that step's failure, logged like any other, and the helper
    returns ``None`` so that the caller's later steps still run. The caller's
    cancellation is a ``CancelledError`` that the waiting ``await`` receives,
    whether or not the step has finished by the time it is handled. Reading
    ``current_task().cancelling()`` instead would not do: it counts the
    ``cancel()`` requests minus the ``uncancel()`` calls, so inside
    ``asyncio.timeout()`` or a ``TaskGroup`` it is already above zero when a
    step raises a ``CancelledError`` of its own.

    An ordinary failure of the step, and a ``CancelledError`` it raised itself,
    are logged and swallowed: the caller already knows an exception is
    propagating through it, and this step's own failure is secondary
    information, not the error to report. A cancellation delivered to *this*
    call while the step is in flight is different -- a control-flow signal, not
    an ordinary error -- so it is never swallowed. The call keeps waiting
    through every further request until the step has finished, and then
    returns the cancellation rather than raising it, so a caller running
    several steps in sequence can still finish the remaining ones before
    deciding which exception ultimately propagates. A ``KeyboardInterrupt``, a
    ``SystemExit`` or any other ``BaseException`` that is not a
    ``CancelledError`` is not a failure to log: it propagates.

    The default log line reads the cleanup exception once, through a guarded,
    non-absorbing description and a frame-only stack, matching this module's
    own ``_close_quietly``, instead of letting the standard traceback
    formatter render it a second, unguarded way with ``exc_info=True``. A
    caller whose logging needs to differ -- a different logger, as the CLI's
    ``_close_quietly``/``_rollback_quietly`` need -- passes ``log_failure``
    rather than this being forked into a second copy of the whole function.

    Args:
        step: Zero-argument callable returning the awaitable to run, e.g.
            ``self._db.rollback`` or ``lambda: self._db.execute("PRAGMA ...")``.
        description: Human-readable description of the step, used only in
            the default warning logged on a failure (ignored when
            ``log_failure`` is given).
        log_failure: Called with the cleanup step's own exception instead of
            the default warning, when the step fails with an ordinary
            exception or raises a ``CancelledError`` of its own. Never called
            for the caller's cancellation, nor for a ``KeyboardInterrupt`` or
            a ``SystemExit``.

    Returns:
        The ``CancelledError`` delivered to this call, if any. ``None`` when
        the step ran to completion -- successfully, by failing, or by raising a
        ``CancelledError`` of its own -- without this call itself being
        cancelled.

    Raises:
        BaseException: A ``KeyboardInterrupt``, a ``SystemExit`` or another
            ``BaseException`` that is neither an ``Exception`` nor a
            ``CancelledError``, raised by the step.

    """
    settled = await _Recovery(None).settle(step)
    failure = settled.failure
    if failure is None:
        return settled.cancellation
    if not isinstance(failure, Exception | asyncio.CancelledError):
        raise failure
    if log_failure is not None:
        log_failure(failure)
    else:
        _log_step_failure(description, failure)
    if settled.cancellation is not None:
        return settled.cancellation
    # See ``_close_quietly`` for why this matters: without a real
    # suspension point after the synchronous logging above, a
    # cancellation or SIGINT requested while this coroutine was running
    # synchronously would be silently dropped instead of reaching the
    # caller. One that lands here is returned like any other, not raised,
    # so that the caller's remaining steps still run.
    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError as cancelled:
        return cancelled
    return None


async def _wait_shielded(
    task: asyncio.Task[Any], *, timeout_seconds: float
) -> asyncio.CancelledError | None:
    """Wait for *task* for at most *timeout_seconds*, through any cancellation of the caller.

    The wait is a single :func:`asyncio.wait` waiter, awaited under :func:`asyncio.shield` and
    reused across every cancellation of the caller's await: the deadline is set once, and a
    repeated cancellation neither restarts it nor shortens it. A cancellation is returned, not
    raised, so the caller can finish its own cleanup first. Nothing here cancels *task*: the
    caller tells a finished task from one still running at the bound by ``task.done()``.

    This is the wait ``SqliteEngravaCore._drain_shielded`` makes for the physical close, without
    its handler over the waiter's result: ``asyncio.wait`` raises nothing but a cancellation of
    its own task, which the shield keeps from the waiter.

    Args:
        task: The already-scheduled task to wait for.
        timeout_seconds: The longest to wait for it.

    Returns:
        The last ``CancelledError`` raised into the caller's await, or ``None``.

    """
    waiter = asyncio.ensure_future(asyncio.wait({task}, timeout=timeout_seconds))
    cancelled: asyncio.CancelledError | None = None
    while not waiter.done():
        try:
            await asyncio.shield(waiter)
        except asyncio.CancelledError as cancel_exc:
            cancelled = cancel_exc
    if not waiter.cancelled():
        # Retrieved, so the waiter is never reported as an unretrieved exception.
        waiter.exception()
    return cancelled


async def _deliver_cancellation(
    cancellation: asyncio.CancelledError | None,
) -> asyncio.CancelledError | None:
    """Give a cancellation requested while the caller ran synchronously a place to land.

    See ``_close_quietly``: a ``cancel()`` that arrives while a coroutine runs synchronously, for
    example inside a log call, is delivered only at its next suspension point. A caller that then
    re-raises an error of its own would end without one, and the request would be dropped.

    Args:
        cancellation: The cancellation the caller already holds, if any.

    Returns:
        The cancellation delivered at the suspension point, else *cancellation*.

    """
    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError as cancelled:
        return cancelled
    return cancellation


#: The provider closes that have started and not finished. The event loop holds only a weak
#: reference to a task, so a close the caller stopped waiting for would otherwise be open to
#: garbage collection while it still runs, and its outcome would never be seen. Each task
#: removes itself when it finishes.
_RUNNING_PROVIDER_CLOSES: set[asyncio.Task[tuple[object, BaseException | None]]] = set()


@dataclasses.dataclass(frozen=True, slots=True)
class _ProviderClose:
    """What one bounded provider close left for its caller to act on.

    Attributes:
        cancellation: The last ``CancelledError`` the caller's own await received while it
            waited, or ``None``. The close does not raise it: the caller finishes its own
            cleanup first, then raises it.
        corrupt_record: The ``CorruptRecordError`` the provider's ``aclose()`` raised, or
            ``None``. A provider is user code that may read the store, so this error is
            handed to the caller rather than logged away; only the caller knows whether
            another exception is already propagating.

    """

    cancellation: asyncio.CancelledError | None = None
    corrupt_record: CorruptRecordError | None = None

    async def log_corrupt_record(
        self, log_failure: Callable[[BaseException], None] | None = None
    ) -> asyncio.CancelledError | None:
        """Log the damaged-record error by its fixed text, when there is one.

        For a caller whose own outcome must not be replaced by it. A cancellation requested
        while the line is logged is delivered at a suspension point and returned.

        Args:
            log_failure: Called with the error instead of the default warning.

        Returns:
            The cancellation of the caller, if one arrived, else ``None``.

        """
        if self.corrupt_record is None:
            return self.cancellation
        _provider_close_reporter(log_failure)(self.corrupt_record)
        return await _deliver_cancellation(self.cancellation)

    async def join(
        self,
        cancellation: asyncio.CancelledError | None,
        corrupt_record: CorruptRecordError | None,
    ) -> tuple[asyncio.CancelledError | None, CorruptRecordError | None]:
        """Combine this outcome with what the caller already holds back to raise.

        What the caller held first stays: the caller raises one cancellation and one
        damaged-record error, and a second damaged record is logged by its fixed text.

        Args:
            cancellation: The cancellation the caller already defers, if any.
            corrupt_record: The damaged-record error the caller already defers, if any.

        Returns:
            The cancellation and the damaged-record error the caller raises, in that order.

        """
        own_cancellation = self.cancellation
        if corrupt_record is not None:
            own_cancellation = await self.log_corrupt_record()
        return (
            cancellation if cancellation is not None else own_cancellation,
            corrupt_record if corrupt_record is not None else self.corrupt_record,
        )


def _provider_close_reporter(
    log_failure: Callable[[BaseException], None] | None,
) -> Callable[[BaseException], None]:
    """Return what logs a failed provider close: *log_failure*, or the core logger's warning."""
    if log_failure is not None:
        return log_failure
    return functools.partial(_log_step_failure, "closing the embedding provider")


def _provider_close_failure(
    task: asyncio.Task[tuple[object, BaseException | None]],
) -> BaseException | None:
    """Return what a finished provider-close task raised, or ``None`` when it did not fail."""
    if task.cancelled():
        # Cancelled before it ran: nothing was closed.
        return asyncio.CancelledError()
    _value, failure = task.result()
    return failure


def _observe_late_provider_close(
    task: asyncio.Task[tuple[object, BaseException | None]],
    *,
    report: Callable[[BaseException], None],
) -> None:
    """Done-callback for a provider close the caller stopped waiting for: log its failure once.

    A ``KeyboardInterrupt`` or ``SystemExit`` the close raised is re-raised, which hands it to
    the event loop as any interrupt raised by a callback is; every other failure, a damaged
    stored record included, is logged by its description.

    Args:
        task: The finished close task.
        report: Logs one failure.

    """
    failure = _provider_close_failure(task)
    if failure is None:
        return
    if not isinstance(failure, Exception | asyncio.CancelledError):
        raise failure
    report(failure)


async def _close_provider(
    provider: object | None,
    *,
    timeout_seconds: float,
    log_failure: Callable[[BaseException], None] | None = None,
) -> _ProviderClose:
    """Close *provider* if it has an ``aclose()``, waiting at most *timeout_seconds* for it.

    The one rule for closing an embedding provider that engrava built, shared by
    ``SqliteEngravaCore.close()``, a failed open and the CLI's ``restore``. ``aclose()`` is an
    optional capability (a plain ``getattr``): a provider without it, or ``None``, is a no-op.

    ``aclose()`` runs as a task of its own, and the wait is :func:`_wait_shielded`, so a
    cancellation of the caller, once or repeatedly, neither cancels it nor shortens the wait;
    it is returned for the caller to raise when its own cleanup is done. A task still running
    at the bound is not cancelled by this call: it stays in :data:`_RUNNING_PROVIDER_CLOSES` until
    it finishes (a caller that ends its event loop right after, as the one-shot ``restore``
    command does, has it cancelled by the runner), and its outcome is then observed by a
    done-callback, a failure logged once; a ``KeyboardInterrupt`` or ``SystemExit`` raised
    that late is not logged, the callback re-raises it, which hands it to the event loop.
    Within the bound, an ordinary ``Exception`` from ``aclose()`` is logged and changes
    nothing for the caller; a ``CorruptRecordError`` is returned; a ``KeyboardInterrupt`` or
    ``SystemExit`` propagates.

    Args:
        provider: The provider to close, or ``None``.
        timeout_seconds: The longest this call waits for ``aclose()``.
        log_failure: Called with a failure to log instead of the default warning under the
            core logger, for a caller whose records go to its own logger (the CLI's).

    Returns:
        The cancellation that arrived during the wait and the damaged-record error, if any.

    Raises:
        KeyboardInterrupt: If ``aclose()`` raised one.
        SystemExit: If ``aclose()`` raised one.

    """
    aclose = getattr(provider, "aclose", None)
    if not callable(aclose):
        return _ProviderClose()
    report = _provider_close_reporter(log_failure)
    task = asyncio.ensure_future(_run_to_outcome(aclose))
    _RUNNING_PROVIDER_CLOSES.add(task)
    task.add_done_callback(_RUNNING_PROVIDER_CLOSES.discard)
    cancellation = await _wait_shielded(task, timeout_seconds=timeout_seconds)
    if not task.done():
        task.add_done_callback(functools.partial(_observe_late_provider_close, report=report))
        return _ProviderClose(cancellation=cancellation)
    failure = _provider_close_failure(task)
    if failure is None:
        return _ProviderClose(cancellation=cancellation)
    if isinstance(failure, CorruptRecordError):
        return _ProviderClose(cancellation=cancellation, corrupt_record=failure)
    if not isinstance(failure, Exception | asyncio.CancelledError):
        raise failure
    report(failure)
    return _ProviderClose(cancellation=await _deliver_cancellation(cancellation))


async def _close_provider_quietly(
    provider: object | None,
    *,
    timeout_seconds: float,
    log_failure: Callable[[BaseException], None] | None = None,
) -> asyncio.CancelledError | None:
    """Close *provider* by :func:`_close_provider`, for a caller whose own outcome must stand.

    A damaged-record error from ``aclose()`` is logged by its fixed text instead of returned,
    so what the provider close does does not replace what the caller is already propagating,
    with one exception: a ``KeyboardInterrupt`` or ``SystemExit`` that ``aclose()`` raises
    before the bound propagates from here and replaces it.

    Args:
        provider: The provider to close, or ``None``.
        timeout_seconds: The longest this call waits for ``aclose()``.
        log_failure: See :func:`_close_provider`.

    Returns:
        The cancellation that arrived during the wait, or ``None``.

    """
    outcome = await _close_provider(
        provider, timeout_seconds=timeout_seconds, log_failure=log_failure
    )
    return await outcome.log_corrupt_record(log_failure)


async def _close_failed_open(
    db: aiosqlite.Connection,
    provider: object | None,
    *,
    timeout_seconds: float,
) -> None:
    """Close what an open that failed holds: the connection, then the provider it resolved.

    Called from the handler of the failure, which then re-raises it: neither close replaces
    that exception, except that a ``KeyboardInterrupt`` or ``SystemExit`` raised by the
    provider close before the bound propagates in its place. The provider is closed also when
    closing the connection raised a cancellation. A cancellation that arrives while the
    provider close is awaited is raised here, after the close ran, and outranks the failure
    being handled.

    Args:
        db: The connection the failed open made.
        provider: The provider the open resolved from configuration, or ``None``.
        timeout_seconds: The longest the provider close is awaited.

    Raises:
        asyncio.CancelledError: A cancellation of the caller, delivered while either close
            was awaited.

    """
    try:
        await _close_quietly(db)
    finally:
        cancellation = await _close_provider_quietly(provider, timeout_seconds=timeout_seconds)
    if cancellation is not None:
        raise cancellation
