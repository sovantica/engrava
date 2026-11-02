"""Shared "run one cleanup step quietly" helpers for the core collaborators.

:func:`_run_cleanup_step_quietly` was moved out of ``engrava_core.py``. Used by
:class:`~engrava.infrastructure.sqlite.core.migrator.CoreSchemaMigrator`'s
FK-recreate and post-recreate-cleanup steps, and by the CLI layer, each of
which must run a rollback or a pragma restore without letting an ordinary
failure there replace whichever exception is already propagating through it.

:func:`_close_quietly` is the same technique for closing a connection. It is the
one implementation behind the store, the service manager, the benchmarks and the
CLI, which differ only in the logger their warning goes to.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from engrava.infrastructure.exception_text import _describe_for_log, _frame_only_stack
from engrava.infrastructure.sqlite.core._logging import CORE_LOGGER_NAME

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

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


def _log_step_failure(description: str, step_exc: Exception) -> None:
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
    the close abandoned mid-way with aiosqlite's non-daemon worker thread
    still alive. The close is run as its own task and shielded so that
    cancelling *this* coroutine does not also cancel the close itself;
    the shield alone would not be enough, though, since it only stops the
    cancellation from reaching the close, not from being re-thrown into
    this coroutine before the close finishes running. So on cancellation
    this explicitly awaits the same task again -- now cancellation-proof,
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
        await asyncio.shield(close_task)
    except asyncio.CancelledError:
        try:
            await close_task
        except Exception as close_exc:  # noqa: BLE001
            report(close_exc)
        raise
    except Exception as close_exc:  # noqa: BLE001
        report(close_exc)
        await asyncio.sleep(0)


async def _run_cleanup_step_quietly(
    step: Callable[[], Coroutine[Any, Any, object]],
    description: str,
    *,
    log_failure: Callable[[Exception], None] | None = None,
) -> asyncio.CancelledError | None:
    """Run one cleanup statement, logging rather than raising an ordinary failure.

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
    than escaping before the shield is even in place.

    An ordinary failure (not a cancellation) is logged and swallowed: the
    caller already knows an exception is propagating through it, and this
    step's own failure is secondary information, not the error to report. A
    cancellation delivered to *this* call while the step is in flight is
    different -- a control-flow signal, not an ordinary error -- so it is
    never swallowed. It is returned rather than raised so a caller running
    several steps in sequence can still finish the remaining ones before
    deciding which exception ultimately propagates.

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
            the default warning logged on an ordinary failure (ignored when
            ``log_failure`` is given).
        log_failure: Called with the cleanup step's own exception instead of
            the default warning, when the step fails with an ordinary
            (non-cancellation) exception. Never called for a cancellation.

    Returns:
        The ``CancelledError`` delivered to this call, if any. ``None`` when
        the step ran to completion -- successfully or not -- without this
        call itself being cancelled.

    """
    try:
        task = asyncio.ensure_future(step())
        await asyncio.shield(task)
    except asyncio.CancelledError as exc:
        try:
            await task
        except Exception as cleanup_exc:  # noqa: BLE001
            if log_failure is not None:
                log_failure(cleanup_exc)
            else:
                _log_step_failure(description, cleanup_exc)
        return exc
    except Exception as cleanup_exc:  # noqa: BLE001
        if log_failure is not None:
            log_failure(cleanup_exc)
        else:
            _log_step_failure(description, cleanup_exc)
        # See ``_close_quietly`` for why this matters: without a real
        # suspension point after the synchronous logging above, a
        # cancellation or SIGINT requested while this coroutine was running
        # synchronously would be silently dropped instead of reaching the
        # caller.
        await asyncio.sleep(0)
    return None
