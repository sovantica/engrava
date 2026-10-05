"""Shared "run one cleanup step quietly" helper for the core collaborators.

Moved out of ``engrava_core.py`` unchanged. Used by
:class:`~engrava.infrastructure.sqlite.core.migrator.CoreSchemaMigrator`'s
FK-recreate and post-recreate-cleanup steps, and by the CLI layer, each of
which must run a rollback or a pragma restore without letting an ordinary
failure there replace whichever exception is already propagating through it.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from engrava.infrastructure.sqlite.core._logging import CORE_LOGGER_NAME

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

logger = logging.getLogger(CORE_LOGGER_NAME)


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
    than copied, unlike :func:`_close_quietly` and its CLI counterpart
    (:mod:`engrava.cli.main`'s own ``_close_quietly``), which are separate
    copies. ``step`` is a zero-argument callable rather than an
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

    The default log line is a plain ``exc_info=True`` warning, matching this
    module's own ``_close_quietly``. A caller whose logging needs to differ
    -- a different logger, or a message shape like the CLI's own
    ``_close_quietly``/``_rollback_quietly``, which reads the cleanup
    exception once through a guarded, non-absorbing description instead of
    letting the standard traceback formatter render it a second, unguarded
    way -- passes ``log_failure`` rather than this being forked into a
    second copy of the whole function.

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
        except Exception as cleanup_exc:
            if log_failure is not None:
                log_failure(cleanup_exc)
            else:
                logger.warning("Error %s during cleanup", description, exc_info=True)
        return exc
    except Exception as cleanup_exc:
        if log_failure is not None:
            log_failure(cleanup_exc)
        else:
            logger.warning("Error %s during cleanup", description, exc_info=True)
        # See ``_close_quietly`` for why this matters: without a real
        # suspension point after the synchronous logging above, a
        # cancellation or SIGINT requested while this coroutine was running
        # synchronously would be silently dropped instead of reaching the
        # caller.
        await asyncio.sleep(0)
    return None
