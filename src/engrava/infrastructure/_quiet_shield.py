"""A shield for waits that read the awaited task's failure themselves.

``asyncio.shield`` on Python 3.14 logs a later failure of its inner through the loop's
exception handler when the inner is still pending at the moment the shield's own done callback
runs, which is when the waiting coroutine was cancelled. The sites that use this module wait
on a close or a creation and are cancelled while it is pending. The close site reads the
close's failure itself, in its drain, and reports it once. For the creation waits, the
cancelled waiter has already left, and the creator marks the failure retrieved. The extra
record is then one of asyncio's own, besides whatever the site reports.

:func:`_quiet_shield` does what ``asyncio.shield`` does on Python 3.11 to 3.13, and adds
nothing that logs. It is private to engrava.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from collections.abc import Awaitable

_T = TypeVar("_T")


def _loop_of(future: asyncio.Future[Any]) -> asyncio.AbstractEventLoop:
    """Return the loop of *future*: its ``get_loop()``, or else its ``_loop``.

    A future-like object that ``asyncio.ensure_future`` accepts may have no ``get_loop``. The
    ``_loop`` read is made after the handler has ended, as ``asyncio`` does it, so that nothing
    it runs sees the ``AttributeError`` as the exception being handled.
    """
    try:
        get_loop = future.get_loop
    except AttributeError:
        pass
    else:
        return get_loop()
    return future._loop  # noqa: SLF001 -- the attribute a future-like without get_loop has


def _list_the_waiter_as_awaiting(
    inner: asyncio.Future[Any], loop: asyncio.AbstractEventLoop
) -> None:
    """On Python 3.14 and later, list the current task as awaiting *inner*.

    The entry is discarded when *inner* ends. Before 3.14 the ``asyncio`` functions that do this
    do not exist, and nothing happens: not even the current-task lookup, which on 3.11 and 3.12
    hashes the loop, as ``asyncio.shield`` there never does.
    """
    add_awaited_by: Any = getattr(asyncio, "future_add_to_awaited_by", None)
    discard_awaited_by: Any = getattr(asyncio, "future_discard_from_awaited_by", None)
    if add_awaited_by is None or discard_awaited_by is None:
        return
    waiter = asyncio.current_task(loop)
    if waiter is not None:
        add_awaited_by(inner, waiter)
        inner.add_done_callback(lambda done: discard_awaited_by(done, waiter))


def _quiet_shield(awaitable: Awaitable[_T]) -> asyncio.Future[_T]:
    """Wait on *awaitable* so that cancelling the waiter does not cancel it, and log nothing.

    Python 3.11 to 3.13 ``asyncio.shield`` does the same, and so does this: an awaitable that is
    already done is returned as it is, with no suspension point. Otherwise the result is an
    outer future on the awaitable's loop, found through its ``get_loop()`` or else its ``_loop``,
    as ``asyncio.shield`` finds it. When the awaitable finishes, its outcome is copied to the
    outer future: a cancelled awaitable cancels it, an exception is set on it, and a result is
    set on it. If the awaitable finishes before the copying callback sees that the outer future
    was cancelled, its exception is only marked retrieved. If the outer future's own callback
    runs first, while the awaitable is still pending, the copying callback is taken off again,
    and a later failure of the awaitable is for its owner to read, as with ``asyncio.shield``.

    Python 3.14's ``asyncio.shield`` also adds a callback that logs the awaitable's later
    failure when it is still pending as the outer future ends. This does not.

    On Python 3.14 and later the waiting task is also listed in the awaitable's awaited-by set,
    through the public ``asyncio`` functions that do it for ``asyncio.shield``, for call-graph
    introspection. Before 3.14 those functions do not exist and nothing is registered.

    Args:
        awaitable: A coroutine, task or future to wait on.

    Returns:
        The awaitable itself when it is already done, else an outer future to await.

    """
    inner = asyncio.ensure_future(awaitable)
    if inner.done():
        return inner
    loop = _loop_of(inner)
    outer: asyncio.Future[_T] = loop.create_future()
    _list_the_waiter_as_awaiting(inner, loop)

    def copy_outcome(done: asyncio.Future[_T]) -> None:
        if outer.cancelled():
            if not done.cancelled():
                done.exception()
            return
        if done.cancelled():
            outer.cancel()
            return
        failure = done.exception()
        if failure is not None:
            outer.set_exception(failure)
        else:
            outer.set_result(done.result())

    def outer_is_done(_: asyncio.Future[_T]) -> None:
        if not inner.done():
            inner.remove_done_callback(copy_outcome)

    inner.add_done_callback(copy_outcome)
    outer.add_done_callback(outer_is_done)
    return outer
