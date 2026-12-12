"""A shield for waits that read the awaited task's failure themselves.

``asyncio.shield`` from Python 3.14.0 to 3.14.8 logs a later failure of its inner through the
loop's exception handler when the inner is still pending at the moment the shield's own done
callback runs, which is when the waiting coroutine was cancelled. The sites that use this module
wait on a close or a creation and are cancelled while it is pending. The close site reads the
close's failure itself, in its drain, and reports it once. For the creation waits, the
cancelled waiter has already left, and the creator marks the failure retrieved. The extra
record is then one of asyncio's own, besides whatever the site reports. From 3.14.9 the shield
no longer logs.

:func:`_quiet_shield` does what ``asyncio.shield`` does on Python 3.11 to 3.13, and adds
nothing that logs. On 3.14 it also lists its outer future in the awaitable's awaited-by set
while it waits, as ``asyncio.shield`` does from 3.14.11. It is private to engrava.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

_T = TypeVar("_T")
_AwaitedBy: TypeAlias = "Callable[[asyncio.Future[Any], asyncio.Future[Any]], None]"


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


def _nothing(future: asyncio.Future[Any], waiter: asyncio.Future[Any]) -> None:
    """Stand in for the awaited-by functions where ``asyncio`` has none."""


def _awaited_by_functions() -> tuple[_AwaitedBy, _AwaitedBy]:
    """Return ``asyncio``'s add and discard functions for the awaited-by set.

    They are public from Python 3.14. Before that both are :func:`_nothing`: nothing is
    registered, and there is no current-task lookup either, which on 3.11 and 3.12 hashes the
    loop, as ``asyncio.shield`` there never does.
    """
    add_awaited_by: _AwaitedBy | None = getattr(asyncio, "future_add_to_awaited_by", None)
    discard_awaited_by: _AwaitedBy | None = getattr(asyncio, "future_discard_from_awaited_by", None)
    if add_awaited_by is None or discard_awaited_by is None:
        return _nothing, _nothing
    return add_awaited_by, discard_awaited_by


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

    ``asyncio.shield`` from Python 3.14.0 to 3.14.8 also adds a callback that logs the
    awaitable's later failure when it is still pending as the outer future ends. 3.14.9 and later
    do not, and this never does.

    On Python 3.14 and later the outer future is listed in the awaitable's awaited-by set while
    the wait lasts, as ``asyncio.shield`` does from 3.14.11, through the public ``asyncio``
    functions, where asyncio records it. Call-graph introspection then shows the waiting task
    through the outer future. The entry is discarded when the awaitable ends or when the outer
    future ends first. Before 3.14 those functions do not exist and nothing is registered.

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
    add_awaited_by, discard_awaited_by = _awaited_by_functions()
    add_awaited_by(inner, outer)

    def copy_outcome(done: asyncio.Future[_T]) -> None:
        discard_awaited_by(done, outer)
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
            discard_awaited_by(inner, outer)

    inner.add_done_callback(copy_outcome)
    outer.add_done_callback(outer_is_done)
    return outer
