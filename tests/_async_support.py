"""Structured concurrency for tests that run coroutines side by side.

``asyncio.gather`` called without ``return_exceptions=True`` returns the first
failure to its caller and leaves every other child running. A test that parks one
child on an event the other must set then hangs, or leaves a task pending past the
test, instead of failing where the defect is. :func:`gather_structured` runs the
same coroutines under ``asyncio.TaskGroup``: a failing child cancels and awaits its
siblings before the failure propagates.

Use it where every child is expected to succeed. A test that expects a child to
fail keeps ``asyncio.gather(..., return_exceptions=True)`` and inspects each
outcome.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, TypeVar, overload

if TYPE_CHECKING:
    from collections.abc import Coroutine

_T = TypeVar("_T")
_T1 = TypeVar("_T1")
_T2 = TypeVar("_T2")
_T3 = TypeVar("_T3")


@overload
async def gather_structured(
    first: Coroutine[Any, Any, _T1],
    second: Coroutine[Any, Any, _T2],
    /,
) -> tuple[_T1, _T2]: ...


@overload
async def gather_structured(
    first: Coroutine[Any, Any, _T1],
    second: Coroutine[Any, Any, _T2],
    third: Coroutine[Any, Any, _T3],
    /,
) -> tuple[_T1, _T2, _T3]: ...


@overload
async def gather_structured(*coroutines: Coroutine[Any, Any, _T]) -> tuple[_T, ...]: ...


async def gather_structured(*coroutines: Coroutine[Any, Any, Any]) -> tuple[Any, ...]:
    """Run *coroutines* concurrently and return their results in argument order.

    The children start in argument order, as with ``asyncio.gather``. When one
    fails, the others are cancelled and awaited before the failure leaves this
    call, so nothing is left pending. A failure surfaces as an
    ``ExceptionGroup``, which pytest renders in full.

    Args:
        *coroutines: The coroutines to run. A site that holds a task passes the
            coroutine the task was made from.

    Returns:
        Each coroutine's result, in the order the coroutines were passed.

    Raises:
        ExceptionGroup: When any coroutine raised.

    """
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(coroutine) for coroutine in coroutines]
    return tuple(task.result() for task in tasks)
