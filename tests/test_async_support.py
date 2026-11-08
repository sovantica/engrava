"""The structured-gather helper leaves nothing pending, and no test gathers any other way.

``tests/_async_support.py`` runs coroutines under ``asyncio.TaskGroup``. These tests pin the
two promises the tests that use it rely on: results come back in argument order, and a child
that fails cancels and awaits its siblings before the failure leaves the call. A source scan
then requires every ``asyncio.gather`` in ``tests/`` to pass ``return_exceptions=True`` or to
be one of the few that clean up their own tasks in a ``finally``. The last test pins the same
rule for the cancellation spy in ``tests/_cancel_unit_support.py``: leaving its block ends
every task it started.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest

from tests._async_support import gather_structured
from tests._cancel_unit_support import (
    outcome_of,
    parked,
    run_in_task,
    starts,
    store_on_file,
    thought,
)

_TESTS_DIR = Path(__file__).resolve().parent

#: ``(file under tests/, test function)`` of each ``asyncio.gather`` that passes no
#: ``return_exceptions=True`` and stays that way: each holds its own tasks and cancels
#: and drains them in a ``finally``.
_KEPT_UNGUARDED_GATHERS = frozenset(
    {
        (
            "test_dreaming_activation.py",
            "test_the_flush_that_lost_the_race_does_not_touch_the_database",
        ),
        (
            "test_outer_rollback_recovery.py",
            "test_writer_already_queued_on_failed_window_is_refused",
        ),
    }
)


async def test_results_come_back_in_argument_order() -> None:
    """Children that finish in reverse still return their results by position."""
    finished_in: list[str] = []

    async def child(name: str, suspensions: int) -> str:
        for _ in range(suspensions):
            await asyncio.sleep(0)
        finished_in.append(name)
        return name

    results = await gather_structured(child("slow", 5), child("fast", 0), child("middle", 2))

    assert finished_in == ["fast", "middle", "slow"]
    assert results == ("slow", "fast", "middle")


async def test_children_start_in_argument_order() -> None:
    """The first suspension-free step of each child runs in the order the children were passed."""
    started: list[str] = []

    async def child(name: str) -> None:
        started.append(name)

    await gather_structured(child("first"), child("second"), child("third"))

    assert started == ["first", "second", "third"]


async def test_a_failing_child_leaves_no_pending_sibling() -> None:
    """A child that fails cancels and awaits its sibling before the failure leaves the call."""
    sibling_parked = asyncio.Event()
    sibling_tasks: list[asyncio.Task[None]] = []

    async def sibling() -> None:
        current = asyncio.current_task()
        assert current is not None
        sibling_tasks.append(current)
        sibling_parked.set()
        await asyncio.Event().wait()  # parked until cancelled

    async def failing_child() -> None:
        await sibling_parked.wait()
        msg = "the child failed"
        raise ValueError(msg)

    # Bounded: a helper that did not cancel the parked sibling would otherwise wait on it forever.
    async with asyncio.timeout(5):
        with pytest.raises(ExceptionGroup) as caught:
            await gather_structured(failing_child(), sibling())

    assert [type(error) for error in caught.value.exceptions] == [ValueError]
    assert len(sibling_tasks) == 1
    assert sibling_tasks[0].done(), "the sibling was left pending"
    assert sibling_tasks[0].cancelled()
    others = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    assert not [task for task in others if not task.done()]


def _enclosing_function_names(tree: ast.AST) -> dict[ast.AST, str]:
    """Map every node to the name of the nearest function that contains it."""
    names: dict[ast.AST, str] = {}

    def visit(node: ast.AST, current: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            current = node.name
        names[node] = current
        for child in ast.iter_child_nodes(node):
            visit(child, current)

    visit(tree, "")
    return names


def _is_a_gather_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    function = node.func
    name = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
    return name == "gather"


def _passes_return_exceptions(call: ast.Call) -> bool:
    return any(
        keyword.arg == "return_exceptions"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for keyword in call.keywords
    )


def _unguarded_gathers() -> set[tuple[str, str]]:
    """Return ``(file, function)`` for every ``gather`` call in ``tests/`` without the guard."""
    found: set[tuple[str, str]] = set()
    for path in sorted(_TESTS_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        names = _enclosing_function_names(tree)
        found.update(
            (path.relative_to(_TESTS_DIR).as_posix(), names[node])
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and _is_a_gather_call(node)
            and not _passes_return_exceptions(node)
        )
    return found


def test_no_unguarded_gather_remains_outside_the_kept_ones() -> None:
    """A test that expects every child to succeed uses ``gather_structured``.

    ``asyncio.gather`` without ``return_exceptions=True`` leaves a sibling running when a
    child fails. Every such call in ``tests/`` is either one of the two that cancel and
    drain their own tasks, or it is rewritten to use the helper.
    """
    unguarded = _unguarded_gathers()

    assert unguarded == _KEPT_UNGUARDED_GATHERS, (
        f"unguarded gathers not in the kept set: {sorted(unguarded - _KEPT_UNGUARDED_GATHERS)}; "
        f"kept entries that no longer match a gather: "
        f"{sorted(_KEPT_UNGUARDED_GATHERS - unguarded)}"
    )


def test_the_scan_sees_a_guarded_and_an_unguarded_gather() -> None:
    """The scan tells the two apart, so an empty result is not a scan that sees nothing."""
    source = (
        "import asyncio\n"
        "async def guarded():\n"
        "    await asyncio.gather(a(), return_exceptions=True)\n"
        "async def bare():\n"
        "    await asyncio.gather(a(), b())\n"
        "async def imported():\n"
        "    await gather(a())\n"
    )
    tree = ast.parse(source)
    names = _enclosing_function_names(tree)

    unguarded = {
        names[node]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _is_a_gather_call(node)
        and not _passes_return_exceptions(node)
    }

    assert unguarded == {"bare", "imported"}


async def test_leaving_a_parked_block_ends_every_task_the_spy_started(tmp_path: Path) -> None:
    """The statement spy owns the tasks it starts: none is still pending after its block."""
    async with store_on_file(tmp_path / "spy.db") as (conn, store):
        async with parked(conn, starts("BEGIN")) as watch:
            call = run_in_task(store.create_thought(thought("t-1")))
            await watch.wait_queued(call)
            spy_tasks = list(watch._tasks)
            assert len(spy_tasks) == 1
            assert not spy_tasks[0].done(), "the gate task should still be waiting on the worker"

        assert all(task.done() for task in spy_tasks), "a task the spy started was left pending"
        assert await outcome_of(call) is None
