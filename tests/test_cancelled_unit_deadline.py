"""One recovery deadline bounds a write unit's wait for the worker, however it is cancelled.

A unit that waits for a queued statement waits for the worker. A worker that never answers must
not hold the call, and the store's write lock, forever. The deadline starts when the unit first
sees a cancellation or a failure, is ``close_timeout_seconds`` from then, and covers every later
boundary and unwind statement of that unit. A repeated ``cancel()`` neither ends the wait nor
renews the deadline, and an unfinished statement quarantines the store and lets the cancellation
(or the original error) propagate.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import pytest

from engrava import ConnectionQuarantinedError, ThoughtNotFoundError
from engrava.infrastructure.sqlite.core._cleanup import _Settled, _StatementState
from tests._cancel_unit_support import (
    cancel_while_queued,
    drain,
    durable_rows,
    outcome_of,
    parked,
    run_in_task,
    starts,
    store_on_file,
    thought,
)

if TYPE_CHECKING:
    from pathlib import Path

_THOUGHTS = "SELECT thought_id FROM thought ORDER BY thought_id"


async def test_a_worker_that_does_not_answer_in_time_quarantines_the_store(
    tmp_path: Path,
) -> None:
    deadline = 0.2
    path = tmp_path / "store.db"
    async with store_on_file(path, close_timeout_seconds=deadline) as (conn, store):
        async with parked(conn, starts("BEGIN")) as watch:
            task = run_in_task(store.create_thought(thought("t-new")))
            await watch.wait_queued(task)
            started = time.monotonic()
            task.cancel()
            # The gate stays shut: the worker never answers within the deadline.
            outcome = await outcome_of(task)
            waited = time.monotonic() - started

            assert store._connection_quarantined
            assert store._quarantine_reason == "insert_new_thought_row could not settle its BEGIN"
            assert isinstance(outcome, asyncio.CancelledError)
            assert waited >= deadline * 0.9, "the call stopped waiting before the deadline"
            with pytest.raises(ConnectionQuarantinedError):
                await store.get_thought("t-new")
        assert durable_rows(path, _THOUGHTS) == []


async def test_a_second_cancel_while_the_statement_is_queued_does_not_end_the_wait(
    tmp_path: Path,
) -> None:
    path = tmp_path / "store.db"
    async with store_on_file(path, close_timeout_seconds=30.0) as (conn, store):
        async with parked(conn, starts("BEGIN")) as watch:
            task = run_in_task(store.create_thought(thought("t-new")))
            finished_before_the_worker_answered = await cancel_while_queued(task, watch, cancels=2)
            outcome = await outcome_of(task)
            await drain(conn)

            assert conn.in_transaction is False
            assert not store._connection_quarantined
            assert finished_before_the_worker_answered is False
            assert isinstance(outcome, asyncio.CancelledError)
        assert durable_rows(path, _THOUGHTS) == []


async def test_the_whole_recovery_of_a_unit_shares_one_deadline(tmp_path: Path) -> None:
    """A settled ``BEGIN`` whose rollback queues behind a long read has what is left of it."""
    deadline = 1.0
    answered_after = 0.6 * deadline
    path = tmp_path / "store.db"
    async with store_on_file(path, close_timeout_seconds=deadline) as (conn, store):
        loop = asyncio.get_running_loop()
        # The worker runs the held BEGIN once the gate opens, then blocks on a long read.
        async with parked(conn, starts("BEGIN"), then_hold=True) as watch:
            first = run_in_task(store.create_thought(thought("t-1")))
            await watch.wait_queued(first)
            # A second writer, queued on the store's write lock behind the first call.
            second = run_in_task(store.create_thought(thought("t-2")))
            await asyncio.sleep(0)

            cancelled_at = loop.time()
            first.cancel()
            await asyncio.sleep(answered_after)
            watch.release()
            first_outcome = await outcome_of(first)
            first_done = loop.time() - cancelled_at
            second_outcome = await outcome_of(second)
            second_done = loop.time() - cancelled_at
            watch.release_hold()

            assert store._connection_quarantined
            assert (
                store._quarantine_reason == "insert_new_thought_row could not settle its rollback"
            )
            assert isinstance(first_outcome, asyncio.CancelledError)
            assert isinstance(second_outcome, ConnectionQuarantinedError)
            # One deadline from the first cancellation: the time the BEGIN took was part of it.
            margin = 0.35
            assert deadline * 0.9 <= first_done <= deadline + margin
            assert second_done <= deadline + margin


async def test_an_unfinished_unwind_statement_lets_the_original_error_propagate(
    tmp_path: Path,
) -> None:
    """The deadline also starts at a failure: with no cancellation the original error is raised."""
    path = tmp_path / "store.db"
    async with store_on_file(path, close_timeout_seconds=0.2) as (conn, store):
        await store.create_thought(thought("t-1"))

        async def fails(*args: object, **kwargs: object) -> None:
            msg = "body failed"
            raise RuntimeError(msg)

        store._read_back_thought = fails  # type: ignore[method-assign, assignment]
        async with parked(conn, starts("ROLLBACK TO")) as watch:
            task = run_in_task(store.update_thought("t-1", content="changed"))
            await watch.wait_queued(task)
            outcome = await outcome_of(task)

            assert store._connection_quarantined
            assert store._quarantine_reason == (
                "update_thought_readback could not settle its ROLLBACK TO"
            )
            assert isinstance(outcome, RuntimeError)
            assert str(outcome) == "body failed"


class TestConcludingASettledStatement:
    """What a unit does with the outcome of one entry or exit statement, branch by branch."""

    async def test_a_clean_completion_returns(self, tmp_path: Path) -> None:
        async with store_on_file(tmp_path / "store.db") as (_conn, store):
            await store._conclude_statement(
                _Settled(_StatementState.COMPLETED), unit="a_unit", what="BEGIN"
            )

            assert not store._connection_quarantined

    async def test_a_completion_the_caller_was_cancelled_during_raises_the_cancellation(
        self, tmp_path: Path
    ) -> None:
        cancellation = asyncio.CancelledError("the caller's")
        async with store_on_file(tmp_path / "store.db") as (_conn, store):
            with pytest.raises(asyncio.CancelledError) as caught:
                await store._conclude_statement(
                    _Settled(_StatementState.COMPLETED, cancellation=cancellation),
                    unit="a_unit",
                    what="BEGIN",
                )

            assert not store._connection_quarantined
            assert caught.value is cancellation

    @pytest.mark.parametrize(
        ("failure", "cancelled", "expected"),
        [
            (OSError("ordinary"), False, "failure"),
            (OSError("ordinary"), True, "cancellation"),
            (KeyboardInterrupt(), True, "failure"),
            (asyncio.CancelledError("its own"), True, "failure"),
        ],
        ids=["failure", "cancellation-outranks-ordinary", "interrupt-outranks", "own-outranks"],
    )
    async def test_a_failure_is_raised_unless_the_caller_was_cancelled_too(
        self, failure: BaseException, cancelled: bool, expected: str, tmp_path: Path
    ) -> None:
        cancellation = asyncio.CancelledError("the caller's")
        settled = _Settled(
            _StatementState.FAILED,
            failure=failure,
            cancellation=cancellation if cancelled else None,
        )
        async with store_on_file(tmp_path / "store.db") as (_conn, store):
            with pytest.raises(BaseException) as caught:
                await store._conclude_statement(settled, unit="a_unit", what="BEGIN")

            assert not store._connection_quarantined
            assert caught.value is (failure if expected == "failure" else cancellation)

    async def test_an_unfinished_statement_quarantines_and_raises_the_cancellation(
        self, tmp_path: Path
    ) -> None:
        cancellation = asyncio.CancelledError("the caller's")
        async with store_on_file(tmp_path / "store.db") as (_conn, store):
            with pytest.raises(asyncio.CancelledError) as caught:
                await store._conclude_statement(
                    _Settled(_StatementState.UNFINISHED, cancellation=cancellation),
                    unit="a_unit",
                    what="BEGIN",
                )

            assert store._connection_quarantined
            assert store._quarantine_reason == "a_unit could not settle its BEGIN"
            assert caught.value is cancellation

    async def test_an_unfinished_statement_with_no_cancellation_raises_a_timeout(
        self, tmp_path: Path
    ) -> None:
        """Reachable only if a unit started its deadline before the statement."""
        async with store_on_file(tmp_path / "store.db") as (_conn, store):
            with pytest.raises(TimeoutError, match="a_unit could not settle its BEGIN"):
                await store._conclude_statement(
                    _Settled(_StatementState.UNFINISHED), unit="a_unit", what="BEGIN"
                )

            assert store._connection_quarantined
            assert store._quarantine_reason == "a_unit could not settle its BEGIN"


class TestTheControllerNeverWaitsForeverOnACallThatEndedEarly:
    """A call that fails before its statement is queued fails the test; it does not hang it."""

    async def test_the_wait_for_the_statement_ends_when_the_call_does(self, tmp_path: Path) -> None:
        async with (
            store_on_file(tmp_path / "store.db") as (conn, store),
            parked(conn, starts("BEGIN")) as watch,
        ):
            # The thought does not exist, so the call raises before it issues a BEGIN.
            task = run_in_task(store.update_thought("missing", content="changed"))

            with pytest.raises(pytest.fail.Exception, match="ended before its statement"):
                await watch.wait_queued(task)

            assert isinstance(await outcome_of(task), ThoughtNotFoundError)
