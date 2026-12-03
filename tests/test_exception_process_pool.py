"""An engrava error raised in a worker process reaches the parent with its type and attributes.

``concurrent.futures.ProcessPoolExecutor`` sends the worker's exception back through pickle. The
pool here uses the ``spawn`` start method, so the worker is a fresh interpreter that imports
engrava on its own, as a task queue's worker would.

Every wait in this file is bounded. The pool is never used as a context manager, because leaving
that block waits for the workers without a limit. ``run_in_workers`` waits for the results up to a
timeout and then, in a ``finally``, terminates, kills and joins every worker it started, each join
bounded, before the non-blocking shutdown, and after it waits, bounded too, until none of them is
still listed as a child. A worker that never returns costs the timeout plus that bounded cleanup.
"""

from __future__ import annotations

import multiprocessing
import signal
import time
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from engrava import ThoughtNotFoundError, WriteContentionError

if TYPE_CHECKING:
    from collections.abc import Callable
    from multiprocessing.process import BaseProcess

#: Generous: a spawned worker has to start an interpreter and import the package.
WORKER_TIMEOUT_SECONDS = 120.0

#: The longest the cleanup waits for one worker to exit after it was told to.
STOP_BOUND_SECONDS = 2.0

#: How long the stalled worker sleeps, far beyond any bound used here.
STALL_SECONDS = 600.0

NOTE = "raised in a worker"


def _thought_not_found() -> ThoughtNotFoundError:
    return ThoughtNotFoundError("t-42")


def _write_contention() -> WriteContentionError:
    return WriteContentionError(operation="create_thought", attempts=7)


#: The errors the worker raises, by name. The test builds the same ones to compare.
BUILDERS: dict[str, Callable[[], Exception]] = {
    "thought_not_found": _thought_not_found,
    "write_contention": _write_contention,
}


def decorated(name: str) -> Exception:
    """Build the named error with a caller-added attribute and a note."""
    error = BUILDERS[name]()
    error.request_id = f"req-{name}"  # type: ignore[attr-defined]
    error.add_note(NOTE)
    return error


def raise_in_worker(name: str) -> None:
    """Raise the named error; this runs in the worker process."""
    raise decorated(name)


def stall_in_worker(ready_path: str) -> None:
    """Note that the worker is running, then never return; this runs in the worker process."""
    Path(ready_path).write_text("ready", encoding="utf-8")
    time.sleep(STALL_SECONDS)


def stall_ignoring_sigterm_in_worker(ready_path: str) -> None:
    """Like ``stall_in_worker`` but survive ``terminate()``, so only ``kill()`` stops it."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    stall_in_worker(ready_path)


def stop_workers(workers: list[BaseProcess]) -> None:
    """Terminate, then kill, then reap every worker; each wait is bounded."""
    for worker in workers:
        worker.terminate()
    for worker in workers:
        worker.join(STOP_BOUND_SECONDS)
    for worker in workers:
        if worker.is_alive():
            worker.kill()
            worker.join(STOP_BOUND_SECONDS)


def started_since(before: set[BaseProcess]) -> list[BaseProcess]:
    """The children listed now that were not listed in ``before``."""
    return [worker for worker in multiprocessing.active_children() if worker not in before]


def reap_workers(before: set[BaseProcess]) -> None:
    """Wait until no child started since ``before`` is listed, for at most ``STOP_BOUND_SECONDS``.

    A stopped worker can stay listed for a moment after ``stop_workers`` and the executor's
    shutdown. The executor's manager thread reaps a worker that dies, too, and the exit is
    recorded on the process object only after that thread's own ``waitpid`` returns; a ``join``
    that loses the race finds nothing to wait for, so it returns at once with the worker still
    listed. A worker that is still running after the stop pass stays listed, and the caller's
    check on the children reports it once the bound has passed.
    """
    deadline = time.monotonic() + STOP_BOUND_SECONDS
    while started_since(before) and time.monotonic() < deadline:
        time.sleep(0.005)


def run_in_workers(
    tasks: list[tuple[Callable[..., object], tuple[object, ...]]], timeout: float
) -> list[BaseException | None]:
    """Run each task in a spawned worker and return what each raised, in order.

    Waits for all the tasks together for at most ``timeout`` seconds and raises ``TimeoutError``
    if any is still running. Whatever happens, every worker started here is stopped and reaped
    before this returns, and the executor is shut down without waiting.
    """
    before = set(multiprocessing.active_children())
    pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    try:
        futures = [pool.submit(function, *arguments) for function, arguments in tasks]
        _, pending = wait(futures, timeout=timeout)
        if pending:
            message = f"{len(pending)} of {len(futures)} tasks did not finish within {timeout}s"
            raise TimeoutError(message)
        return [future.exception(timeout=0) for future in futures]
    finally:
        stop_workers(started_since(before))
        pool.shutdown(wait=False, cancel_futures=True)
        reap_workers(before)


def test_errors_raised_in_a_worker_arrive_with_their_type_and_attributes() -> None:
    names = sorted(BUILDERS)
    before = set(multiprocessing.active_children())

    results = run_in_workers([(raise_in_worker, (name,)) for name in names], WORKER_TIMEOUT_SECONDS)

    for name, error in zip(names, results, strict=True):
        expected = decorated(name)
        assert error is not None, name
        assert type(error) is type(expected), name
        assert error.args == expected.args, name
        assert str(error) == str(expected), name
        assert error.__dict__ == expected.__dict__, name
        assert error.request_id == f"req-{name}", name  # type: ignore[attr-defined]
        assert error.__notes__ == [NOTE], name
    assert set(multiprocessing.active_children()) <= before


@pytest.mark.parametrize(
    "stall",
    [stall_in_worker, stall_ignoring_sigterm_in_worker],
    ids=["sleeping", "ignoring-sigterm"],
)
def test_a_stalled_worker_costs_the_timeout_and_leaves_no_child(
    stall: Callable[[str], None], tmp_path: Path
) -> None:
    """The wait is bounded: the cleanup stops a worker that never returns, even one that
    ignores ``terminate()``.
    """
    timeout = 3.0
    ready = tmp_path / "ready"
    before = set(multiprocessing.active_children())

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="did not finish"):
        run_in_workers([(stall, (str(ready),))], timeout)
    elapsed = time.monotonic() - started

    assert elapsed < timeout + 2 * STOP_BOUND_SECONDS + 1.0
    assert set(multiprocessing.active_children()) <= before
    if not ready.exists():
        pytest.skip("the worker did not start within the timeout, so no stall was exercised")
