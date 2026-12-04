"""Two processes race one guarded update: the loser reports the conflict, not contention.

Each pair is two fresh processes, each with its own ``open_store`` on one file. Each
reads the row first, then waits on a shared barrier placed right before its guarded
statement, so both guard the same revision and exactly one can win. The loser must
raise ``StaleDataError``: never ``WriteContentionError``, and the row must hold the
winner's value. Every wait has a timeout, so a failure shows up as a failure.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import queue
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from multiprocessing.synchronize import Barrier
    from pathlib import Path

PAIRS = 10
WAIT_SECONDS = 30.0


def _worker(db: str, name: str, barrier: Barrier, results: mp.Queue[tuple[str, str]]) -> None:
    from engrava import open_store

    async def run() -> None:
        outcome = "ok"
        async with open_store(db) as store:
            original = store._execute_revision_guarded_write

            async def after_rendezvous(*args: object, **kwargs: object) -> object:
                barrier.wait(WAIT_SECONDS)
                return await original(*args, **kwargs)

            store._execute_revision_guarded_write = after_rendezvous  # type: ignore[method-assign]
            try:
                await store.update_thought("t0", essence=f"written-by-{name}")
            except Exception as exc:  # noqa: BLE001 -- the exception type is the outcome under test
                outcome = type(exc).__name__
        results.put((name, outcome))

    asyncio.run(run())


async def _seed(db: str) -> None:
    from engrava import LifecycleStatus, Priority, ThoughtRecord, ThoughtType, open_store

    async with open_store(db) as store:
        await store.create_thought(
            ThoughtRecord(
                thought_id="t0",
                essence="seed",
                content="seed content",
                thought_type=ThoughtType.OBSERVATION,
                source="test",
                lifecycle_status=LifecycleStatus.ACTIVE,
                priority=Priority.P2,
                created_cycle=1,
                updated_cycle=1,
            )
        )


async def _essence(db: str) -> str:
    from engrava import open_store

    async with open_store(db) as store:
        thought = await store.get_thought("t0")
        assert thought is not None
        return thought.essence


@pytest.mark.integration
async def test_every_loser_of_a_race_reports_the_conflict(tmp_path: Path) -> None:
    db = str(tmp_path / "race.db")
    await _seed(db)
    ctx = mp.get_context("spawn")
    contention: list[tuple[int, str]] = []
    for pair in range(PAIRS):
        barrier = ctx.Barrier(2)
        results = ctx.Queue()
        procs = [ctx.Process(target=_worker, args=(db, name, barrier, results)) for name in "AB"]
        for proc in procs:
            proc.start()
        try:
            outcomes: dict[str, str] = {}
            for _ in procs:
                try:
                    name, outcome = await asyncio.to_thread(results.get, True, 2 * WAIT_SECONDS)
                except queue.Empty:
                    pytest.fail(f"pair {pair}: a worker reported nothing")
                outcomes[name] = outcome
        finally:
            for proc in procs:
                proc.join(WAIT_SECONDS)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(WAIT_SECONDS)
            results.close()
        contention += [(pair, n) for n, o in outcomes.items() if o == "WriteContentionError"]
        assert sorted(outcomes.values()) == ["StaleDataError", "ok"], (pair, outcomes)
        winner = next(name for name, outcome in outcomes.items() if outcome == "ok")
        assert await _essence(db) == f"written-by-{winner}"
        await _reset(db)
    assert contention == []


async def _reset(db: str) -> None:
    from engrava import open_store

    async with open_store(db) as store:
        await store.update_thought("t0", essence="seed")
