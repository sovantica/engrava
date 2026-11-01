"""A dreaming run does not sample the search-latency metric.

The run searches while it creates edges for the thoughts it promotes. Those
searches are machinery, so they add no sample to the caller-facing histogram, a
user search made around or during the run still does, and the suppression never
outlives the run, whatever ends it. Every case runs through both entry points:
the store's ``consolidate()`` and the extension's own ``run_consolidation()``.

Each test asserts that the run really made an internal search (a spy counts it),
so a run that never searched cannot pass for one that did not sample.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.extensions.dreaming import DreamingExtension

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from engrava.domain.dreaming import ConsolidationResult

_QUERY = [0.9, 0.1, 0.0, 0.0]


def _thought(thought_id: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


def _config() -> DreamingConfig:
    """Promote everything and link each promoted thought to its neighbours."""
    return DreamingConfig(
        enabled=True,
        promote_threshold=0.0,
        gates=DreamingGates(min_age_cycles=0, allow_zero_confirmation=True),
        edges=EdgeCreationConfig(
            enabled=True,
            top_k=1,
            min_similarity=0.5,
            edge_weight_factor=0.5,
        ),
    )


class _SearchSpy:
    """Stands in for ``store.search_similar`` and reports what the dreaming run did.

    ``calls`` counts every call. ``on_call`` runs first, inside the caller's task and
    context, on each call; it is where a test blocks the run, fails it, or spawns a
    task. ``original`` is the real method, for a user search that must bypass the spy.
    """

    def __init__(self, store: SqliteEngravaCore) -> None:
        self.original = store.search_similar
        self.calls = 0
        self.on_call: Callable[[], Awaitable[None]] | None = None

    async def __call__(self, *args: object, **kwargs: object) -> list[tuple[str, float]]:
        self.calls += 1
        if self.on_call is not None:
            await self.on_call()
        return await self.original(*args, **kwargs)


@pytest.fixture
def extension() -> DreamingExtension:
    return DreamingExtension(config=_config())


@pytest.fixture
async def store(tmp_path: Path, extension: DreamingExtension) -> AsyncIterator[SqliteEngravaCore]:
    """A store with two similar embedded thoughts and dreaming attached."""
    db = await aiosqlite.connect(str(tmp_path / "latency.db"))
    db.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(db=db)
    await s.ensure_schema()
    for thought_id, vector in (("t-1", [0.9, 0.1, 0.0, 0.0]), ("t-2", [0.85, 0.15, 0.0, 0.0])):
        await s.create_thought(_thought(thought_id))
        await s.store_embedding(thought_id, vector, model_name="test")
    s.attach_dreaming_extension(extension)
    yield s
    await db.close()


@pytest.fixture(params=["consolidate", "run_consolidation"])
def run_dreaming(
    request: pytest.FixtureRequest, store: SqliteEngravaCore, extension: DreamingExtension
) -> Callable[[], Awaitable[ConsolidationResult]]:
    """One dreaming run, through the store's entry point or the extension's own."""
    if request.param == "consolidate":
        return lambda: store.consolidate(current_cycle=10)
    return lambda: extension.run_consolidation(store, 10)


@pytest.fixture
def spy(store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch) -> _SearchSpy:
    search_spy = _SearchSpy(store)
    monkeypatch.setattr(store, "search_similar", search_spy)
    return search_spy


async def _samples(store: SqliteEngravaCore) -> int:
    return (await store.metrics()).search_latency.sample_count


async def _user_search(spy: _SearchSpy) -> None:
    await spy.original(_QUERY)


class TestTheRunAddsNoSample:
    async def test_a_run_adds_none_and_a_user_search_after_it_adds_one(
        self,
        store: SqliteEngravaCore,
        spy: _SearchSpy,
        run_dreaming: Callable[[], Awaitable[ConsolidationResult]],
    ) -> None:
        await _user_search(spy)
        assert await _samples(store) == 1

        result = await run_dreaming()

        assert result.promoted_count >= 1
        assert spy.calls >= 1
        assert await _samples(store) == 1
        await _user_search(spy)
        assert await _samples(store) == 2


class TestConcurrentSearches:
    async def test_a_user_search_in_an_independent_task_is_sampled_inside_the_run(
        self,
        store: SqliteEngravaCore,
        spy: _SearchSpy,
        run_dreaming: Callable[[], Awaitable[ConsolidationResult]],
    ) -> None:
        inside = asyncio.Event()
        release = asyncio.Event()
        blocked = False

        async def hold_the_first_internal_search() -> None:
            nonlocal blocked
            if not blocked:
                blocked = True
                inside.set()
                await release.wait()

        spy.on_call = hold_the_first_internal_search
        run = asyncio.create_task(run_dreaming())
        await inside.wait()

        await asyncio.create_task(_user_search(spy))

        assert await _samples(store) == 1
        release.set()
        await run
        assert spy.calls >= 1
        assert await _samples(store) == 1

    async def test_a_search_in_a_task_spawned_inside_the_run_is_not_sampled(
        self,
        store: SqliteEngravaCore,
        spy: _SearchSpy,
        run_dreaming: Callable[[], Awaitable[ConsolidationResult]],
    ) -> None:
        spawned = 0

        async def search_from_a_spawned_task() -> None:
            nonlocal spawned
            spawned += 1
            await asyncio.create_task(_user_search(spy))

        spy.on_call = search_from_a_spawned_task

        await run_dreaming()

        assert spawned >= 1
        assert await _samples(store) == 0


class TestTheSuppressionEndsWithTheRun:
    @pytest.mark.parametrize("ending", ["raises", "cancelled"])
    async def test_a_user_search_in_the_same_task_after_the_run_is_sampled(
        self,
        store: SqliteEngravaCore,
        spy: _SearchSpy,
        run_dreaming: Callable[[], Awaitable[ConsolidationResult]],
        ending: str,
    ) -> None:
        inside = asyncio.Event()

        async def end_the_run() -> None:
            if ending == "raises":
                msg = "the run fails"
                raise RuntimeError(msg)
            inside.set()
            await asyncio.Event().wait()

        spy.on_call = end_the_run
        caught: list[BaseException] = []

        async def awaiting_task() -> None:
            try:
                await run_dreaming()
            except (RuntimeError, asyncio.CancelledError) as exc:
                caught.append(exc)
            await _user_search(spy)

        task = asyncio.create_task(awaiting_task())
        if ending == "cancelled":
            await inside.wait()
            task.cancel()
        await task

        assert spy.calls == 1
        assert len(caught) == 1
        assert isinstance(caught[0], RuntimeError if ending == "raises" else asyncio.CancelledError)
        assert await _samples(store) == 1
