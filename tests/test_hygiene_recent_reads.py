"""A hygiene run sees the reads that are still waiting in the access buffer.

Reads (``get_thought``, searches) are counted in an in-process buffer and written
to the ``thought`` table in a batch. A standalone ``run_hygiene`` must not score
the stored rows only, or a thought read a moment ago could still look inactive and
be archived. A real run flushes the buffer first; a dry run neither writes nor
drains it, and scores the stored rows with the buffered reads laid over them, so its
preview matches what a real run decides.
"""

from __future__ import annotations

import asyncio
import datetime
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    HygienePolicyConfig,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    WriteLockTimeoutError,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    MakeStore = Callable[..., Awaitable[SqliteEngravaCore]]

_LONG_AGO = "2000-01-01T00:00:00+00:00"
_CYCLE = 1000
_WINDOW_SECONDS = 3600


def _old_thought(thought_id: str) -> ThoughtRecord:
    """A thought untouched for decades, cold in cycles, with a usage signal for the run gate."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        action_outcome_score=0.0,
        created_at=_LONG_AGO,
        updated_at=_LONG_AGO,
    )


@pytest.fixture
async def make_store() -> AsyncIterator[MakeStore]:
    """Build stores with access tracking on and a hygiene policy; close them after."""
    connections: list[aiosqlite.Connection] = []

    async def _make(
        *, dry_run: bool, enabled: bool = True, lock_timeout_seconds: float = 30.0
    ) -> SqliteEngravaCore:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        connections.append(conn)
        store = SqliteEngravaCore(
            conn,
            access_tracking_enabled=True,
            write_lock_acquire_timeout_seconds=lock_timeout_seconds,
            hygiene_policy=HygienePolicyConfig(
                enabled=enabled,
                dry_run=dry_run,
                eviction_threshold=0.9,
                min_inactivity_age_seconds=_WINDOW_SECONDS,
            ),
        )
        await store.ensure_schema()
        for thought_id in ("read-old", "unread-old-1", "unread-old-2"):
            await store.create_thought(_old_thought(thought_id))
        return store

    yield _make
    for conn in connections:
        await conn.close()


async def _rows(store: SqliteEngravaCore) -> list[tuple[object, ...]]:
    cursor = await store._db.execute("SELECT * FROM thought ORDER BY thought_id")
    return [tuple(row) for row in await cursor.fetchall()]


async def _archived_ids(store: SqliteEngravaCore) -> set[str]:
    cursor = await store._db.execute(
        "SELECT thought_id FROM thought WHERE lifecycle_status = 'ARCHIVED'"
    )
    return {str(row["thought_id"]) for row in await cursor.fetchall()}


class TestARealRunCountsARecentRead:
    async def test_a_thought_read_just_before_the_run_is_not_archived(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store(dry_run=False)
        await store.get_thought("read-old")
        now = datetime.datetime.now(datetime.UTC)

        result = await store.run_hygiene(current_cycle=_CYCLE, now=now)

        assert await _archived_ids(store) == {"unread-old-1", "unread-old-2"}
        assert result.archived_count == 2
        assert result.dry_run is False

    async def test_the_run_drains_the_buffer_into_the_table(self, make_store: MakeStore) -> None:
        store = await make_store(dry_run=False)
        await store.get_thought("read-old")
        await store.get_thought("read-old")
        assert len(store._access_buffer) == 1

        await store.run_hygiene(current_cycle=_CYCLE, now=datetime.datetime.now(datetime.UTC))

        assert len(store._access_buffer) == 0
        cursor = await store._db.execute(
            "SELECT access_count, last_accessed_at FROM thought WHERE thought_id = 'read-old'"
        )
        row = await cursor.fetchone()
        assert row is not None
        assert row["access_count"] == 2
        assert row["last_accessed_at"] is not None

    async def test_without_a_read_every_old_thought_is_archived(
        self, make_store: MakeStore
    ) -> None:
        """The control: the same store with no read archives all three."""
        store = await make_store(dry_run=False)

        result = await store.run_hygiene(
            current_cycle=_CYCLE, now=datetime.datetime.now(datetime.UTC)
        )

        assert await _archived_ids(store) == {"read-old", "unread-old-1", "unread-old-2"}
        assert result.archived_count == 3

    async def test_the_flush_comes_before_the_candidates_are_read(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store(dry_run=False)
        calls: list[str] = []
        real_flush = store.flush_access_buffer
        real_candidates = store._lifecycle._hygiene_candidates

        async def _flush() -> int:
            calls.append("flush")
            return await real_flush()

        async def _candidates() -> list[ThoughtRecord]:
            calls.append("candidates")
            return await real_candidates()

        store.flush_access_buffer = _flush  # type: ignore[method-assign]
        store._lifecycle._hygiene_candidates = _candidates  # type: ignore[method-assign]

        await store.run_hygiene(current_cycle=_CYCLE, now=datetime.datetime.now(datetime.UTC))

        assert calls == ["flush", "candidates"]


class TestADryRunPreviewsWhatARealRunDecides:
    async def test_the_preview_equals_what_an_identical_real_run_archives(
        self, make_store: MakeStore
    ) -> None:
        preview_store = await make_store(dry_run=True)
        real_store = await make_store(dry_run=False)
        for store in (preview_store, real_store):
            await store.get_thought("read-old")
        now = datetime.datetime.now(datetime.UTC)

        preview = await preview_store.run_hygiene(current_cycle=_CYCLE, now=now)
        real = await real_store.run_hygiene(current_cycle=_CYCLE, now=now)

        previewed = {reason.thought_id for reason in preview.would_evict}
        archived = await _archived_ids(real_store)
        assert real.would_evict == []
        assert previewed == archived == {"unread-old-1", "unread-old-2"}
        assert "read-old" not in previewed

    async def test_the_preview_writes_nothing_and_leaves_the_buffer_as_it_was(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store(dry_run=True)
        await store.get_thought("read-old")
        await store.get_thought("unread-old-1")
        rows_before = await _rows(store)
        buffer_before = store._access_buffer.snapshot()

        result = await store.run_hygiene(
            current_cycle=_CYCLE, now=datetime.datetime.now(datetime.UTC)
        )

        assert await _rows(store) == rows_before
        assert store._access_buffer.snapshot() == buffer_before
        assert len(buffer_before) == 2
        assert result.dry_run is True
        assert result.archived_count == 0
        assert result.gc_count == 0

    async def test_the_preview_without_a_read_lists_every_old_thought(
        self, make_store: MakeStore
    ) -> None:
        """The control: with nothing buffered the overlay changes nothing."""
        store = await make_store(dry_run=True)

        result = await store.run_hygiene(
            current_cycle=_CYCLE, now=datetime.datetime.now(datetime.UTC)
        )

        assert {reason.thought_id for reason in result.would_evict} == {
            "read-old",
            "unread-old-1",
            "unread-old-2",
        }

    async def test_a_second_preview_gives_the_same_answer(self, make_store: MakeStore) -> None:
        """The preview does not consume the buffered reads it overlays."""
        store = await make_store(dry_run=True)
        await store.get_thought("read-old")
        now = datetime.datetime.now(datetime.UTC)

        first = await store.run_hygiene(current_cycle=_CYCLE, now=now)
        second = await store.run_hygiene(current_cycle=_CYCLE, now=now)

        assert [r.thought_id for r in first.would_evict] == [
            r.thought_id for r in second.would_evict
        ]
        assert "read-old" not in {r.thought_id for r in second.would_evict}


class TestABufferedReadOlderThanTheStoredTime:
    """The stored time is later than the buffered one: the later time scores, dry or real."""

    async def _store_with_a_newer_stored_time(
        self, make_store: MakeStore, *, dry_run: bool
    ) -> SqliteEngravaCore:
        store = await make_store(dry_run=dry_run)
        await store.record_access("read-old")  # stored: now
        store._access_buffer.record("read-old", now=_LONG_AGO)  # buffered: decades ago
        return store

    async def test_a_dry_run_scores_with_the_stored_time_and_agrees_with_the_real_run(
        self, make_store: MakeStore
    ) -> None:
        preview_store = await self._store_with_a_newer_stored_time(make_store, dry_run=True)
        real_store = await self._store_with_a_newer_stored_time(make_store, dry_run=False)
        now = datetime.datetime.now(datetime.UTC)

        preview = await preview_store.run_hygiene(current_cycle=_CYCLE, now=now)
        await real_store.run_hygiene(current_cycle=_CYCLE, now=now)

        previewed = {reason.thought_id for reason in preview.would_evict}
        archived = await _archived_ids(real_store)
        assert "read-old" not in previewed
        assert "read-old" not in archived
        assert previewed == archived == {"unread-old-1", "unread-old-2"}


class TestNothingIsFlushedWhenNothingRuns:
    async def test_a_disabled_policy_leaves_the_buffer_alone(self, make_store: MakeStore) -> None:
        store = await make_store(dry_run=False, enabled=False)
        await store.get_thought("read-old")

        result = await store.run_hygiene(current_cycle=_CYCLE)

        assert result.archived_count == 0
        assert len(store._access_buffer) == 1

    async def test_a_run_refused_for_want_of_a_cycle_leaves_the_buffer_alone(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store(dry_run=False)
        await store.get_thought("read-old")

        with pytest.raises(ValueError, match="current_cycle"):
            await store.run_hygiene()

        assert len(store._access_buffer) == 1


class TestAFlushThatCannotTakeTheLock:
    async def test_the_run_raises_having_drained_and_archived_nothing(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store(dry_run=False, lock_timeout_seconds=0.05)
        await store.get_thought("read-old")
        rows_before = await _rows(store)
        holding = asyncio.Event()
        release = asyncio.Event()

        async def _hold_the_write_lock() -> None:
            async with store._write_lock:
                holding.set()
                await release.wait()

        holder = asyncio.create_task(_hold_the_write_lock())
        await holding.wait()
        try:
            with pytest.raises(WriteLockTimeoutError):
                await store.run_hygiene(
                    current_cycle=_CYCLE, now=datetime.datetime.now(datetime.UTC)
                )
        finally:
            release.set()
            await holder

        assert await _rows(store) == rows_before
        assert len(store._access_buffer) == 1
