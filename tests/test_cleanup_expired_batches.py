"""TTL cleanup keeps an archived row's markers and works in bounded batches.

* Under the archive strategy a row that is already ``ARCHIVED`` loses only its
  ``expires_at``; its hygiene markers stay, so hygiene garbage collection can still
  collect it. Any other row is archived with ``NULL`` markers, as before.
* A call that owns its transaction works in batches of ``_CLEANUP_BATCH_SIZE``: each
  batch is its own unit, committed before the next, and the write lock is released
  between batches. Inside a caller's ``suspend_auto_commit`` window the call is one
  unit. A call made under an outer hold of the lock (a matched ``upsert_by_hash``'s
  cadence cleanup) commits batch by batch but keeps the lock until it returns.
* The candidate read pages by key, so a vetoed, pinned or excluded row of an earlier
  batch is not read again.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from typing import TYPE_CHECKING, TypeVar

import aiosqlite
import pytest

from engrava import (
    HygienePolicyConfig,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.infrastructure.sqlite.core import lifecycle as lifecycle_module

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

_NOW = "2030-01-01T00:00:00+00:00"
_PAST = "2020-01-01T00:00:00+00:00"
_HYGIENE_AT = "2001-01-01T00:00:00+00:00"
_WATCHDOG_SECONDS = 60.0


def _ids(count: int) -> list[str]:
    return [f"t{index:05d}" for index in range(count)]


@contextlib.asynccontextmanager
async def _open(
    path: Path,
    *,
    strategy: str = "archive",
    journal: bool = False,
    ttl_check_every_n: int = 0,
    hygiene_policy: HygienePolicyConfig | None = None,
) -> AsyncIterator[SqliteEngravaCore]:
    conn = await aiosqlite.connect(str(path))
    conn.row_factory = aiosqlite.Row
    try:
        await conn.execute("PRAGMA journal_mode = WAL")
        store = SqliteEngravaCore(
            conn,
            journal_enabled=journal,
            ttl_strategy=strategy,
            ttl_check_every_n=ttl_check_every_n,
            hygiene_policy=hygiene_policy,
        )
        await store.ensure_schema()
        yield store
    finally:
        await conn.close()


async def _seed(
    store: SqliteEngravaCore,
    ids: list[str],
    *,
    status: str = "ACTIVE",
    expires_at: str | None = _PAST,
    pinned: bool = False,
) -> None:
    """Insert rows with one statement each, committed once (no per-row write path)."""
    await store._db.executemany(
        "INSERT INTO thought (thought_id, thought_type, essence, content, priority, "
        "lifecycle_status, expires_at, pinned, created_at, updated_at) "
        "VALUES (?, 'OBSERVATION', 'essence', ?, 'P3', ?, ?, ?, ?, ?)",
        [(tid, f"content of {tid}", status, expires_at, int(pinned), _PAST, _PAST) for tid in ids],
    )
    await store._db.commit()


async def _scalar(store: SqliteEngravaCore, sql: str) -> int:
    cursor = await store._db.execute(sql)
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _archived(store: SqliteEngravaCore) -> int:
    return await _scalar(store, "SELECT COUNT(*) FROM thought WHERE lifecycle_status = 'ARCHIVED'")


async def _archived_on(path: Path) -> int:
    """ARCHIVED rows as a second connection sees them: committed ones only."""
    conn = await aiosqlite.connect(str(path))
    try:
        cursor = await conn.execute(
            "SELECT COUNT(*) FROM thought WHERE lifecycle_status = 'ARCHIVED'"
        )
        row = await cursor.fetchone()
        assert row is not None
        return int(row[0])
    finally:
        await conn.close()


class _Commits:
    """Counts ``_commit_if_written`` calls and runs a hook after each, still under the lock."""

    def __init__(
        self, store: SqliteEngravaCore, after_each: Callable[[int], Awaitable[None]] | None = None
    ) -> None:
        self.calls = 0
        self._original = store._commit_if_written
        self._after_each = after_each
        store._commit_if_written = self  # type: ignore[method-assign]

    async def __call__(self, *, wrote_anything: bool, opened_transaction: bool) -> None:
        await self._original(wrote_anything=wrote_anything, opened_transaction=opened_transaction)
        self.calls += 1
        if self._after_each is not None:
            await self._after_each(self.calls)


class _Competitor:
    """A second writer that waits for the write lock and records what it finds on entry."""

    def __init__(self, store: SqliteEngravaCore, commits: _Commits) -> None:
        self._store = store
        self._commits = commits
        self.seen: list[tuple[int, int]] = []
        self.tasks: list[asyncio.Task[None]] = []

    async def _enter(self) -> None:
        async with self._store._write_lock:
            self.seen.append((await _archived(self._store), self._commits.calls))

    async def spawn_after_first_batch(self, batch_number: int) -> None:
        """Start one competitor right after the first batch's commit, and let it queue."""
        if batch_number != 1:
            return
        self.tasks.append(asyncio.create_task(self._enter()))
        for _ in range(20):
            await asyncio.sleep(0)


_T = TypeVar("_T")


async def _bounded(awaitable: Awaitable[_T]) -> _T:
    # Same task as the caller, so a call made under the caller's hold of the
    # task-reentrant write lock does not wait on that hold.
    async with asyncio.timeout(_WATCHDOG_SECONDS):
        return await awaitable


class TestAnArchivedRowKeepsItsMarkers:
    async def test_the_markers_stay_and_the_expiry_clears(self, tmp_path: Path) -> None:
        async with _open(tmp_path / "markers.db", journal=True) as store:
            await _seed(store, ["h1"], status="ARCHIVED")
            await store._db.execute(
                "UPDATE thought SET archived_at_cycle = 10000, archived_at = ? "
                "WHERE thought_id = 'h1'",
                (_HYGIENE_AT,),
            )
            await store._db.commit()

            result = await _bounded(store.cleanup_expired(now=_NOW))

            cursor = await store._db.execute(
                "SELECT lifecycle_status, expires_at, archived_at_cycle, archived_at, revision "
                "FROM thought WHERE thought_id = 'h1'"
            )
            row = await cursor.fetchone()
            assert row is not None
            assert tuple(row) == ("ARCHIVED", None, 10000, _HYGIENE_AT, 1)
            assert result.applied_count == 1
            assert result.vetoed_count == 0
            entries = list(
                await store._db.execute_fetchall(
                    "SELECT mutation_type, target_id, delta FROM journal_entry"
                )
            )
            assert len(entries) == 1
            assert (entries[0]["mutation_type"], entries[0]["target_id"]) == (
                "UPDATE_THOUGHT",
                "h1",
            )
            integrity = await store._journal.verify_integrity()  # type: ignore[union-attr]
            assert integrity.valid is True

    async def test_the_journal_after_image_keeps_the_markers(self, tmp_path: Path) -> None:
        import json

        async with _open(tmp_path / "after.db", journal=True) as store:
            await _seed(store, ["h1"], status="ARCHIVED")
            await store._db.execute(
                "UPDATE thought SET archived_at_cycle = 7, archived_at = ? WHERE thought_id = 'h1'",
                (_HYGIENE_AT,),
            )
            await store._db.commit()

            await _bounded(store.cleanup_expired(now=_NOW))

            cursor = await store._db.execute("SELECT delta FROM journal_entry")
            row = await cursor.fetchone()
            assert row is not None
            delta = json.loads(row["delta"])
            assert delta["before"]["expires_at"] is not None
            assert delta["after"]["expires_at"] is None
            assert delta["after"]["archived_at_cycle"] == 7
            assert delta["after"]["archived_at"] == _HYGIENE_AT
            assert delta["after"]["lifecycle_status"] == "ARCHIVED"

    async def test_a_later_hygiene_gc_pass_collects_the_row(self, tmp_path: Path) -> None:
        policy = HygienePolicyConfig(
            enabled=True,
            min_inactivity_age_seconds=0,
            eviction_threshold=0.0,
            auto_gc_enabled=True,
            gc_min_archive_age_cycles=0,
            gc_restore_window_seconds=0,
        )
        async with _open(tmp_path / "gc.db", hygiene_policy=policy) as store:
            await _seed(store, ["h1"], status="ARCHIVED")
            await store._db.execute(
                "UPDATE thought SET archived_at_cycle = 5, archived_at = ? WHERE thought_id = 'h1'",
                (_HYGIENE_AT,),
            )
            await store._db.commit()

            await _bounded(store.cleanup_expired(now=_NOW))
            result = await _bounded(store.run_hygiene(current_cycle=1000))

            assert result.gc_count == 1
            assert await _scalar(store, "SELECT COUNT(*) FROM thought") == 0

    async def test_an_active_row_is_archived_with_null_markers_as_before(
        self, tmp_path: Path
    ) -> None:
        async with _open(tmp_path / "active.db", journal=True) as store:
            await _seed(store, ["a1"], status="ACTIVE")
            await store._db.execute(
                "UPDATE thought SET archived_at_cycle = 3, archived_at = ? WHERE thought_id = 'a1'",
                (_HYGIENE_AT,),
            )
            await store._db.commit()

            result = await _bounded(store.cleanup_expired(now=_NOW))

            cursor = await store._db.execute(
                "SELECT lifecycle_status, expires_at, archived_at_cycle, archived_at, revision "
                "FROM thought WHERE thought_id = 'a1'"
            )
            row = await cursor.fetchone()
            assert row is not None
            assert tuple(row) == ("ARCHIVED", None, None, None, 1)
            assert result.applied_count == 1

    async def test_the_delete_strategy_still_deletes_an_archived_row(self, tmp_path: Path) -> None:
        async with _open(tmp_path / "delete.db", strategy="delete") as store:
            await _seed(store, ["h1"], status="ARCHIVED")

            result = await _bounded(store.cleanup_expired(now=_NOW))

            assert await _scalar(store, "SELECT COUNT(*) FROM thought") == 0
            assert result.applied_count == 1


class TestACallThatOwnsItsTransactionWorksInBatches:
    async def test_1201_rows_take_three_batches_and_the_lock_is_released_between_them(
        self, tmp_path: Path
    ) -> None:
        async with _open(tmp_path / "batches.db") as store:
            await _seed(store, _ids(1201))
            commits = _Commits(store)
            competitor = _Competitor(store, commits)
            commits._after_each = competitor.spawn_after_first_batch

            result = await _bounded(store.cleanup_expired(now=_NOW))
            for task in competitor.tasks:
                await _bounded(task)

            assert commits.calls == 3
            assert getattr(lifecycle_module, "_CLEANUP_BATCH_SIZE", None) == 500
            # The other writer got in right after the first batch: 500 rows archived, one commit.
            assert competitor.seen == [(500, 1)]
            assert result.expired_count == 1201
            assert result.applied_count == 1201
            assert result.vetoed_count == 0
            assert result.pinned_kept_count == 0
            assert await _archived(store) == 1201
            assert store._db.in_transaction is False

    async def test_the_result_sums_every_batch_pinned_and_excluded_rows_included(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(lifecycle_module, "_CLEANUP_BATCH_SIZE", 3, raising=False)
        async with _open(tmp_path / "sum.db") as store:
            await _seed(store, _ids(10))
            await store._db.execute(
                "UPDATE thought SET pinned = 1 WHERE thought_id IN ('t00001', 't00006')"
            )
            await store._db.commit()

            result = await _bounded(store.cleanup_expired(now=_NOW, exclude_id="t00004"))

            assert result.expired_count == 7
            assert result.pinned_kept_count == 2
            assert result.applied_count == 7
            assert await _archived(store) == 7
            cursor = await store._db.execute(
                "SELECT lifecycle_status FROM thought WHERE thought_id = 't00004'"
            )
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == "ACTIVE"

    async def test_inside_a_suspend_auto_commit_window_the_call_is_one_unit(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "window.db"
        async with _open(path) as store:
            await _seed(store, _ids(1201))
            commits = _Commits(store)

            async with store.suspend_auto_commit():
                result = await _bounded(store.cleanup_expired(now=_NOW))
                assert commits.calls == 1
                assert await _archived(store) == 1201
                # Nothing is durable yet: the caller owns the commit.
                assert await _archived_on(path) == 0
                await store._db.commit()

            assert result.expired_count == 1201
            assert result.applied_count == 1201
            assert await _archived_on(path) == 1201

    async def test_inside_a_caller_transaction_the_call_is_one_unit(self, tmp_path: Path) -> None:
        """An open transaction is the caller's: one pass over every candidate, one finalization."""
        async with _open(tmp_path / "txn.db") as store:
            await _seed(store, _ids(1201))
            commits = _Commits(store)
            reads: list[str] = []
            original = store._db.execute

            def spy(sql: str, params: tuple[object, ...] | None = None) -> object:
                if sql.startswith("SELECT thought_id, pinned FROM thought"):
                    reads.append(sql)
                return original(sql, params)

            store._db.execute = spy  # type: ignore[method-assign, assignment]
            try:
                await store._db.execute("BEGIN IMMEDIATE")
                result = await _bounded(store.cleanup_expired(now=_NOW))
            finally:
                store._db.execute = original  # type: ignore[method-assign]

            assert commits.calls == 1
            assert len(reads) == 1
            assert "LIMIT" not in reads[0]
            assert result.expired_count == 1201
            assert result.applied_count == 1201
            assert await _archived(store) == 1201

    async def test_now_is_fixed_for_every_batch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Later batches judge the caller's instant, not the clock at the time they run."""
        monkeypatch.setattr(lifecycle_module, "_CLEANUP_BATCH_SIZE", 2, raising=False)
        async with _open(tmp_path / "now.db") as store:
            await _seed(store, _ids(5), expires_at="2020-03-01T00:00:00+00:00")
            await _seed(store, ["u0", "u1", "u2"], expires_at="2020-12-01T00:00:00+00:00")

            result = await _bounded(store.cleanup_expired(now="2020-06-01T00:00:00+00:00"))

            assert result.expired_count == 5
            assert await _archived(store) == 5
            assert (
                await _scalar(store, "SELECT COUNT(*) FROM thought WHERE expires_at IS NOT NULL")
                == 3
            )

    async def test_a_failing_batch_leaves_the_first_committed_and_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(lifecycle_module, "_CLEANUP_BATCH_SIZE", 5, raising=False)
        path = tmp_path / "fail.db"
        async with _open(path, journal=True) as store:
            await _seed(store, _ids(12))
            await store._db.execute(
                "CREATE TRIGGER abort_one BEFORE UPDATE ON thought "
                "WHEN OLD.thought_id = 't00007' BEGIN SELECT RAISE(ABORT, 'refused'); END"
            )
            await store._db.commit()

            with pytest.raises(sqlite3.IntegrityError, match="refused"):
                await _bounded(store.cleanup_expired(now=_NOW))

            # The first batch (t00000..t00004) is committed; the second unwound whole,
            # including its rows before the failing one (t00005, t00006).
            assert await _archived_on(path) == 5
            assert await _archived(store) == 5
            assert store._db.in_transaction is False
            assert await _scalar(store, "SELECT COUNT(*) FROM journal_entry") == 5
            assert (await store._journal.verify_integrity()).valid is True  # type: ignore[union-attr]

    async def test_the_candidate_read_pages_by_key_and_never_rereads_a_kept_row(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A vetoed and a pinned row in the first batch are read once, not again."""
        monkeypatch.setattr(lifecycle_module, "_CLEANUP_BATCH_SIZE", 3, raising=False)
        async with _open(tmp_path / "keyset.db") as store:
            await _seed(store, _ids(9))
            await store._db.execute("UPDATE thought SET pinned = 1 WHERE thought_id = 't00001'")
            await store._db.execute(
                "CREATE TRIGGER veto_one BEFORE UPDATE ON thought "
                "WHEN OLD.thought_id = 't00002' BEGIN SELECT RAISE(IGNORE); END"
            )
            await store._db.commit()
            reads: list[tuple[object, ...]] = []
            original = store._db.execute

            def spy(sql: str, params: tuple[object, ...] | None = None) -> object:
                if sql.startswith("SELECT thought_id, pinned FROM thought"):
                    reads.append(tuple(params or ()))
                    # A read that does not page by key would come back forever.
                    assert len(reads) <= 10, "the candidate read does not advance"
                return original(sql, params)

            monkeypatch.setattr(store._db, "execute", spy)

            result = await _bounded(store.cleanup_expired(now=_NOW))

            # 9 rows in pages of 3: three full pages, then one empty read that ends the call;
            # each read starts past the last key the one before it returned.
            assert [read[1:-1] for read in reads] == [(), ("t00002",), ("t00005",), ("t00008",)]
            assert result.pinned_kept_count == 1
            assert result.vetoed_count == 1
            assert result.applied_count == 7
            assert result.expired_count == 8
            assert await _archived(store) == 7


def _record(thought_id: str, essence: str, content: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=essence,
        content=content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        expires_at=_PAST,
    )


class TestACallUnderAnOuterHoldOfTheLockKeepsIt:
    async def test_a_matched_upsert_cleans_up_in_committed_batches_and_holds_the_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(lifecycle_module, "_CLEANUP_BATCH_SIZE", 2, raising=False)
        path = tmp_path / "upsert.db"
        async with _open(path) as store:
            await store.create_thought(_record("keep-me", "first", "the matched content"))
            await _seed(store, _ids(4))
            store._ttl_check_every_n = 1
            durable_after_each: list[int] = []
            commits = _Commits(store)
            competitor = _Competitor(store, commits)

            async def after_each(batch_number: int) -> None:
                durable_after_each.append(await _archived_on(path))
                await competitor.spawn_after_first_batch(batch_number)

            commits._after_each = after_each

            returned = await _bounded(
                store.upsert_by_hash(_record("other-id", "second", "the matched content"))
            )
            for task in competitor.tasks:
                await _bounded(task)

            assert returned.thought_id == "keep-me"
            assert returned.essence == "second"
            # Each batch is durable when it ends (the first page holds the excluded row,
            # which is read and skipped) ...
            assert durable_after_each == [1, 3, 4]
            assert commits.calls == 3
            # ... but the outer hold keeps the other writer out until the call returns.
            assert competitor.seen == [(4, 3)]
            # The just-written row (the excluded id) was not touched.
            cursor = await store._db.execute(
                "SELECT lifecycle_status, expires_at FROM thought WHERE thought_id = 'keep-me'"
            )
            row = await cursor.fetchone()
            assert row is not None
            assert tuple(row) == ("ACTIVE", _PAST)
