"""The access buffer keeps every count and the latest time.

With access tracking on, a read buffers an access count and a flush applies it. A buffer that
reaches three quarters of its cap schedules one background flush, outside the read that filled
it, so a long run of reads between two consolidations no longer evicts counts. Eviction
warnings are rate limited. A flush, ``record_access`` and the dry-run overlay keep the later of
the stored and the new ``last_accessed_at``. The background flush runs in a fresh context,
never touches a caller's transaction, keeps its errors to itself, and ``close`` waits for it
inside the flush budget.

Every wait is bounded, and every store is closed in ``finally``.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import datetime
import logging
import types
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain._search_metrics import SUPPRESS_SEARCH_METRICS
from engrava.infrastructure.sqlite import engrava_core
from engrava.infrastructure.sqlite.core import _task_flags
from engrava.infrastructure.sqlite.engrava_core import _AccessBuffer
from engrava.mindql.executor import mindql_now
from tests._aiosqlite_worker import stop_worker, wait_for_worker_exit, worker_is_alive
from tests._cancel_unit_support import durable_rows, open_store, thought

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_WATCHDOG_SECONDS = 60.0
_LOGGER = "engrava.infrastructure.sqlite.engrava_core"
_T1 = "2026-01-01T00:00:00+00:00"
_T2 = "2026-01-01T00:00:05.250000+00:00"


async def _seed(store: SqliteEngravaCore, count: int) -> list[str]:
    """Insert ``count`` thoughts by copying one created thought, which is fast."""
    await store.create_thought(thought("seed"))
    cursor = await store._db.execute("PRAGMA table_info(thought)")
    columns = [
        str(row[1])
        for row in await cursor.fetchall()
        if row[1] not in ("thought_id", "content_hash")
    ]
    listed = ", ".join(columns)
    await store._db.execute(
        "WITH RECURSIVE n(i) AS (SELECT 0 UNION ALL SELECT i + 1 FROM n WHERE i + 1 < ?) "  # noqa: S608
        f"INSERT INTO thought (thought_id, content_hash, {listed}) "
        f"SELECT printf('t%05d', i), printf('h%05d', i), {listed} "
        "FROM n, (SELECT * FROM thought WHERE thought_id = 'seed')",
        (count,),
    )
    await store._db.commit()
    return [f"t{i:05d}" for i in range(count)]


@contextlib.asynccontextmanager
async def _store(
    path: Path, *, count: int = 0, cap: int | None = None, **kwargs: object
) -> AsyncIterator[SqliteEngravaCore]:
    """A file-backed store with tracking on, closed in ``finally``."""
    conn, store = await open_store(path, access_tracking_enabled=True, **kwargs)
    try:
        if cap is not None:
            store._access_buffer = _AccessBuffer(cap=cap)
        if count:
            await _seed(store, count)
        yield store
    finally:
        await conn.close()


def _background_task(store: SqliteEngravaCore) -> asyncio.Task[None] | None:
    """The store's pending background flush, or ``None`` (also where the store has none)."""
    task: asyncio.Task[None] | None = getattr(store, "_access_flush_task", None)
    return task


async def _row(store: SqliteEngravaCore, thought_id: str) -> tuple[int, str | None]:
    cursor = await store._db.execute(
        "SELECT access_count, last_accessed_at FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0]), row[1]


def _freeze_clock(monkeypatch: pytest.MonkeyPatch, iso: str) -> None:
    """Make the store's own ``datetime.datetime.now`` return ``iso``."""
    instant = datetime.datetime.fromisoformat(iso)

    class _Frozen(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> _Frozen:  # type: ignore[override]
            return cls.fromtimestamp(instant.timestamp(), tz or datetime.UTC)

    shim = types.ModuleType("datetime")
    shim.__dict__.update(datetime.__dict__)
    shim.datetime = _Frozen  # type: ignore[attr-defined]
    monkeypatch.setattr(engrava_core, "datetime", shim)


class _Clock:
    """A settable stand-in for the buffer's monotonic clock."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestCountsAreKept:
    async def test_every_read_is_counted_across_a_sweep_past_the_cap(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """20,400 reads over 10,200 thoughts with the default cap of 10,000."""
        caplog.set_level(logging.WARNING, logger=_LOGGER)

        async def _sweeps() -> int:
            async with _store(tmp_path / "counts.db", count=10_200) as store:
                assert store._access_buffer._cap == 10_000
                for _ in range(2):
                    for index in range(10_200):
                        await store.get_thought(f"t{index:05d}")
                        pending = _background_task(store)
                        if pending is not None and not pending.done():
                            await asyncio.wait_for(pending, 30)
                await store.flush_access_buffer()
                cursor = await store._db.execute(
                    "SELECT SUM(access_count) FROM thought WHERE thought_id != 'seed'"
                )
                row = await cursor.fetchone()
                assert row is not None
                return int(row[0])

        total = await asyncio.wait_for(_sweeps(), _WATCHDOG_SECONDS * 4)

        assert total == 20_400
        evictions = [r for r in caplog.records if "access buffer full" in r.getMessage()]
        assert len(evictions) <= 5

    async def test_the_read_that_crosses_the_mark_returns_while_the_flush_is_pending(
        self, tmp_path: Path
    ) -> None:
        async with _store(tmp_path / "nonblocking.db", count=20, cap=8) as store:
            started = asyncio.Event()
            release = asyncio.Event()
            real_flush = store.flush_access_buffer

            async def _blocked() -> int:
                started.set()
                await release.wait()
                return await real_flush()

            store.flush_access_buffer = _blocked  # type: ignore[method-assign]
            try:
                # A read that waited for the blocked flush would hang here, so it is bounded.
                async with asyncio.timeout(10):
                    for index in range(5):
                        await store.get_thought(f"t{index:05d}")
                    assert _background_task(store) is None
                    # The sixth distinct id: 6 of 8 is the mark.
                    await store.get_thought("t00005")

                task = _background_task(store)
                assert task is not None
                assert not task.done()
                await asyncio.wait_for(started.wait(), 10)
                assert not task.done()
                assert len(store._access_buffer) == 6
            finally:
                release.set()
                # Read again: a timed-out read leaves the task here, not in a local.
                pending = _background_task(store)
                if pending is not None:
                    done, _ = await asyncio.wait({pending}, timeout=10)
                    if not done:
                        pending.cancel()
                        await asyncio.wait({pending}, timeout=10)
            assert (await _row(store, "t00005"))[0] == 1

    async def test_one_flush_at_a_time_and_none_below_the_mark(self, tmp_path: Path) -> None:
        async with _store(tmp_path / "single.db", count=20, cap=8) as store:
            calls = 0
            release = asyncio.Event()
            real_flush = store.flush_access_buffer

            async def _counted() -> int:
                nonlocal calls
                calls += 1
                await release.wait()
                return await real_flush()

            store.flush_access_buffer = _counted  # type: ignore[method-assign]
            task: asyncio.Task[None] | None = None
            try:
                for index in range(8):
                    await store.get_thought(f"t{index:05d}")
                task = _background_task(store)
                assert task is not None
                for index in range(8, 12):
                    await store.get_thought(f"t{index:05d}")
                assert _background_task(store) is task
            finally:
                release.set()
                if task is not None:
                    await asyncio.wait_for(task, 10)
            assert calls == 1


class TestEvictionWarningsAreBounded:
    def _evictions(self, caplog: pytest.LogCaptureFixture) -> list[str]:
        return [r.getMessage() for r in caplog.records if "access buffer full" in r.getMessage()]

    def test_many_evictions_inside_a_minute_warn_once_then_report_the_count(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_LOGGER)
        clock = _Clock()
        monkeypatch.setattr(engrava_core, "_monotonic_now", clock, raising=False)
        buffer = _AccessBuffer(cap=2)

        for index in range(52):  # 50 evictions: the cap holds 2
            buffer.record(f"id-{index}", now=_T1)
            clock.now += 1.0
        assert len(self._evictions(caplog)) == 1

        clock.now += 61.0
        buffer.record("id-late", now=_T1)

        messages = self._evictions(caplog)
        assert len(messages) == 2
        assert "50 thought(s) since the last warning" in messages[1]
        assert "51 evicted since open" in messages[1]

    def test_a_warning_after_the_window_restarts_the_window(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_LOGGER)
        clock = _Clock()
        monkeypatch.setattr(engrava_core, "_monotonic_now", clock, raising=False)
        buffer = _AccessBuffer(cap=1)

        buffer.record("a", now=_T1)
        buffer.record("b", now=_T1)  # eviction 1: warns
        clock.now += 61.0
        buffer.record("c", now=_T1)  # eviction 2: warns again
        clock.now += 10.0
        buffer.record("d", now=_T1)  # eviction 3: inside the new window

        assert len(self._evictions(caplog)) == 2


_OLDER_NEWER = [
    (_T1, _T2),
    ("2026-01-01T00:00:05+00:00", "2026-01-01T00:00:05.000001+00:00"),
]


class TestTheLatestTimeWins:
    @pytest.mark.parametrize(("older", "newer"), _OLDER_NEWER)
    async def test_a_buffered_read_then_record_access_then_a_flush_keeps_the_later(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, older: str, newer: str
    ) -> None:
        async with _store(tmp_path / "a.db", count=2) as store:
            _freeze_clock(monkeypatch, older)
            store._buffer_accesses(["t00000"])
            _freeze_clock(monkeypatch, newer)
            await store.record_access("t00000")

            await store.flush_access_buffer()

            assert await _row(store, "t00000") == (2, newer)

    @pytest.mark.parametrize(("older", "newer"), _OLDER_NEWER)
    async def test_a_flush_of_the_later_time_over_a_stored_earlier_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, older: str, newer: str
    ) -> None:
        async with _store(tmp_path / "b.db", count=2) as store:
            _freeze_clock(monkeypatch, older)
            await store.record_access("t00000")
            _freeze_clock(monkeypatch, newer)
            store._buffer_accesses(["t00000"])

            await store.flush_access_buffer()

            assert await _row(store, "t00000") == (2, newer)

    async def test_a_flush_into_a_never_accessed_row_sets_the_time(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stored NULL counts as earlier."""
        async with _store(tmp_path / "null.db", count=2) as store:
            assert (await _row(store, "t00000"))[1] is None
            _freeze_clock(monkeypatch, _T1)
            store._buffer_accesses(["t00000"])

            await store.flush_access_buffer()

            assert await _row(store, "t00000") == (1, _T1)

    @pytest.mark.parametrize(("older", "newer"), _OLDER_NEWER)
    async def test_record_access_at_an_earlier_time_keeps_the_stored_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, older: str, newer: str
    ) -> None:
        async with _store(tmp_path / "c.db", count=2) as store:
            _freeze_clock(monkeypatch, newer)
            await store.record_access("t00000")
            _freeze_clock(monkeypatch, older)

            await store.record_access("t00000")

            assert await _row(store, "t00000") == (2, newer)

    @pytest.mark.parametrize(("older", "newer"), _OLDER_NEWER)
    async def test_two_buffered_reads_keep_the_later_time_in_the_entry_the_overlay_and_the_flush(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, older: str, newer: str
    ) -> None:
        async with _store(tmp_path / "d.db", count=2) as store:
            _freeze_clock(monkeypatch, newer)
            store._buffer_accesses(["t00000"])
            _freeze_clock(monkeypatch, older)
            store._buffer_accesses(["t00000"])

            assert store._access_buffer.snapshot() == {"t00000": (2, newer)}
            async with store.suppress_access_tracking():
                stored = await store.get_thought("t00000")
            assert stored is not None
            [overlaid] = store._lifecycle._overlay_buffered_accesses([stored])
            assert (overlaid.access_count, overlaid.last_accessed_at) == (2, newer)

            await store.flush_access_buffer()

            assert await _row(store, "t00000") == (2, newer)

    async def test_the_overlay_keeps_a_stored_time_later_than_the_buffered_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with _store(tmp_path / "e.db", count=2) as store:
            _freeze_clock(monkeypatch, _T2)
            await store.record_access("t00000")
            _freeze_clock(monkeypatch, _T1)
            store._buffer_accesses(["t00000"])
            async with store.suppress_access_tracking():
                stored = await store.get_thought("t00000")
            assert stored is not None

            [overlaid] = store._lifecycle._overlay_buffered_accesses([stored])

            assert (overlaid.access_count, overlaid.last_accessed_at) == (2, _T2)


def _every_engrava_context_var(
    store: SqliteEngravaCore,
) -> list[tuple[contextvars.ContextVar[object], object, object]]:
    """Each ContextVar a write path reads, its default and a value that is not the default."""
    return [
        (store._current_write_unit, None, object()),
        (store._current_auto_commit_window, None, object()),
        (store._suppress_access_tracking, False, True),
        (engrava_core._IN_DERIVATION, False, True),
        (engrava_core._WARNED_CANDIDATES, None, {"some-id"}),
        (engrava_core._DERIVATION_ORIGIN, "create_thought", "somewhere-else"),
        (_task_flags._SUPPRESS_NESTED_AUTO_COMMIT, False, True),
        (SUPPRESS_SEARCH_METRICS, False, True),
        (mindql_now, None, "2026-01-01T00:00:00+00:00"),
    ]  # type: ignore[return-value]


class TestTheBackgroundFlushRunsInAFreshContext:
    @pytest.mark.parametrize("inside_window", [False, True], ids=["plain", "auto-commit-window"])
    async def test_every_engrava_context_variable_has_its_default_inside_the_task(
        self, tmp_path: Path, inside_window: bool
    ) -> None:
        async with _store(tmp_path / "ctx.db", count=10, cap=8) as store:
            variables = _every_engrava_context_var(store)
            seen: dict[str, object] = {}

            async def _record() -> int:
                seen["values"] = [var.get() for var, _default, _other in variables]
                seen["inherited"] = dict(contextvars.copy_context().items())
                return 0

            store.flush_access_buffer = _record  # type: ignore[method-assign]
            for index in range(6):
                store._access_buffer.record(f"t{index:05d}", now=_T1)
            tokens = [(var, var.set(other)) for var, _default, other in variables]
            task: asyncio.Task[None] | None = None
            try:
                if inside_window:
                    async with store.suspend_auto_commit():
                        store._schedule_access_flush()
                        task = _background_task(store)
                else:
                    store._schedule_access_flush()
                    task = _background_task(store)
            finally:
                for var, token in reversed(tokens):
                    var.reset(token)
            assert task is not None
            await asyncio.wait_for(task, 10)

            assert seen["values"] == [default for _var, default, _other in variables]
            assert seen["inherited"] == {}


class TestNoTaskWhenItCannotWrite:
    async def _fill(self, store: SqliteEngravaCore) -> None:
        for index in range(6):
            store._access_buffer.record(f"t{index:05d}", now=_T1)

    async def test_tracking_off(self, tmp_path: Path) -> None:
        conn, store = await open_store(tmp_path / "off.db", access_tracking_enabled=False)
        try:
            store._access_buffer = _AccessBuffer(cap=8)
            await self._fill(store)
            store._schedule_access_flush()
            assert _background_task(store) is None
        finally:
            await conn.close()

    async def test_closing_and_quarantined(self, tmp_path: Path) -> None:
        async with _store(tmp_path / "gone.db", cap=8) as store:
            await self._fill(store)
            store._access_flush_closing = True
            store._schedule_access_flush()
            assert _background_task(store) is None
            store._access_flush_closing = False
            store._connection_quarantined = True
            store._schedule_access_flush()
            assert _background_task(store) is None

    async def test_a_suppressed_read_never_schedules_one(self, tmp_path: Path) -> None:
        """A read-only view reads inside the suppression block and has no buffer of its own."""
        async with _store(tmp_path / "view.db", count=12, cap=8) as store:
            async with store.suppress_access_tracking():
                for index in range(8):
                    await store.get_thought(f"t{index:05d}")
            assert _background_task(store) is None
            assert len(store._access_buffer) == 0


class TestACallersTransactionIsNeverTouched:
    async def test_a_background_flush_defers_and_the_callers_rollback_removes_the_change(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _Clock()
        monkeypatch.setattr(engrava_core, "_monotonic_now", clock, raising=False)
        async with _store(tmp_path / "txn.db", count=10, cap=8) as store:
            await store._db.execute(
                "UPDATE thought SET essence = 'changed' WHERE thought_id = 't00001'"
            )
            assert store._db.in_transaction
            for index in range(6):
                store._buffer_accesses([f"t{index:05d}"])
            task = _background_task(store)
            assert task is not None
            await asyncio.wait_for(task, 10)

            assert len(store._access_buffer) == 6
            assert store._db.in_transaction
            await store._db.rollback()
            cursor = await store._db.execute(
                "SELECT essence, access_count FROM thought WHERE thought_id = 't00001'"
            )
            row = await cursor.fetchone()
            assert row is not None
            assert tuple(row) == ("essence of seed", 0)

            # No new flush within a second of the deferral, one after it.
            store._buffer_accesses(["t00006"])
            assert _background_task(store) is None
            clock.now += 1.5
            store._buffer_accesses(["t00007"])
            task = _background_task(store)
            assert task is not None
            await asyncio.wait_for(task, 10)
            assert len(store._access_buffer) == 0
            assert (await _row(store, "t00001"))[0] == 1


_COUNTS = "SELECT COALESCE(SUM(access_count), 0) FROM thought"


async def _open_store_closing_on_failure(
    path: Path,
    **kwargs: Any,  # noqa: ANN401 -- forwarded to the store
) -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
    """Open a file-backed store with its schema; a setup that fails closes its connection."""
    conn = await aiosqlite.connect(str(path))
    try:
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn, embedding_provider=None, auto_embed=False, **kwargs)
        await store.ensure_schema()
    except BaseException:
        await conn.close()
        raise
    return conn, store


class TestClose:
    async def test_close_waits_for_a_flush_in_flight_and_the_counts_are_kept(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "close.db"
        conn, store = await open_store(
            path, access_tracking_enabled=True, close_timeout_seconds=5.0
        )
        store._owns_connection = True
        gate = asyncio.Event()
        started = asyncio.Event()
        closing: asyncio.Task[None] | None = None
        try:
            await _seed(store, 10)
            store._access_buffer = _AccessBuffer(cap=8)
            real_flush = store.flush_access_buffer
            first_call = True

            async def _first_call_waits() -> int:
                nonlocal first_call
                if first_call:
                    first_call = False
                    started.set()
                    await gate.wait()
                return await real_flush()

            store.flush_access_buffer = _first_call_waits  # type: ignore[method-assign]
            for index in range(6):
                store._buffer_accesses([f"t{index:05d}"])
            assert _background_task(store) is not None
            await asyncio.wait_for(started.wait(), 10)

            closing = asyncio.create_task(store.close())
            await asyncio.sleep(0.1)
            assert not closing.done()
            gate.set()
            await _close_returns_within(closing, 20)
        finally:
            gate.set()
            await _settle_close(closing, conn)

        assert durable_rows(path, _COUNTS) == [(6,)]

    async def test_a_flush_that_never_returns_is_cancelled_inside_the_close_bound(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "wedged.db"
        bound = 0.3
        conn, store = await open_store(
            path, access_tracking_enabled=True, close_timeout_seconds=bound
        )
        store._owns_connection = True
        never = asyncio.Event()
        closing: asyncio.Task[None] | None = None
        try:
            await _seed(store, 10)
            store._access_buffer = _AccessBuffer(cap=8)

            calls = 0

            async def _wedged() -> int:
                nonlocal calls
                calls += 1
                await never.wait()
                return 0

            store.flush_access_buffer = _wedged  # type: ignore[method-assign]
            for index in range(6):
                store._buffer_accesses([f"t{index:05d}"])
            task = _background_task(store)
            assert task is not None

            began = asyncio.get_running_loop().time()
            closing = asyncio.create_task(store.close())
            await _close_returns_within(closing, 10 * bound)
            elapsed = asyncio.get_running_loop().time() - began

            # The background wait used the whole budget, so the close's own flush is
            # skipped: it is not given a second timeout of its own.
            assert calls == 1
            assert elapsed < bound + 1.0
            await asyncio.wait({task}, timeout=10)
            assert task.cancelled()
            close_task = store._quarantine_close_task
            assert close_task is not None
            assert close_task.done()
        finally:
            never.set()
            await _settle_close(closing, conn)

    async def test_a_close_that_cannot_take_the_write_lock_gives_up_and_writes_no_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Another task holds the write lock, so the bounded flush on close gives up.

        The timeouts are ordered close deadline < watchdog < write-lock acquisition
        timeout, so a close that stopped bounding its flush would fail on the watchdog,
        not end because the lock's own timeout ran out first.
        """
        path = tmp_path / "locked.db"
        conn, store = await _open_store_closing_on_failure(
            path,
            access_tracking_enabled=True,
            close_timeout_seconds=0.3,
            write_lock_acquire_timeout_seconds=30.0,
        )
        store._owns_connection = True
        try:
            held = asyncio.Event()
            release = asyncio.Event()
            holder: asyncio.Task[None] | None = None
            closing: asyncio.Task[None] | None = None
            try:
                (seeded,) = await _seed(store, 1)
                store._buffer_accesses([seeded])
                before = store._access_buffer.snapshot()
                assert set(before) == {seeded}
                assert before[seeded][0] == 1

                async def _hold_the_lock() -> None:
                    async with store._write_lock:
                        held.set()
                        await release.wait()

                holder = asyncio.create_task(_hold_the_lock())
                await asyncio.wait_for(held.wait(), 10)
                requested = asyncio.Event()
                real_acquire = store._write_lock.acquire

                async def _signal_then_acquire() -> None:
                    requested.set()
                    await real_acquire()

                monkeypatch.setattr(store._write_lock, "acquire", _signal_then_acquire)

                closing = asyncio.create_task(store.close())
                await _close_returns_within(closing, 5.0)
                assert requested.is_set(), "the close never reached the write lock"
            finally:
                release.set()
                if holder is not None:
                    await asyncio.wait({holder}, timeout=10)
                await _settle_close(closing, conn)

            assert durable_rows(path, _COUNTS) == [(0,)]
            assert store._access_buffer.snapshot() == before
            assert await wait_for_worker_exit(conn) is True
        finally:
            if worker_is_alive(conn):
                # The close under test left the connection open: close it, boundedly.
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(conn.close(), timeout=10)
                await stop_worker(conn, wait_seconds=10)


class _LoopErrors:
    """Collects what the event loop reports for tasks nobody retrieved."""

    def __init__(self) -> None:
        self.contexts: list[dict[str, object]] = []

    def __call__(self, _loop: asyncio.AbstractEventLoop, context: dict[str, object]) -> None:
        self.contexts.append(context)


def _no_closed_connection_use(caplog: pytest.LogCaptureFixture, loop_errors: _LoopErrors) -> None:
    """Nothing logged or reported mentions a ValueError or a closed connection."""
    texts = [r.getMessage() for r in caplog.records] + [str(c) for c in loop_errors.contexts]
    assert not [t for t in texts if "ValueError" in t or "closed" in t.lower()], texts
    assert loop_errors.contexts == []


async def _close_returns_within(closing: asyncio.Task[None], limit: float) -> None:
    """Fail when ``closing`` has not returned within ``limit`` seconds.

    ``close()`` defers a cancellation until it finishes, so ``wait_for`` cannot bound it:
    the close runs in its own task and is observed with a bounded ``asyncio.wait``.
    """
    done, _ = await asyncio.wait({closing}, timeout=limit)
    assert done, f"close() did not return within {limit} s"
    closing.result()


async def _settle_close(closing: asyncio.Task[None] | None, conn: aiosqlite.Connection) -> None:
    """Join a close that was started, or close the connection when none was."""
    if closing is None:
        await conn.close()
        return
    await asyncio.wait({closing}, timeout=10)


class TestCloseJoinsTheBackgroundFlush:
    async def test_a_cancelled_close_still_waits_for_the_flush_and_raises_afterwards(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG, logger=_LOGGER)
        path = tmp_path / "cancelled-close.db"
        loop = asyncio.get_running_loop()
        loop_errors = _LoopErrors()
        loop.set_exception_handler(loop_errors)
        conn, store = await open_store(
            path, access_tracking_enabled=True, close_timeout_seconds=5.0
        )
        store._owns_connection = True
        gate = asyncio.Event()
        started = asyncio.Event()
        closing: asyncio.Future[None] | None = None
        try:
            await _seed(store, 10)
            store._access_buffer = _AccessBuffer(cap=8)
            real_flush = store.flush_access_buffer

            async def _first_call_waits() -> int:
                if not started.is_set():
                    started.set()
                    await gate.wait()
                return await real_flush()

            store.flush_access_buffer = _first_call_waits  # type: ignore[method-assign]
            for index in range(6):
                store._buffer_accesses([f"t{index:05d}"])
            task = _background_task(store)
            assert task is not None
            await asyncio.wait_for(started.wait(), 10)

            closing = asyncio.ensure_future(store.close())
            await asyncio.sleep(0.1)
            closing.cancel()
            await asyncio.sleep(0.1)
            # Cancelled, yet it is still joining the flush: the connection is untouched.
            assert not closing.done()
            assert not task.done()
            assert store._quarantine_close_task is None

            gate.set()
            done, _ = await asyncio.wait({closing}, timeout=20)
            assert done
            assert closing.cancelled()
            assert task.done()
            assert not task.cancelled()
            close_task = store._quarantine_close_task
            assert close_task is not None
            assert close_task.done()
            await asyncio.sleep(0.05)
        finally:
            gate.set()
            if closing is None:
                await conn.close()
            loop.set_exception_handler(None)

        assert durable_rows(path, _COUNTS) == [(6,)]
        _no_closed_connection_use(caplog, loop_errors)

    async def _applied_but_uncommitted(
        self, store: SqliteEngravaCore, release: asyncio.Event
    ) -> None:
        """Make the flush's UPDATE apply, then not finish until ``release`` is set."""
        real_executemany = store._db.executemany

        async def _applied_then_held(sql: str, params: object) -> object:
            cursor = await real_executemany(sql, params)  # type: ignore[arg-type]
            await release.wait()
            return cursor

        store._db.executemany = _applied_then_held  # type: ignore[method-assign,assignment]

    async def test_a_flush_cancelled_at_the_deadline_rolls_back_before_the_connection_closes(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG, logger=_LOGGER)
        path = tmp_path / "deadline-rollback.db"
        bound = 0.4
        loop = asyncio.get_running_loop()
        loop_errors = _LoopErrors()
        loop.set_exception_handler(loop_errors)
        conn, store = await open_store(
            path, access_tracking_enabled=True, close_timeout_seconds=bound
        )
        store._owns_connection = True
        release = asyncio.Event()
        closing: asyncio.Task[None] | None = None
        releaser: asyncio.TimerHandle | None = None
        try:
            await _seed(store, 10)
            store._access_buffer = _AccessBuffer(cap=8)
            await self._applied_but_uncommitted(store, release)
            for index in range(6):
                store._buffer_accesses([f"t{index:05d}"])
            task = _background_task(store)
            assert task is not None

            # The flush is cancelled at ``bound``; the statement finishes inside the recovery
            # bound after that.
            releaser = loop.call_later(bound + bound / 4, release.set)
            closing = asyncio.create_task(store.close())
            await _close_returns_within(closing, 10 * bound)

            # The cancelled flush has finished, its rollback included, before close returned.
            assert task.done()
            assert task.cancelled()
            assert not store._connection_quarantined
            await asyncio.sleep(0.05)
        finally:
            release.set()
            if releaser is not None:
                releaser.cancel()
            await _settle_close(closing, conn)
            loop.set_exception_handler(None)

        assert durable_rows(path, _COUNTS) == [(0,)]
        _no_closed_connection_use(caplog, loop_errors)

    async def test_a_flush_that_cannot_settle_its_rollback_quarantines_the_store(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG, logger=_LOGGER)
        path = tmp_path / "deadline-quarantine.db"
        bound = 0.3
        loop = asyncio.get_running_loop()
        loop_errors = _LoopErrors()
        loop.set_exception_handler(loop_errors)
        conn, store = await open_store(
            path, access_tracking_enabled=True, close_timeout_seconds=bound
        )
        store._owns_connection = True
        release = asyncio.Event()
        closing: asyncio.Task[None] | None = None
        try:
            await _seed(store, 10)
            store._access_buffer = _AccessBuffer(cap=8)
            await self._applied_but_uncommitted(store, release)
            for index in range(6):
                store._buffer_accesses([f"t{index:05d}"])
            task = _background_task(store)
            assert task is not None

            began = loop.time()
            closing = asyncio.create_task(store.close())
            await _close_returns_within(closing, 10 * bound)
            elapsed = loop.time() - began

            assert store._connection_quarantined
            # The flush wait, then one recovery bound, then the (quarantine's) close.
            assert elapsed < 3 * bound + 1.0
            release.set()
            await asyncio.wait({task}, timeout=10)
            assert task.done()
            await asyncio.sleep(0.05)
        finally:
            release.set()
            await _settle_close(closing, conn)
            loop.set_exception_handler(None)

        assert durable_rows(path, _COUNTS) == [(0,)]
        _no_closed_connection_use(caplog, loop_errors)


class TestAFailingBackgroundFlush:
    async def test_a_trigger_that_aborts_is_logged_once_and_the_reader_is_unaffected(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_LOGGER)
        async with _store(tmp_path / "trigger.db", count=10, cap=8) as store:
            await store._db.execute(
                "CREATE TRIGGER no_access_updates BEFORE UPDATE OF access_count ON thought "
                "BEGIN SELECT RAISE(ABORT, 'no access updates'); END"
            )
            await store._db.commit()

            for index in range(6):
                record = await store.get_thought(f"t{index:05d}")
                assert record is not None
            task = _background_task(store)
            assert task is not None
            await asyncio.wait_for(task, 10)

            assert task.exception() is None
            failures = [
                r.getMessage()
                for r in caplog.records
                if "background access-buffer flush failed" in r.getMessage()
            ]
            assert len(failures) == 1
            assert "Error" in failures[0]
            assert not store._db.in_transaction
            assert (await _row(store, "t00000"))[0] == 0

    async def test_a_lock_timeout_is_logged_once_and_the_reader_is_unaffected(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_LOGGER)
        async with _store(
            tmp_path / "timeout.db", count=10, cap=8, write_lock_acquire_timeout_seconds=0.05
        ) as store:
            holding = asyncio.Event()
            release = asyncio.Event()

            async def _hold_the_write_lock() -> None:
                async with store._write_lock:
                    holding.set()
                    await release.wait()

            holder = asyncio.create_task(_hold_the_write_lock())
            try:
                await asyncio.wait_for(holding.wait(), 10)
                for index in range(6):
                    assert await store.get_thought(f"t{index:05d}") is not None
                task = _background_task(store)
                assert task is not None
                await asyncio.wait_for(task, 10)
            finally:
                release.set()
                await asyncio.wait_for(holder, 10)

            failures = [
                r.getMessage()
                for r in caplog.records
                if "background access-buffer flush failed" in r.getMessage()
            ]
            assert len(failures) == 1
            assert "WriteLockTimeoutError" in failures[0]
            # Nothing was drained; a later flush applies it.
            assert len(store._access_buffer) == 6
