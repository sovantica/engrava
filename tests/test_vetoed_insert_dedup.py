"""A vetoed insert on the dedup miss paths raises and leaves no write reservation.

``create_thought(deduplicate=True)``, ``get_or_create`` and ``upsert_by_hash`` take a
``BEGIN IMMEDIATE`` for their decisive probe. A vetoed insert raises ``EngravaError``, and
the probe finalizes the transaction it opened while both locks are held, also inside an
empty ``suspend_auto_commit()`` window where a vetoing trigger's own audit insert has moved
``total_changes``. A cancellation that escapes the insert phase is finalized the same way.
Dedup hits run no insert and are unchanged (the ``control`` tests).
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from typing import TYPE_CHECKING

import pytest

from engrava import ConnectionQuarantinedError, EngravaError, SqliteEngravaCore
from tests._token_support import connect, revision_of, row_of, thought
from tests._vetoed_insert_support import (
    audit_count,
    build_store,
    journal_count,
    scalar,
    vetoed,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable
    from pathlib import Path

    import aiosqlite

API = pytest.mark.parametrize("api", ["create", "get_or_create", "upsert"])
WINDOW = pytest.mark.parametrize("windowed", [False, True], ids=["outside", "in-window"])


async def _call(store: SqliteEngravaCore, api: str, candidate: object) -> object:
    assert hasattr(candidate, "thought_id")
    if api == "create":
        return await store.create_thought(candidate, deduplicate=True)  # type: ignore[arg-type]
    if api == "get_or_create":
        return await store.get_or_create(candidate)  # type: ignore[arg-type]
    return await store.upsert_by_hash(candidate)  # type: ignore[arg-type]


async def other_can_write(other: aiosqlite.Connection) -> bool:
    """Whether a second connection takes the write lock right now, without waiting."""
    try:
        await other.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        if "locked" not in str(exc):
            raise
        return False
    await other.rollback()
    return True


class Env:
    def __init__(
        self, db: aiosqlite.Connection, store: SqliteEngravaCore, other: aiosqlite.Connection
    ) -> None:
        self.db = db
        self.store = store
        self.other = other


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    db, store, _ = await build_store(
        str(tmp_path / "dedup.db"), audited=True, embed=False, wal=True
    )
    other = await connect(str(tmp_path / "dedup.db"), wal=True)
    await other.execute("PRAGMA busy_timeout = 0")
    yield Env(db, store, other)
    await other.close()
    await db.close()


class TestAVetoedMissRaises:
    @API
    @WINDOW
    async def test_raises_stores_nothing_and_releases_the_reservation(
        self, env: Env, api: str, windowed: bool
    ) -> None:
        async def attempt() -> None:
            with pytest.raises(EngravaError) as raised:
                await _call(env.store, api, vetoed("veto-1"))
            assert type(raised.value) is EngravaError
            assert "veto-1" in str(raised.value)
            assert await other_can_write(env.other)

        if windowed:
            async with env.store.suspend_auto_commit():
                await attempt()
                assert not env.db.in_transaction
        else:
            await attempt()
        assert await row_of(env.db, "veto-1") is None
        assert await journal_count(env.db) == 0
        assert await audit_count(env.db) == 0
        assert await other_can_write(env.other)

    @API
    async def test_a_callers_open_transaction_keeps_its_earlier_work(
        self, env: Env, api: str
    ) -> None:
        async with env.store.suspend_auto_commit():
            await env.store.create_thought(thought("keep"))
            with pytest.raises(EngravaError):
                await _call(env.store, api, vetoed("veto-1"))
            assert env.db.in_transaction
            assert await row_of(env.db, "keep") is not None
            assert await audit_count(env.db) == 0
        assert await row_of(env.other, "keep") is not None
        assert await row_of(env.other, "veto-1") is None

    @API
    @WINDOW
    async def test_a_failing_rollback_quarantines_and_surfaces(
        self, env: Env, api: str, windowed: bool
    ) -> None:
        store = env.store

        def broken() -> Awaitable[None]:
            msg = "rollback refused"
            raise sqlite3.OperationalError(msg)

        insert = store._insert_new_thought_row

        async def break_then_insert(*args: object, **kwargs: object) -> object:
            # Only the veto route's rollback fails, not the exploratory probe's earlier one.
            env.db.rollback = broken  # type: ignore[method-assign,assignment]
            return await insert(*args, **kwargs)  # type: ignore[arg-type]

        async def attempt() -> None:
            store._insert_new_thought_row = break_then_insert  # type: ignore[method-assign,assignment]
            with pytest.raises(EngravaError) as raised:
                await _call(store, api, vetoed("veto-1"))
            assert type(raised.value) is EngravaError
            assert isinstance(raised.value.__cause__, sqlite3.OperationalError)

        try:
            if windowed:
                with pytest.raises(ConnectionQuarantinedError):
                    async with store.suspend_auto_commit():
                        await attempt()
            else:
                await attempt()
            assert store._connection_quarantined
            with pytest.raises(ConnectionQuarantinedError):
                await store.create_thought(thought("after"))
        finally:
            if store._quarantine_close_task is not None:
                await asyncio.gather(store._quarantine_close_task, return_exceptions=True)


class _Pause:
    """A SQL function the trigger calls, so the INSERT can be held before its veto."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self) -> int:
        self.entered.set()
        assert self.release.wait(10)
        return 1


class TestCancellation:
    @API
    async def test_cancelled_while_the_insert_is_awaited(self, env: Env, api: str) -> None:
        pause = _Pause()
        await env.db.create_function("pause_insert", 0, pause)
        await env.db.execute("DROP TRIGGER veto_thought_insert")
        await env.db.execute(
            "CREATE TRIGGER veto_thought_insert BEFORE INSERT ON thought "
            "WHEN NEW.content LIKE '%VETOME%' BEGIN "
            "INSERT INTO audit_log (note) VALUES (NEW.thought_id); "
            "SELECT pause_insert(); SELECT RAISE(IGNORE); END"
        )
        await env.db.commit()
        seen: dict[str, object] = {}

        async def body() -> None:
            async with env.store.suspend_auto_commit():
                try:
                    await _call(env.store, api, vetoed("veto-1"))
                except asyncio.CancelledError:
                    seen["cancelled"] = True
                seen["open"] = env.db.in_transaction
                seen["peer"] = await other_can_write(env.other)
                seen["audit"] = await audit_count(env.db)

        task = asyncio.ensure_future(body())
        assert await asyncio.to_thread(pause.entered.wait, 10)
        task.cancel()
        pause.release.set()
        await task

        assert seen == {"cancelled": True, "open": False, "peer": True, "audit": 0}
        await env.store.create_thought(thought("after"))
        assert await row_of(env.db, "after") is not None

    @API
    async def test_cancelled_during_the_savepoints_rollback(self, env: Env, api: str) -> None:
        seen: dict[str, object] = {}
        original = env.db.execute

        async def body() -> None:
            task = asyncio.current_task()
            assert task is not None
            fired = False

            async def execute(sql: str, *args: object, **kwargs: object) -> object:
                nonlocal fired
                if sql.startswith("ROLLBACK TO") and not fired:
                    fired = True
                    task.cancel()
                return await original(sql, *args, **kwargs)

            env.db.execute = execute  # type: ignore[method-assign,assignment]
            async with env.store.suspend_auto_commit():
                try:
                    await _call(env.store, api, vetoed("veto-1"))
                except asyncio.CancelledError:
                    seen["cancelled"] = True
                env.db.execute = original  # type: ignore[method-assign]
                seen["open"] = env.db.in_transaction
                seen["peer"] = await other_can_write(env.other)
                seen["audit"] = await audit_count(env.db)

        await asyncio.ensure_future(body())

        assert seen == {"cancelled": True, "open": False, "peer": True, "audit": 0}
        await env.store.create_thought(thought("after"))

    @API
    async def test_a_cancellation_inside_a_callers_transaction_leaves_it_open(
        self, env: Env, api: str
    ) -> None:
        seen: dict[str, object] = {}
        original = env.db.execute

        async def body() -> None:
            task = asyncio.current_task()
            assert task is not None
            fired = False

            async def execute(sql: str, *args: object, **kwargs: object) -> object:
                nonlocal fired
                if sql.startswith("ROLLBACK TO") and not fired:
                    fired = True
                    task.cancel()
                return await original(sql, *args, **kwargs)

            async with env.store.suspend_auto_commit():
                await env.store.create_thought(thought("keep"))
                env.db.execute = execute  # type: ignore[method-assign,assignment]
                try:
                    await _call(env.store, api, vetoed("veto-1"))
                except asyncio.CancelledError:
                    seen["cancelled"] = True
                env.db.execute = original  # type: ignore[method-assign]
                seen["open"] = env.db.in_transaction
                seen["keep"] = await row_of(env.db, "keep") is not None
                seen["audit"] = await audit_count(env.db)

        await asyncio.ensure_future(body())

        assert seen == {"cancelled": True, "open": True, "keep": True, "audit": 0}


class TestAnAcceptedInsertIsNotUndoneByACancellation:
    """Control: once the insert's savepoint was released the write belongs to the transaction."""

    @API
    @WINDOW
    async def test_a_cancellation_after_the_release_keeps_the_write_for_the_window(
        self, env: Env, api: str, windowed: bool
    ) -> None:
        seen: dict[str, object] = {}
        original = env.db.execute

        async def body() -> None:
            task = asyncio.current_task()
            assert task is not None
            fired = False

            async def execute(sql: str, *args: object, **kwargs: object) -> object:
                nonlocal fired
                result = await original(sql, *args, **kwargs)
                if sql.startswith("RELEASE insert_new_thought_row") and not fired:
                    fired = True
                    task.cancel()
                return result

            env.db.execute = execute  # type: ignore[method-assign,assignment]
            try:
                if windowed:
                    async with env.store.suspend_auto_commit():
                        try:
                            await _call(env.store, api, thought("acc-1"))
                        except asyncio.CancelledError:
                            seen["cancelled"] = True
                        env.db.execute = original  # type: ignore[method-assign]
                        seen["open"] = env.db.in_transaction
                        seen["pending"] = await row_of(env.db, "acc-1") is not None
                else:
                    try:
                        await _call(env.store, api, thought("acc-1"))
                    except asyncio.CancelledError:
                        seen["cancelled"] = True
                    env.db.execute = original  # type: ignore[method-assign]
                    seen["open"] = env.db.in_transaction
            finally:
                env.db.execute = original  # type: ignore[method-assign]

        await asyncio.ensure_future(body())

        if windowed:
            # The accepted write and its journal entry are the window's to commit.
            assert seen == {"cancelled": True, "open": True, "pending": True}
            assert await row_of(env.other, "acc-1") is not None
            assert await journal_count(env.other, "acc-1") == 1
        else:
            # Outside a window nothing is left pending for a later commit to publish.
            assert seen == {"cancelled": True, "open": False}
            assert await row_of(env.other, "acc-1") is None
            assert await journal_count(env.other, "acc-1") == 0


class _JournalRefusedError(ValueError):
    """What the journal raises in the tests below, a ``ValueError`` after the row was written."""


class TestAFailureAfterTheInsertUnwound:
    """A journal ``ValueError`` is routed like any other failure of the insert phase."""

    @staticmethod
    def _refuse_the_journal(store: SqliteEngravaCore) -> None:
        journal = store._journal
        assert journal is not None
        original = journal.append

        async def append(*args: object, **kwargs: object) -> object:
            if kwargs.get("mutation_type") == "INSERT_THOUGHT":
                msg = "journal refused"
                raise _JournalRefusedError(msg)
            return await original(*args, **kwargs)  # type: ignore[arg-type]

        journal.append = append  # type: ignore[method-assign,assignment]

    @API
    @WINDOW
    async def test_the_write_is_undone_and_the_reservation_released(
        self, env: Env, api: str, windowed: bool
    ) -> None:
        self._refuse_the_journal(env.store)

        async def attempt() -> None:
            with pytest.raises(_JournalRefusedError):
                await _call(env.store, api, thought("acc-1"))
            assert not env.db.in_transaction
            assert await other_can_write(env.other)

        if windowed:
            async with env.store.suspend_auto_commit():
                await attempt()
        else:
            await attempt()
        assert await row_of(env.db, "acc-1") is None
        assert await journal_count(env.db) == 0

    @API
    @WINDOW
    async def test_a_failing_rollback_quarantines_and_keeps_the_exception_chain(
        self, env: Env, api: str, windowed: bool
    ) -> None:
        store = env.store
        self._refuse_the_journal(store)
        insert = store._insert_new_thought_row

        def broken() -> Awaitable[None]:
            msg = "rollback refused"
            raise sqlite3.OperationalError(msg)

        async def break_then_insert(*args: object, **kwargs: object) -> object:
            env.db.rollback = broken  # type: ignore[method-assign,assignment]
            return await insert(*args, **kwargs)  # type: ignore[arg-type]

        store._insert_new_thought_row = break_then_insert  # type: ignore[method-assign,assignment]

        async def attempt() -> None:
            with pytest.raises(_JournalRefusedError) as raised:
                await _call(store, api, thought("acc-1"))
            assert isinstance(raised.value.__cause__, sqlite3.OperationalError)

        try:
            if windowed:
                with pytest.raises(ConnectionQuarantinedError):
                    async with store.suspend_auto_commit():
                        await attempt()
            else:
                await attempt()
            assert store._connection_quarantined
            with pytest.raises(ConnectionQuarantinedError):
                await store.create_thought(thought("after"))
        finally:
            if store._quarantine_close_task is not None:
                await asyncio.gather(store._quarantine_close_task, return_exceptions=True)


class TestDedupHitsUnderTheTrigger:
    """Controls: a hit runs no INSERT, so the trigger never fires."""

    async def test_control_create_thought_bumps_the_confirmation_count(self, env: Env) -> None:
        await env.store.create_thought(thought("seed"))
        hit = await env.store.create_thought(
            thought("again", content="content of seed"), deduplicate=True
        )
        assert hit.thought_id == "seed"
        assert hit.confirmation_count == 1
        assert await row_of(env.db, "again") is None

    async def test_control_get_or_create_bumps_and_reports_not_created(self, env: Env) -> None:
        await env.store.create_thought(thought("seed"))
        record, created = await env.store.get_or_create(thought("again", content="content of seed"))
        assert (record.thought_id, created, record.confirmation_count) == ("seed", False, 1)

    async def test_control_an_unchanged_upsert_changes_nothing(self, env: Env) -> None:
        await env.store.create_thought(thought("seed"))
        revision = await revision_of(env.db, "seed")
        journal = await journal_count(env.db)
        record = await env.store.upsert_by_hash(
            thought("again", content="content of seed", essence="essence of seed")
        )
        assert record.thought_id == "seed"
        assert await revision_of(env.db, "seed") == revision
        assert await journal_count(env.db) == journal

    async def test_control_a_changed_upsert_updates_the_mutable_fields(self, env: Env) -> None:
        await env.store.create_thought(thought("seed"))
        record = await env.store.upsert_by_hash(
            thought("again", content="content of seed", essence="a new essence")
        )
        assert (record.thought_id, record.essence) == ("seed", "a new essence")
        assert await scalar(env.db, "SELECT COUNT(*) FROM thought") == 1
