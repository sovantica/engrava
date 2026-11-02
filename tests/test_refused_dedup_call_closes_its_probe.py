"""A dedup call that fails having written nothing closes the transaction it opened.

``create_thought(deduplicate=True)``, ``get_or_create``, ``upsert_by_hash`` and
``confirm_thought`` take the cross-connection write lock with a ``BEGIN
IMMEDIATE`` when no transaction is open. Outside a ``suspend_auto_commit()``
window a failure rolls that transaction back. Inside an empty window it used to
be left to the window's exit, so a caller who caught the refusal held the write
reservation, and every other connection waited, until the window ended.

The rule these tests pin: a failure that wrote nothing closes the transaction the
call itself opened, inside a window too; a failure after a write, a cancellation,
and a store that replaces ``update_thought`` keep today's behaviour.
"""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from engrava import (
    EmbeddingGenerationError,
    InvalidTransitionError,
    LifecycleStatus,
    RevisionToken,
    SqliteEngravaCore,
    ThoughtNotFoundError,
    ThoughtRecord,
)
from tests._token_support import connect as open_connection
from tests._token_support import row_of, thought

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    import aiosqlite

SEEDED_CONTENT = "content of t-1"
FRESH_CONTENT = "fresh content"
PENDING_CONTENT = "content of pending"


class PrepareCore(SqliteEngravaCore):
    """Overrides only the preparation seam, so ``update_thought`` stays the core's own."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.on_prepare: Callable[[ThoughtRecord], Awaitable[ThoughtRecord]] | None = None

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        if self.on_prepare is None:
            return thought
        return await self.on_prepare(thought)


@dataclass
class Env:
    path: str
    store: PrepareCore
    db: aiosqlite.Connection
    other: aiosqlite.Connection
    other_store: SqliteEngravaCore


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    path = str(tmp_path / "closes-its-probe.db")
    first = await open_connection(path, wal=True)
    second = await open_connection(path, wal=True)
    store = PrepareCore(first)
    await store.ensure_schema()
    await first.commit()
    # No busy wait: a write lock the first connection still holds fails at once.
    await second.execute("PRAGMA busy_timeout = 0")
    yield Env(path, store, first, second, SqliteEngravaCore(second))
    await first.close()
    await second.close()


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


async def seen_by(other: aiosqlite.Connection, thought_id: str) -> bool:
    return await row_of(other, thought_id) is not None


async def break_priority(db: aiosqlite.Connection, thought_id: str) -> None:
    """Store a priority the mapper refuses, through the connection's open transaction."""
    await db.execute("UPDATE thought SET priority = 'BOGUS' WHERE thought_id = ?", (thought_id,))


def candidate(content: str, **edits: object) -> ThoughtRecord:
    """A candidate that differs from the seeded row in the fields ``edits`` names."""
    return thought("cand", content=content).model_copy(update=edits)


@dataclass(frozen=True)
class Case:
    """One failing call, and what it raises."""

    expected: type[Exception]
    call: Callable[[Env], Awaitable[object]]
    #: The failing row is met by the decisive probe, not the exploratory one.
    second_probe: bool = False
    #: The row the probe finds has a stored priority the mapper refuses.
    flawed_row: bool = False
    #: The failure comes out of the matched-row update, not out of the probe.
    matched_row: bool = False


def upsert(content: str, **edits: object) -> Callable[[Env], Awaitable[object]]:
    async def call(env: Env) -> object:
        return await env.store.upsert_by_hash(candidate(content, **edits))

    return call


async def get_or_create(env: Env) -> object:
    return await env.store.get_or_create(candidate(SEEDED_CONTENT))


async def create_deduplicating(env: Env) -> object:
    return await env.store.create_thought(candidate(SEEDED_CONTENT), deduplicate=True)


async def confirm_seeded(env: Env) -> object:
    return await env.store.confirm_thought("t-1")


async def confirm_absent(env: Env) -> object:
    return await env.store.confirm_thought("absent")


TRANSITION = {"lifecycle_status": LifecycleStatus.CREATED}
#: Out of range, so ``update_thought``'s validation refuses it before it writes.
VALUE = {"confidence": 7.0}

CASES: dict[str, Case] = {
    "upsert-transition-first": Case(
        InvalidTransitionError, upsert(SEEDED_CONTENT, **TRANSITION), matched_row=True
    ),
    "upsert-transition-second": Case(
        InvalidTransitionError,
        upsert(FRESH_CONTENT, **TRANSITION),
        second_probe=True,
        matched_row=True,
    ),
    "upsert-value-first": Case(ValueError, upsert(SEEDED_CONTENT, **VALUE), matched_row=True),
    "upsert-value-second": Case(
        ValueError, upsert(FRESH_CONTENT, **VALUE), second_probe=True, matched_row=True
    ),
    "upsert-mapper-first": Case(ValueError, upsert(SEEDED_CONTENT), flawed_row=True),
    "upsert-mapper-second": Case(
        ValueError, upsert(FRESH_CONTENT), second_probe=True, flawed_row=True
    ),
    "get-or-create-mapper": Case(ValueError, get_or_create, flawed_row=True),
    "create-deduplicating-mapper": Case(ValueError, create_deduplicating, flawed_row=True),
    "confirm-mapper": Case(ValueError, confirm_seeded, flawed_row=True),
    "confirm-absent": Case(ThoughtNotFoundError, confirm_absent),
}


async def arrange(env: Env, case: Case) -> None:
    """Seed the row the call meets."""
    await env.store.create_thought(thought("t-1"))
    if case.flawed_row and not case.second_probe:
        await break_priority(env.db, "t-1")
        await env.db.commit()


def wire_preparation(env: Env, case: Case, *, pending: bool) -> None:
    """For a decisive-probe case, make the row appear while the candidate is prepared.

    Without a pending write another connection inserts the row, which is the race the
    decisive probe exists for. A pending write holds the write lock, so no other
    connection can insert; the preparation redirects the candidate to the row the
    window itself wrote instead. Wired right before the call, so the window's own
    writes are prepared as usual.
    """
    if not case.second_probe:
        return

    async def prepare(prepared: ThoughtRecord) -> ThoughtRecord:
        env.store.on_prepare = None
        if pending:
            return prepared.model_copy(update={"content": PENDING_CONTENT})
        await env.other_store.create_thought(thought("t-2", content=prepared.content))
        if case.flawed_row:
            await break_priority(env.other, "t-2")
            await env.other.commit()
        return prepared

    env.store.on_prepare = prepare


async def write_pending(env: Env, case: Case) -> None:
    """The window's own write, which holds the transaction open."""
    await env.store.create_thought(thought("pending"))
    if case.flawed_row and case.second_probe:
        await break_priority(env.db, "pending")


@pytest.fixture(params=sorted(CASES))
def case(request: pytest.FixtureRequest) -> Case:
    return CASES[request.param]


def assert_refused_where_expected(
    env: Env, case: Case, caught: pytest.ExceptionInfo[Exception]
) -> None:
    """The exception is the one raised today, from the place the case aims at."""
    assert caught.value.__cause__ is None
    assert (
        any(entry.name == "_upsert_matched_row" for entry in caught.traceback) == case.matched_row
    )
    # A decisive-probe case really got past its preparation.
    assert env.store.on_prepare is None


class TestAWriteFreeFailureClosesTheProbe:
    async def test_inside_an_empty_window_the_transaction_is_closed_and_the_window_goes_on(
        self, env: Env, case: Case
    ) -> None:
        await arrange(env, case)
        wire_preparation(env, case, pending=False)

        async with env.store.suspend_auto_commit():
            with pytest.raises(case.expected) as caught:
                await case.call(env)

            assert_refused_where_expected(env, case, caught)
            assert not env.db.in_transaction
            assert await other_can_write(env.other)

            await env.store.create_thought(thought("later"))
            assert env.db.in_transaction

        assert not env.db.in_transaction
        assert await seen_by(env.other, "later")

    async def test_inside_a_window_with_a_pending_write_the_transaction_stays_open(
        self, env: Env, case: Case
    ) -> None:
        await arrange(env, case)

        async with env.store.suspend_auto_commit():
            await write_pending(env, case)
            wire_preparation(env, case, pending=True)
            with pytest.raises(case.expected) as caught:
                await case.call(env)

            assert_refused_where_expected(env, case, caught)
            assert env.db.in_transaction
            assert await row_of(env.db, "pending") is not None
            assert not await seen_by(env.other, "pending")

        assert not env.db.in_transaction
        assert await seen_by(env.other, "pending")

    async def test_outside_a_window_nothing_stays_open(self, env: Env, case: Case) -> None:
        await arrange(env, case)
        wire_preparation(env, case, pending=False)

        with pytest.raises(case.expected) as caught:
            await case.call(env)

        assert_refused_where_expected(env, case, caught)
        assert not env.db.in_transaction
        assert await other_can_write(env.other)


class _ArmedProvider:
    """An embedding provider that works until it is armed to fail."""

    dimension = 4
    model_name = "armed-4"

    def __init__(self) -> None:
        self.armed = False

    async def embed(self, text: str) -> list[float]:
        if self.armed:
            msg = "provider offline"
            raise RuntimeError(msg)
        return [1.0, 2.0, 3.0, 4.0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


class TestAFailureAfterTheWriteStays:
    async def test_a_matched_row_upsert_whose_embedding_fails_keeps_its_pending_update(
        self, env: Env
    ) -> None:
        provider = _ArmedProvider()
        store = SqliteEngravaCore(
            env.db,
            embedding_provider=provider,  # type: ignore[arg-type]
            auto_embed=True,
            require_embedding=True,
        )
        await store.create_thought(thought("t-1"))
        provider.armed = True

        async with store.suspend_auto_commit():
            with pytest.raises(EmbeddingGenerationError):
                await store.upsert_by_hash(candidate(SEEDED_CONTENT, essence="changed essence"))

            assert env.db.in_transaction
            row = await row_of(env.db, "t-1")
            assert row is not None
            assert row["essence"] == "changed essence"
            other_row = await row_of(env.other, "t-1")
            assert other_row is not None
            assert other_row["essence"] == "essence of t-1"

        assert not env.db.in_transaction
        committed = await row_of(env.other, "t-1")
        assert committed is not None
        assert committed["essence"] == "changed essence"


class _BoomError(Exception):
    """An ordinary exception no library code raises."""


async def settle(store: SqliteEngravaCore) -> None:
    """Let a quarantine's detached close finish, so the fixture's own close does not wait."""
    assert store._quarantine_close_task is not None
    await asyncio.gather(store._quarantine_close_task, return_exceptions=True)


async def table_exists(db: aiosqlite.Connection, name: str) -> bool:
    cursor = await db.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,))
    return await cursor.fetchone() is not None


class _OverridingCore(SqliteEngravaCore):
    """A store that replaces ``update_thought`` by subclassing."""

    writes = False

    async def update_thought(
        self,
        thought_id: str,
        *,
        expected_revision: RevisionToken | None = None,
        **changes: object,
    ) -> ThoughtRecord:
        return await refuse_the_update(self, writes=self.writes)


async def refuse_the_update(store: SqliteEngravaCore, *, writes: bool) -> ThoughtRecord:
    """What an override does before it refuses: optionally a write ``total_changes`` cannot see."""
    if writes:
        await store._db.execute("CREATE TABLE gate_marker (x INTEGER)")
    msg = "refused by the override"
    raise ValueError(msg)


async def overridden_store(
    env: Env, kind: str, *, writes: bool, monkeypatch: pytest.MonkeyPatch
) -> SqliteEngravaCore:
    """A store, seeded, whose effective ``update_thought`` is an override of the given kind."""
    store: SqliteEngravaCore
    if kind == "subclass":
        store = _OverridingCore(env.db)
        store.writes = writes
        await store.create_thought(thought("t-1"))
    elif kind == "instance":
        store = SqliteEngravaCore(env.db)
        await store.create_thought(thought("t-1"))

        async def instance_update(thought_id: str, **changes: object) -> ThoughtRecord:
            return await refuse_the_update(store, writes=writes)

        store.update_thought = instance_update  # type: ignore[method-assign,assignment]
    else:
        store = SqliteEngravaCore(env.db)
        await store.create_thought(thought("t-1"))

        async def class_update(
            self: SqliteEngravaCore, thought_id: str, **changes: object
        ) -> ThoughtRecord:
            return await refuse_the_update(self, writes=writes)

        monkeypatch.setattr(SqliteEngravaCore, "update_thought", class_update)
    return store


class TestTheLimitsHold:
    async def test_a_cancellation_before_any_write_leaves_the_transaction_to_the_window(
        self, env: Env
    ) -> None:
        store = env.store
        await store.create_thought(thought("t-1"))
        original = store._read_thought_row_for_write

        async def cancelled(*args: object, **kwargs: object) -> object:
            raise asyncio.CancelledError

        store._read_thought_row_for_write = cancelled  # type: ignore[method-assign,assignment]
        async with store.suspend_auto_commit():
            with pytest.raises(asyncio.CancelledError):
                await store.upsert_by_hash(candidate(SEEDED_CONTENT, essence="changed essence"))

            assert env.db.in_transaction
            store._read_thought_row_for_write = original  # type: ignore[method-assign]

        assert not env.db.in_transaction

    async def test_a_callers_own_transaction_survives_even_when_nothing_was_ever_written(
        self, env: Env
    ) -> None:
        """A fresh connection has changed no row, so only the ownership test keeps this apart."""
        fresh = await open_connection(env.path, wal=True)
        try:
            store = SqliteEngravaCore(fresh)
            async with store.suspend_auto_commit():
                await fresh.execute("BEGIN")
                await fresh.execute("CREATE TABLE caller_marker (x INTEGER)")
                assert fresh.total_changes == 0

                with pytest.raises(ThoughtNotFoundError):
                    await store.confirm_thought("absent")

                assert fresh.in_transaction
                assert await table_exists(fresh, "caller_marker")
                assert not await table_exists(env.other, "caller_marker")

            assert await table_exists(env.other, "caller_marker")
        finally:
            await fresh.close()

    async def test_an_ordinary_exception_after_a_quarantine_is_not_replaced(self, env: Env) -> None:
        store = env.store
        await store.create_thought(thought("t-1"))

        async def quarantining(*args: object, **kwargs: object) -> object:
            await store._quarantine_connection("test")
            raise _BoomError

        store._get_thought_row = quarantining  # type: ignore[method-assign,assignment]
        try:
            with pytest.raises(_BoomError):
                async with store.suspend_auto_commit():
                    await store.confirm_thought("t-1")
        finally:
            await settle(store)

    @pytest.mark.parametrize("kind", ["subclass", "instance", "class"])
    async def test_a_store_that_replaces_update_thought_keeps_the_pending_write_of_its_override(
        self, env: Env, kind: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await overridden_store(env, kind, writes=True, monkeypatch=monkeypatch)

        async with store.suspend_auto_commit():
            with pytest.raises(ValueError, match="refused by the override"):
                await store.upsert_by_hash(candidate(SEEDED_CONTENT, essence="changed essence"))

            assert env.db.in_transaction
            assert await table_exists(env.db, "gate_marker")
            assert not await table_exists(env.other, "gate_marker")

        assert not env.db.in_transaction
        assert await table_exists(env.other, "gate_marker")

    @pytest.mark.parametrize("kind", ["subclass", "instance", "class"])
    async def test_a_store_that_replaces_update_thought_keeps_todays_rule_for_a_write_free_refusal(
        self, env: Env, kind: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await overridden_store(env, kind, writes=False, monkeypatch=monkeypatch)

        async with store.suspend_auto_commit():
            with pytest.raises(ValueError, match="refused by the override"):
                await store.upsert_by_hash(candidate(SEEDED_CONTENT, essence="changed essence"))

            assert env.db.in_transaction

        assert not env.db.in_transaction

    @pytest.mark.parametrize("fault", ["operational", "cancelled"])
    async def test_a_failing_rollback_quarantines_and_never_replaces_the_refusal(
        self, env: Env, fault: str
    ) -> None:
        injected: BaseException
        injected = (
            sqlite3.OperationalError("disk I/O error")
            if fault == "operational"
            else asyncio.CancelledError()
        )

        async def failing_rollback() -> None:
            raise injected

        env.db.rollback = failing_rollback  # type: ignore[method-assign]
        expected: type[BaseException] = (
            ThoughtNotFoundError if fault == "operational" else asyncio.CancelledError
        )
        try:
            with pytest.raises(expected) as caught:
                async with env.store.suspend_auto_commit():
                    await env.store.confirm_thought("absent")
        finally:
            await settle(env.store)

        assert env.store._connection_quarantined
        if fault == "operational":
            assert caught.value.__cause__ is injected
        else:
            assert caught.value is injected
