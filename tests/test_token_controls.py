"""Controls for the caller-held token: what must not change when it is not used.

Nothing here touches the token API, so every case runs, and passes, on the
release tip before the token exists as well as after. They pin the behaviour
the token work must leave alone: ``get_thought`` keeps its type and its
side effects, and the four methods that gain ``expected_revision`` behave as
they always did when it is omitted.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    DefaultEngravaHooks,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _thought(thought_id: str = "t-1", **overrides: object) -> ThoughtRecord:
    params: dict[str, object] = {
        "thought_id": thought_id,
        "thought_type": ThoughtType.OBSERVATION,
        "essence": f"essence of {thought_id}",
        "content": f"content of {thought_id}",
        "priority": Priority.P3,
        "lifecycle_status": LifecycleStatus.ACTIVE,
        "source": "test",
    }
    params.update(overrides)
    return ThoughtRecord(**params)  # type: ignore[arg-type]


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    await SqliteEngravaCore(conn).ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    return SqliteEngravaCore(db)


class _CountingHooks(DefaultEngravaHooks):
    def __init__(self) -> None:
        self.retrieved: list[str] = []

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.retrieved.append(thought.thought_id)
        return thought


class TestGetThoughtIsUnchanged:
    """``get_thought`` returns a plain record, buffers one access and runs the hook once."""

    async def test_it_returns_the_record_itself_not_an_envelope(
        self, store: SqliteEngravaCore
    ) -> None:
        created = await store.create_thought(_thought())

        fetched = await store.get_thought("t-1")

        assert type(fetched) is ThoughtRecord
        assert fetched == created

    async def test_an_absent_id_returns_none(self, store: SqliteEngravaCore) -> None:
        assert await store.get_thought("missing") is None

    async def test_it_buffers_one_access_and_none_when_suppressed(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db, access_tracking_enabled=True)
        await store.create_thought(_thought())
        await store.flush_access_buffer()

        await store.get_thought("t-1")
        assert await store.flush_access_buffer() == 1

        async with store.suppress_access_tracking():
            await store.get_thought("t-1")
        assert await store.flush_access_buffer() == 0

    async def test_it_runs_the_retrieval_hook_once(self, db: aiosqlite.Connection) -> None:
        hooks = _CountingHooks()
        store = SqliteEngravaCore(db, hooks=hooks)
        await store.create_thought(_thought())
        hooks.retrieved.clear()

        await store.get_thought("t-1")

        assert hooks.retrieved == ["t-1"]


class _SeamCounting(SqliteEngravaCore):
    """A store that counts the preparation seam and the content-hash probes."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.seam_calls = 0
        self.probe_calls = 0

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.seam_calls += 1
        return await super().prepare_thought_for_insert(thought)

    async def _get_thought_by_content_hash(
        self, content_hash: str, *, scope: str | None
    ) -> ThoughtRecord | None:
        self.probe_calls += 1
        return await super()._get_thought_by_content_hash(content_hash, scope=scope)


class TestUpsertWithoutAnExpectationKeepsBothProbes:
    """No token: the two-phase path, the preparation seam and the insert are as they were."""

    async def test_a_miss_runs_both_probes_the_seam_and_inserts(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _SeamCounting(db)

        stored = await store.upsert_by_hash(_thought("new"))

        assert stored.thought_id == "new"
        assert (store.probe_calls, store.seam_calls) == (2, 1)
        cursor = await db.execute("SELECT COUNT(*) FROM thought WHERE thought_id = 'new'")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 1

    async def test_a_hit_runs_one_probe_and_no_seam_and_updates(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _SeamCounting(db)
        await store.create_thought(_thought("t-1"))
        store.probe_calls = store.seam_calls = 0

        stored = await store.upsert_by_hash(
            _thought("candidate", content="content of t-1", essence="changed")
        )

        assert stored.thought_id == "t-1"
        assert stored.essence == "changed"
        assert (store.probe_calls, store.seam_calls) == (1, 0)

    async def test_an_unchanged_hit_returns_the_row_and_leaves_no_transaction_open(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("t-1"))
        changes_before = db.total_changes

        stored = await store.upsert_by_hash(
            _thought("candidate", content="content of t-1", essence="essence of t-1")
        )

        assert stored.thought_id == "t-1"
        assert db.total_changes == changes_before
        assert not db.in_transaction


class TestWithoutAnExpectationTheEpochIsNeverRead:
    """No token: no write statement touches ``_metadata`` and the guard is what it always was."""

    async def test_no_statement_mentions_the_epoch(self, db: aiosqlite.Connection) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("t-1"))
        await store.update_thought("t-1", lifecycle_status=LifecycleStatus.ARCHIVED)
        statements: list[str] = []
        original = db.execute

        async def spy(sql: str, parameters: object = None) -> object:
            statements.append(sql)
            return await original(sql, parameters)

        db.execute = spy  # type: ignore[method-assign,assignment]
        try:
            await store.update_thought("t-1", essence="one")
            await store.restore_thought("t-1")
            await store.invalidate_thought("t-1", "2030-01-01T00:00:00Z")
            await store.upsert_by_hash(
                _thought("candidate", content="content of t-1", essence="two")
            )
        finally:
            db.execute = original  # type: ignore[method-assign]

        assert statements
        assert not [sql for sql in statements if "_metadata" in sql]
        guarded = [sql for sql in statements if sql.lstrip().startswith("UPDATE thought")]
        assert guarded
        assert all(sql.endswith("WHERE thought_id = ? AND revision = ?") for sql in guarded)
