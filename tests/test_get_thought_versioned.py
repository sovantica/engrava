"""``get_thought_versioned``: the record, the token, and what stays the same as ``get_thought``.

The versioned read returns the record the plain read returns, plus a token
built from the stored row and the database's restore epoch. Three things are
pinned: the token's contents (read back through the private codec), where its
inputs come from (one statement, so one snapshot), and the parity with
``get_thought`` that a caller relies on (access buffering and the retrieval
hook), including that the token follows the stored row, not the hook's result.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    ConnectionQuarantinedError,
    DefaultEngravaHooks,
    InvalidRevisionTokenError,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    Versioned,
)
from engrava.domain.models._revision_token import decode_revision_token
from engrava.infrastructure.sqlite.core.restore_epoch import (
    RESTORE_EPOCH_METADATA_KEY,
    MalformedRestoreEpochError,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_EPOCH_KEY = RESTORE_EPOCH_METADATA_KEY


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


@pytest.fixture
async def tracking_store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    return SqliteEngravaCore(db, access_tracking_enabled=True)


async def _revision(db: aiosqlite.Connection, thought_id: str = "t-1") -> int:
    cursor = await db.execute("SELECT revision FROM thought WHERE thought_id = ?", (thought_id,))
    row = await cursor.fetchone()
    assert row is not None
    return int(row["revision"])


async def _set_epoch(db: aiosqlite.Connection, value: object) -> None:
    await db.execute("DELETE FROM _metadata WHERE key = ?", (_EPOCH_KEY,))
    await db.execute("INSERT INTO _metadata (key, value) VALUES (?, ?)", (_EPOCH_KEY, value))
    await db.commit()


class TestTheRecordAndTheToken:
    """What comes back, and what the token says."""

    async def test_the_record_equals_the_plain_reads_and_a_token_comes_with_it(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(_thought())

        versioned = await store.get_thought_versioned("t-1")
        plain = await store.get_thought("t-1")

        assert isinstance(versioned, Versioned)
        assert versioned.record == plain
        assert isinstance(versioned.token, str)
        assert versioned.token

    async def test_the_token_names_the_epoch_the_entity_the_id_and_the_revision(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought())
        await store.update_thought("t-1", essence="changed once")
        await store.update_thought("t-1", essence="changed twice")
        assert await _revision(db) == 2

        versioned = await store.get_thought_versioned("t-1")

        assert versioned is not None
        decoded = decode_revision_token(versioned.token)
        assert (decoded.epoch, decoded.entity, decoded.entity_id, decoded.revision) == (
            0,
            "thought",
            "t-1",
            2,
        )

    async def test_the_token_follows_the_row_as_it_changes(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_thought())
        before = await store.get_thought_versioned("t-1")
        await store.update_thought("t-1", essence="changed")
        after = await store.get_thought_versioned("t-1")

        assert before is not None
        assert after is not None
        assert before.token != after.token
        assert decode_revision_token(after.token).revision == (
            decode_revision_token(before.token).revision + 1
        )

    async def test_an_absent_id_returns_none(self, store: SqliteEngravaCore) -> None:
        assert await store.get_thought_versioned("missing") is None

    async def test_a_subclass_row_mapping_is_applied(self, db: aiosqlite.Connection) -> None:
        """The versioned read builds the record through ``_row_to_thought``, the seam."""

        class _Remapping(SqliteEngravaCore):
            def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
                return super()._row_to_thought(row).model_copy(update={"essence": "remapped"})

        store = _Remapping(db)
        await store.create_thought(_thought())

        versioned = await store.get_thought_versioned("t-1")

        assert versioned is not None
        assert versioned.record.essence == "remapped"

    async def test_a_quarantined_connection_fails_fast(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_thought())
        await store._quarantine_connection("test")
        try:
            with pytest.raises(ConnectionQuarantinedError):
                await store.get_thought_versioned("t-1")
        finally:
            # The quarantine closes the connection on a detached task; let it
            # finish so the fixture's own close does not wait on it.
            assert store._quarantine_close_task is not None
            await asyncio.gather(store._quarantine_close_task, return_exceptions=True)


class TestTheEpochInputs:
    """The epoch a token carries is read and validated by the CLI's own rule."""

    async def test_an_absent_key_is_epoch_zero(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_thought())

        versioned = await store.get_thought_versioned("t-1")

        assert versioned is not None
        assert decode_revision_token(versioned.token).epoch == 0

    @pytest.mark.parametrize(("stored", "epoch"), [("0", 0), ("7", 7), ("0012", 12)])
    async def test_a_valid_decimal_text_is_that_epoch(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, stored: str, epoch: int
    ) -> None:
        await store.create_thought(_thought())
        await _set_epoch(db, stored)

        versioned = await store.get_thought_versioned("t-1")

        assert versioned is not None
        assert decode_revision_token(versioned.token).epoch == epoch

    async def test_a_stored_null_is_malformed_not_zero(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought())
        await _set_epoch(db, None)

        with pytest.raises(MalformedRestoreEpochError):
            await store.get_thought_versioned("t-1")

    @pytest.mark.parametrize("stored", ["abc", "-1", "", " 7", "7.0", "1_0"])
    async def test_a_malformed_text_raises(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, stored: str
    ) -> None:
        await store.create_thought(_thought())
        await _set_epoch(db, stored)

        with pytest.raises(MalformedRestoreEpochError, match=_EPOCH_KEY):
            await store.get_thought_versioned("t-1")

    async def test_a_malformed_epoch_buffers_no_access(
        self, tracking_store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await tracking_store.create_thought(_thought())
        await _set_epoch(db, "abc")

        with pytest.raises(MalformedRestoreEpochError):
            await tracking_store.get_thought_versioned("t-1")

        assert await tracking_store.flush_access_buffer() == 0


class TestOneSnapshot:
    """The row and the three epoch columns come from one statement."""

    async def test_one_statement_reads_the_row_and_the_epoch(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought())
        await _set_epoch(db, "3")
        statements: list[str] = []
        original = db.execute

        async def spy(sql: str, parameters: object = None) -> object:
            statements.append(sql)
            return await original(sql, parameters)

        db.execute = spy  # type: ignore[method-assign,assignment]
        try:
            versioned = await store.get_thought_versioned("t-1")
        finally:
            db.execute = original  # type: ignore[method-assign]

        assert versioned is not None
        assert decode_revision_token(versioned.token).epoch == 3
        assert len(statements) == 1, statements
        assert "FROM thought" in statements[0]
        assert "_metadata" in statements[0]

    async def test_the_epoch_columns_ride_along_without_reaching_the_record(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(_thought())

        versioned = await store.get_thought_versioned("t-1")

        assert versioned is not None
        dumped = versioned.record.model_dump()
        assert not [name for name in dumped if name.startswith("_epoch")]
        assert versioned.record == await store.get_thought("t-1")


class _EnrichingHooks(DefaultEngravaHooks):
    """Hooks whose retrieval step returns an enriched record under another id."""

    def __init__(self) -> None:
        self.seen: list[ThoughtRecord] = []

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.seen.append(thought)
        return thought.model_copy(update={"thought_id": "hook-id", "essence": "enriched"})


class TestParityWithGetThought:
    """The versioned read buffers an access and runs the hook exactly like ``get_thought``."""

    async def test_it_buffers_one_access_when_tracking_is_on(
        self, tracking_store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await tracking_store.create_thought(_thought())
        await tracking_store.flush_access_buffer()

        await tracking_store.get_thought_versioned("t-1")

        assert await tracking_store.flush_access_buffer() == 1
        cursor = await db.execute("SELECT access_count FROM thought WHERE thought_id = 't-1'")
        row = await cursor.fetchone()
        assert row is not None
        assert row["access_count"] == 1

    async def test_it_buffers_none_inside_suppress_access_tracking(
        self, tracking_store: SqliteEngravaCore
    ) -> None:
        await tracking_store.create_thought(_thought())
        await tracking_store.flush_access_buffer()

        async with tracking_store.suppress_access_tracking():
            await tracking_store.get_thought_versioned("t-1")

        assert await tracking_store.flush_access_buffer() == 0

    async def test_it_buffers_none_when_tracking_is_off(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_thought())

        await store.get_thought_versioned("t-1")

        assert await store.flush_access_buffer() == 0

    async def test_an_absent_id_buffers_nothing(self, tracking_store: SqliteEngravaCore) -> None:
        await tracking_store.get_thought_versioned("missing")

        assert await tracking_store.flush_access_buffer() == 0

    async def test_the_hook_runs_once_and_the_token_follows_the_stored_row(
        self, db: aiosqlite.Connection
    ) -> None:
        hooks = _EnrichingHooks()
        store = SqliteEngravaCore(db, hooks=hooks)
        await store.create_thought(_thought())
        hooks.seen.clear()

        versioned = await store.get_thought_versioned("t-1")

        assert versioned is not None
        assert [seen.thought_id for seen in hooks.seen] == ["t-1"]
        assert versioned.record.thought_id == "hook-id"
        assert versioned.record.essence == "enriched"
        assert decode_revision_token(versioned.token).entity_id == "t-1"

    async def test_the_token_refuses_the_hooks_id_and_accepts_the_stored_one(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db, hooks=_EnrichingHooks())
        await store.create_thought(_thought())
        versioned = await store.get_thought_versioned("t-1")
        assert versioned is not None

        with pytest.raises(InvalidRevisionTokenError):
            await store.update_thought(
                versioned.record.thought_id, essence="x", expected_revision=versioned.token
            )

        written = await store.update_thought("t-1", essence="x", expected_revision=versioned.token)
        assert written.essence == "x"

    async def test_the_hook_sees_what_get_thought_shows_it(self, db: aiosqlite.Connection) -> None:
        hooks = _EnrichingHooks()
        store = SqliteEngravaCore(db, hooks=hooks)
        await store.create_thought(_thought())
        hooks.seen.clear()

        await store.get_thought("t-1")
        await store.get_thought_versioned("t-1")

        assert len(hooks.seen) == 2
        assert hooks.seen[0] == hooks.seen[1]
