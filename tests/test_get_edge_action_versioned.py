"""``get_edge_versioned`` and ``get_action_versioned``: the record, the token, what stays alone.

The two reads are the first single-id public reads for an edge and an action.
Each returns the record the existing list read (``get_edges``, ``get_actions``)
returns for it, plus a token built from the stored row and the database's
restore epoch. Pinned here: the token's contents (read back through the private
codec), where its inputs come from (one statement, so one snapshot), the epoch
inputs, and that, like every edge and action read today, neither read runs a
retrieval hook or buffers an access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import (
    ActionRecord,
    ActionStatus,
    DefaultEngravaHooks,
    EdgeRecord,
    SqliteEngravaCore,
    ThoughtRecord,
    VerificationStatus,
    Versioned,
)
from engrava.domain.models._revision_token import decode_revision_token
from engrava.infrastructure.sqlite.core.restore_epoch import (
    RESTORE_EPOCH_METADATA_KEY,
    MalformedRestoreEpochError,
)
from tests._token_entity_support import action_token, edge_token, entity_revision, seed_graph
from tests._token_support import connect as open_connection
from tests._token_support import set_epoch

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

_EPOCH_KEY = RESTORE_EPOCH_METADATA_KEY


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection()
    await SqliteEngravaCore(conn).ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    return SqliteEngravaCore(db)


async def _read(
    store: SqliteEngravaCore, table: str
) -> Versioned[EdgeRecord] | Versioned[ActionRecord] | None:
    if table == "edge":
        return await store.get_edge_versioned("e-1")
    return await store.get_action_versioned("a-1")


READS = ["edge", "action"]


class TestTheRecordAndTheToken:
    """What comes back, and what the token says."""

    async def test_the_edge_equals_the_list_reads_and_a_token_comes_with_it(
        self, store: SqliteEngravaCore
    ) -> None:
        await seed_graph(store)

        versioned = await store.get_edge_versioned("e-1")
        listed = await store.get_edges("t-1")

        assert isinstance(versioned, Versioned)
        assert listed == [versioned.record]
        assert isinstance(versioned.token, str)
        assert versioned.token

    async def test_the_action_equals_the_list_reads_and_a_token_comes_with_it(
        self, store: SqliteEngravaCore
    ) -> None:
        await seed_graph(store)

        versioned = await store.get_action_versioned("a-1")
        listed = await store.get_actions("t-1")

        assert isinstance(versioned, Versioned)
        assert listed == [versioned.record]
        assert isinstance(versioned.token, str)
        assert versioned.token

    @pytest.mark.parametrize("table", READS)
    async def test_the_token_names_the_epoch_the_entity_the_id_and_the_revision(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, table: str
    ) -> None:
        await seed_graph(store)
        for step in range(2):
            if table == "edge":
                await store.update_edge("e-1", weight=0.6 + step / 10)
            else:
                await store.update_action(
                    "a-1",
                    verification_status=(VerificationStatus.PARTIAL, VerificationStatus.FAILED)[
                        step
                    ],
                )
        assert await entity_revision(db, table, f"{table[0]}-1") == 2

        versioned = await _read(store, table)

        assert versioned is not None
        decoded = decode_revision_token(versioned.token)
        assert (decoded.epoch, decoded.entity, decoded.entity_id, decoded.revision) == (
            0,
            table,
            f"{table[0]}-1",
            2,
        )

    async def test_the_edge_token_follows_the_row_as_it_changes(
        self, store: SqliteEngravaCore
    ) -> None:
        await seed_graph(store)
        before = await edge_token(store)
        await store.update_edge("e-1", weight=0.9)
        after = await edge_token(store)

        assert before != after
        assert decode_revision_token(after).revision == decode_revision_token(before).revision + 1

    async def test_the_action_token_follows_the_row_as_it_changes(
        self, store: SqliteEngravaCore
    ) -> None:
        await seed_graph(store)
        before = await action_token(store)
        await store.update_action("a-1", status=ActionStatus.EXECUTING)
        after = await action_token(store)

        assert before != after
        assert decode_revision_token(after).revision == decode_revision_token(before).revision + 1

    @pytest.mark.parametrize("table", READS)
    async def test_an_absent_id_returns_none(self, store: SqliteEngravaCore, table: str) -> None:
        if table == "edge":
            assert await store.get_edge_versioned("missing") is None
        else:
            assert await store.get_action_versioned("missing") is None

    async def test_a_token_of_one_entity_is_not_the_other(self, store: SqliteEngravaCore) -> None:
        await seed_graph(store)

        edge_decoded = decode_revision_token(await edge_token(store))
        action_decoded = decode_revision_token(await action_token(store))

        assert (edge_decoded.entity, action_decoded.entity) == ("edge", "action")


class TestTheEpochInputs:
    """The epoch a token carries is read and validated by the CLI's own rule."""

    @pytest.mark.parametrize("table", READS)
    async def test_an_absent_key_is_epoch_zero(self, store: SqliteEngravaCore, table: str) -> None:
        await seed_graph(store)

        versioned = await _read(store, table)

        assert versioned is not None
        assert decode_revision_token(versioned.token).epoch == 0

    @pytest.mark.parametrize("table", READS)
    @pytest.mark.parametrize(("stored", "epoch"), [("0", 0), ("7", 7), ("0012", 12)])
    async def test_a_valid_decimal_text_is_that_epoch(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        table: str,
        stored: str,
        epoch: int,
    ) -> None:
        await seed_graph(store)
        await set_epoch(db, stored)

        versioned = await _read(store, table)

        assert versioned is not None
        assert decode_revision_token(versioned.token).epoch == epoch

    @pytest.mark.parametrize("table", READS)
    async def test_a_stored_null_is_malformed_not_zero(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, table: str
    ) -> None:
        await seed_graph(store)
        await set_epoch(db, None)

        with pytest.raises(MalformedRestoreEpochError):
            await _read(store, table)

    @pytest.mark.parametrize("table", READS)
    @pytest.mark.parametrize("stored", ["abc", "-1", "", " 7", "7.0", "1_0"])
    async def test_a_malformed_text_raises(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, table: str, stored: str
    ) -> None:
        await seed_graph(store)
        await set_epoch(db, stored)

        with pytest.raises(MalformedRestoreEpochError, match=_EPOCH_KEY):
            await _read(store, table)

    @pytest.mark.parametrize("table", READS)
    async def test_an_absent_id_validates_nothing(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, table: str
    ) -> None:
        """Contrast: with no row there is no token to build, so a corrupt epoch is not read."""
        await seed_graph(store)
        await set_epoch(db, "abc")

        if table == "edge":
            assert await store.get_edge_versioned("missing") is None
        else:
            assert await store.get_action_versioned("missing") is None


class TestOneSnapshot:
    """The row and the three epoch columns come from one statement."""

    @pytest.mark.parametrize("table", READS)
    async def test_one_statement_reads_the_row_and_the_epoch(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, table: str
    ) -> None:
        await seed_graph(store)
        await set_epoch(db, "3")
        # The one-time PRAGMA that builds an edge read's select list is not part of the read.
        await store._edge_select_list()
        statements: list[str] = []
        original = db.execute

        async def spy(sql: str, parameters: object = None) -> object:
            statements.append(sql)
            return await original(sql, parameters)

        db.execute = spy  # type: ignore[method-assign,assignment]  # the spy wraps this connection's own method
        try:
            versioned = await _read(store, table)
        finally:
            db.execute = original  # type: ignore[method-assign]  # puts the connection's own method back

        assert versioned is not None
        assert decode_revision_token(versioned.token).epoch == 3
        assert len(statements) == 1, statements
        assert f"FROM {table}" in statements[0]
        assert "_metadata" in statements[0]

    async def test_the_epoch_columns_ride_along_without_reaching_the_record(
        self, store: SqliteEngravaCore
    ) -> None:
        await seed_graph(store)

        edge_read = await store.get_edge_versioned("e-1")
        action_read = await store.get_action_versioned("a-1")

        assert edge_read is not None
        assert action_read is not None
        for dumped in (edge_read.record.model_dump(), action_read.record.model_dump()):
            assert not [name for name in dumped if name.startswith("_epoch")]


class _CountingHooks(DefaultEngravaHooks):
    """Hooks that record every retrieval and storage step they are given."""

    def __init__(self) -> None:
        self.retrieved: list[str] = []
        self.stored: list[str] = []

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.retrieved.append(thought.thought_id)
        return thought

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.stored.append(thought.thought_id)
        return thought


class TestNoHookAndNoAccess:
    """Like the reads they sit beside, neither read runs a hook or buffers an access."""

    @pytest.mark.parametrize("table", READS)
    async def test_no_hook_runs_and_no_access_is_buffered(
        self, db: aiosqlite.Connection, table: str
    ) -> None:
        hooks = _CountingHooks()
        store = SqliteEngravaCore(db, access_tracking_enabled=True, hooks=hooks)
        await seed_graph(store)
        await store.flush_access_buffer()
        hooks.retrieved.clear()
        hooks.stored.clear()

        versioned = await _read(store, table)

        assert versioned is not None
        assert hooks.retrieved == []
        assert hooks.stored == []
        assert await store.flush_access_buffer() == 0

    async def test_control_a_thought_read_on_the_same_store_does_both(
        self, db: aiosqlite.Connection
    ) -> None:
        """The spy hooks and the tracking are live: ``get_thought`` reaches both."""
        hooks = _CountingHooks()
        store = SqliteEngravaCore(db, access_tracking_enabled=True, hooks=hooks)
        await seed_graph(store)
        await store.flush_access_buffer()
        hooks.retrieved.clear()

        await store.get_thought("t-1")

        assert hooks.retrieved == ["t-1"]
        assert await store.flush_access_buffer() == 1
