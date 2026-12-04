"""The restore epoch inside an edge or action token, and the guard against a late restore.

Pinned on a file-backed database with a second connection, as for thoughts:

* a token issued before ``engrava restore`` runs on the same database is stale
  afterwards, even for a row the snapshot restores at the token's own revision;
* the guarded ``UPDATE`` also requires the stored epoch to be exactly what the
  early read saw, so a restore that commits between the early check and the
  write, or any other change to the stored value (one that only differs after
  an embedded NUL included), makes the write match nothing;
* ``invalidate_edge`` forwards its token, so a change between its first check
  and the delegated update is refused.

The seams run a competing write through the second connection at one exact
point of the call.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from engrava import EdgeRecord, SqliteEngravaCore, StaleDataError
from engrava.cli.main import cli
from engrava.domain.models._revision_token import decode_revision_token
from tests._token_entity_support import (
    ENTITY_METHODS,
    OMITTED,
    TARGETS,
    call_change,
    edge_token,
    entity_row,
    move_the_row,
    seed_graph,
    token_for_method,
)
from tests._token_support import (
    EPOCH_KEY,
    count,
    forget_the_revision_floor,
    intrude_after,
    intrude_before,
    set_epoch,
)
from tests._token_support import connect as open_connection

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    import aiosqlite

Stores = tuple[SqliteEngravaCore, "aiosqlite.Connection", "aiosqlite.Connection"]

#: The competing write of each method's table: bumps the revision the way another writer would.
_COMPETE = {
    "edge": "UPDATE edge SET weight = 0.11, revision = revision + 1 WHERE edge_id = 'e-1'",
    "action": (
        "UPDATE action SET verification_status = 'FAILED', revision = revision + 1 "
        "WHERE action_id = 'a-1'"
    ),
}


@pytest.fixture
async def stores(tmp_path: Path) -> AsyncIterator[Stores]:
    """One store on a file-backed WAL database, and a second raw connection to the same file."""
    path = str(tmp_path / "epoch.db")
    first = await open_connection(path, wal=True)
    second = await open_connection(path, wal=True)
    await SqliteEngravaCore(first).ensure_schema()
    await first.commit()
    store = SqliteEngravaCore(first, journal_enabled=True)
    await seed_graph(store)
    await first.commit()
    yield store, first, second
    await first.close()
    await second.close()


def _run_cli(db_path: str, *args: str) -> None:
    result = CliRunner().invoke(cli, ["--db", db_path, *args])
    assert result.exit_code == 0, result.output


async def _cli(db: aiosqlite.Connection, *args: str) -> None:
    """Run the CLI against the connection's own file, off the running loop."""
    cursor = await db.execute("PRAGMA database_list")
    rows = list(await cursor.fetchall())
    await asyncio.to_thread(_run_cli, str(rows[0]["file"]), *args)


async def _empty_the_graph(store: SqliteEngravaCore) -> None:
    """Delete both thoughts, which cascades to the edge and the action.

    The snapshot then restores every row at exactly the revision a token read
    before the restore names, and collides with nothing the target still holds.
    """
    await store.delete_thought("t-1")
    await store.delete_thought("t-2")


async def _stored_epoch(db: aiosqlite.Connection) -> object:
    cursor = await db.execute("SELECT value FROM _metadata WHERE key = ?", (EPOCH_KEY,))
    row = await cursor.fetchone()
    return None if row is None else row["value"]


def _write_epoch(other: aiosqlite.Connection, value: str) -> Callable[[], Awaitable[object]]:
    async def intruder() -> None:
        await other.execute("UPDATE _metadata SET value = ? WHERE key = ?", (value, EPOCH_KEY))
        await other.commit()

    return intruder


def _compete(other: aiosqlite.Connection, method: str) -> Callable[[], Awaitable[object]]:
    async def intruder() -> None:
        await other.execute(_COMPETE[TARGETS[method][0]])
        await other.commit()

    return intruder


class TestARestoreInvalidatesEveryHeldToken:
    """Epoch inside the token: the same revision, a different epoch, stale."""

    @pytest.mark.parametrize(
        "floor_edited", [True, False], ids=["epoch-alone", "floor-lifts-the-row"]
    )
    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_a_token_from_before_a_restore_into_the_same_database_is_stale(
        self, stores: Stores, tmp_path: Path, method: str, *, floor_edited: bool
    ) -> None:
        store, db, _ = stores
        table, entity_id = TARGETS[method]
        await move_the_row(store, method)
        await db.commit()
        snapshot = str(tmp_path / "snapshot.jsonl")
        await _cli(db, "snapshot", "-o", snapshot)
        token = await token_for_method(store, method)
        held_revision = decode_revision_token(token).revision
        await _empty_the_graph(store)
        if floor_edited:
            # The deletes raised the revision floor to the revision the token names, so it is
            # put back: the epoch alone has to refuse the token here.
            await forget_the_revision_floor(db)
        await _cli(db, "restore", "-i", snapshot)
        restored = await entity_row(db, table, entity_id)
        assert restored is not None
        assert held_revision == 1
        if floor_edited:
            assert restored["revision"] == held_revision
        else:
            # The floor is the revision the deletes removed, so the restored row goes above it.
            assert restored["revision"] > held_revision
        assert await _stored_epoch(db) == "1"
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError):
            await call_change(store, method, token)

        assert await entity_row(db, table, entity_id) == restored
        assert await count(db, "journal_entry") == journal_before
        # Contrast: the same write, with a token read after the restore, succeeds.
        await call_change(store, method, await token_for_method(store, method))

    async def test_a_token_read_after_the_restore_carries_the_new_epoch(
        self, stores: Stores, tmp_path: Path
    ) -> None:
        store, db, _ = stores
        snapshot = str(tmp_path / "snapshot.jsonl")
        await _cli(db, "snapshot", "-o", snapshot)
        before = decode_revision_token(await edge_token(store))
        await _empty_the_graph(store)
        await _cli(db, "restore", "-i", snapshot)

        after = decode_revision_token(await edge_token(store))

        assert (before.epoch, after.epoch) == (0, 1)


class TestTheGuardHoldsTheEpochToo:
    """A change to the stored epoch after the early check makes the write match nothing."""

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    @pytest.mark.parametrize(
        ("intruded", "why"),
        [("6", "the epoch advances"), ("5\x00bad", "text that differs only after a NUL")],
    )
    async def test_a_late_change_to_the_epoch_is_refused_and_writes_nothing(
        self, stores: Stores, method: str, intruded: str, why: str
    ) -> None:
        store, db, other = stores
        table, entity_id = TARGETS[method]
        await set_epoch(db, "5")
        token = await token_for_method(store, method)
        assert decode_revision_token(token).epoch == 5
        before = await entity_row(db, table, entity_id)
        journal_before = await count(db, "journal_entry")
        fired = intrude_before(
            store, "_execute_revision_guarded_write", _write_epoch(other, intruded)
        )

        with pytest.raises(StaleDataError):
            await call_change(store, method, token)

        assert fired, why
        assert await _stored_epoch(db) == intruded
        assert await entity_row(db, table, entity_id) == before
        assert await count(db, "journal_entry") == journal_before
        assert not db.in_transaction

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_a_late_rewrite_of_the_same_epoch_does_not_refuse(
        self, stores: Stores, method: str
    ) -> None:
        """Contrast: the seam itself is harmless; only a changed value refuses."""
        store, db, other = stores
        await set_epoch(db, "5")
        token = await token_for_method(store, method)
        fired = intrude_before(store, "_execute_revision_guarded_write", _write_epoch(other, "5"))

        await call_change(store, method, token)

        assert fired

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_a_late_restore_into_an_absent_key_database_is_refused(
        self, stores: Stores, method: str
    ) -> None:
        """A token issued with no epoch key stored (epoch 0); a key that appears late misses."""
        store, db, other = stores
        token = await token_for_method(store, method)
        assert decode_revision_token(token).epoch == 0

        async def _insert_key() -> None:
            await other.execute(
                "INSERT INTO _metadata (key, value) VALUES (?, ?)", (EPOCH_KEY, "0")
            )
            await other.commit()

        fired = intrude_before(store, "_execute_revision_guarded_write", _insert_key)
        table, entity_id = TARGETS[method]
        before = await entity_row(db, table, entity_id)

        with pytest.raises(StaleDataError):
            await call_change(store, method, token)

        assert fired
        assert await entity_row(db, table, entity_id) == before

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_control_without_a_token_the_guard_does_not_look_at_the_epoch(
        self, stores: Stores, method: str
    ) -> None:
        """Control: no expectation, no epoch term; the call goes through."""
        store, db, other = stores
        await set_epoch(db, "5")
        fired = intrude_before(store, "_execute_revision_guarded_write", _write_epoch(other, "6"))

        await call_change(store, method, OMITTED)

        assert fired


class TestInvalidateEdgeForwardsTheToken:
    """The first check protects the interval validation; the forward protects the write."""

    async def test_a_write_between_the_first_check_and_the_delegated_update_is_refused(
        self, stores: Stores
    ) -> None:
        store, db, other = stores
        token = await edge_token(store)
        fired = intrude_before(store, "update_edge", _compete(other, "invalidate_edge"))
        before_revision = decode_revision_token(token).revision

        with pytest.raises(StaleDataError):
            await call_change(store, "invalidate_edge", token)

        assert fired
        stored = await entity_row(db, "edge", "e-1")
        assert stored is not None
        assert stored["valid_until"] == "2030-01-01T00:00:00+00:00"
        assert stored["revision"] == before_revision + 1

    async def test_control_without_a_token_the_same_interleaving_is_not_refused(
        self, stores: Stores
    ) -> None:
        """Control: the default call re-reads in the delegated update, so it goes through."""
        store, _, other = stores
        fired = intrude_before(store, "update_edge", _compete(other, "invalidate_edge"))

        written = await call_change(store, "invalidate_edge", OMITTED)

        assert fired
        assert isinstance(written, EdgeRecord)
        assert written.valid_until is not None

    async def test_a_write_after_the_first_read_is_caught_by_the_forward(
        self, stores: Stores
    ) -> None:
        store, _, other = stores
        token = await edge_token(store)
        fired = intrude_after(store, "_read_edge_row_for_write", _compete(other, "invalidate_edge"))

        with pytest.raises(StaleDataError):
            await call_change(store, "invalidate_edge", token)

        assert fired


class TestAGuardRefusalIsClean:
    """Stage (b) of the unwind: a refusal by the guarded write itself leaves nothing behind."""

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_a_competing_write_after_the_early_check_leaves_the_connection_clean(
        self, stores: Stores, method: str
    ) -> None:
        store, db, other = stores
        table, entity_id = TARGETS[method]
        token = await token_for_method(store, method)
        fired = intrude_before(store, "_execute_revision_guarded_write", _compete(other, method))
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError):
            await call_change(store, method, token)

        assert fired
        assert not db.in_transaction
        stored = await entity_row(db, table, entity_id)
        assert stored is not None
        assert stored["revision"] == decode_revision_token(token).revision + 1
        assert await count(db, "journal_entry") == journal_before
