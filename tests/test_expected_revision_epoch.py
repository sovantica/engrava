"""The restore epoch inside the token, and the guard that holds it against a late restore.

Two things are pinned on a file-backed database with a second connection:

* a token issued before ``engrava restore`` runs on the same database is stale
  afterwards, even for a row the snapshot restores at the token's own revision
  (the revision alone could not tell);
* the guarded ``UPDATE`` also requires the stored epoch to be exactly what the
  early read saw, so a restore that commits between the early check and the
  write, or any other change to the stored value (one that only differs after
  an embedded NUL included), makes the write match nothing.

The seams run a competing write through the second connection at one exact
point of the call, the way the in-process interleaving tests do.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from engrava import SqliteEngravaCore, StaleDataError
from engrava.cli.main import cli
from engrava.domain.models._revision_token import decode_revision_token
from tests._token_support import (
    EPOCH_KEY,
    METHODS,
    OMITTED,
    call,
    count,
    forget_the_revision_floor,
    intrude_after,
    intrude_before,
    row_of,
    seed,
    set_epoch,
    thought,
    token_for,
)
from tests._token_support import connect as open_connection

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    import aiosqlite

Stores = tuple[SqliteEngravaCore, "aiosqlite.Connection", "aiosqlite.Connection"]


@pytest.fixture
async def stores(tmp_path: Path) -> AsyncIterator[Stores]:
    """One store on a file-backed WAL database, and a second raw connection to the same file."""
    path = str(tmp_path / "epoch.db")
    first = await open_connection(path, wal=True)
    second = await open_connection(path, wal=True)
    await SqliteEngravaCore(first).ensure_schema()
    await first.commit()
    yield SqliteEngravaCore(first, journal_enabled=True), first, second
    await first.close()
    await second.close()


def _run_cli(db_path: str, *args: str) -> None:
    result = CliRunner().invoke(cli, ["--db", db_path, *args])
    assert result.exit_code == 0, result.output


async def _cli(db: aiosqlite.Connection, *args: str) -> None:
    """Run the CLI against the connection's own file, off the running loop."""
    cursor = await db.execute("PRAGMA database_list")
    rows = list(await cursor.fetchall())
    path = str(rows[0]["file"])
    await asyncio.to_thread(_run_cli, path, *args)


async def _stored_epoch(db: aiosqlite.Connection) -> object:
    cursor = await db.execute("SELECT value FROM _metadata WHERE key = ?", (EPOCH_KEY,))
    row = await cursor.fetchone()
    return None if row is None else row["value"]


class TestARestoreInvalidatesEveryHeldToken:
    """Epoch inside the token: the same revision, a different epoch, stale."""

    @pytest.mark.parametrize(
        "floor_edited", [True, False], ids=["epoch-alone", "floor-lifts-the-row"]
    )
    @pytest.mark.parametrize("method", METHODS)
    async def test_a_token_from_before_a_restore_into_the_same_database_is_stale(
        self, stores: Stores, tmp_path: Path, method: str, *, floor_edited: bool
    ) -> None:
        store, db, _ = stores
        await seed(store, method)
        await db.commit()
        snapshot = str(tmp_path / "snapshot.jsonl")
        await _cli(db, "snapshot", "-o", snapshot)
        token = await token_for(store)
        held_revision = decode_revision_token(token).revision
        await store.delete_thought("t-1")
        if floor_edited:
            # The target does not hold the row at restore time, so the snapshot restores it at
            # exactly the revision the token names. The delete raised the revision floor to
            # that revision, so the floor is put back: the epoch alone has to refuse the token.
            await forget_the_revision_floor(db)
        await _cli(db, "restore", "-i", snapshot)
        restored = await row_of(db)
        assert restored is not None
        if floor_edited:
            assert restored["revision"] == held_revision
        else:
            # The floor is the revision the delete removed, so the restored row goes above it.
            assert restored["revision"] > held_revision
        assert await _stored_epoch(db) == "1"
        before = restored
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError):
            await call(store, method, token)

        assert await row_of(db) == before
        assert await count(db, "journal_entry") == journal_before
        # Control: the same write, with a token read after the restore, succeeds.
        await call(store, method, await token_for(store))

    async def test_a_token_read_after_the_restore_carries_the_new_epoch(
        self, stores: Stores, tmp_path: Path
    ) -> None:
        store, db, _ = stores
        await store.create_thought(thought())
        await db.commit()
        snapshot = str(tmp_path / "snapshot.jsonl")
        await _cli(db, "snapshot", "-o", snapshot)
        before = decode_revision_token(await token_for(store))
        await store.delete_thought("t-1")
        await _cli(db, "restore", "-i", snapshot)

        after = decode_revision_token(await token_for(store))

        assert (before.epoch, after.epoch) == (0, 1)


def _write_epoch(other: aiosqlite.Connection, value: str) -> Callable[[], Awaitable[object]]:
    async def intruder() -> None:
        await other.execute("UPDATE _metadata SET value = ? WHERE key = ?", (value, EPOCH_KEY))
        await other.commit()

    return intruder


class TestTheGuardHoldsTheEpochToo:
    """A change to the stored epoch after the early check makes the write match nothing."""

    @pytest.mark.parametrize("method", ["update_thought", "restore_thought"])
    @pytest.mark.parametrize(
        ("intruded", "why"),
        [("6", "the epoch advances"), ("5\x00bad", "text that differs only after a NUL")],
    )
    async def test_a_late_change_to_the_epoch_is_refused_and_writes_nothing(
        self, stores: Stores, method: str, intruded: str, why: str
    ) -> None:
        store, db, other = stores
        await seed(store, method)
        await set_epoch(db, "5")
        token = await token_for(store)
        assert decode_revision_token(token).epoch == 5
        before = await row_of(db)
        journal_before = await count(db, "journal_entry")
        fired = intrude_before(
            store, "_execute_revision_guarded_write", _write_epoch(other, intruded)
        )

        with pytest.raises(StaleDataError):
            await call(store, method, token)

        assert fired, why
        assert await _stored_epoch(db) == intruded
        assert await row_of(db) == before
        assert await count(db, "journal_entry") == journal_before
        assert not db.in_transaction

    @pytest.mark.parametrize("method", ["update_thought", "restore_thought"])
    async def test_a_late_rewrite_of_the_same_epoch_does_not_refuse(
        self, stores: Stores, method: str
    ) -> None:
        """Control: the seam itself is harmless; only a changed value refuses."""
        store, db, other = stores
        await seed(store, method)
        await set_epoch(db, "5")
        token = await token_for(store)
        fired = intrude_before(store, "_execute_revision_guarded_write", _write_epoch(other, "5"))

        written = await call(store, method, token)

        assert fired
        assert written.thought_id == "t-1"

    @pytest.mark.parametrize("method", ["update_thought", "restore_thought"])
    async def test_a_late_restore_into_an_absent_key_database_is_refused(
        self, stores: Stores, method: str
    ) -> None:
        """A token issued with no epoch key stored (epoch 0); a key that appears late misses."""
        store, db, other = stores
        await seed(store, method)
        await db.commit()
        token = await token_for(store)
        assert decode_revision_token(token).epoch == 0

        async def _insert_key() -> None:
            await other.execute(
                "INSERT INTO _metadata (key, value) VALUES (?, ?)", (EPOCH_KEY, "0")
            )
            await other.commit()

        fired = intrude_before(store, "_execute_revision_guarded_write", _insert_key)
        before = await row_of(db)

        with pytest.raises(StaleDataError):
            await call(store, method, token)

        assert fired
        assert await row_of(db) == before

    async def test_without_a_token_the_guard_does_not_look_at_the_epoch(
        self, stores: Stores
    ) -> None:
        """Control: no expectation, no epoch term; the call goes through."""
        store, db, other = stores
        await seed(store, "update_thought")
        await set_epoch(db, "5")
        fired = intrude_before(store, "_execute_revision_guarded_write", _write_epoch(other, "6"))

        written = await call(store, "update_thought", OMITTED)

        assert fired
        assert written.essence == "written with a token"


class TestAGuardRefusalIsClean:
    """Stage (b) of the unwind: a refusal by the guarded write itself leaves nothing behind."""

    @pytest.mark.parametrize("method", ["update_thought", "restore_thought"])
    async def test_a_competing_write_after_the_early_check_leaves_the_connection_clean(
        self, stores: Stores, method: str
    ) -> None:
        store, db, other = stores
        await seed(store, method)
        await db.commit()
        token = await token_for(store)

        async def _compete() -> None:
            await other.execute(
                "UPDATE thought SET essence = 'by the other writer', revision = revision + 1 "
                "WHERE thought_id = 't-1'"
            )
            await other.commit()

        fired = intrude_before(store, "_execute_revision_guarded_write", _compete)
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError):
            await call(store, method, token)

        assert fired
        assert not db.in_transaction
        stored = await row_of(db)
        assert stored is not None
        assert stored["essence"] == "by the other writer"
        assert stored["revision"] == decode_revision_token(token).revision + 1
        assert await count(db, "journal_entry") == journal_before


class TestInvalidateForwardsTheToken:
    """The first check protects the interval validation; the forward protects the write."""

    async def test_a_write_between_the_first_check_and_the_delegated_update_is_refused(
        self, stores: Stores
    ) -> None:
        store, db, other = stores
        await seed(store, "invalidate_thought")
        await db.commit()
        token = await token_for(store)

        async def _compete() -> None:
            await other.execute(
                "UPDATE thought SET essence = 'by the other writer', revision = revision + 1 "
                "WHERE thought_id = 't-1'"
            )
            await other.commit()

        fired = intrude_before(store, "update_thought", _compete)
        before_revision = decode_revision_token(token).revision

        with pytest.raises(StaleDataError):
            await call(store, "invalidate_thought", token)

        assert fired
        stored = await row_of(db)
        assert stored is not None
        assert stored["valid_until"] is None
        assert stored["revision"] == before_revision + 1

    async def test_without_a_token_the_same_interleaving_is_not_refused(
        self, stores: Stores
    ) -> None:
        """Control: the default call re-reads in the delegated update, so it goes through."""
        store, db, other = stores
        await seed(store, "invalidate_thought")
        await db.commit()

        async def _compete() -> None:
            await other.execute(
                "UPDATE thought SET essence = 'by the other writer', revision = revision + 1 "
                "WHERE thought_id = 't-1'"
            )
            await other.commit()

        fired = intrude_before(store, "update_thought", _compete)

        written = await call(store, "invalidate_thought", OMITTED)

        assert fired
        assert written.valid_until is not None

    async def test_a_write_after_the_early_read_of_the_first_check_is_caught_by_the_forward(
        self, stores: Stores
    ) -> None:
        store, db, other = stores
        await seed(store, "invalidate_thought")
        await db.commit()
        token = await token_for(store)

        async def _compete() -> None:
            await other.execute(
                "UPDATE thought SET essence = 'by the other writer', revision = revision + 1 "
                "WHERE thought_id = 't-1'"
            )
            await other.commit()

        fired = intrude_after(store, "_get_thought_row_versioned", _compete)

        with pytest.raises(StaleDataError):
            await call(store, "invalidate_thought", token)

        assert fired
