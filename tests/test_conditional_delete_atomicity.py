"""The guard of a conditional delete, its outcomes, and what a refusal leaves behind.

A conditional delete reads the row and the stored restore epoch in one statement,
then repeats the revision and the epoch in the ``DELETE``'s own ``WHERE``. The
seams here run a competing write on the call's own connection at the one moment
between the two, immediately before the guarded ``DELETE`` (a second connection
is locked out by the call's own ``BEGIN IMMEDIATE``, which the contention case
shows):

* a bumped revision and a changed epoch are each refused and nothing is deleted;
* a trigger that vetoes the delete while the row is still at the token's
  revision and the restore epoch is unchanged is not stale: the call returns
  ``False``, as an unconditional delete does;
* a refusal ends a transaction the call opened and leaves a caller's
  ``suspend_auto_commit()`` window as it was.
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING

import pytest

from engrava import (
    ConnectionQuarantinedError,
    InvalidRevisionTokenError,
    SqliteEngravaCore,
    StaleDataError,
)
from tests._conditional_delete_support import (
    SIDE_EFFECT_TABLE,
    TARGETS,
    EdgeTarget,
    Target,
    bump_revision,
    change_epoch,
    count_rollbacks,
    seam_before_delete,
    statement_log,
)
from tests._token_support import connect as open_connection
from tests._token_support import count, row_of, set_epoch, thought

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    import aiosqlite

Stores = tuple[SqliteEngravaCore, "aiosqlite.Connection", "aiosqlite.Connection"]


@pytest.fixture
async def stores(tmp_path: Path) -> AsyncIterator[Stores]:
    path = str(tmp_path / "atomicity.db")
    first = await open_connection(path, wal=True)
    second = await open_connection(path, wal=True)
    await SqliteEngravaCore(first).ensure_schema()
    await first.commit()
    yield SqliteEngravaCore(first, journal_enabled=True), first, second
    await first.close()
    await second.close()


@pytest.fixture(params=sorted(TARGETS))
async def target(request: pytest.FixtureRequest, stores: Stores) -> Target:
    store, db, _ = stores
    seeded = TARGETS[request.param](store, db)
    await seeded.seed()
    return seeded


class TestThePredicateDiscriminates:
    """The seam runs after the early check, so only the guarded ``DELETE`` can catch it."""

    async def test_a_revision_bumped_after_the_early_check_is_refused_and_nothing_is_deleted(
        self, target: Target, stores: Stores
    ) -> None:
        _, db, _ = stores
        token = await target.token()
        before = await target.state()
        fired = seam_before_delete(target.store, target.delete_prefix, bump_revision(target))

        with pytest.raises(StaleDataError) as caught:
            await target.delete(expected_revision=token)

        assert fired
        assert await target.state() == before
        assert not db.in_transaction
        assert caught.value.entity_type == target.stale_name
        assert caught.value.entity_id == target.entity_id

    @pytest.mark.parametrize(
        "changed", ["6", "5\x00bad"], ids=["epoch-advances", "differs-after-a-nul"]
    )
    async def test_an_epoch_changed_after_the_early_check_is_refused_and_nothing_is_deleted(
        self, target: Target, stores: Stores, changed: str
    ) -> None:
        _, db, _ = stores
        await set_epoch(db, "5")
        token = await target.token()
        before = await target.state()
        fired = seam_before_delete(target.store, target.delete_prefix, change_epoch(changed))

        with pytest.raises(StaleDataError):
            await target.delete(expected_revision=token)

        assert fired
        assert await target.state() == before
        assert not db.in_transaction

    async def test_a_seam_that_changes_nothing_does_not_refuse(
        self, target: Target, stores: Stores
    ) -> None:
        """Control: the seam itself is harmless; only a changed revision or epoch refuses."""
        _, db, _ = stores
        await set_epoch(db, "5")
        token = await target.token()
        fired = seam_before_delete(target.store, target.delete_prefix, change_epoch("5"))

        deleted = await target.delete(expected_revision=token)

        assert fired
        assert await target.row() is None
        assert deleted is True


class TestContention:
    """A second connection is locked out between the early read and the delete."""

    @pytest.mark.parametrize("conditional", [False, True], ids=["unconditional", "conditional"])
    async def test_it_cannot_move_the_row_in_that_window(
        self, target: Target, stores: Stores, conditional: bool
    ) -> None:
        """The unconditional delete is the control for the same scenario, without a token."""
        _, _, other = stores
        await other.execute("PRAGMA busy_timeout = 50")
        keywords = {"expected_revision": await target.token()} if conditional else {}
        outcomes: list[object] = []

        async def intruder(_execute: Callable[..., Awaitable[object]]) -> None:
            try:
                await other.execute(
                    f"UPDATE {target.table} SET revision = revision + 1 "  # noqa: S608 -- a test literal
                    f"WHERE {target.id_column} = ?",
                    (target.entity_id,),
                )
                await other.commit()
                outcomes.append("wrote")
            except sqlite3.OperationalError as exc:
                outcomes.append(exc)
                await other.rollback()

        fired = seam_before_delete(target.store, target.delete_prefix, intruder)

        deleted = await target.delete(**keywords)

        assert fired
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], sqlite3.OperationalError), outcomes
        assert await target.row() is None
        assert deleted is True


class TestOneSnapshot:
    async def test_the_row_and_the_epoch_come_from_one_statement(
        self, target: Target, stores: Stores
    ) -> None:
        await set_epoch(stores[1], "3")
        token = await target.token()
        statements = statement_log(target.store)

        await target.delete(expected_revision=token)

        guarded = next(
            i for i, sql in enumerate(statements) if sql.startswith(target.delete_prefix)
        )
        reads = [sql for sql in statements[:guarded] if "_metadata" in sql]
        assert len(reads) == 1, reads
        assert f"FROM {target.table}" in reads[0]
        assert "EXISTS" in reads[0]
        # The guard repeats both facts in the DELETE's own predicate.
        assert "revision = ?" in statements[guarded]
        assert "_metadata" in statements[guarded]


class _CommitSpy:
    """Records the ``wrote_anything`` each finalization of a delete was given."""

    def __init__(self, store: SqliteEngravaCore) -> None:
        self.wrote: list[bool] = []
        original = store._commit_if_written

        async def spy(*, wrote_anything: bool, opened_transaction: bool) -> None:
            self.wrote.append(wrote_anything)
            await original(wrote_anything=wrote_anything, opened_transaction=opened_transaction)

        store._commit_if_written = spy  # type: ignore[method-assign]


class TestATriggerVeto:
    """Nothing moved, the token is still valid, and a trigger said no: ``False``, not stale."""

    async def test_a_veto_with_a_fresh_token_returns_false_and_undoes_the_triggers_write(
        self, target: Target, stores: Stores
    ) -> None:
        _, db, _ = stores
        await target.install_veto_trigger()
        token = await target.token()
        before = await target.state()
        commits = _CommitSpy(target.store)

        deleted = await target.delete(expected_revision=token)

        assert await target.state() == before
        assert await count(db, SIDE_EFFECT_TABLE) == 0
        assert commits.wrote == [False]
        assert not db.in_transaction
        assert deleted is False

    async def test_a_veto_inside_a_caller_window_undoes_the_triggers_write_and_keeps_the_callers(
        self, target: Target, stores: Stores
    ) -> None:
        store, db, _ = stores
        await target.install_veto_trigger()
        token = await target.token()
        rows = (await target.row(), await target.children())

        async with store.suspend_auto_commit():
            await store.create_thought(thought("pending"))
            assert db.in_transaction

            deleted = await target.delete(expected_revision=token)

            assert deleted is False
            assert db.in_transaction
            assert await row_of(db, "pending") is not None
            assert await count(db, SIDE_EFFECT_TABLE) == 0

        assert not db.in_transaction
        assert await row_of(db, "pending") is not None
        assert await count(db, SIDE_EFFECT_TABLE) == 0
        assert (await target.row(), await target.children()) == rows

    async def test_a_trigger_that_moves_only_the_epoch_and_then_vetoes_is_stale(
        self, target: Target, stores: Stores
    ) -> None:
        """The veto result needs the revision and the epoch unchanged; the epoch alone is enough."""
        _, db, _ = stores
        await set_epoch(db, "5")
        await db.execute(
            f"CREATE TRIGGER epoch_veto_{target.table} BEFORE DELETE ON {target.table} "  # noqa: S608 -- a test literal
            "BEGIN UPDATE _metadata SET value = '6' WHERE key = 'restore_epoch'; "
            "SELECT RAISE(IGNORE); END"
        )
        await db.commit()
        token = await target.token()
        before = await target.state()

        with pytest.raises(StaleDataError):
            await target.delete(expected_revision=token)

        assert await target.state() == before
        assert not db.in_transaction

    async def test_a_veto_without_an_expectation_returns_false_too(
        self, target: Target, stores: Stores
    ) -> None:
        """Control: the unconditional veto result the conditional one matches."""
        _, db, _ = stores
        await target.install_veto_trigger()
        before = await target.state()

        deleted = await target.delete()

        assert await target.state() == before
        assert not db.in_transaction
        assert deleted is False

    async def test_an_unconditional_veto_inside_a_caller_window_undoes_the_triggers_write(
        self, target: Target, stores: Stores
    ) -> None:
        store, db, _ = stores
        await target.install_veto_trigger()
        rows = (await target.row(), await target.children())

        async with store.suspend_auto_commit():
            await store.create_thought(thought("pending"))
            assert db.in_transaction

            deleted = await target.delete()

            assert deleted is False
            assert db.in_transaction
            assert await row_of(db, "pending") is not None
            assert await count(db, SIDE_EFFECT_TABLE) == 0

        assert not db.in_transaction
        assert await row_of(db, "pending") is not None
        assert await count(db, SIDE_EFFECT_TABLE) == 0
        assert (await target.row(), await target.children()) == rows
        assert await target.journal_rows() == 0

    async def test_an_unconditional_veto_inside_a_raw_caller_transaction_undoes_the_triggers_write(
        self, target: Target, stores: Stores
    ) -> None:
        _, db, _ = stores
        await target.install_veto_trigger()
        await db.execute("CREATE TABLE caller_notes (note TEXT)")
        await db.commit()
        await db.execute("BEGIN")
        await db.execute("INSERT INTO caller_notes VALUES ('pending')")
        rows = (await target.row(), await target.children())

        deleted = await target.delete()

        assert deleted is False
        assert db.in_transaction
        assert await count(db, "caller_notes") == 1
        assert await count(db, SIDE_EFFECT_TABLE) == 0

        # The caller's commit is what would have made the trigger's row durable.
        await db.commit()

        assert not db.in_transaction
        assert await count(db, "caller_notes") == 1
        assert await count(db, SIDE_EFFECT_TABLE) == 0
        assert (await target.row(), await target.children()) == rows
        assert await target.journal_rows() == 0

    async def test_an_unconditional_veto_with_no_caller_transaction_leaves_nothing_open(
        self, target: Target, stores: Stores
    ) -> None:
        _, db, _ = stores
        await target.install_veto_trigger()
        rows = (await target.row(), await target.children())

        deleted = await target.delete()

        assert deleted is False
        assert not db.in_transaction
        assert await count(db, SIDE_EFFECT_TABLE) == 0
        assert (await target.row(), await target.children()) == rows
        assert await target.journal_rows() == 0

    async def test_a_delete_that_names_no_row_inside_a_caller_window_keeps_the_callers_write(
        self, target: Target, stores: Stores
    ) -> None:
        store, db, _ = stores
        assert await target.delete() is True
        assert await target.journal_rows() == 1

        async with store.suspend_auto_commit():
            await store.create_thought(thought("pending"))
            assert db.in_transaction

            deleted = await target.delete()

            assert deleted is False
            assert db.in_transaction
            assert await row_of(db, "pending") is not None

        assert not db.in_transaction
        assert await row_of(db, "pending") is not None
        assert await target.journal_rows() == 1

    async def test_a_delete_after_the_veto_trigger_is_dropped_is_journaled_and_commits(
        self, target: Target, stores: Stores
    ) -> None:
        store, db, other = stores
        await target.install_veto_trigger()
        async with store.suspend_auto_commit():
            await store.create_thought(thought("pending"))
            assert await target.delete() is False
        assert await target.journal_rows() == 0
        await db.execute(f"DROP TRIGGER veto_{target.table}")
        await db.commit()

        deleted = await target.delete()

        assert deleted is True
        assert await target.journal_rows() == 1
        assert not db.in_transaction
        cursor = await other.execute(
            f"SELECT COUNT(*) FROM {target.table} WHERE {target.id_column} = ?",  # noqa: S608 -- a test literal
            (target.entity_id,),
        )
        found = await cursor.fetchone()
        assert found is not None
        assert found[0] == 0

    async def test_a_veto_does_not_hide_a_real_mismatch(
        self, target: Target, stores: Stores
    ) -> None:
        """With the trigger installed, a moved row is still stale rather than a quiet ``False``."""
        _, db, _ = stores
        await target.install_veto_trigger()
        token = await target.token()
        await target.move()
        before = await target.state()

        with pytest.raises(StaleDataError):
            await target.delete(expected_revision=token)

        assert await target.state() == before
        assert not db.in_transaction


async def _early_refusal(target: Target) -> Callable[[], Awaitable[object]]:
    """A call that the early check refuses: the token went stale before it."""
    token = await target.token()
    await target.move()

    async def refused() -> object:
        return await target.delete(expected_revision=token)

    return refused


async def _guard_refusal(target: Target) -> Callable[[], Awaitable[object]]:
    """A call that only the guarded ``DELETE`` can refuse: the row moves after the early check."""
    token = await target.token()
    seam_before_delete(target.store, target.delete_prefix, bump_revision(target))

    async def refused() -> object:
        return await target.delete(expected_revision=token)

    return refused


REFUSALS = {"early-check": _early_refusal, "guard": _guard_refusal}


@pytest.fixture(params=sorted(REFUSALS))
async def refusal(
    request: pytest.FixtureRequest, target: Target
) -> Callable[[], Awaitable[object]]:
    return await REFUSALS[request.param](target)


class TestARefusalLeavesNoTransactionOfItsOwn:
    async def test_with_no_caller_window_the_connection_is_not_in_a_transaction(
        self, target: Target, stores: Stores, refusal: Callable[[], Awaitable[object]]
    ) -> None:
        _, db, _ = stores
        before = await target.state()

        with pytest.raises(StaleDataError):
            await refusal()

        assert not db.in_transaction
        assert await target.state() == before

    async def test_inside_an_empty_caller_window_no_transaction_of_the_calls_own_stays_open(
        self, target: Target, stores: Stores, refusal: Callable[[], Awaitable[object]]
    ) -> None:
        store, db, _ = stores

        async with store.suspend_auto_commit():
            assert not db.in_transaction
            with pytest.raises(StaleDataError):
                await refusal()
            assert not db.in_transaction

    async def test_inside_a_window_with_a_pending_write_a_caught_refusal_leaves_it_in_place(
        self, target: Target, stores: Stores, refusal: Callable[[], Awaitable[object]]
    ) -> None:
        store, db, _ = stores
        revision = (await target.row() or {})["revision"]
        rollbacks = count_rollbacks(db)

        async with store.suspend_auto_commit():
            await store.create_thought(thought("pending"))
            assert db.in_transaction
            with pytest.raises(StaleDataError):
                await refusal()
            assert db.in_transaction
            assert await row_of(db, "pending") is not None
            assert rollbacks == []
            # The refused call undid its own work only: the row is whole.
            row = await target.row()
            assert row is not None
            assert row["revision"] == revision

        assert not db.in_transaction
        assert await row_of(db, "pending") is not None

    async def test_an_uncaught_refusal_escaping_the_window_rolls_the_window_back(
        self, target: Target, stores: Stores, refusal: Callable[[], Awaitable[object]]
    ) -> None:
        store, db, _ = stores

        async def window() -> None:
            async with store.suspend_auto_commit():
                await store.create_thought(thought("pending"))
                await refusal()

        with pytest.raises(StaleDataError):
            await window()

        assert not db.in_transaction
        assert await row_of(db, "pending") is None
        assert await target.row() is not None


class TestWithoutAnExpectationNothingChanged:
    async def test_an_absent_row_is_false(self, target: Target) -> None:
        assert await target.delete() is True

        assert await target.delete() is False


class TestASuccessfulDeleteIsStillOneUnit:
    """The delete, the vector purge and the journal entry stay failure-atomic under a token."""

    async def test_a_failing_journal_append_unwinds_a_conditional_delete(
        self, target: Target, stores: Stores
    ) -> None:
        _, db, _ = stores
        token = await target.token()
        before = await target.state()
        journal = target.store._journal
        assert journal is not None

        async def fail(*_args: object, **_kwargs: object) -> object:
            msg = "forced journal failure"
            raise RuntimeError(msg)

        journal._get_latest_entry_state = fail  # type: ignore[method-assign,assignment]

        with pytest.raises(RuntimeError, match="forced journal failure"):
            await target.delete(expected_revision=token)

        assert await target.state() == before
        assert not db.in_transaction


@pytest.fixture
async def edge_target(stores: Stores) -> EdgeTarget:
    store, db, _ = stores
    seeded = EdgeTarget(store, db)
    await seeded.seed()
    return seeded


async def _delete_edge_while_another_task_holds_the_write_lock(
    store: SqliteEngravaCore, **keywords: object
) -> bool:
    """Run ``delete_edge`` while a second task holds the lock, and give up after a second."""
    held = asyncio.Event()
    release = asyncio.Event()

    async def holder() -> None:
        async with store._write_lock:
            held.set()
            await release.wait()

    task = asyncio.create_task(holder())
    await held.wait()
    try:
        return await asyncio.wait_for(
            store.delete_edge("e-1", **keywords),  # type: ignore[arg-type]
            timeout=1.0,
        )
    finally:
        release.set()
        await task


class TestAQuarantinedStoreRefusesBeforeTheLock:
    """The connection check comes after the token decode and before the write lock."""

    @pytest.mark.parametrize("conditional", [False, True], ids=["unconditional", "conditional"])
    async def test_it_raises_while_another_task_holds_the_write_lock(
        self, edge_target: EdgeTarget, stores: Stores, conditional: bool
    ) -> None:
        store, _, _ = stores
        keywords = {"expected_revision": await edge_target.token()} if conditional else {}
        await store._quarantine_connection("test")
        try:
            with pytest.raises(ConnectionQuarantinedError):
                await _delete_edge_while_another_task_holds_the_write_lock(store, **keywords)
        finally:
            # The quarantine closes the connection on a detached task; let it
            # finish so the fixture's own close does not wait on it.
            assert store._quarantine_close_task is not None
            await asyncio.gather(store._quarantine_close_task, return_exceptions=True)

    async def test_a_malformed_token_is_refused_before_the_quarantine_is(
        self, edge_target: EdgeTarget, stores: Stores
    ) -> None:
        store, _, _ = stores
        await store._quarantine_connection("test")
        try:
            with pytest.raises(InvalidRevisionTokenError):
                await store.delete_edge("e-1", expected_revision="not-a-token")  # type: ignore[arg-type]
        finally:
            assert store._quarantine_close_task is not None
            await asyncio.gather(store._quarantine_close_task, return_exceptions=True)
