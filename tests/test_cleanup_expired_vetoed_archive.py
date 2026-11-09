"""``cleanup_expired`` journals only the rows it archived.

A ``BEFORE UPDATE`` trigger can veto an archive with ``RAISE(IGNORE)``: the UPDATE
changes no row and the thought stays ``ACTIVE``. The archive loop journals a row
only when its UPDATE changed one, so no ``UPDATE_THOUGHT`` entry records an archive
that did not happen (``run_hygiene``'s archive stage follows the same rule):

* ``expired_count`` still counts the expired candidates, vetoed ones included, under
  both strategies;
* a write a vetoing trigger made before it vetoed (an audit row) is a surviving write
  and is committed;
* a pure veto commits nothing, leaves no transaction open, and does not commit a
  caller's pending work along with it;
* the ``delete`` strategy is untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    CleanupResult,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

if TYPE_CHECKING:
    from pathlib import Path

_NOW = "2030-01-01T00:00:00+00:00"
_VETO_ONE = (
    "CREATE TRIGGER veto_one BEFORE UPDATE ON thought WHEN OLD.thought_id = 'v1' "
    "BEGIN SELECT RAISE(IGNORE); END"
)
_VETO_ALL = "CREATE TRIGGER veto_all BEFORE UPDATE ON thought BEGIN SELECT RAISE(IGNORE); END"
_VETO_ALL_WITH_AUDIT = (
    "CREATE TRIGGER veto_all_audit BEFORE UPDATE ON thought BEGIN "
    "INSERT INTO audit_log (id) VALUES (OLD.thought_id); SELECT RAISE(IGNORE); END"
)
_DELETE_VETO_ONE = (
    "CREATE TRIGGER delete_veto_one BEFORE DELETE ON thought WHEN OLD.thought_id = 'v1' "
    "BEGIN SELECT RAISE(IGNORE); END"
)


def _expired(thought_id: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="essence",
        content=f"content of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        expires_at="2020-01-01T00:00:00+00:00",
    )


async def _open(
    path: Path, *, strategy: str = "archive", journal: bool = True
) -> SqliteEngravaCore:
    conn = await aiosqlite.connect(str(path))
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode = WAL")
    store = SqliteEngravaCore(conn, journal_enabled=journal, ttl_strategy=strategy)
    await store.ensure_schema()
    return store


async def _seed(store: SqliteEngravaCore, ids: tuple[str, ...] = ("v0", "v1", "v2")) -> None:
    for thought_id in ids:
        await store.create_thought(_expired(thought_id))


async def _journal(store: SqliteEngravaCore, mutation_type: str) -> list[str]:
    cursor = await store._db.execute(
        "SELECT target_id FROM journal_entry WHERE mutation_type = ? ORDER BY sequence_number",
        (mutation_type,),
    )
    return [str(row[0]) for row in await cursor.fetchall()]


async def _status(store: SqliteEngravaCore, thought_id: str) -> str:
    cursor = await store._db.execute(
        "SELECT lifecycle_status FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return str(row[0])


async def _read_elsewhere(path: Path, sql: str) -> list[tuple[object, ...]]:
    """Run ``sql`` on a new connection: only what is committed is visible."""
    conn = await aiosqlite.connect(str(path))
    try:
        cursor = await conn.execute(sql)
        return [tuple(row) for row in await cursor.fetchall()]
    finally:
        await conn.close()


class TestAVetoedArchiveIsNotJournaled:
    async def test_two_entries_for_three_expired_rows_one_vetoed(self, tmp_path: Path) -> None:
        store = await _open(tmp_path / "veto-one.db")
        try:
            await _seed(store)
            await store._db.execute(_VETO_ONE)

            result = await store.cleanup_expired(now=_NOW)

            assert await _status(store, "v0") == "ARCHIVED"
            assert await _status(store, "v1") == "ACTIVE"
            assert await _status(store, "v2") == "ARCHIVED"
            assert sorted(await _journal(store, "UPDATE_THOUGHT")) == ["v0", "v2"]
            assert store._db.in_transaction is False
            assert result == CleanupResult(
                expired_count=3,
                strategy_applied="archive",
                timestamp=_NOW,
                applied_count=2,
                vetoed_count=1,
            )
        finally:
            await store._db.close()

    async def test_the_chain_stays_valid_without_the_vetoed_entry(self, tmp_path: Path) -> None:
        store = await _open(tmp_path / "veto-chain.db")
        try:
            await _seed(store)
            await store._db.execute(_VETO_ONE)

            await store.cleanup_expired(now=_NOW)

            integrity = await store.verify_journal()
            assert integrity.valid is True
        finally:
            await store._db.close()

    async def test_without_a_veto_every_row_is_journaled(self, tmp_path: Path) -> None:
        """Control: the entry is dropped only for the vetoed row."""
        store = await _open(tmp_path / "no-veto.db")
        try:
            await _seed(store)

            result = await store.cleanup_expired(now=_NOW)

            assert sorted(await _journal(store, "UPDATE_THOUGHT")) == ["v0", "v1", "v2"]
            assert result.expired_count == 3
            assert [await _status(store, tid) for tid in ("v0", "v1", "v2")] == ["ARCHIVED"] * 3
        finally:
            await store._db.close()


class TestAPureVeto:
    @pytest.mark.parametrize("journal", [True, False])
    async def test_commits_nothing_and_leaves_no_transaction_open(
        self, tmp_path: Path, journal: bool
    ) -> None:
        path = tmp_path / "pure-veto.db"
        store = await _open(path, journal=journal)
        try:
            await _seed(store)
            await store._db.execute(_VETO_ALL)
            entries_before = len(await _journal(store, "UPDATE_THOUGHT"))

            result = await store.cleanup_expired(now=_NOW)

            assert store._db.in_transaction is False
            assert len(await _journal(store, "UPDATE_THOUGHT")) == entries_before
            assert [await _status(store, tid) for tid in ("v0", "v1", "v2")] == ["ACTIVE"] * 3
            assert result.expired_count == 3
            statuses = await _read_elsewhere(path, "SELECT lifecycle_status FROM thought")
            assert statuses == [("ACTIVE",)] * 3
        finally:
            await store._db.close()

    @pytest.mark.parametrize("journal", [True, False])
    async def test_does_not_commit_a_callers_pending_work(
        self, tmp_path: Path, journal: bool
    ) -> None:
        path = tmp_path / "pure-veto-raw.db"
        store = await _open(path, journal=journal)
        try:
            await _seed(store)
            await store._db.execute(_VETO_ALL)
            await store._db.execute("CREATE TABLE marker (id TEXT)")
            await store._db.commit()
            await store._db.execute("BEGIN")
            await store._db.execute("INSERT INTO marker (id) VALUES ('pending')")

            await store.cleanup_expired(now=_NOW)

            # The caller's transaction is still its own: still open, its work uncommitted.
            assert store._db.in_transaction is True
            assert await _read_elsewhere(path, "SELECT id FROM marker") == []
            await store._db.rollback()
        finally:
            await store._db.close()


class TestAVetoThatWritesAnAuditRow:
    @pytest.mark.parametrize("journal", [True, False])
    async def test_the_audit_row_is_committed_and_the_row_stays_active(
        self, tmp_path: Path, journal: bool
    ) -> None:
        path = tmp_path / "audit-veto.db"
        store = await _open(path, journal=journal)
        try:
            await _seed(store)
            await store._db.execute("CREATE TABLE audit_log (id TEXT NOT NULL)")
            await store._db.commit()
            await store._db.execute(_VETO_ALL_WITH_AUDIT)

            result = await store.cleanup_expired(now=_NOW)

            assert store._db.in_transaction is False
            assert [await _status(store, tid) for tid in ("v0", "v1", "v2")] == ["ACTIVE"] * 3
            assert sorted(await _journal(store, "UPDATE_THOUGHT")) == []
            assert result.expired_count == 3
            audit = await _read_elsewhere(path, "SELECT id FROM audit_log ORDER BY id")
            assert audit == [("v0",), ("v1",), ("v2",)]
        finally:
            await store._db.close()

    async def test_the_audit_row_commits_beside_an_archived_row(self, tmp_path: Path) -> None:
        path = tmp_path / "audit-mixed.db"
        store = await _open(path)
        try:
            await _seed(store)
            await store._db.execute("CREATE TABLE audit_log (id TEXT NOT NULL)")
            await store._db.commit()
            await store._db.execute(
                "CREATE TRIGGER veto_v1_audit BEFORE UPDATE ON thought WHEN OLD.thought_id = 'v1' "
                "BEGIN INSERT INTO audit_log (id) VALUES (OLD.thought_id); "
                "SELECT RAISE(IGNORE); END"
            )

            await store.cleanup_expired(now=_NOW)

            assert sorted(await _journal(store, "UPDATE_THOUGHT")) == ["v0", "v2"]
            assert await _read_elsewhere(path, "SELECT id FROM audit_log") == [("v1",)]
            statuses = await _read_elsewhere(
                path, "SELECT thought_id, lifecycle_status FROM thought ORDER BY thought_id"
            )
            assert statuses == [("v0", "ARCHIVED"), ("v1", "ACTIVE"), ("v2", "ARCHIVED")]
        finally:
            await store._db.close()


class TestTheDeleteStrategyWithAVeto:
    async def test_a_vetoed_delete_is_counted_and_not_journaled(self, tmp_path: Path) -> None:
        store = await _open(tmp_path / "delete-veto.db", strategy="delete")
        try:
            await _seed(store)
            await store._db.execute(_DELETE_VETO_ONE)

            result = await store.cleanup_expired(now=_NOW)

            assert sorted(await _journal(store, "DELETE_THOUGHT")) == ["v0", "v2"]
            assert await _journal(store, "UPDATE_THOUGHT") == []
            assert await _status(store, "v1") == "ACTIVE"
            assert result == CleanupResult(
                expired_count=3,
                strategy_applied="delete",
                timestamp=_NOW,
                applied_count=2,
                vetoed_count=1,
            )
        finally:
            await store._db.close()
