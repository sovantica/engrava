"""A derived child a ``BEFORE INSERT`` trigger vetoed is silently not created.

Derivation goes on: the child is in none of the three tallies (``created``, ``reused``,
``skipped``), has no journal entry, embedding, provenance edge or audit row, under both
``on_error`` policies and with the provenance edge on and off. When the unwind of the child's
savepoint itself fails, the connection is quarantined and no sibling is attempted.
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING

import pytest

from engrava import (
    ConnectionQuarantinedError,
    DefaultEngravaHooks,
    DerivedRecord,
    DeriveGates,
    DeriveResult,
    EngravaError,
    Priority,
    ThoughtType,
)
from engrava.infrastructure.sqlite.engrava_core import _derived_thought_id
from tests._token_support import row_of, thought
from tests._vetoed_insert_support import (
    MARKER,
    audit_count,
    build_store,
    install_veto_trigger,
    journal_count,
    scalar,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import aiosqlite

    from engrava import DeriveContext, SqliteEngravaCore, ThoughtRecord

ON_ERROR = pytest.mark.parametrize("on_error", ["log", "raise"])
EDGE = pytest.mark.parametrize("edge", [True, False], ids=["edge", "no-edge"])
VETOED_CHILD = f"{MARKER} derived child"
ACCEPTED_CHILD = "an accepted derived child"


class Producer(DefaultEngravaHooks):
    """Derives the same contents from every source."""

    def __init__(self, contents: Sequence[str], *, edge: bool = True) -> None:
        self.contents = list(contents)
        self.edge = edge

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        return [
            DerivedRecord(
                content=content,
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
                attach_provenance_edge=self.edge,
            )
            for content in self.contents
        ]


class _Rollback(Exception):  # noqa: N818 -- a test sentinel, not an error type
    pass


async def _store(
    producer: Producer,
    on_error: str,
    *,
    enabled: bool = False,
    audited: bool = True,
) -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
    db, store, _ = await build_store(
        audited=audited,
        hooks=producer,
        derive_gates=DeriveGates(enabled=enabled, on_error=on_error),  # type: ignore[arg-type]
    )
    return db, store


async def _assert_child_absent(db: aiosqlite.Connection, content: str) -> None:
    child_id = _derived_thought_id(content)
    assert await row_of(db, child_id) is None
    assert await journal_count(db, child_id) == 0
    assert await scalar(db, "SELECT COUNT(*) FROM edge WHERE from_thought_id = ?", child_id) == 0
    assert await scalar(db, "SELECT COUNT(*) FROM embedding WHERE owner_id = ?", child_id) == 0
    assert await audit_count(db) == 0


class TestTheTally:
    @ON_ERROR
    @EDGE
    async def test_a_vetoed_child_is_in_no_tally_and_its_sibling_is_stored(
        self, on_error: str, edge: bool
    ) -> None:
        db, store = await _store(Producer([VETOED_CHILD, ACCEPTED_CHILD], edge=edge), on_error)
        try:
            await store.create_thought(thought("src"))

            result = await store.derive_existing("src")

            assert result == DeriveResult(thought_id="src", created=1, reused=0, skipped=0)
            await _assert_child_absent(db, VETOED_CHILD)
            sibling = _derived_thought_id(ACCEPTED_CHILD)
            assert await row_of(db, sibling) is not None
            assert await journal_count(db, sibling) == 1
            assert (
                await scalar(db, "SELECT COUNT(*) FROM embedding WHERE owner_id = ?", sibling) == 1
            )
            expected_edges = 1 if edge else 0
            assert await scalar(db, "SELECT COUNT(*) FROM edge") == expected_edges
            assert not db.in_transaction
        finally:
            await db.close()

    @ON_ERROR
    @EDGE
    async def test_the_on_store_path_derives_the_same_way(self, on_error: str, edge: bool) -> None:
        db, store = await _store(
            Producer([VETOED_CHILD, ACCEPTED_CHILD], edge=edge), on_error, enabled=True
        )
        try:
            await store.create_thought(thought("src"))

            await _assert_child_absent(db, VETOED_CHILD)
            assert await row_of(db, _derived_thought_id(ACCEPTED_CHILD)) is not None
            assert await row_of(db, "src") is not None
        finally:
            await db.close()

    @ON_ERROR
    async def test_control_an_accepted_child_is_created(self, on_error: str) -> None:
        db, store = await _store(Producer([ACCEPTED_CHILD]), on_error)
        try:
            await store.create_thought(thought("src"))
            result = await store.derive_existing("src")
            assert result == DeriveResult(thought_id="src", created=1)
        finally:
            await db.close()


class TestInsideACallersTransaction:
    async def _derive_in_a_window_then_roll_back(
        self, db: aiosqlite.Connection, store: SqliteEngravaCore
    ) -> None:
        async with store.suspend_auto_commit():
            await store.update_thought("other", essence="staged")
            result = await store.derive_existing("src")
            assert result == DeriveResult(thought_id="src")
            assert db.in_transaction
            assert await audit_count(db) == 0
            raise _Rollback

    @ON_ERROR
    async def test_the_transaction_stays_open_and_the_callers_rollback_removes_its_write(
        self, on_error: str
    ) -> None:
        db, store = await _store(Producer([VETOED_CHILD]), on_error)
        try:
            await store.create_thought(thought("src"))
            await store.create_thought(thought("other"))
            with pytest.raises(_Rollback):
                await self._derive_in_a_window_then_roll_back(db, store)
            other = await row_of(db, "other")
            assert other is not None
            assert other["essence"] == "essence of other"
            await _assert_child_absent(db, VETOED_CHILD)
        finally:
            await db.close()


class TestAVetoOverAnExistingChild:
    @ON_ERROR
    async def test_the_existing_child_and_its_embedding_are_preserved_and_nothing_is_counted(
        self, on_error: str
    ) -> None:
        db, store = await _store(Producer([VETOED_CHILD]), on_error)
        try:
            await db.execute("DROP TRIGGER veto_thought_insert")
            await db.commit()
            await store.create_thought(thought("src-a"))
            seeded = await store.derive_existing("src-a")
            assert seeded.created == 1
            child_id = _derived_thought_id(VETOED_CHILD)
            assert (
                await scalar(db, "SELECT COUNT(*) FROM embedding WHERE owner_id = ?", child_id) == 1
            )
            edges = await scalar(db, "SELECT COUNT(*) FROM edge")
            journal = await journal_count(db)
            await install_veto_trigger(db, audited=True)
            await store.create_thought(thought("src-b"))
            journal += 1

            result = await store.derive_existing("src-b")

            assert result == DeriveResult(thought_id="src-b", created=0, reused=0, skipped=0)
            assert await row_of(db, child_id) is not None
            assert (
                await scalar(db, "SELECT COUNT(*) FROM embedding WHERE owner_id = ?", child_id) == 1
            )
            assert await scalar(db, "SELECT COUNT(*) FROM edge") == edges
            assert await scalar(db, "SELECT COUNT(*) FROM edge WHERE to_thought_id = 'src-b'") == 0
            assert await journal_count(db) == journal
            assert await audit_count(db) == 0
        finally:
            await db.close()


class TestAFailedUnwind:
    @ON_ERROR
    async def test_it_quarantines_and_attempts_no_sibling(
        self, on_error: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db, store = await _store(Producer([VETOED_CHILD, ACCEPTED_CHILD]), on_error)
        try:
            await store.create_thought(thought("src"))
            attempted: list[str] = []
            original_insert = store._insert_derived_row

            async def spy(child: ThoughtRecord) -> object:
                attempted.append(child.thought_id)
                return await original_insert(child)

            monkeypatch.setattr(store, "_insert_derived_row", spy)
            original_execute = db.execute

            async def failing_execute(sql: str, *args: object, **kwargs: object) -> object:
                if sql.startswith("ROLLBACK TO insert_derived_row"):
                    msg = "rollback to refused"
                    raise sqlite3.OperationalError(msg)
                return await original_execute(sql, *args, **kwargs)

            db.execute = failing_execute  # type: ignore[method-assign,assignment]

            with pytest.raises(EngravaError) as raised:
                await store.derive_existing("src")

            assert type(raised.value) is EngravaError
            assert store._connection_quarantined
            assert attempted == [_derived_thought_id(VETOED_CHILD)]
            with pytest.raises(ConnectionQuarantinedError):
                await store.create_thought(thought("after"))
        finally:
            if store._quarantine_close_task is not None:
                await asyncio.gather(store._quarantine_close_task, return_exceptions=True)
