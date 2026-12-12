"""A thought insert a ``BEFORE INSERT`` trigger vetoed raises; it does not report success.

A trigger that ends in ``RAISE(IGNORE)`` skips the row without an error. Every package-owned
insert reads the insert's own cursor, and a vetoed one raises ``EngravaError`` from inside
the insert's savepoint, so nothing of the call lands: no row, journal entry, embedding,
``on_store`` call, derived child, audit row or residue purge. Both a bare ``RAISE(IGNORE)``
trigger and one that first writes an audit row are driven. The tests named ``control`` pass
on a build without the change.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from engrava import EngravaError
from engrava.mindql.parser import parse
from tests._token_support import row_of, thought
from tests._vetoed_insert_support import (
    MARKER,
    ProducingHooks,
    RecordingHooks,
    audit_count,
    build_store,
    install_accepted_audit,
    journal_count,
    producing_gates,
    scalar,
    thought_count,
    vetoed,
)

if TYPE_CHECKING:
    import aiosqlite

    from engrava import SqliteEngravaCore
    from tests._vetoed_insert_support import SpyProvider

AUDITED = pytest.mark.parametrize("audited", [False, True], ids=["bare", "audited"])


def _assert_veto(exc: BaseException, thought_id: str | None = None) -> str:
    """The exact public class, with a message that names the thought; returns the id."""
    assert type(exc) is EngravaError
    match = re.search(r"skipped the insert of (\S+); nothing was stored", str(exc))
    assert match is not None, str(exc)
    if thought_id is not None:
        assert match.group(1) == thought_id
    return match.group(1)


async def _assert_nothing_landed(
    db: aiosqlite.Connection,
    provider: SpyProvider,
    hooks: RecordingHooks,
    *,
    thoughts: int,
    journal: int,
) -> None:
    assert await thought_count(db) == thoughts
    assert await journal_count(db) == journal
    assert provider.calls == 0
    assert hooks.stored == []
    if isinstance(hooks, ProducingHooks):
        assert hooks.produced_for == []
    assert await audit_count(db) == 0
    assert not db.in_transaction


class TestTheDirectCreatePaths:
    @AUDITED
    async def test_create_thought_raises_and_stores_nothing(self, audited: bool) -> None:
        hooks = ProducingHooks()
        db, store, provider = await build_store(
            audited=audited, hooks=hooks, derive_gates=producing_gates()
        )
        try:
            with pytest.raises(EngravaError) as raised:
                await store.create_thought(vetoed("veto-1"))
            _assert_veto(raised.value, "veto-1")
            await _assert_nothing_landed(db, provider, hooks, thoughts=0, journal=0)
        finally:
            await db.close()

    @AUDITED
    async def test_the_store_is_usable_afterwards_and_an_accepted_insert_runs_everything(
        self, audited: bool
    ) -> None:
        """Control: the same fixture, an accepted thought journals, embeds, hooks and derives."""
        hooks = ProducingHooks()
        db, store, provider = await build_store(
            audited=audited, hooks=hooks, derive_gates=producing_gates()
        )
        try:
            with pytest.raises(EngravaError):
                await store.create_thought(vetoed("veto-1"))
            await store.create_thought(thought("ok-1"))
            assert await row_of(db, "ok-1") is not None
            assert await journal_count(db, "ok-1") == 1
            assert provider.calls == 2  # the parent and its derived child
            assert hooks.stored == ["ok-1"]
            assert hooks.produced_for == ["ok-1"]
            assert (
                await scalar(db, "SELECT COUNT(*) FROM thought WHERE content = 'derived from ok-1'")
                == 1
            )
            assert await audit_count(db) == 0
        finally:
            await db.close()

    async def test_vector_residue_of_the_vetoed_id_is_preserved(self) -> None:
        db, store, _ = await build_store(embed=False)
        try:
            await db.execute("PRAGMA foreign_keys = OFF")
            await db.execute(
                "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, "
                "dimension, vector_blob, created_at) "
                "VALUES ('emb-1', 'THOUGHT', 'veto-1', 'm', 3, x'000000000000000000000000', 'now')"
            )
            await db.commit()
            with pytest.raises(EngravaError):
                await store.create_thought(vetoed("veto-1"))
            assert await scalar(db, "SELECT COUNT(*) FROM embedding WHERE owner_id = 'veto-1'") == 1
        finally:
            await db.close()

    async def test_control_residue_of_an_accepted_id_is_purged(self) -> None:
        db, store, _ = await build_store(embed=False)
        try:
            await db.execute("PRAGMA foreign_keys = OFF")
            await db.execute(
                "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, "
                "dimension, vector_blob, created_at) "
                "VALUES ('emb-1', 'THOUGHT', 'ok-1', 'm', 3, x'000000000000000000000000', 'now')"
            )
            await db.commit()
            await store.create_thought(thought("ok-1"))
            assert await scalar(db, "SELECT COUNT(*) FROM embedding WHERE owner_id = 'ok-1'") == 0
        finally:
            await db.close()

    @AUDITED
    async def test_remember_raises_and_stores_nothing(self, audited: bool) -> None:
        hooks = ProducingHooks()
        db, store, provider = await build_store(
            audited=audited, hooks=hooks, derive_gates=producing_gates()
        )
        try:
            with pytest.raises(EngravaError) as raised:
                await store.remember(f"{MARKER} remembered")
            _assert_veto(raised.value)
            await _assert_nothing_landed(db, provider, hooks, thoughts=0, journal=0)
            await store.remember("an accepted memory")
            assert await thought_count(db) == 2  # the memory and its derived child
        finally:
            await db.close()

    @AUDITED
    async def test_mindql_create_thought_raises_and_stores_nothing(self, audited: bool) -> None:
        hooks = ProducingHooks()
        db, store, provider = await build_store(
            audited=audited, hooks=hooks, derive_gates=producing_gates()
        )
        try:
            statement = (
                "CREATE THOUGHT 'veto-m' SET thought_type = OBSERVATION, essence = 'e', "
                f"content = '{MARKER} via mindql', priority = P2, lifecycle_status = ACTIVE, "
                "source = 'mql'"
            )
            with pytest.raises(EngravaError) as raised:
                await store.execute_mindql(parse(statement))
            _assert_veto(raised.value, "veto-m")
            await _assert_nothing_landed(db, provider, hooks, thoughts=0, journal=0)
        finally:
            await db.close()


class TestTheSingleRowInsertHelperUnderCountChanges:
    """With ``PRAGMA count_changes=ON`` a statement's ``rowcount`` reads 0 until it is drained."""

    async def _on(self, db: aiosqlite.Connection) -> None:
        await db.execute("PRAGMA count_changes = ON")
        cursor = await db.execute("PRAGMA count_changes")
        row = await cursor.fetchone()
        assert row is not None
        assert int(row[0]) == 1

    async def test_a_vetoed_insert_reports_not_stored(self) -> None:
        db, store, _ = await build_store(journal=False, embed=False, audited=True)
        try:
            await self._on(db)
            assert await store._execute_thought_insert(vetoed("veto-1")) is False
            await db.rollback()
            assert await thought_count(db) == 0
        finally:
            await db.close()

    async def test_an_accepted_audited_insert_reports_stored(self) -> None:
        db, store, _ = await build_store(journal=False, embed=False)
        try:
            await install_accepted_audit(db)
            await self._on(db)
            assert await store._execute_thought_insert(thought("ok-1")) is True
            await db.rollback()
        finally:
            await db.close()


class TestSupersession:
    async def _seed(self, audited: bool) -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
        db, store, _ = await build_store(audited=audited, embed=False)
        await store.create_thought(thought("pred"))
        return db, store

    @pytest.mark.parametrize("count_changes", [False, True], ids=["pragma-off", "pragma-on"])
    @AUDITED
    async def test_a_vetoed_successor_raises_and_the_whole_call_rolls_back(
        self, audited: bool, count_changes: bool
    ) -> None:
        db, store = await self._seed(audited)
        try:
            if count_changes:
                await db.execute("PRAGMA count_changes = ON")
                cursor = await db.execute("PRAGMA count_changes")
                row = await cursor.fetchone()
                assert row is not None
                assert int(row[0]) == 1
            before = await row_of(db, "pred")
            journal_before = await journal_count(db)
            edges_before = await scalar(db, "SELECT COUNT(*) FROM edge")
            edge_calls: list[object] = []
            original = store.create_edge

            async def spy(*args: object, **kwargs: object) -> object:
                edge_calls.append(args)
                return await original(*args, **kwargs)  # type: ignore[arg-type]

            store.create_edge = spy  # type: ignore[method-assign,assignment]

            with pytest.raises(EngravaError) as raised:
                await store.supersede_thought("pred", vetoed("veto-s"))

            _assert_veto(raised.value, "veto-s")
            assert edge_calls == []
            assert await row_of(db, "pred") == before
            assert await journal_count(db) == journal_before
            assert await scalar(db, "SELECT COUNT(*) FROM edge") == edges_before
            assert await thought_count(db) == 1
            assert await audit_count(db) == 0
            assert not db.in_transaction
            await store.create_thought(thought("after"))
            assert await row_of(db, "after") is not None
        finally:
            await db.close()

    async def test_control_an_accepted_successor_supersedes(self) -> None:
        db, store = await self._seed(False)
        try:
            result = await store.supersede_thought("pred", thought("succ"))
            assert result.successor.thought_id == "succ"
        finally:
            await db.close()


class TestBulkStore:
    @AUDITED
    async def test_a_vetoed_middle_row_raises_and_nothing_is_stored(self, audited: bool) -> None:
        hooks = RecordingHooks()
        db, store, provider = await build_store(audited=audited, hooks=hooks)
        try:
            with pytest.raises(EngravaError) as raised:
                await store.bulk_store([thought("b-1"), vetoed("veto-2"), thought("b-3")])
            _assert_veto(raised.value, "veto-2")
            assert await thought_count(db) == 0
            assert await journal_count(db) == 0
            assert await audit_count(db) == 0
            assert provider.calls == 0
            assert not db.in_transaction
        finally:
            await db.close()

    async def test_inside_a_callers_window_the_caught_error_leaves_the_prefix(self) -> None:
        """The documented limit: a nested batch whose caller catches the error keeps its prefix."""
        db, store, _ = await build_store(embed=False, audited=True)
        try:
            async with store.suspend_auto_commit():
                with pytest.raises(EngravaError):
                    await store.bulk_store([thought("b-1"), vetoed("veto-2"), thought("b-3")])
            assert await row_of(db, "b-1") is not None
            assert await row_of(db, "veto-2") is None
            assert await row_of(db, "b-3") is None
            assert await audit_count(db) == 0
        finally:
            await db.close()
