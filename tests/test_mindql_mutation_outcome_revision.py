"""The revision in a mutation's outcome row is informational and read on a best-effort basis.

The domain call has committed by the time the token is read. A row that is gone, a malformed
restore epoch or SQLite contention on ``_metadata`` must leave the mutation's success intact with
``revision`` ``None``, while a damaged record, a non-``Exception`` signal and every error of the
domain call itself still propagate. Each success case is checked against a second connection, so
"committed" means committed.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from engrava.domain.exceptions import CorruptRecordError
from engrava.infrastructure.sqlite.core.restore_epoch import MalformedRestoreEpochError
from tests._mindql_mutation_support import (
    run,
    seeded_store,
    token_of,
)
from tests._token_support import intrude_after, set_epoch

if TYPE_CHECKING:
    from pathlib import Path

_UPDATE = "UPDATE THOUGHT 't-1' SET essence = 'committed'"
_CREATE = (
    "CREATE THOUGHT 'n-1' SET thought_type = OBSERVATION, essence = 'new', content = 'body', "
    "priority = P2, lifecycle_status = ACTIVE, source = 'mql'"
)


def _committed(path: str, query: str, *params: object) -> list[tuple[object, ...]]:
    """Run a read on a second connection, so it sees only what is committed."""
    with closing(sqlite3.connect(path)) as other:
        return [tuple(row) for row in other.execute(query, params).fetchall()]


class _Stop(BaseException):
    """A ``BaseException`` that is not an ``Exception``."""


class TestARowGoneBeforeTheRead:
    """Another task deleted the row between the call and the revision read."""

    @pytest.mark.parametrize(
        ("text", "method", "journal_type", "target"),
        [
            (_UPDATE, "update_thought", "UPDATE_THOUGHT", "t-1"),
            (_CREATE, "create_thought", "INSERT_THOUGHT", "n-1"),
            ("UPDATE EDGE 'e-1' SET weight = 0.75", "update_edge", "UPDATE_EDGE", "e-1"),
            ("UPDATE ACTION 'a-1' SET status = EXECUTING", "update_action", "UPDATE_ACTION", "a-1"),
        ],
    )
    async def test_the_mutation_succeeds_with_a_null_revision(
        self, tmp_path: Path, text: str, method: str, journal_type: str, target: str
    ) -> None:
        """No error, ``revision`` ``None``, and the journal entry of the call is committed."""
        path = str(tmp_path / "gone.db")
        conn, store, _ = await seeded_store(path)
        table = {"thought": "thought", "edge": "edge", "action": "action"}[
            method.split("_", maxsplit=1)[1]
        ]

        async def delete_the_row() -> None:
            await conn.execute(f"DELETE FROM {table} WHERE {table}_id = ?", (target,))  # noqa: S608 -- a test literal
            await conn.commit()

        fired = intrude_after(store, method, delete_the_row)
        try:
            result = await run(store, text)

            assert fired == [1], "the row was deleted after the call and before the read"
            assert (journal_type, target) in [
                (str(row[0]), str(row[1]))
                for row in _committed(path, "SELECT mutation_type, target_id FROM journal_entry")
            ]
            assert result.rows[0]["id"] == target
            assert result.rows[0]["revision"] is None
        finally:
            await conn.close()


class TestAMalformedRestoreEpoch:
    """An unguarded call does not check the epoch, so the read after it is what meets it."""

    @pytest.mark.parametrize("text", [_UPDATE, _CREATE])
    async def test_an_unguarded_mutation_still_succeeds_with_a_null_revision(
        self, tmp_path: Path, text: str
    ) -> None:
        """The write is committed; only the informational token is missing."""
        path = str(tmp_path / "epoch.db")
        conn, store, _ = await seeded_store(path)
        try:
            await set_epoch(conn, "not-a-number")

            result = await run(store, text)

            assert result.rows[0]["revision"] is None
            expected_essence = "committed" if "UPDATE" in text else "new"
            target = "t-1" if "UPDATE" in text else "n-1"
            assert _committed(path, "SELECT essence FROM thought WHERE thought_id = ?", target) == [
                (expected_essence,)
            ]
        finally:
            await conn.close()

    async def test_the_public_getter_does_raise_on_the_same_store(self, tmp_path: Path) -> None:
        """The control: the malformed epoch is real, so the null above comes from the fallback."""
        conn, store, _ = await seeded_store(str(tmp_path / "control.db"))
        try:
            await set_epoch(conn, "not-a-number")

            with pytest.raises(MalformedRestoreEpochError):
                await store.get_thought_versioned("t-1")
        finally:
            await conn.close()

    async def test_a_guarded_update_still_raises_the_domain_calls_error(
        self, tmp_path: Path
    ) -> None:
        """With ``EXPECT REVISION`` the domain call reads the epoch itself, and refuses."""
        path = str(tmp_path / "guarded.db")
        conn, store, _ = await seeded_store(path)
        try:
            token = await token_of(store, "thought", "t-1")
            await set_epoch(conn, "not-a-number")

            with pytest.raises(MalformedRestoreEpochError):
                await run(store, f"{_UPDATE} EXPECT REVISION '{token}'")

            assert _committed(path, "SELECT essence FROM thought WHERE thought_id = 't-1'") == [
                ("essence of t-1",)
            ]
        finally:
            await conn.close()


class TestContentionOnTheMetadataTable:
    """Contention during the read is forgiven; the same contention inside the call is not."""

    async def test_contention_after_the_commit_keeps_the_success(self, tmp_path: Path) -> None:
        """A second connection holds an exclusive lock while the token is read."""
        path = str(tmp_path / "after.db")
        conn, store, _ = await seeded_store(path)
        holder = sqlite3.connect(path, isolation_level=None)

        async def hold_the_lock() -> None:
            await conn.execute("PRAGMA busy_timeout = 0")
            holder.execute("BEGIN EXCLUSIVE")

        fired = intrude_after(store, "update_thought", hold_the_lock)
        try:
            result = await run(store, _UPDATE)
            holder.execute("ROLLBACK")

            assert fired == [1]
            assert result.rows[0]["revision"] is None
            assert _committed(path, "SELECT essence FROM thought WHERE thought_id = 't-1'") == [
                ("committed",)
            ]
        finally:
            holder.close()
            await conn.close()

    async def test_the_same_contention_inside_the_call_propagates(self, tmp_path: Path) -> None:
        """The lock is held before the call: its own ``OperationalError`` is not swallowed."""
        path = str(tmp_path / "inside.db")
        conn, store, _ = await seeded_store(path)
        holder = sqlite3.connect(path, isolation_level=None)
        try:
            await conn.execute("PRAGMA busy_timeout = 0")
            holder.execute("BEGIN EXCLUSIVE")

            with pytest.raises(sqlite3.OperationalError, match="locked"):
                await run(store, _UPDATE)

            holder.execute("ROLLBACK")
            assert _committed(path, "SELECT essence FROM thought WHERE thought_id = 't-1'") == [
                ("essence of t-1",)
            ]
        finally:
            holder.close()
            await conn.close()


class TestWhatTheFallbackMustNotSwallow:
    """Only an ``Exception`` that is not a damaged record is forgiven."""

    async def test_a_corrupt_record_from_the_read_propagates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The package rule for broad handlers: a damaged record is never turned into ``None``."""
        conn, store, _ = await seeded_store()

        async def damaged(*_args: object, **_kwargs: object) -> None:
            kind = "thought"
            raise CorruptRecordError(kind, "t-1", ("metadata_json",), ("ValueError",))

        monkeypatch.setattr(store, "_read_revision_token", damaged)
        try:
            with pytest.raises(CorruptRecordError):
                await run(store, _UPDATE)
        finally:
            await conn.close()

    async def test_a_base_exception_from_the_read_propagates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cancellation-style signal is not an ``Exception`` and is not caught."""
        conn, store, _ = await seeded_store()

        async def stop(*_args: object, **_kwargs: object) -> None:
            raise _Stop

        monkeypatch.setattr(store, "_read_revision_token", stop)
        try:
            with pytest.raises(_Stop):
                await run(store, _UPDATE)
        finally:
            await conn.close()

    async def test_an_ordinary_error_from_the_read_is_forgiven(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The counterpart: any other ``Exception`` leaves the success and a null revision."""
        conn, store, _ = await seeded_store()

        async def broken(*_args: object, **_kwargs: object) -> None:
            msg = "the lookup failed"
            raise RuntimeError(msg)

        monkeypatch.setattr(store, "_read_revision_token", broken)
        try:
            result = await run(store, _UPDATE)

            assert result.rows[0]["revision"] is None
            stored = await store.get_thought("t-1")
            assert stored is not None
            assert stored.essence == "committed"
        finally:
            await conn.close()

    async def test_the_private_read_builds_the_token_the_getters_build(self) -> None:
        """For each entity the private read equals the public getter's token; a miss is ``None``."""
        conn, store, _ = await seeded_store()
        try:
            for entity, entity_id in (("thought", "t-1"), ("edge", "e-1"), ("action", "a-1")):
                expected = await token_of(store, entity, entity_id)

                assert await store._read_revision_token(entity, entity_id) == expected
                assert await store._read_revision_token(entity, "missing") is None
        finally:
            await conn.close()
