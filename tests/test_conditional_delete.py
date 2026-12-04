"""A delete can be made conditional on the caller's token.

``delete_thought`` and ``delete_edge`` take a keyword-only ``expected_revision``.
With one, the delete removes the row only if it is still the version the token
names: the row and the stored restore epoch are read in one statement inside the
call's own transaction, an absent row, another epoch or another revision is
``StaleDataError``, and the ``DELETE`` itself repeats the revision and epoch in
its ``WHERE`` clause. Without one, both deletes are unconditional.

Every case here runs against each delete through a ``Target`` (see
``tests/_conditional_delete_support.py``). The cases that need a store's own
internals (the orphan sweep, the vector index, the in-repo callers) are in
``tests/test_conditional_delete_thought.py``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from engrava import InvalidRevisionTokenError, SqliteEngravaCore, StaleDataError
from engrava.domain.models._revision_token import decode_revision_token, encode_revision_token
from tests._conditional_delete_support import (
    TARGETS,
    Target,
    run_cli,
    statement_log,
)
from tests._token_support import connect as open_connection
from tests._token_support import forge_token, forget_the_revision_floor

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import aiosqlite

Stores = tuple[SqliteEngravaCore, "aiosqlite.Connection", "aiosqlite.Connection"]


@pytest.fixture
async def stores(tmp_path: Path) -> AsyncIterator[Stores]:
    """One journaling store on a file-backed WAL database, and a second connection to the file."""
    path = str(tmp_path / "delete.db")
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


class TestAFreshToken:
    """The token names the row as it is: the delete goes through, once."""

    async def test_the_row_and_its_children_go_and_the_journal_records_one_delete(
        self, target: Target
    ) -> None:
        token = await target.token()
        children_before = await target.children()
        bystanders_before = await target.bystanders()

        deleted = await target.delete(expected_revision=token)

        assert await target.row() is None
        assert await target.children() == dict.fromkeys(children_before, 0)
        assert await target.bystanders() == bystanders_before
        assert await target.journal_rows() == 1
        assert deleted is True

    async def test_the_journal_before_image_is_the_row_without_the_epoch_columns(
        self, target: Target, stores: Stores
    ) -> None:
        _, db, _ = stores
        before = await target.row()
        token = await target.token()

        await target.delete(expected_revision=token)

        cursor = await db.execute(
            "SELECT target_id, delta FROM journal_entry WHERE mutation_type = ?",
            (target.journal_type,),
        )
        entry = await cursor.fetchone()
        assert entry is not None
        delta = json.loads(entry["delta"])
        assert not [key for key in delta["before"] if key.startswith("_epoch")]
        assert delta["after"] is None
        assert entry["target_id"] == target.entity_id
        if target.name == "edge":
            assert delta["before"] == before

    async def test_an_explicit_none_is_the_same_as_leaving_the_keyword_out(
        self, target: Target
    ) -> None:
        assert await target.delete(expected_revision=None) is True
        assert await target.row() is None
        assert await target.delete(expected_revision=None) is False

    async def test_with_journaling_off_a_fresh_token_still_deletes(
        self, target: Target, stores: Stores
    ) -> None:
        _, db, _ = stores
        plain = type(target)(SqliteEngravaCore(db), db)
        token = await plain.token()

        deleted = await plain.delete(expected_revision=token)

        assert await plain.row() is None
        assert deleted is True


class TestAStaleToken:
    """A write between the read and the delete: refused, and nothing changes."""

    async def test_a_moved_row_is_refused_and_everything_is_as_it_was(self, target: Target) -> None:
        token = await target.token()
        await target.move()
        before = await target.state()

        with pytest.raises(StaleDataError) as caught:
            await target.delete(expected_revision=token)

        assert await target.state() == before
        assert caught.value.entity_type == target.stale_name
        assert caught.value.entity_id == target.entity_id
        assert caught.value.expected_version == decode_revision_token(token).revision

    async def test_a_row_deleted_since_the_read_is_stale_not_false(self, target: Target) -> None:
        token = await target.token()
        assert await target.delete() is True
        before = await target.state()

        with pytest.raises(StaleDataError) as caught:
            await target.delete(expected_revision=token)

        assert await target.state() == before
        assert caught.value.entity_type == target.stale_name
        assert caught.value.expected_version == decode_revision_token(token).revision

    async def test_with_journaling_off_the_conditional_read_still_runs_and_still_refuses(
        self, target: Target, stores: Stores
    ) -> None:
        _, db, _ = stores
        plain_store = SqliteEngravaCore(db)
        plain = type(target)(plain_store, db)
        token = await plain.token()
        await plain.move()
        before = await plain.state()
        statements = statement_log(plain_store)

        with pytest.raises(StaleDataError):
            await plain.delete(expected_revision=token)

        assert await plain.state() == before
        # The row and the epoch were read although nothing is journaled.
        assert [s for s in statements if "_metadata" in s and f"FROM {plain.table}" in s]


class TestARestoreInvalidatesTheToken:
    @pytest.mark.parametrize("clear", [False, True], ids=["epoch-alone", "floor-lifts-the-row"])
    async def test_a_token_from_before_a_restore_into_the_same_database_is_refused_after_it(
        self, target: Target, stores: Stores, tmp_path: Path, *, clear: bool
    ) -> None:
        _, db, _ = stores
        # Moved once first, so the row is at revision 1, above the 0 of the rows a merge restore
        # replaces in passing: the foreign-key cascade of such a replace deletes their children
        # and raises the floor to 0.
        await target.move()
        await db.commit()
        snapshot = str(tmp_path / "snapshot.jsonl")
        await run_cli(db, "snapshot", "-o", snapshot)
        token = await target.token()
        held_revision = decode_revision_token(token).revision
        assert held_revision == 1
        assert await target.delete() is True
        if clear:
            # The delete raised the revision floor to the held revision, and ``--clear`` raises
            # it again with its own deletes, so the restored row goes above the token's revision.
            await run_cli(db, "restore", "-i", snapshot, "--clear")
        else:
            # The target does not hold the row at restore time, so the snapshot restores it at
            # exactly the revision the token names, and the epoch alone has to refuse the token.
            # The delete raised the floor to that revision, so the floor is put back first. A
            # merge into the journalled target needs the flag, as the rows it still holds collide.
            await forget_the_revision_floor(db)
            await run_cli(db, "restore", "-i", snapshot, "--orphan-journal-entries")
        restored = await target.row()
        assert restored is not None
        if clear:
            assert restored["revision"] > held_revision
        else:
            assert restored["revision"] == held_revision
        before = await target.state()

        with pytest.raises(StaleDataError):
            await target.delete(expected_revision=token)

        assert await target.state() == before
        # Control: a token read after the restore deletes.
        assert await target.delete(expected_revision=await target.token()) is True


class TestTokenArgumentsAreCheckedBeforeAnythingIsRead:
    """An argument refusal opens no transaction and runs no statement at all."""

    async def test_a_token_for_another_row_of_the_same_type_at_the_same_revision(
        self, target: Target, stores: Stores
    ) -> None:
        _, db, _ = stores
        other = await target.other_token()
        token = await target.token()
        assert decode_revision_token(other).revision == decode_revision_token(token).revision
        before = await target.state()
        statements = statement_log(target.store)

        with pytest.raises(InvalidRevisionTokenError):
            await target.delete(expected_revision=other)

        assert statements == []
        assert not db.in_transaction
        assert await target.state() == before

    @pytest.mark.parametrize(
        "bad",
        [
            "not-a-token",
            "rv9.e30",
            forge_token({"e": 0, "t": "thought", "i": "x"}),
            forge_token({"e": True, "t": "thought", "i": "x", "r": 0}),
        ],
        ids=["no-prefix", "unknown-version", "missing-field", "bool-epoch"],
    )
    async def test_a_malformed_token_on_an_absent_id_is_refused_before_the_transaction_opens(
        self, target: Target, stores: Stores, bad: str
    ) -> None:
        _, db, _ = stores
        assert await target.delete() is True
        statements = statement_log(target.store)

        with pytest.raises(InvalidRevisionTokenError):
            await target.delete(expected_revision=bad)

        assert statements == []
        assert "BEGIN IMMEDIATE" not in statements
        assert not db.in_transaction

    async def test_a_token_for_another_entity_type_is_refused_before_anything_is_read(
        self, target: Target, stores: Stores
    ) -> None:
        _, db, _ = stores
        wrong_type = "edge" if target.name == "thought" else "thought"
        token = encode_revision_token(
            epoch=0, entity=wrong_type, entity_id=target.entity_id, revision=0
        )
        before = await target.state()
        statements = statement_log(target.store)

        with pytest.raises(InvalidRevisionTokenError):
            await target.delete(expected_revision=token)

        assert statements == []
        assert not db.in_transaction
        assert await target.state() == before


class TestTheOrderOfTheCall:
    """The connection is checked first, then the transaction opens, then the row is read."""

    async def test_the_usability_check_precedes_the_transaction_and_the_read(
        self, target: Target
    ) -> None:
        store = target.store
        token = await target.token()
        events: list[str] = []
        real_ensure = store._ensure_connection_usable
        real_execute = store._db.execute

        def ensure() -> None:
            events.append("ENSURE")
            real_ensure()

        async def spy(sql: str, parameters: object = None) -> object:
            events.append(sql)
            return await real_execute(sql, parameters)

        store._ensure_connection_usable = ensure  # type: ignore[method-assign]
        store._db.execute = spy  # type: ignore[method-assign,assignment]

        assert await target.delete(expected_revision=token) is True

        begin = events.index("BEGIN IMMEDIATE")
        read = next(i for i, event in enumerate(events) if "_metadata" in event)
        assert events.index("ENSURE") < begin < read, events
