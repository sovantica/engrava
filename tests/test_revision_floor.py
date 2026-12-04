"""A row deleted and created again under the same id cannot take a revision an old token holds.

A revision token names the restore epoch, the entity, the id and the revision. A new row starts
at revision 0, so before the revision floor a row that was deleted and created again could be
brought back to the revision an old token holds, and the old token was accepted although the row
held another history. A delete now raises a database-wide floor, in ``_metadata``, to the revision
it removed, and an insert at or below the floor is moved to one above it.

Every case runs on a file-backed store, through the same calls for a thought, an edge and an
action (see ``Subject``). The cases that make a rolled-back window, a plain SQL statement or the
``gc`` command delete or insert are in the classes that name them. What a restore does with the
floor is in ``tests/test_revision_floor_restore.py``; the triggers themselves are in
``tests/test_revision_floor_migration.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import (
    DefaultEngravaHooks,
    DeriveContext,
    DerivedRecord,
    DeriveGates,
    Priority,
    RevisionToken,
    SqliteEngravaCore,
    StaleDataError,
    ThoughtRecord,
    ThoughtType,
)
from engrava.cli.main import _gc_delete_children_of
from engrava.domain.models._revision_token import decode_revision_token
from tests._conditional_delete_support import run_cli
from tests._revision_floor_support import (
    SUBJECTS,
    ActionSubject,
    EdgeSubject,
    Subject,
    ThoughtSubject,
    floor_of,
)
from tests._token_support import connect, thought

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
    from pathlib import Path

    import aiosqlite

Stores = tuple[SqliteEngravaCore, "aiosqlite.Connection"]

pytestmark = pytest.mark.integration


@pytest.fixture
async def stores(tmp_path: Path) -> AsyncIterator[Stores]:
    """One journaling store on a file-backed WAL database, and its connection."""
    conn = await connect(str(tmp_path / "floor.db"), wal=True)
    await SqliteEngravaCore(conn).ensure_schema()
    await conn.commit()
    yield SqliteEngravaCore(conn, journal_enabled=True), conn
    await conn.close()


@pytest.fixture(params=SUBJECTS, ids=["thought", "edge", "action"])
async def subject(request: pytest.FixtureRequest, stores: Stores) -> Subject:
    store, db = stores
    seeded: Subject = request.param(store, db)
    await seeded.seed()
    return seeded


class TestTheProbesCase:
    """A token read before the delete is refused once the row is created again."""

    async def test_the_old_token_is_refused_however_many_writes_follow_the_create(
        self, subject: Subject
    ) -> None:
        token = await subject.reach(2)
        await subject.delete()
        assert await subject.row() is None
        await subject.create()
        # Nothing written yet, then one write, then two: on a store without the floor the row
        # is back at revision 0 and reaches the token's 2 on the third pass.
        for writes in range(3):
            assert await subject.revision() > 2, f"after {writes} writes"
            await subject.refuse(token)
            await subject.update()

    async def test_the_old_token_is_refused_after_two_updates_of_the_other_history(
        self, subject: Subject
    ) -> None:
        token = await subject.reach(2)
        await subject.delete()
        await subject.create()
        await subject.update()
        await subject.update()

        await subject.refuse(token)

    async def test_control_one_ordinary_update_after_the_read_makes_the_token_stale(
        self, subject: Subject
    ) -> None:
        token = await subject.reach(2)
        await subject.update()

        await subject.refuse(token)

    async def test_a_sibling_created_before_the_delete_keeps_revision_0_and_its_token(
        self, subject: Subject
    ) -> None:
        await subject.create_sibling()
        sibling_token = await subject.token(subject.sibling_id)
        await subject.reach(2)
        await subject.delete()
        await subject.create()
        await subject.update()
        await subject.update()

        assert await subject.revision(subject.sibling_id) == 0
        await subject.guarded(sibling_token, subject.sibling_id)
        assert await subject.revision(subject.sibling_id) == 1


class TestACascade:
    """A thought's edge and action go with it, and neither token survives the re-creation."""

    async def test_the_edge_and_action_tokens_are_refused_after_both_are_created_again(
        self, stores: Stores
    ) -> None:
        store, db = stores
        edges, actions = EdgeSubject(store, db), ActionSubject(store, db)
        await edges.seed()
        await actions.seed()
        # The edge is at 1 and the action at 3, so a floor that misses the action's delete is
        # below the action's revision and the action could be brought back to it.
        await edges.create()
        await actions.create()
        await edges.bring_to(1)
        await actions.bring_to(3)
        edge_token = await edges.token()
        action_token = await actions.token()

        await store.delete_thought("t-1")
        assert await edges.row() is None
        assert await actions.row() is None
        await edges.create()
        await actions.create()
        await edges.bring_to(1)
        await actions.bring_to(3)

        await edges.refuse(edge_token)
        await actions.refuse(action_token)
        assert await edges.revision() > 1
        assert await actions.revision() > 3


class TestTheBoundary:
    """The floor of a deleted row at revision 0 is 0, so the next row starts at 1."""

    async def test_a_row_deleted_at_revision_0_is_created_again_at_1_and_its_token_is_refused(
        self, subject: Subject, stores: Stores
    ) -> None:
        _, db = stores
        await subject.create()
        token = await subject.token()
        assert await subject.revision() == 0

        await subject.delete()
        assert await floor_of(db) == "0"
        await subject.create()

        assert await subject.revision() == 1
        await subject.refuse(token)


class TestBeforeTheFirstDelete:
    """A store that has never deleted a row behaves as it did: rows start at 0."""

    async def test_control_rows_start_at_revision_0_and_count_one_per_write(
        self, subject: Subject
    ) -> None:
        await subject.create()
        await subject.create_sibling()

        assert await subject.revision() == 0
        assert await subject.revision(subject.sibling_id) == 0
        await subject.update()
        await subject.update()
        assert await subject.revision() == 2

    async def test_the_floor_is_seeded_at_minus_one_and_stays_there_without_a_delete(
        self, subject: Subject, stores: Stores
    ) -> None:
        _, db = stores
        assert await floor_of(db) == "-1"

        await subject.create()
        await subject.update()

        assert await floor_of(db) == "-1"


class TestTheFloorNeverDecreases:
    async def test_deleting_the_revisions_5_and_then_2_leaves_the_floor_at_5(
        self, subject: Subject, stores: Stores
    ) -> None:
        """Run on each table: the lower revision is deleted after the higher one set the floor."""
        _, db = stores
        await subject.create()
        await subject.create_sibling()
        await subject.bring_to(5)
        await subject.bring_to(2, subject.sibling_id)

        await subject.delete()
        assert await floor_of(db) == "5"
        await subject.delete(subject.sibling_id)

        assert await subject.row(subject.sibling_id) is None
        assert await floor_of(db) == "5"

    async def test_it_is_one_floor_for_the_three_tables(self, stores: Stores) -> None:
        store, db = stores
        edges, actions = EdgeSubject(store, db), ActionSubject(store, db)
        await edges.seed()
        await edges.create()
        await actions.create()
        await actions.bring_to(5)
        await edges.bring_to(2)

        await store.delete_thought("t-1")

        assert await floor_of(db) == "5"
        await store.delete_thought("t-2")
        assert await floor_of(db) == "5"


async def _through_the_store(subject: Subject) -> None:
    """The store's own delete: ``delete_thought``, ``delete_edge``, an action with its thought."""
    await subject.delete()


async def _through_the_thoughts_delete(subject: Subject) -> None:
    """``delete_thought`` on the thought an edge hangs on.

    The thought is deleted first, and with foreign keys on the cascade removes the edge, so the
    explicit edge delete that follows it finds nothing. The next path is the one it removes.
    """
    await subject.store.delete_thought("t-1")


async def _through_the_explicit_child_deletes_of_delete_thought(subject: Subject) -> None:
    """``delete_thought`` with foreign keys off, where its explicit child deletes remove the child.

    There is no cascade to remove the edge or the action when the thought goes, so the deletes
    ``delete_thought`` runs for its children are the ones that do.
    """
    await subject.db.execute("PRAGMA foreign_keys = OFF")
    try:
        await subject.store.delete_thought("t-1")
    finally:
        await subject.db.execute("PRAGMA foreign_keys = ON")


async def _through_gc(subject: Subject) -> None:
    """``engrava gc``: the archived thought, then the edges and actions it owned."""
    await subject.db.execute(
        "UPDATE thought SET lifecycle_status = 'ARCHIVED' WHERE thought_id = 't-1'"
    )
    await subject.db.commit()
    await run_cli(subject.db, "gc")


async def _through_the_child_deletes_of_gc(subject: Subject) -> None:
    """The explicit child deletes of ``gc``, which find work only when the cascade did not run.

    The command's own connection enforces foreign keys, so there the cascade has already removed
    the children and these statements delete nothing. With enforcement off they are what removes
    them, and that is the case run here.
    """
    await subject.db.execute("PRAGMA foreign_keys = OFF")
    await subject.db.execute("DELETE FROM thought WHERE thought_id = 't-1'")
    await subject.db.commit()
    assert await subject.row() is not None, "the thought is gone and the child is an orphan"
    await _gc_delete_children_of(subject.db, ["t-1"])
    await subject.db.commit()
    await subject.db.execute("PRAGMA foreign_keys = ON")


async def _through_a_plain_delete(subject: Subject) -> None:
    """A plain SQL ``DELETE`` of the row, which no code of the store ran."""
    await subject.db.execute(
        f"DELETE FROM {subject.table} WHERE {subject.key} = ?",  # noqa: S608 -- fixed names
        (subject.row_id,),
    )
    await subject.db.commit()


async def _through_the_foreign_key_cascade(subject: Subject) -> None:
    """A plain SQL ``DELETE`` of the thought, with foreign keys on, which cascades to the child."""
    await subject.db.execute("DELETE FROM thought WHERE thought_id = 't-1'")
    await subject.db.commit()


async def _through_the_orphan_purge(subject: Subject) -> None:
    """The migrator's clean-up of rows whose thought is gone, as it deletes them."""
    await subject.db.execute("PRAGMA foreign_keys = OFF")
    await subject.db.execute("DELETE FROM thought WHERE thought_id = 't-1'")
    await subject.db.commit()
    assert await subject.row() is not None, "the thought is gone and the child is an orphan"
    await subject.store._migrator._purge_orphan_children()
    await subject.db.commit()
    await subject.db.execute("PRAGMA foreign_keys = ON")


#: Every way ``src/`` deletes a row of the three tables, for each entity that has it:
#:
#: * the store's own deletes: ``delete_thought`` (the cascade removes its edges and actions),
#:   ``delete_edge``, and, with foreign keys off, the explicit deletes of ``delete_thought`` for the
#:   edges and actions that go with a thought;
#: * ``engrava gc``: the thought, the foreign-key cascade, and its own explicit child deletes;
#: * statements no code of the store runs: a plain ``DELETE`` of the row, and of its thought;
#: * the migrator's orphan purge, its only delete of a core row. In the ladder it runs at 11 -> 12,
#:   before these triggers exist and before any token does, so no upgrade reaches it with a token
#:   held; it is run here as a method.
PATHS = {
    ThoughtSubject: [
        _through_the_store,
        _through_gc,
        _through_a_plain_delete,
    ],
    EdgeSubject: [
        _through_the_store,
        _through_the_thoughts_delete,
        _through_the_explicit_child_deletes_of_delete_thought,
        _through_gc,
        _through_the_child_deletes_of_gc,
        _through_a_plain_delete,
        _through_the_foreign_key_cascade,
        _through_the_orphan_purge,
    ],
    ActionSubject: [
        _through_the_store,
        _through_the_explicit_child_deletes_of_delete_thought,
        _through_gc,
        _through_the_child_deletes_of_gc,
        _through_a_plain_delete,
        _through_the_foreign_key_cascade,
        _through_the_orphan_purge,
    ],
}
CASES = [
    pytest.param(kind, path, id=f"{kind.table}-{path.__name__.removeprefix('_through_')}")
    for kind, paths in PATHS.items()
    for path in paths
]


class TestEveryDeletePath:
    @pytest.mark.parametrize(("kind", "path"), CASES)
    async def test_the_old_token_is_refused_after_the_row_goes_by_this_path(
        self, stores: Stores, kind: type[Subject], path: Callable[[Subject], Awaitable[None]]
    ) -> None:
        store, db = stores
        subject = kind(store, db)
        await subject.seed()
        token = await subject.reach(3)

        await path(subject)
        assert await subject.row() is None
        await subject.create()
        await subject.bring_to(3)

        await subject.refuse(token)
        assert await subject.revision() > 3


class Splitter(DefaultEngravaHooks):
    """Derive one child per sentence of the source; a child's id is a ``uuid5`` of its content."""

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        return [
            DerivedRecord(
                content=part.strip(), thought_type=ThoughtType.OBSERVATION, priority=Priority.P3
            )
            for part in thought.content.split(".")
            if part.strip()
        ]


class TestEveryInsertPath:
    """The inserts that are not a plain ``create_thought``: derived children and the upsert."""

    async def test_a_derived_child_that_is_deleted_and_derived_again_refuses_the_old_token(
        self, tmp_path: Path
    ) -> None:
        conn = await connect(str(tmp_path / "derived.db"), wal=True)
        try:
            await SqliteEngravaCore(conn).ensure_schema()
            await conn.commit()
            store = SqliteEngravaCore(
                conn, Splitter(), journal_enabled=True, derive_gates=DeriveGates(enabled=True)
            )
            await store.create_thought(thought("src-1", content="Anna lives in Gdansk."))
            cursor = await conn.execute(
                "SELECT thought_id FROM thought WHERE thought_id != 'src-1'"
            )
            (child_id,) = [row[0] for row in await cursor.fetchall()]
            for index in range(2):
                await store.update_thought(child_id, essence=f"read {index}")
            versioned = await store.get_thought_versioned(child_id)
            assert versioned is not None
            token = versioned.token

            await store.delete_thought(child_id)
            await store.create_thought(thought("src-2", content="Anna lives in Gdansk."))

            derived_again = await store.get_thought_versioned(child_id)
            assert derived_again is not None, "the same content derives the same id"
            assert decode_revision_token(derived_again.token).revision > 2
            with pytest.raises(StaleDataError):
                await store.update_thought(child_id, expected_revision=token, essence="late")
        finally:
            await conn.close()

    async def test_the_insert_branch_of_an_upsert_by_hash_starts_above_the_deleted_row(
        self, stores: Stores
    ) -> None:
        store, db = stores
        subject = ThoughtSubject(store, db)
        await store.upsert_by_hash(thought("t-1", content="hashed content"))
        await store.upsert_by_hash(thought("t-1", content="hashed content", essence="second"))
        await store.upsert_by_hash(thought("t-1", content="hashed content", essence="third"))
        assert await subject.revision() == 2
        token = await subject.token()

        await store.delete_thought("t-1")
        await store.upsert_by_hash(thought("t-1", content="hashed content"))
        await store.upsert_by_hash(thought("t-1", content="hashed content", essence="second"))
        await store.upsert_by_hash(thought("t-1", content="hashed content", essence="third"))

        assert await subject.revision() > 2
        await subject.refuse(token)


_INSERTS = {
    "thought": (
        "INSERT INTO thought (thought_id, thought_type, essence, content, priority, revision) "
        "VALUES (?, 'OBSERVATION', 'e', 'c', 'P3', ?)"
    ),
    # An edge type of its own per row, so that no two edges collide on the endpoints and the type.
    "edge": (
        "INSERT INTO edge (edge_id, edge_type, from_thought_id, to_thought_id, revision) "
        "VALUES (?, ?, 'p-1', 'p-2', ?)"
    ),
    "action": (
        "INSERT INTO action (action_id, source_thought_id, action_type, intent, revision) "
        "VALUES (?, 'p-1', 'probe', 'probe', ?)"
    ),
}


def _insert_values(table: str, row_id: str, revision: int) -> tuple[object, ...]:
    return (row_id, row_id, revision) if table == "edge" else (row_id, revision)


class TestAnInsertAboveTheFloor:
    """An insert at or below the floor goes to one above it; one above it keeps its revision."""

    @pytest.mark.parametrize("table", ["thought", "edge", "action"])
    async def test_a_plain_insert_keeps_a_revision_above_the_floor_and_lifts_the_rest(
        self, stores: Stores, table: str
    ) -> None:
        store, db = stores
        for parent in ("p-1", "p-2"):
            await db.execute(_INSERTS["thought"], _insert_values("thought", parent, 10))
        await store.create_thought(thought("gone"))
        for index in range(3):
            await store.update_thought("gone", content=f"older {index}")
        await store.delete_thought("gone")
        assert await floor_of(db) == "3"

        for row_id, inserted, stored in [
            ("above", 4, 4),
            ("far-above", 10, 10),
            ("at-the-floor", 3, 4),
            ("below", 1, 4),
            ("zero", 0, 4),
        ]:
            await db.execute(_INSERTS[table], _insert_values(table, row_id, inserted))
            cursor = await db.execute(
                f"SELECT revision FROM {table} WHERE {table}_id = ?",  # noqa: S608 -- fixed names
                (row_id,),
            )
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == stored, row_id
        await db.commit()
        assert await floor_of(db) == "3"


class _WindowFailedError(Exception):
    """Raised inside a ``suspend_auto_commit`` window to roll it back."""


async def _read_a_token_in_a_window_that_fails(
    subject: ThoughtSubject, tokens: list[RevisionToken]
) -> None:
    async with subject.store.suspend_auto_commit():
        await subject.create()
        await subject.update()
        await subject.update()
        tokens.append(await subject.token())
        raise _WindowFailedError


class TestOutsideTheFloor:
    """What the floor does not cover, and the docs say so."""

    async def test_documented_limit_a_token_read_in_a_window_that_rolls_back_is_not_protected(
        self, stores: Stores
    ) -> None:
        store, db = stores
        subject = ThoughtSubject(store, db)
        tokens: list[RevisionToken] = []

        with pytest.raises(_WindowFailedError):
            await _read_a_token_in_a_window_that_fails(subject, tokens)
        assert await subject.row() is None, "the window rolled the row back"
        (token,) = tokens

        await subject.create()
        await subject.update()
        await subject.update()

        # The row the token names never existed, so no delete raised the floor above it, and the
        # row now at the same revision takes the token. A fix for this case turns the line below
        # red on purpose; the docs name the limit.
        await store.update_thought("t-1", expected_revision=token, content="written with it")
        assert await subject.revision() == 3
