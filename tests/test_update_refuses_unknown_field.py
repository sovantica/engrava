"""``update_thought`` and ``update_edge`` refuse a field name the record does not have.

``update_thought(id, prioritty="P1")`` used to succeed: the typo changed nothing the
caller asked for, moved ``updated_at`` and looked like a successful edit (an edge
dropped the name without a trace). A name in ``changes`` that is not a field of the
record the store read now raises a plain ``ValueError`` naming the record type and
every unknown name, and nothing is written or journaled.

The accepted names are the fields of the record's own type (the record the store just
read), so a store subclass whose ``_row_to_thought`` returns a record subclass keeps the
extra fields of that subclass. The check opens the validation step of the documented
order of refusals: an engine-owned name, a malformed token, an absent row, a stale token
and an unrepaired damaged record all win over it, and it wins over everything the call
validates on its own.

Every case goes through a public entry point. State is read back with raw SQL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from engrava import (
    CorruptRecordError,
    EdgeNotFoundError,
    EdgeRecord,
    EngineOwnedFieldError,
    InvalidRevisionTokenError,
    InvalidTransitionError,
    LifecycleStatus,
    Priority,
    ProvenanceContext,
    SqliteEngravaCore,
    StaleDataError,
    ThoughtNotFoundError,
    ThoughtRecord,
)
from tests._corrupt_record_support import (
    EDGE_DAMAGES,
    THOUGHT_DAMAGES,
    Damage,
    build_disk_store,
    damage_edge,
    damage_thought,
    edge,
    indexed_expressions_evaluate,
    malform_provenance,
    new_store,
    open_connection,
    raw_cells,
    thought,
)
from tests._corrupt_record_writes_support import StatementSpy, record_writes, world

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    import aiosqlite

#: A value no assertion about a message may find in it.
MARKER = "VALUE-MARKER-7c2e9d"

_ENGINE_OWNED = {"confirmation_count", "access_count", "last_accessed_at", "action_outcome_score"}


# ---------------------------------------------------------------------------
# Fixtures + helpers
# ---------------------------------------------------------------------------


async def _update_thought(
    store: SqliteEngravaCore, entity_id: str, **changes: object
) -> ThoughtRecord:
    return await store.update_thought(entity_id, **changes)


async def _update_edge(store: SqliteEngravaCore, entity_id: str, **changes: object) -> EdgeRecord:
    return await store.update_edge(entity_id, **changes)


@dataclass(frozen=True)
class Target:
    """One of the two methods, with what a test needs to drive and read it."""

    kind: str  # the table, and the prefix of its id column
    record: str  # the record type's name, as the message carries it
    entity_id: str
    typo: str  # a plausible misspelling of a real field
    real_change: dict[str, object]  # a valid change of a real field
    absent_error: type[Exception]
    update: Callable[..., Awaitable[object]]


THOUGHT = Target(
    "thought",
    "ThoughtRecord",
    "t-1",
    "prioritty",
    {"priority": Priority.P1},
    ThoughtNotFoundError,
    _update_thought,
)
EDGE = Target(
    "edge", "EdgeRecord", "e-1", "wieght", {"weight": 0.9}, EdgeNotFoundError, _update_edge
)


@pytest.fixture(params=[THOUGHT, EDGE], ids=["thought", "edge"])
def target(request: pytest.FixtureRequest) -> Target:
    """The method under test: ``update_thought`` or ``update_edge``."""
    return request.param  # type: ignore[no-any-return]


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


async def _populate(store: SqliteEngravaCore) -> SqliteEngravaCore:
    await store.create_thought(thought("t-1", provenance=ProvenanceContext(actor_id="actor")))
    await store.create_thought(thought("t-2"))
    await store.create_edge(edge("e-1", "t-1", "t-2"))
    return store


@pytest.fixture
async def store(conn: aiosqlite.Connection) -> SqliteEngravaCore:
    """A journaling store holding ``t-1``, ``t-2`` and the edge ``e-1`` between them."""
    return await _populate(await new_store(conn, journaling=True))


async def _picture(
    conn: aiosqlite.Connection, target: Target
) -> tuple[object, tuple[object, ...], int, bool]:
    """Everything a refused call must leave as it was."""
    return (
        await world(conn),
        await raw_cells(conn, target.kind, target.entity_id),
        conn.total_changes,
        conn.in_transaction,
    )


# ---------------------------------------------------------------------------
# 1. The refusal
# ---------------------------------------------------------------------------


class TestTheRefusal:
    """A name that is not a field of the record raises, naming the record and the name."""

    async def test_one_unknown_name_raises_a_plain_value_error(
        self, store: SqliteEngravaCore, target: Target
    ) -> None:
        with pytest.raises(ValueError) as info:
            await target.update(store, target.entity_id, **{target.typo: "P1"})

        assert type(info.value) is ValueError
        assert str(info.value) == f"{target.record} has no field named '{target.typo}'"

    async def test_two_unknown_names_appear_sorted(
        self, store: SqliteEngravaCore, target: Target
    ) -> None:
        with pytest.raises(ValueError) as info:
            await target.update(store, target.entity_id, zz_second=1, aa_first=2)

        assert type(info.value) is ValueError
        assert str(info.value) == f"{target.record} has no fields named 'aa_first', 'zz_second'"

    async def test_a_value_is_never_in_the_message(
        self, store: SqliteEngravaCore, target: Target
    ) -> None:
        with pytest.raises(ValueError) as info:
            await target.update(store, target.entity_id, **{target.typo: MARKER})

        assert MARKER not in str(info.value)
        assert MARKER not in repr(info.value)
        assert target.typo in str(info.value)

    async def test_nothing_is_written_read_back_or_journaled(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, target: Target
    ) -> None:
        """The whole row, ``updated_at`` and ``revision`` included, the journal and the counter."""
        before = await _picture(conn, target)
        spy = StatementSpy(conn)

        with spy.watch() as statements, pytest.raises(ValueError):
            await target.update(store, target.entity_id, **{target.typo: "x"})

        assert record_writes(statements) == []
        assert await _picture(conn, target) == before

    async def test_a_known_name_beside_the_unknown_one_is_not_applied(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, target: Target
    ) -> None:
        before = await _picture(conn, target)

        with pytest.raises(ValueError) as info:
            await target.update(store, target.entity_id, **target.real_change, **{target.typo: "x"})

        assert str(info.value) == f"{target.record} has no field named '{target.typo}'"
        assert await _picture(conn, target) == before

    async def test_the_known_name_alone_is_applied(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, target: Target
    ) -> None:
        """Control: the same real change without the typo lands and moves the row."""
        before = await raw_cells(conn, target.kind, target.entity_id)

        await target.update(store, target.entity_id, **target.real_change)

        assert await raw_cells(conn, target.kind, target.entity_id) != before


# ---------------------------------------------------------------------------
# 2. Transactions
# ---------------------------------------------------------------------------


@pytest.fixture
async def file_store(
    tmp_path: Path,
) -> AsyncIterator[tuple[SqliteEngravaCore, aiosqlite.Connection]]:
    """A journaling store on a database file, and a second connection that only reads."""
    path = tmp_path / "unknown-field.db"
    writer = await open_connection(path)
    await writer.execute("PRAGMA journal_mode = WAL")
    store = await _populate(await new_store(writer, journaling=True))
    await writer.commit()
    reader = await open_connection(path)
    yield store, reader
    await reader.close()
    await writer.close()


async def _committed_thought_ids(reader: aiosqlite.Connection) -> set[str]:
    cursor = await reader.execute("SELECT thought_id FROM thought")
    return {row[0] for row in await cursor.fetchall()}


class TestTransactions:
    """The refusal opens no transaction and closes none that the caller opened."""

    async def test_outside_a_window_no_transaction_is_left_open(
        self, file_store: tuple[SqliteEngravaCore, aiosqlite.Connection], target: Target
    ) -> None:
        store, _ = file_store
        assert not store._db.in_transaction

        with pytest.raises(ValueError):
            await target.update(store, target.entity_id, **{target.typo: "x"})

        assert not store._db.in_transaction

    async def test_inside_a_window_the_pending_write_survives_the_caught_refusal(
        self, file_store: tuple[SqliteEngravaCore, aiosqlite.Connection], target: Target
    ) -> None:
        store, reader = file_store

        async with store.suspend_auto_commit():
            await store.create_thought(thought("t-pending"))
            with pytest.raises(ValueError):
                await target.update(store, target.entity_id, **{target.typo: "x"})

            assert store._db.in_transaction
            assert "t-pending" not in await _committed_thought_ids(reader)

        assert "t-pending" in await _committed_thought_ids(reader)
        assert not store._db.in_transaction

    async def test_inside_an_empty_window_nothing_is_left_open(
        self, file_store: tuple[SqliteEngravaCore, aiosqlite.Connection], target: Target
    ) -> None:
        store, _ = file_store

        async with store.suspend_auto_commit():
            with pytest.raises(ValueError):
                await target.update(store, target.entity_id, **{target.typo: "x"})

            assert not store._db.in_transaction

        assert not store._db.in_transaction


# ---------------------------------------------------------------------------
# 3. Order: the documented one
# ---------------------------------------------------------------------------

_THOUGHT_DAMAGE = {d.name: d for d in THOUGHT_DAMAGES}


def _unknown_message(target: Target) -> str:
    return f"{target.record} has no field named '{target.typo}'"


def _versioned_read(store: SqliteEngravaCore, target: Target) -> Awaitable[object]:
    read = store.get_thought_versioned if target.kind == "thought" else store.get_edge_versioned
    return read(target.entity_id)


class TestEarlierRefusalsWin:
    """Each pair also names an unknown field: the refusal above it in the order is the one heard."""

    async def test_an_engine_owned_name(self, store: SqliteEngravaCore, target: Target) -> None:
        with pytest.raises(EngineOwnedFieldError):
            await target.update(store, target.entity_id, confirmation_count=1, **{target.typo: "x"})

    async def test_a_malformed_token(self, store: SqliteEngravaCore, target: Target) -> None:
        with pytest.raises(InvalidRevisionTokenError):
            await target.update(
                store, target.entity_id, expected_revision="not-a-token", **{target.typo: "x"}
            )

    async def test_an_absent_row(self, store: SqliteEngravaCore, target: Target) -> None:
        with pytest.raises(target.absent_error):
            await target.update(store, "missing", **{target.typo: "x"})

    async def test_a_stale_token(self, store: SqliteEngravaCore, target: Target) -> None:
        versioned = await _versioned_read(store, target)
        await target.update(store, target.entity_id, **target.real_change)

        with pytest.raises(StaleDataError):
            await target.update(
                store,
                target.entity_id,
                expected_revision=versioned.token,  # type: ignore[attr-defined]
                **{target.typo: "x"},
            )

    async def test_a_damaged_row_without_a_repair(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, target: Target
    ) -> None:
        if target.kind == "thought":
            await damage_thought(conn, "t-1", _THOUGHT_DAMAGE["nul-after-object"])
        else:
            await damage_edge(conn, "e-1", EDGE_DAMAGES[0])

        with pytest.raises(CorruptRecordError) as info:
            await target.update(store, target.entity_id, **target.real_change, **{target.typo: "x"})

        assert info.value.repair_blocked is False

    async def test_a_repair_that_leaves_a_damaged_column_alone(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """Both thought columns are damaged and the call replaces only one of them."""
        await damage_thought(conn, "t-1", _THOUGHT_DAMAGE["both-columns"])

        with pytest.raises(CorruptRecordError):
            await store.update_thought("t-1", metadata={}, prioritty="P1")


class TestTheUnknownNameWinsOverTheRest:
    """The check opens the validation step: it is heard ahead of everything the call validates."""

    @staticmethod
    def _repair_of(damage: Damage) -> dict[str, object]:
        """The keywords that replace every damaged column of ``damage``."""
        repair: dict[str, object] = {}
        if "metadata_json" in damage.columns:
            repair["metadata"] = {}
        if "provenance" in damage.columns:
            repair["provenance"] = None
        return repair

    @pytest.mark.parametrize(
        "damage",
        [
            _THOUGHT_DAMAGE["nul-after-object"],
            _THOUGHT_DAMAGE["invalid-utf8-provenance-text"],
            _THOUGHT_DAMAGE["both-columns"],
        ],
        ids=repr,
    )
    async def test_a_complete_repair_of_a_thought_is_refused_and_the_row_stays_damaged(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await damage_thought(conn, "t-1", damage)
        before = await _picture(conn, THOUGHT)

        with pytest.raises(ValueError) as info:
            await store.update_thought("t-1", **self._repair_of(damage), prioritty="P1")

        assert type(info.value) is ValueError
        assert str(info.value) == _unknown_message(THOUGHT)
        assert await _picture(conn, THOUGHT) == before
        with pytest.raises(CorruptRecordError):
            await store.get_thought("t-1")

    @pytest.mark.parametrize("damage", EDGE_DAMAGES, ids=repr)
    async def test_a_complete_repair_of_an_edge_is_refused_and_the_row_stays_damaged(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await damage_edge(conn, "e-1", damage)
        before = await _picture(conn, EDGE)

        with pytest.raises(ValueError) as info:
            await store.update_edge("e-1", metadata={}, wieght=0.9)

        assert type(info.value) is ValueError
        assert str(info.value) == _unknown_message(EDGE)
        assert await _picture(conn, EDGE) == before
        with pytest.raises(CorruptRecordError):
            await store.get_edges("t-1")

    @pytest.mark.parametrize(
        "repair",
        [{"provenance": None}, {"metadata": {}, "provenance": None}],
        ids=["provenance-only", "both-columns"],
    )
    async def test_a_provenance_repair_sqlite_would_block_is_refused_as_an_unknown_name(
        self, tmp_path: Path, repair: dict[str, object]
    ) -> None:
        """Not the blocking ``CorruptRecordError``, which is raised later, in the savepoint."""
        path = tmp_path / "blocked.db"
        await build_disk_store(
            path, {"healthy": "GOOD-SESSION-0001", "bad": "BAD-SESSION-0001"}, journaling=True
        )
        malform_provenance(path, "BAD-SESSION-0001")
        assert not indexed_expressions_evaluate(path, "bad")
        connection = await open_connection(path)
        try:
            blocked_store = await new_store(connection, journaling=True)
            with pytest.raises(CorruptRecordError) as blocked:
                await blocked_store.update_thought("bad", **repair)
            assert blocked.value.repair_blocked is True
            before = await world(connection), connection.total_changes

            with pytest.raises(ValueError) as info:
                await blocked_store.update_thought("bad", **repair, prioritty="P1")

            assert type(info.value) is ValueError
            assert str(info.value) == "ThoughtRecord has no field named 'prioritty'"
            assert (await world(connection), connection.total_changes) == before
            assert not connection.in_transaction
        finally:
            await connection.close()

    @pytest.mark.parametrize(
        "invalid",
        [
            pytest.param({"created_at": "2001-01-01T00:00:00+00:00"}, id="created_at"),
            pytest.param({"lifecycle_status": LifecycleStatus.CREATED}, id="lifecycle"),
            pytest.param({"confidence": 7}, id="confidence"),
        ],
    )
    async def test_a_thought_with_other_invalid_input(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, invalid: dict[str, object]
    ) -> None:
        """Without the unknown name each of these raises its own error; with it, only the name."""
        with pytest.raises(Exception) as own:
            await store.update_thought("t-1", **invalid)
        assert not str(own.value).startswith("ThoughtRecord has no field")
        before = await _picture(conn, THOUGHT)

        with pytest.raises(ValueError) as info:
            await store.update_thought("t-1", **invalid, prioritty="P1")

        assert type(info.value) is ValueError
        assert str(info.value) == _unknown_message(THOUGHT)
        assert await _picture(conn, THOUGHT) == before

    @pytest.mark.parametrize(
        "invalid",
        [
            pytest.param({"weight": 2}, id="weight"),
            pytest.param({"to_thought_id": "t-1"}, id="self-edge"),
        ],
    )
    async def test_an_edge_with_other_invalid_input(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, invalid: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError) as own:
            await store.update_edge("e-1", **invalid)
        assert not str(own.value).startswith("EdgeRecord has no field")
        before = await _picture(conn, EDGE)

        with pytest.raises(ValueError) as info:
            await store.update_edge("e-1", **invalid, wieght=0.9)

        assert type(info.value) is ValueError
        assert str(info.value) == _unknown_message(EDGE)
        assert await _picture(conn, EDGE) == before


# ---------------------------------------------------------------------------
# 4. Nothing else is refused
# ---------------------------------------------------------------------------

#: What naming a field with its current value already did before the check existed. Every other
#: field is accepted. ``thought_id`` and ``edge_id`` cannot be named at all: the keyword meets the
#: positional parameter of the same name.
_ALREADY_RAISES: dict[str, type[Exception]] = {
    "thought.lifecycle_status": InvalidTransitionError,
    "thought.thought_id": TypeError,
    "edge.edge_id": TypeError,
}

_THOUGHT_FIELDS = [
    f"thought.{name}" for name in sorted(ThoughtRecord.model_fields) if name not in _ENGINE_OWNED
]
_EDGE_FIELDS = [
    f"edge.{name}" for name in sorted(EdgeRecord.model_fields) if name not in _ENGINE_OWNED
]


class TestNothingElseIsRefused:
    """Every field of the record stays accepted as a name; its value is judged as before."""

    @pytest.mark.parametrize("qualified", _THOUGHT_FIELDS + _EDGE_FIELDS)
    async def test_a_field_named_with_its_current_value(
        self, store: SqliteEngravaCore, qualified: str
    ) -> None:
        kind, name = qualified.split(".")

        async def call() -> object:
            if kind == "thought":
                current = await store.get_thought("t-1")
                assert current is not None
                return await store.update_thought("t-1", **{name: getattr(current, name)})
            versioned = await store.get_edge_versioned("e-1")
            assert versioned is not None
            return await store.update_edge("e-1", **{name: getattr(versioned.record, name)})

        expected = _ALREADY_RAISES.get(qualified)
        if expected is None:
            await call()
        else:
            with pytest.raises(expected) as info:
                await call()
            assert "has no field" not in str(info.value)

    async def test_the_field_lists_are_the_whole_models(self) -> None:
        """A field added to a record later is covered by the parametrization above."""
        assert len(_THOUGHT_FIELDS) == len(ThoughtRecord.model_fields) - len(_ENGINE_OWNED)
        assert len(_EDGE_FIELDS) == len(EdgeRecord.model_fields)

    async def test_an_edge_update_with_no_arguments_behaves_as_before(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """No column changes; with journaling on, the before == after entry is still appended."""
        before_row = await raw_cells(conn, "edge", "e-1")
        journal_before = (await world(conn))["journal_entry"]
        stored = (await store.get_edge_versioned("e-1")).record  # type: ignore[union-attr]

        returned = await store.update_edge("e-1")

        assert returned == stored
        assert await raw_cells(conn, "edge", "e-1") == before_row
        assert len((await world(conn))["journal_entry"]) == len(journal_before) + 1


# ---------------------------------------------------------------------------
# 5. A record subclass
# ---------------------------------------------------------------------------


class _LayeredThought(ThoughtRecord):
    """A record subclass with one extra field, as a store subclass's own model."""

    memory_layer: str = "working"


class _LayeredStore(SqliteEngravaCore):
    """A store subclass whose ``_row_to_thought`` returns the record subclass."""

    def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
        return _LayeredThought.model_validate(super()._row_to_thought(row).model_dump())


class TestARecordSubclass:
    """The accepted names are those of the record the store read, not a fixed list."""

    @pytest.fixture
    async def layered(self, conn: aiosqlite.Connection) -> SqliteEngravaCore:
        return await _populate(await new_store(conn, journaling=True))

    @pytest.fixture
    async def layered_store(self, conn: aiosqlite.Connection) -> _LayeredStore:
        boot = await new_store(conn, journaling=True)
        await _populate(boot)
        return _LayeredStore(conn, journal_enabled=True)

    async def test_the_extra_field_is_accepted_as_a_name(
        self, layered_store: _LayeredStore
    ) -> None:
        returned = await layered_store.update_thought("t-1", memory_layer="semantic")

        assert isinstance(returned, _LayeredThought)

    async def test_the_extra_field_and_a_core_field_together(
        self, layered_store: _LayeredStore, conn: aiosqlite.Connection
    ) -> None:
        await layered_store.update_thought("t-1", memory_layer="semantic", priority=Priority.P1)

        cells = await (
            await conn.execute("SELECT priority FROM thought WHERE thought_id = 't-1'")
        ).fetchone()
        assert cells is not None
        assert cells[0] == "P1"

    async def test_an_unknown_name_is_still_refused_naming_the_subclass(
        self, layered_store: _LayeredStore, conn: aiosqlite.Connection
    ) -> None:
        before = await _picture(conn, THOUGHT)

        with pytest.raises(ValueError) as info:
            await layered_store.update_thought("t-1", memory_layer="semantic", prioritty="P1")

        assert type(info.value) is ValueError
        assert str(info.value) == "_LayeredThought has no field named 'prioritty'"
        assert await _picture(conn, THOUGHT) == before

    async def test_the_extra_field_is_unknown_to_a_store_without_the_subclass(
        self, layered: SqliteEngravaCore
    ) -> None:
        """Control: the same name is refused where the record is the core one."""
        with pytest.raises(ValueError) as info:
            await layered.update_thought("t-1", memory_layer="semantic")

        assert str(info.value) == "ThoughtRecord has no field named 'memory_layer'"
