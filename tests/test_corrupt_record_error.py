"""``CorruptRecordError`` and the one classification of an undecodable stored payload.

A thought or edge whose ``metadata_json`` or ``provenance`` SQLite accepts but no record
can hold is *damaged*. This module pins the error (its fields, its fixed message, its
pickling, its export), the classification that decides what is damaged (the check the
by-hash lookup already made, now with one cause per column), and the two row mappers that
raise the error with neither the stored text nor the original exception attached.
"""

from __future__ import annotations

import copy
import pickle
import traceback
from typing import TYPE_CHECKING

import pytest

import engrava
from engrava import CorruptRecordError, EngravaError, SqliteEngravaCore
from engrava.infrastructure.sqlite import engrava_core
from engrava.infrastructure.sqlite.engrava_core import (
    _EDGE_METADATA_ADAPTER,
    _THOUGHT_METADATA_ADAPTER,
    _read_stored_payloads,
    _row_to_edge,
    _validate_stored_payloads,
)
from tests._corrupt_record_support import (
    EDGE_DAMAGES,
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    Raw,
    damage_edge,
    damage_thought,
    edge,
    healthy_provenance,
    new_store,
    open_connection,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite


def _as_stored(raw: Raw | None, default: str | None) -> str | bytes | None:
    """The value the store hands the mapper: text as text, hand-written bytes as bytes."""
    if raw is None:
        return default
    return raw[1] if isinstance(raw, tuple) else raw


def _assert_no_text(error: BaseException) -> None:
    """The error, its traceback and its chain hold no stored text and no original error."""
    assert SENTINEL not in str(error)
    assert SENTINEL not in repr(error)
    assert SENTINEL not in "".join(traceback.format_exception(error))
    assert error.__cause__ is None
    assert error.__context__ is None


class TestTheError:
    def test_it_is_an_engrava_error_with_the_named_fields(self) -> None:
        error = CorruptRecordError(
            "thought", "t-1", ("metadata_json", "provenance"), ("ValidationError", "ValueError")
        )

        assert isinstance(error, EngravaError)
        assert (error.record_kind, error.record_id) == ("thought", "t-1")
        assert error.columns == ("metadata_json", "provenance")
        assert error.cause_types == ("ValidationError", "ValueError")
        assert error.repair_blocked is False

    def test_the_message_is_a_fixed_template_of_the_fields(self) -> None:
        error = CorruptRecordError("edge", "e-9", ("metadata_json",), ("UnicodeDecodeError",))

        assert str(error) == (
            "stored edge 'e-9' cannot be read: column metadata_json holds a payload that "
            "cannot be decoded (UnicodeDecodeError)"
        )
        assert error.message == str(error)

    def test_two_columns_are_named_in_the_plural(self) -> None:
        error = CorruptRecordError("thought", "t", ("metadata_json", "provenance"), ("A", "B"))

        assert "columns metadata_json, provenance hold a payload" in str(error)

    def test_an_unknown_source_is_not_made_up(self) -> None:
        error = CorruptRecordError(None, None, (), ("UnicodeDecodeError",))

        assert str(error) == "a stored value cannot be decoded (UnicodeDecodeError)"
        assert (error.record_kind, error.record_id, error.columns) == (None, None, ())

    def test_a_known_kind_with_no_id_names_the_kind(self) -> None:
        error = CorruptRecordError("thought", None, ("metadata_json",), ("UnicodeDecodeError",))

        assert str(error).startswith("stored thought cannot be read: column metadata_json")

    def test_a_blocked_repair_says_so_and_keeps_the_flag(self) -> None:
        error = CorruptRecordError("thought", "t-1", ("provenance",), (), repair_blocked=True)

        assert error.repair_blocked is True
        assert str(error).startswith("stored thought 't-1' cannot be updated, replaced or deleted")

    @pytest.mark.parametrize(
        "error",
        [
            CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",)),
            CorruptRecordError(None, None, (), ("UnicodeDecodeError",)),
            CorruptRecordError("edge", "e", ("metadata_json",), (), repair_blocked=True),
        ],
        ids=["thought", "unknown", "blocked"],
    )
    def test_it_survives_pickle_and_copy(self, error: CorruptRecordError) -> None:
        for clone in (pickle.loads(pickle.dumps(error)), copy.copy(error), copy.deepcopy(error)):  # noqa: S301
            assert isinstance(clone, CorruptRecordError)
            assert (clone.record_kind, clone.record_id) == (error.record_kind, error.record_id)
            assert clone.columns == error.columns
            assert clone.cause_types == error.cause_types
            assert clone.repair_blocked == error.repair_blocked
            assert str(clone) == str(error)

    def test_it_is_exported_from_the_package(self) -> None:
        assert engrava.CorruptRecordError is CorruptRecordError
        assert "CorruptRecordError" in engrava.__all__

    def test_it_is_not_a_value_error(self) -> None:
        """A handler for the decoding errors it replaces must not swallow it by accident."""
        assert not issubclass(CorruptRecordError, ValueError)


class TestTheClassification:
    @pytest.mark.parametrize("damage", THOUGHT_DAMAGES, ids=repr)
    def test_a_damaged_payload_is_named_with_its_cause(self, damage: Damage) -> None:
        metadata = _as_stored(damage.metadata, "{}")
        provenance = _as_stored(damage.provenance, None)

        found = _read_stored_payloads(metadata, provenance, codec="utf-8")

        assert found.columns == damage.columns
        assert found.cause_types == damage.cause_types

    @pytest.mark.parametrize("damage", THOUGHT_DAMAGES, ids=repr)
    def test_it_agrees_with_the_check_the_by_hash_lookup_makes(self, damage: Damage) -> None:
        """One definition of damaged: the validating check raises exactly when a column is named."""
        metadata = _as_stored(damage.metadata, "{}")
        provenance = _as_stored(damage.provenance, None)

        with pytest.raises(engrava_core._PAYLOAD_ERRORS):
            _validate_stored_payloads(metadata, provenance, codec="utf-8")
        assert _read_stored_payloads(metadata, provenance, codec="utf-8").columns

    @pytest.mark.parametrize(
        ("metadata", "provenance"),
        [
            ("{}", None),
            (None, None),
            ("", None),
            (b'{"k": 1, "n": {"x": "y"}}', None),
            ('{"k": 1, "k": [1]}', None),
            ("{}", '{"actor_id": "a", "session_id": "s"}'),
            ("{}", b'{"actor_id": "a"}'),
        ],
    )
    def test_a_decodable_row_reports_no_damage_and_its_values(
        self, metadata: str | bytes | None, provenance: str | bytes | None
    ) -> None:
        found = _read_stored_payloads(metadata, provenance, codec="utf-8")

        assert (found.columns, found.cause_types) == ((), ())
        _validate_stored_payloads(metadata, provenance, codec="utf-8")

    def test_the_decoded_values_are_the_ones_hydration_uses(self) -> None:
        found = _read_stored_payloads(
            b'{"k": 1, "k": 2, "n": {"x": "y"}}',
            b'{"actor_id": "bob"}',
            codec="utf-8",
        )

        assert found.metadata == {"k": 1, "n": {"x": "y"}}
        assert found.provenance is not None
        assert found.provenance.actor_id == "bob"

    def test_a_damaged_column_leaves_its_value_empty_and_the_other_intact(self) -> None:
        found = _read_stored_payloads("[]", b'{"actor_id": "bob"}', codec="utf-8")

        assert found.columns == ("metadata_json",)
        assert found.metadata == {}
        assert found.provenance is not None

    def test_the_failure_itself_is_not_kept(self) -> None:
        found = _read_stored_payloads(f'["{SENTINEL}"]', None, codec="utf-8")

        assert SENTINEL not in repr(found)

    @pytest.mark.parametrize("damage", EDGE_DAMAGES, ids=repr)
    def test_an_edge_has_the_one_metadata_column(self, damage: Damage) -> None:
        found = _read_stored_payloads(
            _as_stored(damage.metadata, "{}"),
            None,
            codec="utf-8",
            adapter=_EDGE_METADATA_ADAPTER,
            has_provenance=False,
        )

        assert (found.columns, found.cause_types) == (damage.columns, damage.cause_types)

    def test_both_adapters_judge_the_same_field_type(self) -> None:
        for document in ({"a": 1}, {"a": {"b": [1]}}, [1], 7):
            assert _accepts(_THOUGHT_METADATA_ADAPTER, document) == _accepts(
                _EDGE_METADATA_ADAPTER, document
            )

    def test_bytes_with_no_codec_are_a_bug_of_the_caller_not_damage(self) -> None:
        with pytest.raises(RuntimeError, match="before the database encoding was read"):
            _read_stored_payloads(b"{}", None, codec=None)

    @pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be"])
    def test_utf16_payloads_are_read_in_the_database_encoding(self, codec: str) -> None:
        good = _read_stored_payloads("{}".encode(codec), None, codec=codec)
        bad = _read_stored_payloads("\ud800".encode(codec, "surrogatepass"), None, codec=codec)

        assert good.columns == ()
        assert (bad.columns, bad.cause_types) == (("metadata_json",), ("UnicodeDecodeError",))


def _accepts(adapter: object, document: object) -> bool:
    try:
        adapter.validate_python(document)  # type: ignore[attr-defined]
    except engrava_core._PAYLOAD_ERRORS:
        return False
    return True


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


@pytest.fixture
async def store(conn: aiosqlite.Connection) -> SqliteEngravaCore:
    return await new_store(conn)


class TestTheThoughtMapper:
    @pytest.mark.parametrize("damage", THOUGHT_DAMAGES, ids=repr)
    async def test_a_damaged_row_raises_a_named_error_holding_no_stored_text(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await store.create_thought(thought("t-1"))
        await damage_thought(conn, "t-1", damage)
        row = await store._get_thought_row("t-1")
        assert row is not None

        with pytest.raises(CorruptRecordError) as caught:
            store._row_to_thought(row)

        error = caught.value
        assert (error.record_kind, error.record_id) == ("thought", "t-1")
        assert error.columns == damage.columns
        assert error.cause_types == damage.cause_types
        assert error.repair_blocked is False
        _assert_no_text(error)

    async def test_a_healthy_row_hydrates_as_before(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        written = thought(
            "t-1", metadata={"k": "v", "n": {"x": 1}}, provenance=healthy_provenance()
        )
        await store.create_thought(written)
        row = await store._get_thought_row("t-1")
        assert row is not None

        record = store._row_to_thought(row)

        assert record.metadata == {"k": "v", "n": {"x": 1}}
        assert record.provenance == healthy_provenance()
        assert record.essence == written.essence

    async def test_an_error_that_is_not_a_payloads_own_is_left_alone(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """An enum column that holds nothing valid is not a payload; it keeps failing as before."""
        await store.create_thought(thought("t-1"))
        await conn.execute("UPDATE thought SET thought_type = 'NOT-A-TYPE' WHERE thought_id='t-1'")
        await conn.commit()
        row = await store._get_thought_row("t-1")
        assert row is not None

        with pytest.raises(ValueError, match="NOT-A-TYPE") as caught:
            store._row_to_thought(row)

        assert not isinstance(caught.value, CorruptRecordError)


class TestTheEdgeMapper:
    @pytest.mark.parametrize("damage", EDGE_DAMAGES, ids=repr)
    async def test_a_damaged_edge_raises_a_named_error_holding_no_stored_text(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await store.create_thought(thought("a"))
        await store.create_thought(thought("b"))
        await store.create_edge(edge("e-1", "a", "b"))
        await damage_edge(conn, "e-1", damage)
        row = await store._get_edge_row("e-1")
        assert row is not None

        with pytest.raises(CorruptRecordError) as caught:
            _row_to_edge(row, codec=await store._database_codec())

        error = caught.value
        assert (error.record_kind, error.record_id) == ("edge", "e-1")
        assert error.columns == damage.columns
        assert error.cause_types == damage.cause_types
        _assert_no_text(error)

    async def test_a_healthy_edge_hydrates_as_before(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await store.create_thought(thought("a"))
        await store.create_thought(thought("b"))
        await store.create_edge(edge("e-1", "a", "b", metadata={"k": "v"}))
        row = await store._get_edge_row("e-1")
        assert row is not None

        record = _row_to_edge(row, codec=await store._database_codec())

        assert record.metadata == {"k": "v"}
        assert record.edge_id == "e-1"


class TestASubclassOverrideOfTheMapper:
    """``_row_to_thought`` is an override seam and holds the check, so an override keeps working."""

    @pytest.fixture
    async def extended(self, conn: aiosqlite.Connection) -> tuple[SqliteEngravaCore, list[object]]:
        seen: list[object] = []

        class Extended(SqliteEngravaCore):
            def _row_to_thought(self, row):  # type: ignore[no-untyped-def]  # noqa: ANN001, ANN202
                seen.append(row["thought_id"])
                assert "essence" in row.keys()  # noqa: SIM118 -- a sqlite3.Row has no ``in`` over keys
                return super()._row_to_thought(row)

        boot = await new_store(conn)
        store = Extended(conn)
        await store._probe_fts()
        await boot.create_thought(thought("healthy"))
        await boot.create_thought(thought("damaged"))
        return store, seen

    async def test_a_healthy_row_goes_through_the_override(
        self, extended: tuple[SqliteEngravaCore, list[object]]
    ) -> None:
        store, seen = extended

        assert (await store.get_thought("healthy")) is not None
        assert seen == ["healthy"]

    async def test_a_damaged_row_still_raises_through_the_override(
        self, extended: tuple[SqliteEngravaCore, list[object]], conn: aiosqlite.Connection
    ) -> None:
        store, seen = extended
        await damage_thought(conn, "damaged", THOUGHT_DAMAGES[1])

        with pytest.raises(CorruptRecordError) as caught:
            await store.get_thought("damaged")

        assert caught.value.record_id == "damaged"
        assert seen == ["damaged"]

    async def test_a_repair_hands_the_override_the_row_with_the_damage_emptied(
        self, extended: tuple[SqliteEngravaCore, list[object]], conn: aiosqlite.Connection
    ) -> None:
        store, seen = extended
        await damage_thought(conn, "damaged", THOUGHT_DAMAGES[1])

        repaired = await store.update_thought("damaged", metadata={"k": "v"})

        assert repaired.metadata == {"k": "v"}
        assert "damaged" in seen
