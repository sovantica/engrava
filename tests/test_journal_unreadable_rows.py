"""A journal row that cannot be read fails verification and is named by ``get_entries``.

A hand-edited or damaged file can leave a row that SQLite accepts and no entry can hold: a
``delta`` that is not JSON, text that is not valid in the database encoding, a BLOB in a text
column, a ``sequence_number`` that is not an integer. ``verify_integrity`` reports such a row as
``valid=False`` and never raises for row content; ``get_entries`` raises
``CorruptRecordError`` (``record_kind="journal_entry"``). Neither message quotes a stored value.
Every case runs in each database encoding.
"""

from __future__ import annotations

import asyncio
import datetime
import itertools
import types
from dataclasses import dataclass
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    CorruptRecordError,
    JournalIntegrityResult,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.infrastructure.sqlite import journal_writer as journal_writer_module
from engrava.infrastructure.sqlite.journal_writer import JournalWriter
from tests._corrupt_record_support import SENTINEL
from tests._journal_hash_support import (
    ENCODINGS,
    build_chain,
    insert_rows,
    open_db,
    set_column,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_WATCHDOG_SECONDS = 60.0


def _bad_text(codec: str, prefix: str) -> bytes:
    """Bytes that are text in no database encoding: a stray byte, or a lone surrogate."""
    if codec == "utf-8":
        return prefix.encode() + b"\xff"
    return prefix.encode(codec) + "\ud800".encode(codec, "surrogatepass")


def _deep(depth: int) -> str:
    return '{"a":' * depth + "1" + "}" * depth


@dataclass(frozen=True)
class Damage:
    """One way a column can be unreadable, and what a read must report about it."""

    name: str
    column: str
    make: Callable[[str], object]
    cause: str
    as_text: bool = False
    id_readable: bool = True

    def __repr__(self) -> str:
        return self.name


DAMAGES = [
    Damage("non-json-delta", "delta", lambda _codec: f"not json {SENTINEL}", "JSONDecodeError"),
    Damage(
        "digit-limit-delta",
        "delta",
        lambda _codec: '{"n": ' + "9" * 5000 + f', "s": "{SENTINEL}"}}',
        "ValueError",
    ),
    Damage(
        "deep-nesting-delta",
        "delta",
        lambda _codec: f'{{"s": "{SENTINEL}", "n": ' + _deep(200_000) + "}",
        "RecursionError",
    ),
    Damage(
        "blob-delta",
        "delta",
        f'{{"s": "{SENTINEL}"}}'.encode,
        "TypeError",
    ),
    Damage(
        "blob-mutation-type",
        "mutation_type",
        f"INSERT_{SENTINEL}".encode,
        "TypeError",
    ),
    Damage(
        "undecodable-delta",
        "delta",
        lambda codec: _bad_text(codec, f'{{"s": "{SENTINEL} '),
        "UnicodeDecodeError",
        as_text=True,
    ),
    Damage(
        "undecodable-entry-id",
        "entry_id",
        lambda codec: _bad_text(codec, f"id-{SENTINEL}-"),
        "UnicodeDecodeError",
        as_text=True,
        id_readable=False,
    ),
]


def _undecodable(column: str) -> Damage:
    """Text in ``column`` that does not decode, for a text column other than the two above."""
    return Damage(
        f"undecodable-{column.replace('_', '-')}",
        column,
        lambda codec: _bad_text(codec, f"{column}-{SENTINEL}-"),
        "UnicodeDecodeError",
        as_text=True,
    )


# Every text column is read the same protected way; one plainly selected column would make
# the fetch itself raise, quoting the bytes.
DAMAGES += [
    _undecodable(column)
    for column in ("mutation_type", "target_id", "parent_hash", "entry_hash", "created_at")
]


@pytest.fixture(params=list(ENCODINGS), ids=list(ENCODINGS))
def encoding(request: pytest.FixtureRequest) -> str:
    return str(request.param)


async def _verify(connection: aiosqlite.Connection) -> JournalIntegrityResult:
    return await asyncio.wait_for(JournalWriter(connection).verify_integrity(), _WATCHDOG_SECONDS)


async def _journal(encoding: str, formats: list[bool]) -> aiosqlite.Connection:
    rows = build_chain(formats)
    connection = await open_db(encoding=encoding)
    try:
        await insert_rows(connection, rows)
    except BaseException:
        await connection.close()
        raise
    return connection


async def _damage(
    connection: aiosqlite.Connection, sequence: int, damage: Damage, enc: str
) -> None:
    await set_column(
        connection,
        sequence,
        damage.column,
        damage.make(ENCODINGS[enc]),
        as_text=damage.as_text,
    )


class TestTheWalkReportsAnUnreadableRow:
    @pytest.mark.parametrize("damage", DAMAGES, ids=repr)
    @pytest.mark.parametrize(("sequence", "page"), [(1, "first"), (5, "later")])
    async def test_it_fails_at_that_sequence_without_raising(
        self,
        damage: Damage,
        sequence: int,
        page: str,
        encoding: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(journal_writer_module, "_VERIFY_PAGE_SIZE", 3)
        connection = await _journal(encoding, [False] * 6)
        try:
            assert (await _verify(connection)).valid is True
            await _damage(connection, sequence, damage, encoding)

            result = await _verify(connection)

            assert result.valid is False, page
            assert result.first_invalid_sequence == sequence
            assert result.entries_checked == sequence
            assert result.legacy_entries == 0
            message = result.error_message
            assert message is not None
            assert f"sequence {sequence}" in message
            assert f"column {damage.column}" in message
            assert SENTINEL not in message
        finally:
            await connection.close()

    async def test_the_legacy_entries_before_it_are_still_counted(self, encoding: str) -> None:
        connection = await _journal(encoding, [True, True, False])
        try:
            await _damage(connection, 3, DAMAGES[0], encoding)

            result = await _verify(connection)

            assert (result.valid, result.first_invalid_sequence) == (False, 3)
            assert result.legacy_entries == 2
        finally:
            await connection.close()

    async def test_the_first_unreadable_column_in_table_order_is_named(self, encoding: str) -> None:
        connection = await _journal(encoding, [False] * 2)
        try:
            await _damage(connection, 2, DAMAGES[4], encoding)
            await _damage(connection, 2, DAMAGES[0], encoding)

            result = await _verify(connection)

            assert result.error_message is not None
            assert "column mutation_type" in result.error_message
        finally:
            await connection.close()

    async def test_a_failure_of_the_first_format_reserialisation_is_an_unreadable_delta(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = JournalWriter.compute_hash

        def refuse(
            sequence: int,
            mutation_type: str,
            target_id: str | None,
            delta: dict[str, object],
            parent_hash: str | None,
        ) -> str:
            if sequence == 2:
                raise RecursionError
            return original(sequence, mutation_type, target_id, delta, parent_hash)

        connection = await _journal("UTF-8", [True, True])
        try:
            await set_column(connection, 2, "delta", '{"n": -1}')
            monkeypatch.setattr(JournalWriter, "compute_hash", staticmethod(refuse))

            result = await _verify(connection)

            assert (result.valid, result.first_invalid_sequence) == (False, 2)
            assert result.error_message is not None
            assert "column delta" in result.error_message
        finally:
            await connection.close()


class TestASequenceThatIsNotAnInteger:
    @pytest.mark.parametrize("position", [1, 5], ids=["first-page", "later-page"])
    @pytest.mark.parametrize(
        ("label", "value", "as_text"),
        [
            ("real", 2.5, False),
            ("text", f"seq-{SENTINEL}", False),
            ("text-that-is-not-valid-utf8", b"seq-\xff", True),
        ],
    )
    async def test_it_fails_before_any_row_is_read(
        self,
        *,
        label: str,
        value: object,
        as_text: bool,
        position: int,
        encoding: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(journal_writer_module, "_VERIFY_PAGE_SIZE", 3)
        connection = await _journal(encoding, [False] * 6)
        try:
            if as_text and encoding != "UTF-8":
                value = _bad_text(ENCODINGS[encoding], "seq-")
            await set_column(connection, position, "sequence_number", value, as_text=as_text)

            result = await _verify(connection)

            assert result.valid is False, label
            assert result.entries_checked == 0
            assert result.first_invalid_sequence is None
            assert result.legacy_entries == 0
            assert result.error_message is not None
            assert "column sequence_number" in result.error_message
            assert SENTINEL not in result.error_message
        finally:
            await connection.close()

    async def test_get_entries_names_the_row_and_the_column(self, encoding: str) -> None:
        connection = await _journal(encoding, [False] * 3)
        try:
            await set_column(connection, 2, "sequence_number", 2.5)

            with pytest.raises(CorruptRecordError) as caught:
                await JournalWriter(connection).get_entries()

            assert caught.value.record_kind == "journal_entry"
            assert caught.value.record_id == "entry-2"
            assert caught.value.columns == ("sequence_number",)
            assert caught.value.cause_types == ("TypeError",)
        finally:
            await connection.close()

    async def test_get_entries_reads_a_text_sequence_that_is_not_valid_utf8(
        self, encoding: str
    ) -> None:
        connection = await _journal(encoding, [False] * 3)
        try:
            await set_column(
                connection,
                2,
                "sequence_number",
                _bad_text(ENCODINGS[encoding], "seq-"),
                as_text=True,
            )

            with pytest.raises(CorruptRecordError) as caught:
                await JournalWriter(connection).get_entries()

            assert caught.value.columns == ("sequence_number",)
        finally:
            await connection.close()


class TestGetEntriesNamesAnUnreadableRow:
    @pytest.mark.parametrize("damage", DAMAGES, ids=repr)
    async def test_it_raises_corrupt_record_error_naming_the_row_and_the_column(
        self, damage: Damage, encoding: str
    ) -> None:
        connection = await _journal(encoding, [False] * 3)
        try:
            await _damage(connection, 2, damage, encoding)

            with pytest.raises(CorruptRecordError) as caught:
                await JournalWriter(connection).get_entries()

            error = caught.value
            assert error.record_kind == "journal_entry"
            assert error.record_id == ("entry-2" if damage.id_readable else None)
            assert error.columns == (damage.column,)
            assert error.cause_types == (damage.cause,)
            assert SENTINEL not in str(error)
            assert error.__cause__ is None
            assert error.__context__ is None
        finally:
            await connection.close()

    async def test_a_query_that_leaves_the_row_out_reads_the_others(self, encoding: str) -> None:
        connection = await _journal(encoding, [False] * 3)
        try:
            await _damage(connection, 2, DAMAGES[0], encoding)

            entries = await JournalWriter(connection).get_entries(target_id="t3")

            assert [entry.sequence_number for entry in entries] == [3]
        finally:
            await connection.close()

    async def test_every_unreadable_column_is_named_in_table_order(self, encoding: str) -> None:
        connection = await _journal(encoding, [False] * 3)
        try:
            await _damage(connection, 2, DAMAGES[4], encoding)
            await _damage(connection, 2, DAMAGES[0], encoding)

            with pytest.raises(CorruptRecordError) as caught:
                await JournalWriter(connection).get_entries()

            assert caught.value.columns == ("mutation_type", "delta")
            assert caught.value.cause_types == ("TypeError", "JSONDecodeError")
        finally:
            await connection.close()

    async def test_a_null_entry_id_is_unreadable_and_has_no_id(self, encoding: str) -> None:
        connection = await _journal(encoding, [False] * 3)
        try:
            await connection.execute(
                "UPDATE journal_entry SET entry_id = NULL WHERE sequence_number = 2"
            )
            await connection.commit()

            result = await _verify(connection)
            with pytest.raises(CorruptRecordError) as caught:
                await JournalWriter(connection).get_entries()

            assert (result.valid, result.first_invalid_sequence) == (False, 2)
            assert caught.value.record_id is None
            assert caught.value.columns == ("entry_id",)
            assert caught.value.cause_types == ("TypeError",)
        finally:
            await connection.close()


async def _count(connection: aiosqlite.Connection) -> int:
    cursor = await connection.execute("SELECT COUNT(*) FROM journal_entry")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


class TestAppendRefusesAnUnreadableTail:
    """A new entry links to the tail, so a tail it cannot read refuses the append by name."""

    @pytest.mark.parametrize(
        ("label", "column", "make", "as_text", "cause"),
        [
            (
                "undecodable-entry-hash",
                "entry_hash",
                lambda codec: _bad_text(codec, f"hash-{SENTINEL}-"),
                True,
                "UnicodeDecodeError",
            ),
            (
                "blob-entry-hash",
                "entry_hash",
                lambda _c: f"hash-{SENTINEL}".encode(),
                False,
                "TypeError",
            ),
            ("text-sequence", "sequence_number", lambda _c: f"seq-{SENTINEL}", False, "TypeError"),
        ],
    )
    async def test_it_raises_corrupt_record_error_and_writes_nothing(
        self,
        *,
        label: str,
        column: str,
        make: Callable[[str], object],
        as_text: bool,
        cause: str,
        encoding: str,
    ) -> None:
        connection = await _journal(encoding, [False] * 3)
        try:
            await set_column(connection, 3, column, make(ENCODINGS[encoding]), as_text=as_text)

            with pytest.raises(CorruptRecordError) as caught:
                await JournalWriter(connection).append("INSERT_THOUGHT", "t-new", {"after": {}})

            error = caught.value
            assert error.record_kind == "journal_entry", label
            assert error.record_id == "entry-3"
            assert error.columns == (column,)
            assert error.cause_types == (cause,)
            assert SENTINEL not in str(error)
            assert await _count(connection) == 3
        finally:
            await connection.close()

    async def test_a_damaged_row_before_the_tail_does_not_stop_an_append(
        self, encoding: str
    ) -> None:
        connection = await _journal(encoding, [False] * 3)
        try:
            await _damage(connection, 1, DAMAGES[0], encoding)

            entry = await JournalWriter(connection).append("INSERT_THOUGHT", "t-new", {"after": {}})

            assert entry.sequence_number == 4
            assert await _count(connection) == 4
        finally:
            await connection.close()

    async def test_a_journaled_store_write_raises_and_leaves_no_row(self, tmp_path: Path) -> None:
        connection = await aiosqlite.connect(str(tmp_path / "store.db"))
        connection.row_factory = aiosqlite.Row
        try:
            store = SqliteEngravaCore(connection, journal_enabled=True)
            await store.ensure_schema()
            await store.create_thought(_thought("t-1"))
            await set_column(
                connection, 1, "entry_hash", f"hash-{SENTINEL}-".encode() + b"\xff", as_text=True
            )

            with pytest.raises(CorruptRecordError) as caught:
                await asyncio.wait_for(store.create_thought(_thought("t-2")), _WATCHDOG_SECONDS)

            assert caught.value.columns == ("entry_hash",)
            assert SENTINEL not in str(caught.value)
            assert await store.get_thought("t-2") is None
            assert await _count(connection) == 1
        finally:
            await connection.close()


def _thought(thought_id: str) -> ThoughtRecord:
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
    )


class TestEveryDatabaseEncoding:
    """A healthy journal reads normally, and its second-format hash is the same everywhere."""

    _TEXT = "caf\u00e9 \u4e2d\U0001f600"

    async def test_a_healthy_second_format_journal_verifies_and_reads(self, encoding: str) -> None:
        connection = await open_db(encoding=encoding)
        try:
            writer = JournalWriter(connection)
            written = [
                await writer.append(
                    "INSERT_THOUGHT", f"t|{self._TEXT}", {"after": {"text": self._TEXT}}
                ),
                await writer.append("UPDATE_THOUGHT", None, {"after": {"text": "b"}}),
            ]
            await connection.commit()

            result = await _verify(connection)
            read = await writer.get_entries()

            assert result == JournalIntegrityResult(valid=True, entries_checked=2)
            assert read == written
        finally:
            await connection.close()

    async def test_a_healthy_first_format_journal_verifies_and_reads(self, encoding: str) -> None:
        connection = await open_db(encoding=encoding)
        try:
            rows = build_chain([True] * 3, target_ids=[f"t|{self._TEXT}", None, "t3"])
            await insert_rows(connection, rows)

            result = await _verify(connection)
            read = await JournalWriter(connection).get_entries()

            assert result == JournalIntegrityResult(valid=True, entries_checked=3, legacy_entries=3)
            assert [entry.target_id for entry in read] == [f"t|{self._TEXT}", None, "t3"]
            assert [entry.entry_hash for entry in read] == [row.entry_hash for row in rows]
        finally:
            await connection.close()

    async def test_the_second_format_hash_is_the_same_in_the_three_encodings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fixed = datetime.datetime(2031, 5, 6, 7, 8, 9, 123456, tzinfo=datetime.UTC)

        class FixedClock(datetime.datetime):
            @classmethod
            def now(cls, tz: datetime.tzinfo | None = None) -> FixedClock:
                return cls(*fixed.timetuple()[:6], fixed.microsecond, tzinfo=tz)

        monkeypatch.setattr(
            journal_writer_module,
            "datetime",
            types.SimpleNamespace(datetime=FixedClock, UTC=datetime.UTC),
        )
        counter = itertools.count(1)
        monkeypatch.setattr(
            journal_writer_module,
            "_uuid",
            types.SimpleNamespace(uuid4=lambda: f"00000000-0000-4000-8000-{next(counter):012d}"),
        )
        hashes: dict[str, list[str]] = {}
        for name in ENCODINGS:
            counter = itertools.count(1)
            connection = await open_db(encoding=name)
            try:
                writer = JournalWriter(connection)
                await writer.append("INSERT_THOUGHT", f"t|{self._TEXT}", {"a": self._TEXT})
                await writer.append("DELETE_THOUGHT", None, {"a": None})
                hashes[name] = [entry.entry_hash for entry in await writer.get_entries()]
                assert (await _verify(connection)).valid is True
            finally:
                await connection.close()

        assert len({tuple(value) for value in hashes.values()}) == 1, hashes
