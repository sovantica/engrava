"""The journal hash binds every column of an entry, in two formats the walk tells apart.

An entry written by this release carries a hash over the compact JSON array of the format
tag, the version and every other column (the second format). An entry an earlier release
wrote carries the first format's hash, which joins five fields with an unescaped ``|`` and
leaves ``entry_id`` and ``created_at`` out; the walk still accepts it, counts it in
``legacy_entries`` and accepts it only before the first second-format entry.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

from engrava import JournalIntegrityResult
from engrava.infrastructure.sqlite import journal_writer as journal_writer_module
from engrava.infrastructure.sqlite.journal_writer import JournalWriter
from tests._journal_hash_support import (
    build_chain,
    insert_rows,
    open_db,
    set_column,
)

if TYPE_CHECKING:
    import aiosqlite

_WATCHDOG_SECONDS = 60.0


async def _verify(connection: aiosqlite.Connection) -> JournalIntegrityResult:
    return await asyncio.wait_for(JournalWriter(connection).verify_integrity(), _WATCHDOG_SECONDS)


async def _written_chain(connection: aiosqlite.Connection) -> list[str]:
    """Append entries through the writer, ids that hold the field separator included."""
    writer = JournalWriter(connection)
    await writer.append("INSERT_THOUGHT", "t1|part", {"before": None, "after": {"k": "v"}})
    await writer.append("UPDATE_THOUGHT", None, {"before": {"k": "v"}, "after": {"k": "w"}})
    await writer.append("DELETE_THOUGHT", "", {"before": {"k": "w"}, "after": None})
    await connection.commit()
    return [entry.entry_hash for entry in await writer.get_entries()]


class TestTheSecondFormatBindsEveryColumn:
    async def test_an_untouched_chain_verifies_with_nothing_counted_as_earlier(self) -> None:
        connection = await open_db()
        try:
            hashes = await _written_chain(connection)

            result = await _verify(connection)

            assert result == JournalIntegrityResult(valid=True, entries_checked=3)
            assert result.legacy_entries == 0
            assert len(set(hashes)) == 3
        finally:
            await connection.close()

    async def test_every_entry_the_writer_appends_carries_the_second_format_hash(self) -> None:
        connection = await open_db()
        try:
            await _written_chain(connection)
            rows = await (await connection.execute("SELECT * FROM journal_entry")).fetchall()

            for row in rows:
                assert row["entry_hash"] == JournalWriter.compute_entry_hash(
                    sequence_number=row["sequence_number"],
                    entry_id=row["entry_id"],
                    mutation_type=row["mutation_type"],
                    target_id=row["target_id"],
                    delta_text=row["delta"],
                    parent_hash=row["parent_hash"],
                    created_at=row["created_at"],
                )
        finally:
            await connection.close()

    @pytest.mark.parametrize(
        ("label", "column_values"),
        [
            (
                "a field boundary moved",
                {"mutation_type": "INSERT_THOUGHT|t1", "target_id": "part"},
            ),
            ("entry_id rewritten", {"entry_id": "forged"}),
            ("created_at rewritten", {"created_at": "1999-01-01T00:00:00+00:00"}),
            ("mutation_type rewritten", {"mutation_type": "DELETE_THOUGHT"}),
            ("target_id rewritten", {"target_id": "t2"}),
        ],
    )
    async def test_a_file_edit_of_any_column_fails_at_that_entry(
        self, label: str, column_values: dict[str, str]
    ) -> None:
        connection = await open_db()
        try:
            await _written_chain(connection)
            assert (await _verify(connection)).valid is True
            for column, value in column_values.items():
                await set_column(connection, 1, column, value)

            result = await _verify(connection)

            assert result.valid is False, label
            assert result.first_invalid_sequence == 1
            assert result.error_message is not None
            assert "sequence 1" in result.error_message
        finally:
            await connection.close()

    async def test_a_null_target_id_turned_into_an_empty_string_fails(self) -> None:
        connection = await open_db()
        try:
            await _written_chain(connection)
            await set_column(connection, 2, "target_id", "")

            result = await _verify(connection)

            assert (result.valid, result.first_invalid_sequence) == (False, 2)
        finally:
            await connection.close()

    async def test_an_empty_target_id_turned_into_null_fails(self) -> None:
        connection = await open_db()
        try:
            await _written_chain(connection)
            await connection.execute(
                "UPDATE journal_entry SET target_id = NULL WHERE sequence_number = 3"
            )
            await connection.commit()

            result = await _verify(connection)

            assert (result.valid, result.first_invalid_sequence) == (False, 3)
        finally:
            await connection.close()


class TestTheSecondFormatBindsTheStoredDeltaText:
    @pytest.mark.parametrize(
        ("label", "text"),
        [
            ("other whitespace", '{"after":{"k":"v"},"before":null}'),
            ("other key order", '{"before": null, "after": {"k": "v"}}'),
            ("a character as an escape", '{"after": {"k": "\\u0076"}, "before": null}'),
        ],
    )
    async def test_an_equal_value_written_as_other_text_fails_with_the_hash_unchanged(
        self, label: str, text: str
    ) -> None:
        connection = await open_db()
        try:
            await _written_chain(connection)
            stored = await (
                await connection.execute(
                    "SELECT delta FROM journal_entry WHERE sequence_number = 1"
                )
            ).fetchone()
            assert stored is not None
            assert json.loads(stored["delta"]) == json.loads(text), label
            assert stored["delta"] != text
            await set_column(connection, 1, "delta", text)

            result = await _verify(connection)

            assert (result.valid, result.first_invalid_sequence) == (False, 1), label
        finally:
            await connection.close()

    @pytest.mark.parametrize(
        "text",
        [
            '{"n": 1, "after": {"text": "entry 1"}}',
            '{"after":{"text":"entry 1"},"n":1}',
            '{"after": {"text": "\\u0065ntry 1"}, "n": 1}',
        ],
    )
    async def test_the_same_rewrite_of_a_first_format_entry_still_verifies(self, text: str) -> None:
        connection = await open_db()
        try:
            await insert_rows(connection, build_chain([True, True]))
            await set_column(connection, 1, "delta", text)

            result = await _verify(connection)

            assert (result.valid, result.legacy_entries) == (True, 2)
        finally:
            await connection.close()


class TestFirstFormatJournals:
    async def test_a_journal_written_in_the_first_format_verifies_and_is_counted(self) -> None:
        connection = await open_db()
        try:
            await insert_rows(connection, build_chain([True] * 4))

            result = await _verify(connection)

            assert result == JournalIntegrityResult(valid=True, entries_checked=4, legacy_entries=4)
        finally:
            await connection.close()

    async def test_a_boundary_moved_in_a_first_format_entry_still_verifies(self) -> None:
        connection = await open_db()
        try:
            await insert_rows(connection, build_chain([True, True], target_ids=["t1|part", "t2"]))
            await set_column(connection, 1, "mutation_type", "INSERT_THOUGHT|t1")
            await set_column(connection, 1, "target_id", "part")

            result = await _verify(connection)

            assert (result.valid, result.entries_checked, result.legacy_entries) == (True, 2, 2)
        finally:
            await connection.close()

    async def test_entry_id_and_created_at_rewritten_in_a_first_format_entry_still_verify(
        self,
    ) -> None:
        connection = await open_db()
        try:
            await insert_rows(connection, build_chain([True, True]))
            await set_column(connection, 1, "entry_id", "forged")
            await set_column(connection, 1, "created_at", "1999-01-01T00:00:00+00:00")

            result = await _verify(connection)

            assert (result.valid, result.legacy_entries) == (True, 2)
        finally:
            await connection.close()

    async def test_a_changed_first_format_entry_still_fails(self) -> None:
        connection = await open_db()
        try:
            await insert_rows(connection, build_chain([True, True, True]))
            await set_column(connection, 2, "delta", '{"n": -1}')

            result = await _verify(connection)

            assert (result.valid, result.first_invalid_sequence) == (False, 2)
            assert result.legacy_entries == 1
            assert result.error_message is not None
            assert "Hash mismatch at sequence 2" in result.error_message
        finally:
            await connection.close()


class TestTheChangeOfFormat:
    async def test_appends_after_a_first_format_prefix_link_to_it_and_verify(self) -> None:
        connection = await open_db()
        try:
            prefix = build_chain([True, True, True])
            await insert_rows(connection, prefix)
            writer = JournalWriter(connection)
            first_new = await writer.append("UPDATE_THOUGHT", "t3", {"before": None, "after": {}})
            await writer.append("UPDATE_THOUGHT", "t3", {"before": {}, "after": {"a": 1}})
            await connection.commit()

            result = await _verify(connection)

            assert first_new.sequence_number == 4
            assert first_new.parent_hash == prefix[-1].entry_hash
            assert result == JournalIntegrityResult(valid=True, entries_checked=5, legacy_entries=3)
        finally:
            await connection.close()

    async def test_a_first_format_entry_after_a_second_format_one_fails_with_its_own_message(
        self,
    ) -> None:
        connection = await open_db()
        try:
            rows = build_chain([False, True, True])
            await insert_rows(connection, rows)

            result = await _verify(connection)

            assert (result.valid, result.first_invalid_sequence) == (False, 2)
            assert result.legacy_entries == 0
            assert result.error_message is not None
            assert "earlier hash format" in result.error_message
            assert "Hash mismatch" not in result.error_message
        finally:
            await connection.close()

    async def test_a_tampered_entry_after_the_change_is_a_hash_mismatch(self) -> None:
        connection = await open_db()
        try:
            await insert_rows(connection, build_chain([True, False, False]))
            await set_column(connection, 3, "delta", '{"n": -1}')

            result = await _verify(connection)

            assert (result.valid, result.first_invalid_sequence) == (False, 3)
            assert result.legacy_entries == 1
            assert result.error_message is not None
            assert "Hash mismatch at sequence 3" in result.error_message
        finally:
            await connection.close()

    @pytest.mark.parametrize("page_size", [1, 2, 3, 4])
    async def test_the_change_of_format_may_fall_on_a_page_boundary(
        self, page_size: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(journal_writer_module, "_VERIFY_PAGE_SIZE", page_size)
        connection = await open_db()
        try:
            await insert_rows(connection, build_chain([True, True, False, False, False]))

            result = await _verify(connection)

            assert result == JournalIntegrityResult(valid=True, entries_checked=5, legacy_entries=2)
        finally:
            await connection.close()

    @pytest.mark.parametrize("page_size", [1, 2, 3])
    async def test_a_first_format_entry_on_the_page_after_a_second_format_one_still_fails(
        self, page_size: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(journal_writer_module, "_VERIFY_PAGE_SIZE", page_size)
        connection = await open_db()
        try:
            await insert_rows(connection, build_chain([True, False, True, False]))

            result = await _verify(connection)

            assert (result.valid, result.first_invalid_sequence) == (False, 3)
            assert result.legacy_entries == 1
            assert result.error_message is not None
            assert "earlier hash format" in result.error_message
        finally:
            await connection.close()


#: The pinned vector: fixed inputs, the preimage they give, and its SHA-256.
_VECTOR_INPUTS: dict[str, Any] = {
    "sequence_number": 1,
    "entry_id": "0b1f5e0a-7c4d-4a53-9a30-2f6f4f7d8c11",
    "mutation_type": "INSERT_THOUGHT",
    "target_id": "t1|part",
    "delta_text": '{"after":{"essence":"a"},"before":null}',
    "parent_hash": None,
    "created_at": "2026-01-01T00:00:00+00:00",
}
_VECTOR_PREIMAGE = (
    '["engrava-journal",2,1,"0b1f5e0a-7c4d-4a53-9a30-2f6f4f7d8c11","INSERT_THOUGHT",'
    r'"t1|part","{\"after\":{\"essence\":\"a\"},\"before\":null}",null,'
    '"2026-01-01T00:00:00+00:00"]'
)
_VECTOR_DIGEST = "f1c6dab2db7256ee75f1b111b635a641622848ea10a357320feeaed537fb48b2"


class TestTheVector:
    """``compute_entry_hash`` over fixed inputs is a constant a reader can recompute."""

    def test_the_hash_is_the_pinned_constant(self) -> None:
        assert JournalWriter.compute_entry_hash(**_VECTOR_INPUTS) == _VECTOR_DIGEST

    def test_the_constant_is_the_sha256_of_the_written_out_preimage(self) -> None:
        assert hashlib.sha256(_VECTOR_PREIMAGE.encode("utf-8")).hexdigest() == _VECTOR_DIGEST

    @pytest.mark.parametrize(
        "field",
        [
            "sequence_number",
            "entry_id",
            "mutation_type",
            "target_id",
            "delta_text",
            "parent_hash",
            "created_at",
        ],
    )
    def test_changing_any_one_input_changes_the_hash(self, field: str) -> None:
        changed = {
            **_VECTOR_INPUTS,
            field: 2 if field == "sequence_number" else f"changed {field}",
        }

        assert JournalWriter.compute_entry_hash(**changed) != _VECTOR_DIGEST

    def test_none_and_the_empty_string_differ_for_target_id_and_parent_hash(self) -> None:
        for field in ("target_id", "parent_hash"):
            none = JournalWriter.compute_entry_hash(**{**_VECTOR_INPUTS, field: None})
            empty = JournalWriter.compute_entry_hash(**{**_VECTOR_INPUTS, field: ""})
            assert none != empty, field

    def test_text_moved_across_a_field_boundary_changes_the_hash(self) -> None:
        moved = {**_VECTOR_INPUTS, "mutation_type": "INSERT_THOUGHT|t1", "target_id": "part"}

        assert JournalWriter.compute_entry_hash(**moved) != _VECTOR_DIGEST

    def test_text_outside_ascii_is_escaped_in_the_preimage(self) -> None:
        # The preimage is ASCII whatever the text: a code point past the basic plane is a
        # surrogate pair of escapes, and the digest is the one of that written-out text.
        inputs = {
            **_VECTOR_INPUTS,
            "sequence_number": 7,
            "entry_id": "e-7",
            "mutation_type": "UPDATE_THOUGHT",
            "target_id": "caf\u00e9 \u4e2d\U0001f600",
            "delta_text": '{"after":"\u00e9"}',
            "parent_hash": "a" * 64,
        }
        preimage = (
            r'["engrava-journal",2,7,"e-7","UPDATE_THOUGHT","caf\u00e9 \u4e2d\ud83d\ude00",'
            r'"{\"after\":\"\u00e9\"}","' + "a" * 64 + '","2026-01-01T00:00:00+00:00"]'
        )
        digest = "fda6adbb6ecd9f7ff1669314ef33dab0a678fbc69bb8e9cc49ac5d7f85e5a9b2"

        assert JournalWriter.compute_entry_hash(**inputs) == digest
        assert hashlib.sha256(preimage.encode("utf-8")).hexdigest() == digest

    def test_the_first_format_hash_is_unchanged(self) -> None:
        delta = {"before": None, "after": {"essence": "a"}}
        canonical = '1|INSERT_THOUGHT|t1|{"after": {"essence": "a"}, "before": null}|'

        assert (
            JournalWriter.compute_hash(1, "INSERT_THOUGHT", "t1", delta, None)
            == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        )
