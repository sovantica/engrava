"""``JournalWriter.verify_integrity`` reads the journal in keyset pages.

The walk reads the highest sequence number first, then pages of ``_VERIFY_PAGE_SIZE``
entries up to it, carrying the previous hash across pages. The first page has no lower
predicate, so the zero and negative sequences the schema allows are read. An entry
appended during the walk is past the bound and is not checked.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import JournalIntegrityResult, SqliteEngravaCore
from engrava.infrastructure.sqlite import journal_writer as journal_writer_module
from engrava.infrastructure.sqlite.journal_writer import JournalWriter

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

_WATCHDOG_SECONDS = 60.0
_PAGE_SQL = "SELECT entry_id, sequence_number"
_BOUND_SQL = "SELECT MAX(sequence_number)"


@pytest.fixture
async def conn(tmp_path: Path) -> AsyncIterator[aiosqlite.Connection]:
    connection = await aiosqlite.connect(str(tmp_path / "journal-pages.db"))
    connection.row_factory = aiosqlite.Row
    try:
        await SqliteEngravaCore(connection, journal_enabled=True).ensure_schema()
        yield connection
    finally:
        await connection.close()


async def _write_chain(connection: aiosqlite.Connection, sequences: Sequence[int]) -> None:
    """Insert a well-formed chain whose entries carry exactly *sequences*, in order."""
    rows: list[tuple[Any, ...]] = []
    parent: str | None = None
    for sequence in sequences:
        delta: dict[str, object] = {"n": sequence}
        entry_hash = JournalWriter.compute_hash(
            sequence, "CREATE_THOUGHT", f"t{sequence}", delta, parent
        )
        rows.append(
            (
                f"e{sequence}",
                sequence,
                "CREATE_THOUGHT",
                f"t{sequence}",
                json.dumps(delta),
                parent,
                entry_hash,
                "2030-01-01T00:00:00+00:00",
            )
        )
        parent = entry_hash
    await connection.executemany(
        "INSERT INTO journal_entry (entry_id, sequence_number, mutation_type, target_id, "
        "delta, parent_hash, entry_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    await connection.commit()


class _ReadSpy:
    """Records the journal reads a walk makes, and can run a hook before each page read."""

    def __init__(self, connection: aiosqlite.Connection) -> None:
        self.bound_reads = 0
        self.page_reads: list[tuple[Any, ...]] = []
        self.before_page: Any = None
        self._original = connection.execute

    def install(self, monkeypatch: pytest.MonkeyPatch, connection: aiosqlite.Connection) -> None:
        spy = self

        async def execute(sql: str, parameters: tuple[Any, ...] | None = None) -> object:
            if sql.startswith(_BOUND_SQL):
                spy.bound_reads += 1
            elif sql.startswith(_PAGE_SQL) and "FROM journal_entry" in sql:
                spy.page_reads.append(tuple(parameters or ()))
                assert len(spy.page_reads) <= 50, "the walk does not advance"
                if spy.before_page is not None:
                    await spy.before_page(len(spy.page_reads))
            return await spy._original(sql, parameters)

        monkeypatch.setattr(connection, "execute", execute)


async def _verify(connection: aiosqlite.Connection) -> JournalIntegrityResult:
    return await asyncio.wait_for(JournalWriter(connection).verify_integrity(), _WATCHDOG_SECONDS)


class TestTheWalkReadsInPages:
    async def test_2500_entries_verify_valid_in_three_pages(
        self, conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _write_chain(conn, range(1, 2501))
        spy = _ReadSpy(conn)
        spy.install(monkeypatch, conn)

        result = await _verify(conn)

        assert result.valid is True
        assert result.entries_checked == 2500
        assert result.first_invalid_sequence is None
        assert result.error_message is None
        assert getattr(journal_writer_module, "_VERIFY_PAGE_SIZE", None) == 1000
        assert spy.bound_reads == 1
        # Bound, page size; then bound, last sequence read, page size.
        assert spy.page_reads == [(2500, 1000), (2500, 1000, 1000), (2500, 2000, 1000)]

    async def test_the_previous_hash_is_carried_across_pages(
        self, conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(journal_writer_module, "_VERIFY_PAGE_SIZE", 3, raising=False)
        await _write_chain(conn, range(1, 8))

        result = await _verify(conn)

        assert (result.valid, result.entries_checked) == (True, 7)

    async def test_a_page_boundary_that_is_an_exact_multiple_is_walked_whole(
        self, conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(journal_writer_module, "_VERIFY_PAGE_SIZE", 3, raising=False)
        await _write_chain(conn, range(1, 7))

        result = await _verify(conn)

        assert (result.valid, result.entries_checked) == (True, 6)

    async def test_an_empty_journal_is_valid_with_nothing_checked(
        self, conn: aiosqlite.Connection
    ) -> None:
        result = await _verify(conn)

        assert (result.valid, result.entries_checked) == (True, 0)

    async def test_a_tampered_entry_in_the_second_page_is_reported_at_its_sequence(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _write_chain(conn, range(1, 2501))
        await conn.execute(
            "UPDATE journal_entry SET delta = '{\"n\": -1}' WHERE sequence_number = 1500"
        )
        await conn.commit()

        result = await _verify(conn)

        assert result.valid is False
        assert result.first_invalid_sequence == 1500
        assert result.entries_checked == 1500
        assert result.error_message is not None
        assert "Hash mismatch at sequence 1500" in result.error_message

    async def test_a_broken_link_on_a_page_boundary_is_reported(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _write_chain(conn, range(1, 2501))
        await conn.execute(
            "UPDATE journal_entry SET parent_hash = 'x' WHERE sequence_number = 1001"
        )
        await conn.commit()

        result = await _verify(conn)

        assert result.valid is False
        assert result.first_invalid_sequence == 1001
        assert result.error_message is not None
        assert "Parent hash mismatch at sequence 1001" in result.error_message


class TestZeroAndNegativeSequencesAreRead:
    async def test_a_sole_entry_moved_from_sequence_1_to_0_is_reported_at_0(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _write_chain(conn, [1])
        await conn.execute("UPDATE journal_entry SET sequence_number = 0")
        await conn.commit()

        result = await _verify(conn)

        assert result.valid is False
        assert result.first_invalid_sequence == 0
        assert result.entries_checked == 1

    async def test_a_sole_entry_with_a_negative_sequence_is_reported_there(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _write_chain(conn, [1])
        await conn.execute("UPDATE journal_entry SET sequence_number = -5")
        await conn.commit()

        result = await _verify(conn)

        assert result.valid is False
        assert result.first_invalid_sequence == -5

    async def test_a_valid_chain_through_negative_zero_and_positive_sequences_verifies(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _write_chain(conn, [-2, -1, 0, 1, 2])

        result = await _verify(conn)

        assert (result.valid, result.entries_checked) == (True, 5)


class TestAnEntryAppendedDuringTheWalkIsPastTheBound:
    async def test_it_is_not_checked_and_does_not_fail_the_walk(
        self, conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(journal_writer_module, "_VERIFY_PAGE_SIZE", 3, raising=False)
        await _write_chain(conn, range(1, 8))
        writer = JournalWriter(conn)
        spy = _ReadSpy(conn)
        appended: list[int] = []

        async def append_during_the_walk(page_number: int) -> None:
            if page_number == 2:
                entry = await writer.append(
                    mutation_type="CREATE_THOUGHT", target_id="late", delta={"late": True}
                )
                appended.append(entry.sequence_number)

        spy.before_page = append_during_the_walk
        spy.install(monkeypatch, conn)

        result = await asyncio.wait_for(writer.verify_integrity(), _WATCHDOG_SECONDS)

        assert appended == [8]
        assert (result.valid, result.entries_checked) == (True, 7)
        assert all(read[0] == 7 for read in spy.page_reads)
