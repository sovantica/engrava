"""Shared helpers for the journal hash-format tests.

A journal row is written by hand in either hash format, so a test can build a journal
the way an earlier release wrote it (the first format), the way this release writes it
(the second), or a mix, and then damage single columns the way a hand-edited file would.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import aiosqlite

from engrava import SqliteEngravaCore
from engrava.infrastructure.sqlite.journal_writer import JournalWriter

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

#: ``PRAGMA encoding`` values and the Python codec of each.
ENCODINGS = {"UTF-8": "utf-8", "UTF-16le": "utf-16-le", "UTF-16be": "utf-16-be"}

_BASE_TIME = datetime.datetime(2030, 1, 1, tzinfo=datetime.UTC)


@dataclass(frozen=True)
class Row:
    """One ``journal_entry`` row, every column as stored."""

    entry_id: str
    sequence_number: int
    mutation_type: str
    target_id: str | None
    delta_text: str
    parent_hash: str | None
    entry_hash: str
    created_at: str


def build_row(
    sequence: int, parent_hash: str | None, *, legacy: bool, target_id: str | None
) -> Row:
    """Build the row at ``sequence``, hashed in the first format when ``legacy`` is set."""
    delta: dict[str, object] = {"n": sequence, "after": {"text": f"entry {sequence}"}}
    delta_text = json.dumps(delta, sort_keys=True)
    entry_id = f"entry-{sequence}"
    created_at = (_BASE_TIME + datetime.timedelta(seconds=sequence)).isoformat()
    if legacy:
        entry_hash = JournalWriter.compute_hash(
            sequence, "INSERT_THOUGHT", target_id, delta, parent_hash
        )
    else:
        entry_hash = JournalWriter.compute_entry_hash(
            sequence_number=sequence,
            entry_id=entry_id,
            mutation_type="INSERT_THOUGHT",
            target_id=target_id,
            delta_text=delta_text,
            parent_hash=parent_hash,
            created_at=created_at,
        )
    return Row(
        entry_id,
        sequence,
        "INSERT_THOUGHT",
        target_id,
        delta_text,
        parent_hash,
        entry_hash,
        created_at,
    )


def build_chain(
    formats: Iterable[bool],
    *,
    first_sequence: int = 1,
    target_ids: Sequence[str | None] | None = None,
) -> list[Row]:
    """Build a linked chain; each element of ``formats`` is ``True`` for a first-format row.

    ``target_ids`` gives each row's ``target_id`` (``t<sequence>`` by default).
    """
    rows: list[Row] = []
    parent: str | None = None
    for offset, legacy in enumerate(formats):
        sequence = first_sequence + offset
        target = f"t{sequence}" if target_ids is None else target_ids[offset]
        row = build_row(sequence, parent, legacy=legacy, target_id=target)
        rows.append(row)
        parent = row.entry_hash
    return rows


async def open_db(path: Path | None = None, *, encoding: str = "UTF-8") -> aiosqlite.Connection:
    """Open a database in ``encoding`` (in memory without a path) with the journal table."""
    connection = await aiosqlite.connect(":memory:" if path is None else str(path))
    try:
        connection.row_factory = aiosqlite.Row
        await connection.execute(f'PRAGMA encoding = "{encoding}"')
        await SqliteEngravaCore(connection, journal_enabled=True).ensure_schema()
    except BaseException:
        await connection.close()
        raise
    return connection


async def insert_rows(connection: aiosqlite.Connection, rows: Iterable[Row]) -> None:
    """Insert ``rows`` as they are and commit."""
    await connection.executemany(
        "INSERT INTO journal_entry (entry_id, sequence_number, mutation_type, target_id, "
        "delta, parent_hash, entry_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                row.entry_id,
                row.sequence_number,
                row.mutation_type,
                row.target_id,
                row.delta_text,
                row.parent_hash,
                row.entry_hash,
                row.created_at,
            )
            for row in rows
        ],
    )
    await connection.commit()


async def set_column(
    connection: aiosqlite.Connection,
    sequence: int,
    column: str,
    value: object,
    *,
    as_text: bool = False,
) -> None:
    """Rewrite one column of the row at ``sequence``, the way a file edit would, and commit.

    ``as_text`` stores bytes as TEXT (``CAST(X'...' AS TEXT)``), which SQLite accepts even
    when they are not valid text; without it bytes are stored as a BLOB. The bytes go in as a
    hex literal because SQLite 3.45 reads a bound BLOB as UTF-8 before the cast, so in a
    UTF-16 database it would store replacement characters instead of the bytes given.
    """
    if as_text and isinstance(value, bytes):
        placeholder, params = f"CAST(X'{value.hex()}' AS TEXT)", (sequence,)
    else:
        placeholder, params = ("CAST(? AS TEXT)" if as_text else "?"), (value, sequence)
    await connection.execute(
        f"UPDATE journal_entry SET {column} = {placeholder} WHERE sequence_number = ?",  # noqa: S608
        params,
    )
    await connection.commit()
