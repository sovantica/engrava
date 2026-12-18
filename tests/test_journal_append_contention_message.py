"""The journal writer's contention message counts attempts, and the count is true."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.infrastructure.sqlite.journal_writer import JournalWriter

if TYPE_CHECKING:
    from collections.abc import Sequence


class _CountingCollider:
    """A connection stand-in whose journal insert always raises the sequence collision."""

    def __init__(self, real: aiosqlite.Connection) -> None:
        self._real = real
        self.insert_attempts = 0

    async def execute(self, sql: str, parameters: Sequence[object] = ()) -> aiosqlite.Cursor:
        if sql.lstrip().startswith("INSERT INTO journal_entry"):
            self.insert_attempts += 1
            message = "UNIQUE constraint failed: journal_entry.sequence_number"
            raise sqlite3.IntegrityError(message)
        return await self._real.execute(sql, parameters)

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


async def test_contention_message_counts_the_five_attempts_made() -> None:
    """Five inserts were attempted (a first and four retries), and the message says so."""
    async with aiosqlite.connect(":memory:") as conn:
        conn.row_factory = aiosqlite.Row
        await SqliteEngravaCore(conn, journal_enabled=True).ensure_schema()
        collider = _CountingCollider(conn)
        writer = JournalWriter(collider)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError) as caught:
            await writer.append("INSERT_THOUGHT", "t-1", {"before": None, "after": {}})
    assert collider.insert_attempts == 5
    assert (
        str(caught.value)
        == "Failed to append journal entry after 5 attempts due to sequence contention"
    )
