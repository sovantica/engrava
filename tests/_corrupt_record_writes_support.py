"""A statement spy and a before/after picture of the store, for the refusal tests.

A refusing unit must write nothing: no ``INSERT``, ``UPDATE`` or ``DELETE`` on
``thought``, ``edge``, ``action`` or ``journal_entry``, so a write that is later
rolled back cannot pass. ``StatementSpy`` records every statement the connection is
asked to run while a ``with`` block is open; ``record_writes`` picks those out.
Access bookkeeping (``SET access_count``) is not a record write and is left out.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

    import aiosqlite

_RECORD_WRITE = re.compile(
    r"^\s*(?:INSERT(?:\s+OR\s+\w+)?\s+INTO|UPDATE|DELETE\s+FROM)\s+\"?(thought|edge|action|journal_entry)\"?(?![\w])",
    re.IGNORECASE,
)
_ACCESS_BOOKKEEPING = re.compile(r"\bSET\s+access_count\b", re.IGNORECASE)


class StatementSpy:
    """Records the SQL every statement of one connection runs while a block is open."""

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn
        self._paused = False

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Leave out the statements a test itself runs (for example to damage a row mid-call)."""
        self._paused = True
        try:
            yield
        finally:
            self._paused = False

    @contextmanager
    def watch(self) -> Iterator[list[str]]:
        """Yield the list the statements are appended to, until the block exits."""
        statements: list[str] = []
        original_execute = self._conn.execute
        original_many = self._conn.executemany

        async def execute(sql: str, parameters: object = None) -> object:
            if not self._paused:
                statements.append(" ".join(sql.split()))
            return await original_execute(sql, parameters)  # type: ignore[arg-type]

        async def executemany(sql: str, parameters: object) -> object:
            if not self._paused:
                statements.append(" ".join(sql.split()))
            return await original_many(sql, parameters)  # type: ignore[arg-type]

        self._conn.execute = execute  # type: ignore[method-assign,assignment]
        self._conn.executemany = executemany  # type: ignore[method-assign,assignment]
        try:
            yield statements
        finally:
            self._conn.execute = original_execute  # type: ignore[method-assign]
            self._conn.executemany = original_many  # type: ignore[method-assign]


def record_writes(statements: list[str]) -> list[str]:
    """Return the statements that write a thought, edge, action or journal row."""
    return [s for s in statements if _RECORD_WRITE.match(s) and not _ACCESS_BOOKKEEPING.search(s)]


async def world(conn: aiosqlite.Connection) -> dict[str, list[tuple[object, ...]]]:
    """Every row of the four record tables, payloads as bytes, for a before/after comparison."""
    picture: dict[str, list[tuple[object, ...]]] = {}
    for table, order in (
        ("thought", "thought_id"),
        ("edge", "edge_id"),
        ("action", "action_id"),
        ("journal_entry", "sequence_number"),
    ):
        names = [r[1] for r in await (await conn.execute(f"PRAGMA table_info({table})")).fetchall()]
        select = ", ".join(
            f"CAST({n} AS BLOB)" if n in ("metadata_json", "provenance") else n for n in names
        )
        cursor = await conn.execute(f"SELECT {select} FROM {table} ORDER BY {order}")  # noqa: S608
        picture[table] = [tuple(r) for r in await cursor.fetchall()]
    return picture
