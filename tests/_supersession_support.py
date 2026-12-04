"""Builders and snapshots shared by the supersession tests.

Not a test module. Every store here is journal-enabled and in memory unless a
test gives a path, so a test can compare the whole of what a call left behind.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from engrava import SqliteEngravaCore
from tests._token_support import connect, thought

if TYPE_CHECKING:
    from pathlib import Path

    import aiosqlite

__all__ = [
    "AT",
    "START",
    "Tables",
    "committed_tables",
    "journal_types",
    "open_store",
    "tables",
    "thought",
]

#: Table name to its rows, each row a column-name to value mapping.
Tables = dict[str, list[dict[str, object]]]

#: A predecessor's usual start, and an instant well after it.
START = "2026-01-01T00:00:00+00:00"
AT = "2026-06-01T00:00:00+00:00"


async def open_store(path: str = ":memory:", **options: object) -> SqliteEngravaCore:
    """Open a journal-enabled store on its own connection and bring its schema to head."""
    options.setdefault("journal_enabled", True)
    conn = await connect(path)
    store = SqliteEngravaCore(conn, **options)  # type: ignore[arg-type]  # forwarded untyped options
    await store.ensure_schema()
    return store


async def tables(store: SqliteEngravaCore) -> Tables:
    """Every row of the thought, edge and journal tables, read on the store's connection.

    The read sees the connection's pending writes too, so a call that left
    something uncommitted is visible here as well as one that committed it.
    """
    return await _read_tables(store._db)


async def committed_tables(path: str | Path) -> Tables:
    """The same rows, read on a new connection, so only what was committed is seen."""
    conn = await connect(str(path))
    try:
        return await _read_tables(conn)
    finally:
        await conn.close()


async def _read_tables(db: aiosqlite.Connection) -> Tables:
    contents: Tables = {}
    for table, order in (
        ("thought", "thought_id"),
        ("edge", "edge_id"),
        ("journal_entry", "sequence_number"),
    ):
        cursor = await db.execute(f"SELECT * FROM {table} ORDER BY {order}")  # noqa: S608 -- fixed names
        contents[table] = [
            dict(zip(row.keys(), tuple(row), strict=True)) for row in await cursor.fetchall()
        ]
    return contents


async def journal_types(store: SqliteEngravaCore) -> list[tuple[str, str | None]]:
    """The journal as ``(mutation type, target id)`` pairs, in sequence order."""
    cursor = await store._db.execute(
        "SELECT mutation_type, target_id FROM journal_entry ORDER BY sequence_number"
    )
    return [(str(row[0]), row[1]) for row in await cursor.fetchall()]
