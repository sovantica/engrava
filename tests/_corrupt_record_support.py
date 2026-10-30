"""Shared fixtures for the undecodable-record tests.

Every damaged value a test stores carries ``SENTINEL``, so a test can prove that
no failure diagnostic (an exception text, a formatted traceback, a log record, a
CLI line, a journal entry) quotes the stored text.

``Damage`` is one way to leave a row that SQLite accepts and no record can hold,
written by hand the way a damaged file would hold it. ``store_raw`` writes a value
as TEXT (also when its bytes are not valid UTF-8) or as a BLOB. ``new_store``, ``thought`` and
``edge`` build the healthy rows around it.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING

import aiosqlite

from engrava import (
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.domain.models.provenance import ProvenanceContext

if TYPE_CHECKING:
    from pathlib import Path

#: Inside every damaged value a test stores.
SENTINEL = "SNTNL-4c1f9e"

#: A stored payload: JSON text, or raw bytes stored as TEXT (``"text"``, which SQLite
#: accepts although they are not valid UTF-8) or as a BLOB (``"blob"``).
Raw = str | tuple[str, bytes]


@dataclass(frozen=True)
class Damage:
    """One way a stored payload can be undecodable, and what the store must say about it."""

    name: str
    columns: tuple[str, ...]
    cause_types: tuple[str, ...]
    metadata: Raw | None = None
    provenance: Raw | None = None

    def __repr__(self) -> str:
        return self.name


def _deep(depth: int) -> str:
    return '{"a":' * depth + "1" + "}" * depth


#: Thought fixtures. ``cause_types`` is what the classification reports, one per column.
THOUGHT_DAMAGES = [
    Damage(
        "nul-after-object",
        ("metadata_json",),
        ("JSONDecodeError",),
        metadata=f'{{"k": "{SENTINEL}"}}\x00{SENTINEL} tail',
    ),
    Damage("top-level-array", ("metadata_json",), ("ValidationError",), metadata="[]"),
    Damage(
        "nested-array",
        ("metadata_json",),
        ("ValidationError",),
        metadata=f'{{"n": {{"x": ["{SENTINEL}", 2]}}}}',
    ),
    Damage(
        "invalid-utf8-metadata-text",
        ("metadata_json",),
        ("UnicodeDecodeError",),
        metadata=("text", f'{{"n": "{SENTINEL} '.encode() + b'\xff\xfe"}'),
    ),
    Damage(
        "invalid-utf8-provenance-text",
        ("provenance",),
        ("UnicodeDecodeError",),
        provenance=("text", f'{{"actor_id": "{SENTINEL} '.encode() + b'\xff"}'),
    ),
    Damage(
        "provenance-fails-its-model",
        ("provenance",),
        ("ValidationError",),
        provenance=f'{{"actor_id": ["{SENTINEL}"]}}',
    ),
    Damage(
        "both-columns",
        ("metadata_json", "provenance"),
        ("ValidationError", "UnicodeDecodeError"),
        metadata=f'["{SENTINEL}"]',
        provenance=("text", f'{{"actor_id": "{SENTINEL} '.encode() + b'\xff"}'),
    ),
    Damage(
        "digit-limit",
        ("metadata_json",),
        ("ValueError",),
        metadata='{"n": ' + "9" * 5000 + f', "s": "{SENTINEL}"}}',
    ),
    Damage(
        "deep-nesting-fails-validation",
        ("metadata_json",),
        ("ValidationError",),
        metadata=f'{{"s": "{SENTINEL}", "n": ' + _deep(300) + "}",
    ),
    Damage(
        "deep-nesting-fails-decoding",
        ("metadata_json",),
        ("RecursionError",),
        metadata=f'{{"s": "{SENTINEL}", "n": ' + _deep(200_000) + "}",
    ),
]

#: The two reads of a TEXT payload that is not valid UTF-8 fail in the driver itself
#: (with the stored text in its message) unless the payload is read as bytes.
TEXT_INVALID = [d for d in THOUGHT_DAMAGES if d.name.startswith("invalid-utf8")]

#: Edge fixtures (an edge has the one payload column).
EDGE_DAMAGES = [
    Damage("edge-top-level-array", ("metadata_json",), ("ValidationError",), metadata="[]"),
    Damage(
        "edge-nested-array",
        ("metadata_json",),
        ("ValidationError",),
        metadata=f'{{"n": {{"x": ["{SENTINEL}"]}}}}',
    ),
    Damage(
        "edge-invalid-utf8-text",
        ("metadata_json",),
        ("UnicodeDecodeError",),
        metadata=("text", f'{{"n": "{SENTINEL} '.encode() + b'\xff"}'),
    ),
]

#: Valid JSON holding a string with a byte that is not valid UTF-8; the value a
#: collapse key extracts from it cannot be fetched by the driver.
COLLAPSE_DAMAGE = Damage(
    "collapse-key-invalid-utf8",
    ("metadata_json",),
    ("UnicodeDecodeError",),
    metadata=("text", f'{{"group": "{SENTINEL} '.encode() + b'\xff"}'),
)


def thought(thought_id: str, *, content: str | None = None, **fields: object) -> ThoughtRecord:
    """Build a healthy thought; ``fields`` override any model field."""
    base: dict[str, object] = {
        "thought_id": thought_id,
        "thought_type": ThoughtType.NOTE,
        "essence": f"essence of {thought_id}",
        "content": content if content is not None else f"content of {thought_id}",
        "priority": Priority.P2,
        "lifecycle_status": LifecycleStatus.ACTIVE,
        "created_cycle": 0,
        "updated_cycle": 0,
        "source": "test-suite",
        "source_type": KnowledgeSource.EXPERIENCE,
    }
    base.update(fields)
    return ThoughtRecord(**base)  # type: ignore[arg-type]


def edge(
    edge_id: str,
    from_id: str,
    to_id: str,
    edge_type: EdgeType = EdgeType.ASSOCIATED,
    **fields: object,
) -> EdgeRecord:
    """Build a healthy edge."""
    base: dict[str, object] = {
        "edge_id": edge_id,
        "from_thought_id": from_id,
        "to_thought_id": to_id,
        "edge_type": edge_type,
        "weight": 0.5,
        "created_cycle": 0,
        "source": KnowledgeSource.EXPERIENCE,
    }
    base.update(fields)
    return EdgeRecord(**base)  # type: ignore[arg-type]


def healthy_provenance() -> ProvenanceContext:
    """A provenance a thought can hold."""
    return ProvenanceContext(actor_id="actor", session_id="session")


async def open_connection(path: Path | None = None) -> aiosqlite.Connection:
    """Open a connection with the settings the store expects (in memory without a path)."""
    conn = await aiosqlite.connect(":memory:" if path is None else str(path))
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    return conn


async def new_store(
    conn: aiosqlite.Connection, *, journaling: bool = False, **options: object
) -> SqliteEngravaCore:
    """Create the schema on ``conn`` and return a store over it."""
    boot = SqliteEngravaCore(conn, journal_enabled=journaling)
    await boot.ensure_schema()
    store = SqliteEngravaCore(conn, journal_enabled=journaling, **options)  # type: ignore[arg-type]
    await store._probe_fts()
    return store


async def store_raw(
    conn: aiosqlite.Connection, table: str, row_id: str, column: str, raw: Raw
) -> None:
    """Write ``raw`` into ``column`` of one row, the way hand-written SQL would."""
    if isinstance(raw, tuple):
        kind, data = raw
        placeholder = "CAST(? AS TEXT)" if kind == "text" else "?"
        value: object = data
    else:
        placeholder, value = "?", raw
    key = f"{table}_id"
    await conn.execute(
        f"UPDATE {table} SET {column} = {placeholder} WHERE {key} = ?",  # noqa: S608
        (value, row_id),
    )


async def damage_thought(conn: aiosqlite.Connection, thought_id: str, damage: Damage) -> None:
    """Rewrite a stored thought into ``damage``'s shape and commit."""
    if damage.metadata is not None:
        await store_raw(conn, "thought", thought_id, "metadata_json", damage.metadata)
    if damage.provenance is not None:
        await store_raw(conn, "thought", thought_id, "provenance", damage.provenance)
    await conn.commit()


async def damage_edge(conn: aiosqlite.Connection, edge_id: str, damage: Damage) -> None:
    """Rewrite a stored edge's metadata into ``damage``'s shape and commit."""
    assert damage.metadata is not None
    await store_raw(conn, "edge", edge_id, "metadata_json", damage.metadata)
    await conn.commit()


async def raw_cells(conn: aiosqlite.Connection, table: str, row_id: str) -> tuple[object, ...]:
    """Return every cell of one row, payloads as bytes, for before/after comparisons."""
    names = [r[1] for r in await (await conn.execute(f"PRAGMA table_info({table})")).fetchall()]
    select = ", ".join(
        f"CAST({n} AS BLOB)" if n in ("metadata_json", "provenance") else n for n in names
    )
    cursor = await conn.execute(
        f"SELECT {select} FROM {table} WHERE {table}_id = ?",  # noqa: S608
        (row_id,),
    )
    row = await cursor.fetchone()
    assert row is not None
    return tuple(row)


class RecordingHandler(logging.Handler):
    """Collects every log record, formatted with a handler the way a deployment would."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []
        self.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def formatted(self) -> list[str]:
        """Each record as the handler formats it (the traceback of ``exc_info`` included)."""
        return [self.format(r) for r in self.records]


#: The Python codec of each database encoding a test can ask for.
CODECS = {"UTF-8": "utf-8", "UTF-16le": "utf-16-le", "UTF-16be": "utf-16-be"}


async def build_disk_store(
    path: Path,
    session_ids: dict[str, str],
    *,
    journaling: bool = False,
    encoding: str = "UTF-8",
) -> None:
    """Create a database file whose thoughts carry the given ``{thought_id: session_id}``."""
    conn = await open_connection(path)
    try:
        if encoding != "UTF-8":
            await conn.execute(f'PRAGMA encoding = "{encoding}"')  # before the first table
        store = await new_store(conn, journaling=journaling)
        for thought_id, session_id in session_ids.items():
            await store.create_thought(
                thought(thought_id, provenance=ProvenanceContext(session_id=session_id))
            )
        await conn.commit()
    finally:
        await conn.close()


def malform_provenance(path: Path, session_id: str, *, encoding: str = "UTF-8") -> None:
    """Edit the database file so the provenance holding ``session_id`` is not parseable by SQLite.

    The stored document is rewritten in place at the same length (its opening brace becomes
    a bracket), with both provenance indexes in place, the way file-level damage leaves it.
    Journal text and index pages never hold the compact document, so exactly one place
    matches.
    """
    codec = CODECS[encoding]
    data = path.read_bytes()
    text = '{"session_id":"' + session_id + '"'
    needle = text.encode(codec)
    assert data.count(needle) == 1, "the provenance document must be stored exactly once"
    path.write_bytes(data.replace(needle, ("[" + text[1:]).encode(codec), 1))


def indexed_expressions_evaluate(path: Path, thought_id: str) -> bool:
    """Return whether the provenance index expressions evaluate on one row (SQLite's own test).

    This is the engine's definition of "SQLite can parse it": the indexed expressions, read
    from the table itself (``NOT INDEXED``), raise ``malformed JSON`` on a value it cannot.
    """
    con = sqlite3.connect(path)
    try:
        con.execute(
            "SELECT COUNT(typeof(json_extract(provenance, '$.session_id'))), "
            "COUNT(typeof(json_extract(provenance, '$.actor_id'))) "
            "FROM thought NOT INDEXED WHERE thought_id = ?",
            (thought_id,),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        if str(exc) != "malformed JSON":
            raise
        return False
    finally:
        con.close()
    return True
