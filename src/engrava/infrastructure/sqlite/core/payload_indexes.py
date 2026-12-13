"""The expression indexes over a stored payload column, and the check that evaluates them.

Two expression indexes on ``thought`` evaluate ``json_extract(provenance, ...)``. SQLite
evaluates them on the **old** value when it updates the indexed column of a row, deletes
the row or replaces it, so a ``provenance`` that SQLite itself cannot parse makes every
such statement fail with ``malformed JSON``, whatever engrava does. engrava never writes
such a value and the indexes refuse it on every write while they exist, so it comes from
outside engrava, for example damage to the database file or a write made with the
indexes dropped.

``first_unparseable_row`` answers, before a repair or a restore writes, whether a row is
one of those. The predicate is the indexes' own: it evaluates exactly the indexed
expressions, with the table read directly (``NOT INDEXED``), because SQLite can answer a
projection of an indexed expression from the index without looking at the stored value.
It returns an id and never content (only ``typeof`` of each expression is computed), and
it maps only SQLite's two errors for a value its JSON functions cannot evaluate, matched
by their exact message (see ``_UNEVALUABLE_JSON``): any other error propagates unchanged.
``json_valid`` is not the predicate. JSON5 text and a JSONB blob are not valid JSON by
that test, yet SQLite 3.45 and later evaluates both, so they stay ordinary damaged
payloads that a repair replaces. Because the check runs the engine's own expressions, an
older SQLite that cannot evaluate them blocks such a value and a newer one does not, with
no version table here.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Final, Literal

from engrava.domain.exceptions import CorruptRecordError

if TYPE_CHECKING:
    from collections.abc import Sequence

    import aiosqlite

#: The expressions of the expression indexes that read a payload column, by table.
#: Each is the exact text of an index definition (``schema_core.sql``); a test pins this
#: mapping to the indexes a fresh database carries, so an index added over a payload
#: column cannot be added without the check evaluating it.
PAYLOAD_INDEX_EXPRESSIONS: Final[dict[str, tuple[str, ...]]] = {
    "thought": (
        "json_extract(provenance, '$.session_id')",
        "json_extract(provenance, '$.actor_id')",
    ),
    "edge": (),
}

#: The two messages SQLite gives for a stored value its JSON functions cannot evaluate, each
#: matched whole. ``malformed JSON`` is the failure for text (and, from 3.45, for a blob) that
#: is not a document it reads. ``JSON cannot hold BLOB values`` is how a SQLite before 3.45,
#: which has no JSONB, fails on a blob: the same fact, that this value cannot be evaluated,
#: so a blob provenance is blocked there as a JSON5 or JSONB one would be. Both are mapped,
#: or a repair would meet the second as a raw error from inside SQLite on an older engine.
_UNEVALUABLE_JSON: Final = frozenset({"malformed JSON", "JSON cannot hold BLOB values"})

#: Ids checked per statement, below 999, SQLite's historical default limit on host parameters.
_CHUNK: Final = 500


def _is_unevaluable_json(exc: sqlite3.OperationalError) -> bool:
    """Return whether ``exc`` is one of the two errors for a value JSON functions cannot read."""
    return str(exc) in _UNEVALUABLE_JSON


def _statement(table: str, where: str) -> str:
    """Build the statement that evaluates every indexed expression over the chosen rows."""
    counts = ", ".join(
        f"COUNT(typeof({expression}))" for expression in PAYLOAD_INDEX_EXPRESSIONS[table]
    )
    return f"SELECT {counts} FROM {table} NOT INDEXED{where}"  # noqa: S608 -- table and expressions are module constants


async def _evaluates(
    db: aiosqlite.Connection, table: Literal["thought", "edge"], ids: Sequence[str] | None
) -> bool:
    """Return whether the indexed expressions evaluate over ``ids`` (every row if ``None``).

    The rows are reached by their rowid, so a lookup by id stays a seek although the
    table is read with ``NOT INDEXED``.
    """
    if ids is None:
        sql, params = _statement(table, ""), []
    else:
        placeholders = ", ".join("?" for _ in ids)
        sql = _statement(
            table,
            f" WHERE rowid IN (SELECT rowid FROM {table} WHERE {table}_id IN ({placeholders}))",  # noqa: S608 -- table is a literal; the ids are bound
        )
        params = list(ids)
    try:
        cursor = await db.execute(sql, params)
        await cursor.fetchall()
    except sqlite3.OperationalError as exc:
        if _is_unevaluable_json(exc):
            return False
        raise
    return True


async def _has_payload_index(db: aiosqlite.Connection, table: Literal["thought", "edge"]) -> bool:
    """Return whether any index of ``table`` reads a payload column.

    Without one nothing evaluates a payload when a row is updated, deleted or
    replaced, so no value can make those statements fail: a schema older than the
    indexes, or a database mid-recovery with the indexes dropped.
    """
    cursor = await db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND tbl_name = ? AND sql IS NOT NULL "
        "AND (sql LIKE '%provenance%' OR sql LIKE '%metadata_json%') LIMIT 1",
        (table,),
    )
    return await cursor.fetchone() is not None


async def first_unparseable_row(
    db: aiosqlite.Connection,
    table: Literal["thought", "edge"],
    ids: Sequence[str] | None = None,
) -> str | None:
    """Return the first row, in id order, whose indexed payload expressions raise.

    In the common case (no such row) this is one statement over the chosen rows. Only
    when it fails does a further pass narrow the failure down to the first row in id
    order. Nothing is written and no payload content is read out.

    Args:
        db: The connection to check on; inside the transaction of the repair, so the
            check and the write see the same state.
        table: ``"thought"`` or ``"edge"``.
        ids: The rows to check, or ``None`` for every row of the table.

    Returns:
        The id of the first row (ascending) whose indexed expressions raise one of SQLite's
        two errors for a value it cannot evaluate as JSON, or ``None`` when every chosen row
        evaluates (always the case for a table with no such index).

    Raises:
        sqlite3.OperationalError: Any SQLite error other than the two above.

    """
    if not PAYLOAD_INDEX_EXPRESSIONS[table] or not await _has_payload_index(db, table):
        return None
    if ids is None:
        if await _evaluates(db, table, None):
            return None
        cursor = await db.execute(f"SELECT {table}_id FROM {table} ORDER BY {table}_id")  # noqa: S608 -- table is a literal
        ordered = [str(row[0]) for row in await cursor.fetchall()]
    else:
        ordered = sorted(set(ids))
    for start in range(0, len(ordered), _CHUNK):
        chunk = ordered[start : start + _CHUNK]
        if await _evaluates(db, table, chunk):
            continue
        for row_id in chunk:
            if not await _evaluates(db, table, [row_id]):
                return row_id
    return None


async def refuse_unparseable_provenance(
    db: aiosqlite.Connection, thought_ids: Sequence[str] | None
) -> None:
    """Raise a ``repair_blocked`` error if SQLite cannot parse a thought's provenance.

    The check a repair or a restore makes before it writes: an ``UPDATE`` that sets
    ``provenance``, a ``DELETE`` or an ``INSERT OR REPLACE`` of such a row would fail
    inside SQLite. The error names the first such thought, in id order, and
    ``provenance``; it is raised outside every handler, so it carries neither the
    SQLite error as cause nor as context.

    Args:
        db: The connection, inside the transaction of the repair or restore.
        thought_ids: The thoughts the write would change or remove, or ``None`` for
            every thought (``restore --clear``).

    Raises:
        CorruptRecordError: With ``repair_blocked=True``.
        sqlite3.OperationalError: Any SQLite error other than the two mapped ones.

    """
    unparseable = await first_unparseable_row(db, "thought", thought_ids)
    if unparseable is not None:
        raise CorruptRecordError(
            record_kind="thought",
            record_id=unparseable,
            columns=("provenance",),
            cause_types=("OperationalError",),
            repair_blocked=True,
        )
