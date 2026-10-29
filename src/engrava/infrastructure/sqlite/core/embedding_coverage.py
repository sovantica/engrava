"""Which thoughts should own a vector, and which do.

One definition of "eligible" and "embedded" for the metrics snapshot (the
counts) and for ``SqliteEngravaCore.backfill_embeddings`` (the work list), so
the number a snapshot reports as missing is the number a backfill works
through.

A thought is **eligible** unless it is a REFLECTION that dreaming wrote:
``thought_type = 'REFLECTION'`` and either ``source_type = 'DREAMING'`` or at
least one outgoing ``CONSOLIDATED_FROM`` edge. Dreaming stores such a
thought's vector as a centroid of its members and owns recomputing it, so its
text is never embedded in its place. A REFLECTION a caller created directly is
eligible like any other thought. A thought is **embedded** when it owns at
least one ``embedding`` row with ``owner_type = 'THOUGHT'``, however many it
owns.

Everything here is read-only and counts in SQL; no row is loaded to be counted.
The SQL fragments refer to the thought table as ``t``. A backfill works through
the missing thoughts oldest first: ``created_at`` (a thought without one sorts
first), then insertion order (the table's ``rowid``) for equal timestamps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import aiosqlite

#: SQL predicate over ``thought t``: the thought should own a vector.
ELIGIBLE_THOUGHT = (
    "NOT (t.thought_type = 'REFLECTION' AND (t.source_type = 'DREAMING' "
    "OR EXISTS (SELECT 1 FROM edge lineage "
    "WHERE lineage.from_thought_id = t.thought_id "
    "AND lineage.edge_type = 'CONSOLIDATED_FROM')))"
)

#: SQL predicate over ``thought t``: the thought owns at least one vector.
OWNS_THOUGHT_VECTOR = (
    "EXISTS (SELECT 1 FROM embedding owned "
    "WHERE owned.owner_id = t.thought_id AND owned.owner_type = 'THOUGHT')"
)

#: ``_metadata`` key holding the model name the store's vectors were made with.
_MODEL_NAME_KEY = "embedding_model_name"

#: ``_metadata`` key holding the width of the store's vectors.
_DIMENSION_KEY = "embedding_dimension"


class BackfillCandidate(NamedTuple):
    """One eligible thought without a vector, as a backfill reads it.

    Attributes:
        thought_id: The thought's ID.
        essence: The essence at the moment of the read.
        content: The content at the moment of the read.
        sort_key: The thought's ``created_at`` (``''`` when it has none).
        row_id: The thought's ``rowid``, which breaks a tie in ``sort_key``.

    """

    thought_id: str
    essence: str
    content: str
    sort_key: str
    row_id: int


async def count_eligible_and_embedded(db: aiosqlite.Connection) -> tuple[int, int]:
    """Count the eligible thoughts and, among them, those that own a vector.

    Args:
        db: The store's connection.

    Returns:
        ``(eligible, embedded)``. ``embedded`` counts eligible thoughts only,
        so ``eligible - embedded`` is the number still without a vector.

    """
    cursor = await db.execute(
        f"SELECT COUNT(*), COALESCE(SUM({OWNS_THOUGHT_VECTOR}), 0) "  # noqa: S608 -- module constants only
        f"FROM thought t WHERE {ELIGIBLE_THOUGHT}"
    )
    row = await cursor.fetchone()
    if row is None:  # pragma: no cover -- an aggregate query always returns a row
        return (0, 0)
    return (int(row[0]), int(row[1]))


async def count_missing(db: aiosqlite.Connection) -> int:
    """Count the eligible thoughts that own no vector.

    Args:
        db: The store's connection.

    Returns:
        The number of eligible thoughts without a vector.

    """
    cursor = await db.execute(
        "SELECT COUNT(*) FROM thought t "  # noqa: S608 -- module constants only
        f"WHERE {ELIGIBLE_THOUGHT} AND NOT {OWNS_THOUGHT_VECTOR}"
    )
    row = await cursor.fetchone()
    return int(row[0]) if row is not None else 0


async def holds_embedding_rows(db: aiosqlite.Connection) -> bool:
    """Return whether the ``embedding`` table holds any row at all.

    Args:
        db: The store's connection.

    Returns:
        ``True`` when at least one ``embedding`` row exists, whoever owns it.

    """
    cursor = await db.execute("SELECT EXISTS (SELECT 1 FROM embedding)")
    row = await cursor.fetchone()
    return row is not None and bool(row[0])


async def read_stored_identity(db: aiosqlite.Connection) -> tuple[str | None, int | None]:
    """Read the embedding model identity the store recorded in ``_metadata``.

    A database from before the ``_metadata`` table existed has no identity to
    read; that is reported as none, not as an error.

    Args:
        db: The store's connection.

    Returns:
        ``(model_name, dimension)``; each is ``None`` when it is not stored.

    """
    cursor = await db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = '_metadata'"
    )
    if await cursor.fetchone() is None:
        return (None, None)
    cursor = await db.execute(
        "SELECT key, value FROM _metadata WHERE key IN (?, ?)",
        (_MODEL_NAME_KEY, _DIMENSION_KEY),
    )
    stored = {str(row[0]): row[1] for row in await cursor.fetchall()}
    model_name = stored.get(_MODEL_NAME_KEY)
    dimension = stored.get(_DIMENSION_KEY)
    return (
        None if model_name is None else str(model_name),
        None if dimension is None else int(dimension),
    )


async def read_backfill_page(
    db: aiosqlite.Connection, *, after: BackfillCandidate | None, size: int
) -> list[BackfillCandidate]:
    """Read the next page of eligible thoughts that own no vector, oldest first.

    The page starts after *after* in the ``(created_at, rowid)`` order, so a
    thought a run could not embed is not read again by the same run.

    Args:
        db: The store's connection.
        after: The last candidate of the previous page, or ``None`` for the
            first page.
        size: The most candidates to return; at least 1.

    Returns:
        Up to *size* candidates, oldest first.

    """
    sql = (
        "SELECT t.thought_id, t.essence, t.content, COALESCE(t.created_at, ''), t.rowid "  # noqa: S608 -- module constants only
        f"FROM thought t WHERE {ELIGIBLE_THOUGHT} AND NOT {OWNS_THOUGHT_VECTOR}"
    )
    params: list[object] = []
    if after is not None:
        sql += (
            " AND (COALESCE(t.created_at, '') > ? "
            "OR (COALESCE(t.created_at, '') = ? AND t.rowid > ?))"
        )
        params += [after.sort_key, after.sort_key, after.row_id]
    sql += " ORDER BY COALESCE(t.created_at, ''), t.rowid LIMIT ?"
    params.append(size)
    cursor = await db.execute(sql, params)
    return [BackfillCandidate(*row) for row in await cursor.fetchall()]


async def read_if_still_missing(
    db: aiosqlite.Connection, thought_id: str
) -> tuple[str, str] | None:
    """Read a thought's current text, if it is still eligible and still has no vector.

    Args:
        db: The store's connection.
        thought_id: The thought to look up.

    Returns:
        ``(essence, content)`` as stored now, or ``None`` when the thought is
        gone, has gained a vector, or is no longer eligible.

    """
    cursor = await db.execute(
        "SELECT t.essence, t.content FROM thought t "  # noqa: S608 -- module constants only
        f"WHERE t.thought_id = ? AND {ELIGIBLE_THOUGHT} AND NOT {OWNS_THOUGHT_VECTOR}",
        (thought_id,),
    )
    row = await cursor.fetchone()
    return None if row is None else (str(row[0]), str(row[1]))
