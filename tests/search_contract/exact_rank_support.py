"""Shared helpers for the tests of the exact-expression ranking in ``search_fts``.

A bare keyword query whose expression gains parts (``well-architected`` also searches
``well`` and ``architected``) returns the thoughts that its own terms match first, then
the thoughts found only through the parts. The tests here need four things:

* small stores whose rows are given as ``(id, essence, content)``, with the fields the
  eligibility tests change (type, lifecycle, priority);
* the keyword statement as it ran before the grouping, so a test can state the raw BM25
  scores and the raw order the grouped statement must start from;
* a record of the statements a search executes and their bound parameters, taken by
  wrapping ``execute`` on the store's connection, so no production code carries a hook;
* the plain statement's text, so a test can tell the grouped statement from it.

Everything runs against in-memory SQLite.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
from typing import TYPE_CHECKING

import aiosqlite

from engrava import SqliteEngravaCore
from engrava.domain.enums import (
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
    ThoughtVisibility,
)
from engrava.domain.models.thought import ThoughtRecord

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Sequence

#: The keyword statement as it ran before a bare query's expression could gain parts.
#: ``{archived}`` is the archived-exclusion clause and ``{filter}`` the caller's clause.
_ORIGINAL_SQL = (
    "SELECT t.thought_id, -bm25(thought_fts) AS score "
    "FROM thought_fts "
    "JOIN thought t ON t.rowid = thought_fts.rowid "
    "WHERE thought_fts MATCH ? "
    "AND (t.expires_at IS NULL OR t.expires_at > ?) "
    "AND NOT (t.thought_type = 'REFLECTION' AND t.lifecycle_status != 'ACTIVE')"
    "{archived} "
    "{filter}"
    "ORDER BY score DESC, t.thought_id ASC "
    "LIMIT ?"
)


@dataclasses.dataclass(frozen=True)
class Doc:
    """A thought to store.

    Args:
        thought_id: The thought's identifier.
        text: Written to both ``essence`` and ``content``, unless ``essence`` is given.
        essence: The ``essence`` when it differs from ``text``.
        thought_type: The thought type.
        priority: The priority, which the filter tests select on.
    """

    thought_id: str
    text: str
    essence: str | None = None
    thought_type: ThoughtType = ThoughtType.OBSERVATION
    priority: Priority = Priority.P2


def _record(doc: Doc) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=doc.thought_id,
        thought_type=doc.thought_type,
        essence=doc.text if doc.essence is None else doc.essence,
        content=doc.text,
        priority=doc.priority,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        confidence=0.8,
        source_type=KnowledgeSource.EXPERIENCE,
        visibility=ThoughtVisibility.SELECTIVE,
    )


@contextlib.asynccontextmanager
async def open_store(docs: Sequence[Doc]) -> AsyncIterator[SqliteEngravaCore]:
    """Open an in-memory store holding ``docs`` in order, and close it afterwards.

    Args:
        docs: The thoughts to create, in insertion order (the order is what a missing
            ``thought_id`` tie-break would fall back to).

    Yields:
        The populated store.
    """
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    store = SqliteEngravaCore(conn)
    await store.ensure_schema()
    try:
        for doc in docs:
            await store.create_thought(_record(doc))
        yield store
    finally:
        await conn.close()


async def mark(
    store: SqliteEngravaCore,
    thought_id: str,
    *,
    lifecycle_status: str | None = None,
    expires_at: str | None = None,
) -> None:
    """Write a thought's lifecycle status or expiry directly.

    The public calls refuse an expiry in the past and enforce the lifecycle's
    transitions; a test needs only the stored state.

    Args:
        store: The store.
        thought_id: The thought to change.
        lifecycle_status: The new ``lifecycle_status``, if given.
        expires_at: The new ``expires_at`` (an ISO instant), if given.
    """
    if lifecycle_status is not None:
        await store._db.execute(
            "UPDATE thought SET lifecycle_status = ? WHERE thought_id = ?",
            (lifecycle_status, thought_id),
        )
    if expires_at is not None:
        await store._db.execute(
            "UPDATE thought SET expires_at = ? WHERE thought_id = ?", (expires_at, thought_id)
        )
    await store._db.commit()


def fillers(count: int = 8) -> list[Doc]:
    """Return ``count`` rows that each hold the single token ``x``.

    Args:
        count: How many rows.

    Returns:
        Rows ``fill-0`` to ``fill-{count-1}``, none of which a query for ``well`` or
        ``a-b`` matches.
    """
    return [Doc(f"fill-{index}", "x") for index in range(count)]


def eight_filler_docs() -> list[Doc]:
    """Return the eight-filler store: the exact token, its parts, the words apart, fillers.

    ``well`` and ``architected`` come before the row that writes them apart, and the
    two single-word rows score alike, so their order is the ``thought_id`` tie-break.

    Returns:
        The rows, in insertion order.
    """
    return [
        Doc("exact", "well-architected"),
        Doc("well", "well"),
        Doc("architected", "architected"),
        Doc("apart", "well architected"),
        *fillers(8),
    ]


async def original_search(
    store: SqliteEngravaCore,
    expression: str,
    *,
    top_k: int = 1000,
    include_archived: bool = False,
    filter_clause: tuple[str, list[object]] | None = None,
    now_iso: str | None = None,
) -> list[tuple[str, float]]:
    """Run the keyword statement as it ran before the grouping.

    Args:
        store: The store to search.
        expression: The ``MATCH`` expression.
        top_k: The limit.
        include_archived: Whether archived rows stay eligible.
        filter_clause: The caller's ``(fragment, params)`` filter, if any.
        now_iso: The expiry instant; the host clock when ``None``.

    Returns:
        ``(thought_id, score)`` in the statement's order.
    """
    archived = "" if include_archived else " AND t.lifecycle_status != 'ARCHIVED'"
    fragment, params = filter_clause if filter_clause is not None else ("", [])
    sql = _ORIGINAL_SQL.format(
        archived=archived, filter=f"AND {fragment} " if filter_clause is not None else ""
    )
    instant = now_iso or datetime.datetime.now(datetime.UTC).isoformat()
    cursor = await store._db.execute(sql, (expression, instant, *params, top_k))
    rows = await cursor.fetchall()
    return [(row["thought_id"], float(row["score"])) for row in rows]


def oracle(
    candidates: list[tuple[str, float]], exact_ids: set[str], top_k: int
) -> list[tuple[str, float]]:
    """Group, cut and scale the candidates the way the keyword arm must.

    Args:
        candidates: ``(id, score)`` for the expanded expression, in score order.
        exact_ids: The ids the exact expression matches.
        top_k: The limit.

    Returns:
        The expected ``(id, score)`` list.
    """
    ordered = [c for c in candidates if c[0] in exact_ids] + [
        c for c in candidates if c[0] not in exact_ids
    ]
    cut = ordered[:top_k]
    exact = [score for thought_id, score in cut if thought_id in exact_ids]
    part = [score for thought_id, score in cut if thought_id not in exact_ids]
    if not exact or not part or max(part) <= min(exact) / 2:
        return cut
    half, top = min(exact) / 2, max(part)
    return [(i, s if i in exact_ids else (s / top) * half) for i, s in cut]


async def expected_grouped(
    store: SqliteEngravaCore,
    own: str,
    expanded: str,
    top_k: int,
    *,
    include_archived: bool = False,
    filter_clause: tuple[str, list[object]] | None = None,
    now_iso: str | None = None,
) -> list[tuple[str, float]]:
    """Return the grouped keyword results from two separate ``MATCH`` runs.

    Args:
        store: The store to search.
        own: The exact expression (the query's own terms).
        expanded: The expression with the added parts.
        top_k: The limit.
        include_archived: Whether archived rows stay eligible.
        filter_clause: The caller's ``(fragment, params)`` filter, if any.
        now_iso: The expiry instant; the host clock when ``None``.

    Returns:
        The expected ``(id, score)`` list.
    """
    candidates = await original_search(
        store,
        expanded,
        include_archived=include_archived,
        filter_clause=filter_clause,
        now_iso=now_iso,
    )
    exact = await original_search(
        store, own, include_archived=include_archived, filter_clause=filter_clause, now_iso=now_iso
    )
    exact_ids = {thought_id for thought_id, _ in exact}
    return oracle(candidates, exact_ids, top_k)


def original_statement(*, include_archived: bool = False, filtered: bool = False) -> str:
    """Return the text of the plain keyword statement a search runs.

    Args:
        include_archived: Whether the call keeps archived rows eligible.
        filtered: Whether the call carries a ``_filter_clause``; the test's clause is
            ``t.priority = ?``.

    Returns:
        The statement, as the plain path executes it.
    """
    return _ORIGINAL_SQL.format(
        archived="" if include_archived else " AND t.lifecycle_status != 'ARCHIVED'",
        filter="AND t.priority = ? " if filtered else "",
    )


#: A caller filter that keeps the priority-``P2`` rows (every :class:`Doc` default).
PRIORITY_P2_FILTER: tuple[str, list[object]] = ("t.priority = ?", ["P2"])


#: Calls that read rows from, or close, a cursor a statement opened.
_CURSOR_CALLS = frozenset({"fetchone", "fetchmany", "fetchall", "close"})


@contextlib.contextmanager
def submitted_statements(store: SqliteEngravaCore) -> Iterator[list[str]]:
    """Record every call the store submits to its connection while the block runs.

    aiosqlite runs each connection and cursor method (``execute``, ``executemany``,
    ``executescript``, ``execute_fetchall``, a cursor's own ``execute``) through the
    connection's ``_execute``, so wrapping it sees every statement a search submits,
    whatever its text: one that starts with a comment, or an ``EXPLAIN``.

    Args:
        store: The store whose connection is wrapped.

    Yields:
        The submitted statements' text in order, with ``<name>`` for any other call
        except a cursor's reads and its close.
    """
    connection = store._db
    real_submit = connection._execute
    submitted: list[str] = []

    async def submit(fn: Callable[..., object], *args: object, **kwargs: object) -> object:
        name = getattr(fn, "__name__", repr(fn))
        if "execute" in name and args and isinstance(args[0], str):
            submitted.append(args[0])
        elif name not in _CURSOR_CALLS:
            submitted.append(f"<{name}>")
        return await real_submit(fn, *args, **kwargs)

    connection._execute = submit  # type: ignore[method-assign]
    try:
        yield submitted
    finally:
        del connection._execute


class StatementTrace:
    """Records every keyword statement a store executes, with its bound parameters.

    Args:
        store: The store whose connection is wrapped.

    Attributes:
        calls: ``(sql, params)`` per keyword statement, in execution order.
    """

    def __init__(self, store: SqliteEngravaCore) -> None:
        self._connection = store._db
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    @contextlib.contextmanager
    def recording(self) -> Iterator[StatementTrace]:
        """Wrap ``execute`` on the connection while the block runs.

        Yields:
            This trace.
        """
        connection = self._connection
        real_execute = connection.execute

        async def execute(sql: str, parameters: Sequence[object] = ()) -> aiosqlite.Cursor:
            if "bm25(thought_fts)" in sql and not sql.startswith("EXPLAIN"):
                self.calls.append((sql, tuple(parameters)))
            return await real_execute(sql, parameters)

        connection.execute = execute  # type: ignore[method-assign]
        try:
            yield self
        finally:
            del connection.execute
