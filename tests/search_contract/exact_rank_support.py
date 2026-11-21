"""Shared helpers for the tests of the exact-expression ranking in ``search_fts``.

A bare keyword query whose expression gains parts (``well-architected`` also searches
``well`` and ``architected``) returns the thoughts that its own terms match first, each
scoring its own terms' BM25 plus half its parts' BM25, then the thoughts found only
through the parts. The tests here need five things:

* small stores whose rows are given as ``(id, essence, content)``, with the fields the
  eligibility tests change (type, lifecycle, priority);
* the keyword statement as it ran before the grouping, so a test can state the raw BM25
  scores and the raw order the grouped statement must start from;
* the grouped statement as it ran before the parts were weighed, which a part weight of 1
  reproduces up to floating-point rounding;
* a record of the statements a search executes and their bound parameters, taken by
  wrapping ``execute`` on the store's connection, so no production code carries a hook;
* the plain statement's text, so a test can tell the grouped statement from it.

Everything runs against in-memory SQLite.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import re
from typing import TYPE_CHECKING, NamedTuple

import aiosqlite

from engrava import SqliteEngravaCore
from engrava.domain.enums import (
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
    ThoughtVisibility,
)
from engrava.domain.models.thought import MetadataValue, ThoughtRecord
from engrava.infrastructure.sqlite.core.retrieval import _scale_part_only_scores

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


#: The grouped keyword statement as it ran before the parts were weighed: the exact
#: group's rows scored by their BM25 over the whole expression. ``{filter}`` is the
#: caller's clause; the exact expression is bound first.
_UNWEIGHTED_GROUPED_SQL = (
    "SELECT t.thought_id, -bm25(thought_fts) AS score, "
    "thought_fts.rowid IN "
    "(SELECT rowid FROM thought_fts WHERE thought_fts MATCH ?) AS exact_hit "
    "FROM thought_fts "
    "JOIN thought t ON t.rowid = thought_fts.rowid "
    "WHERE thought_fts MATCH ? "
    "AND (t.expires_at IS NULL OR t.expires_at > ?) "
    "AND NOT (t.thought_type = 'REFLECTION' AND t.lifecycle_status != 'ACTIVE')"
    " AND t.lifecycle_status != 'ARCHIVED' "
    "{filter}"
    "ORDER BY exact_hit DESC, score DESC, t.thought_id ASC "
    "LIMIT ?"
)

#: The weight of the added parts inside the exact group, as the tests state it (not
#: read from the implementation, so a change of the constant there is caught).
PART_WEIGHT = 0.5


class Bound(NamedTuple):
    """The leading parameters of a grouped keyword statement, in binding order.

    Args:
        weight: The weight of the parts, as bound (a test checks its type).
        exact: The exact expression.
        parts: The parts expression.
        expanded: The whole expression.
    """

    weight: object
    exact: object
    parts: object
    expanded: object


def limits(sql: str) -> list[str]:
    """Return the operand of every ``LIMIT`` in a statement, in text order.

    Args:
        sql: The statement.

    Returns:
        ``["?"]`` for the plain statement. The grouped statement has two unlimited
        subqueries (``-1``, which keeps SQLite from flattening them) and then the one
        bound limit, so ``["-1", "-1", "?"]``. That holds when no caller filter brings a
        ``LIMIT`` of its own: a compiled metadata filter's key lookup adds ``LIMIT 1``,
        which gives ``["1", "?"]`` for the plain statement and
        ``["-1", "-1", "1", "?"]`` for the grouped one.
    """
    return re.findall(r"LIMIT (-?\d+|\?)", sql)


def bound(params: tuple[object, ...]) -> Bound:
    """Read the weight and the three expressions off a grouped statement's parameters.

    Args:
        params: The parameters the statement was executed with.

    Returns:
        The first four, named, exactly as bound: nothing is coerced.
    """
    weight, exact, parts, expanded = params[:4]
    return Bound(weight, exact, parts, expanded)


@dataclasses.dataclass(frozen=True)
class Doc:
    """A thought to store.

    Args:
        thought_id: The thought's identifier.
        text: Written to both ``essence`` and ``content``, unless ``essence`` is given.
        essence: The ``essence`` when it differs from ``text``.
        thought_type: The thought type.
        priority: The priority, which the filter tests select on.
        metadata: The thought's metadata, which a metadata filter selects on.
        visibility: The thought's visibility column, which a visibility filter selects on.
        valid_from: The start of the thought's valid interval, or ``None`` for open.
        valid_until: The end of the thought's valid interval, or ``None`` for open.
    """

    thought_id: str
    text: str
    essence: str | None = None
    thought_type: ThoughtType = ThoughtType.OBSERVATION
    priority: Priority = Priority.P2
    metadata: dict[str, MetadataValue] | None = None
    visibility: ThoughtVisibility = ThoughtVisibility.SELECTIVE
    valid_from: str | None = None
    valid_until: str | None = None


def _record(doc: Doc) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=doc.thought_id,
        thought_type=doc.thought_type,
        essence=doc.text if doc.essence is None else doc.essence,
        content=doc.text,
        priority=doc.priority,
        metadata={} if doc.metadata is None else doc.metadata,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        confidence=0.8,
        source_type=KnowledgeSource.EXPERIENCE,
        visibility=doc.visibility,
        valid_from=doc.valid_from,
        valid_until=doc.valid_until,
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
    candidates: list[tuple[str, float]],
    own: dict[str, float],
    parts: dict[str, float],
    top_k: int,
    *,
    weight: float = PART_WEIGHT,
) -> list[tuple[str, float]]:
    """Weigh, group, cut and scale the candidates the way the keyword arm must.

    A row the exact expression matches scores its exact BM25 plus ``weight`` times its
    parts' BM25 (``0`` when no part matches it); any other row keeps its BM25 over the
    whole expression. The exact rows come first, each group by score, then
    ``thought_id`` in binary order.

    Args:
        candidates: ``(id, score)`` for the expanded expression.
        own: The score per id under the exact expression alone.
        parts: The score per id under the parts expression alone.
        top_k: The limit.
        weight: The weight of the parts inside the exact group.

    Returns:
        The expected ``(id, score)`` list.
    """
    scored = [
        (i, own[i] + weight * parts.get(i, 0.0) if i in own else whole) for i, whole in candidates
    ]
    scored.sort(key=lambda item: (item[0] not in own, -item[1], item[0]))
    cut = scored[:top_k]
    exact = [score for thought_id, score in cut if thought_id in own]
    part = [score for thought_id, score in cut if thought_id not in own]
    if not exact or not part or max(part) <= min(exact) / 2:
        return cut
    half, top = min(exact) / 2, max(part)
    return [(i, s if i in own else (s / top) * half) for i, s in cut]


async def expected_grouped(
    store: SqliteEngravaCore,
    own: str,
    parts: str,
    expanded: str,
    top_k: int,
    *,
    weight: float = PART_WEIGHT,
    include_archived: bool = False,
    filter_clause: tuple[str, list[object]] | None = None,
    now_iso: str | None = None,
) -> list[tuple[str, float]]:
    """Return the grouped keyword results from three separate ``MATCH`` runs.

    Args:
        store: The store to search.
        own: The exact expression (the query's own terms).
        parts: The parts expression (the added parts alone).
        expanded: The expression with the added parts.
        top_k: The limit.
        weight: The weight of the parts inside the exact group.
        include_archived: Whether archived rows stay eligible.
        filter_clause: The caller's ``(fragment, params)`` filter, if any.
        now_iso: The expiry instant; the host clock when ``None``.

    Returns:
        The expected ``(id, score)`` list.
    """
    runs = [
        dict(
            await original_search(
                store,
                expression,
                include_archived=include_archived,
                filter_clause=filter_clause,
                now_iso=now_iso,
            )
        )
        for expression in (own, parts)
    ]
    candidates = await original_search(
        store,
        expanded,
        include_archived=include_archived,
        filter_clause=filter_clause,
        now_iso=now_iso,
    )
    return oracle(candidates, runs[0], runs[1], top_k, weight=weight)


async def unweighted_grouped_search(
    store: SqliteEngravaCore,
    own: str,
    expanded: str,
    top_k: int,
    *,
    filter_clause: tuple[str, list[object]] | None = None,
) -> list[tuple[str, float]]:
    """Run the grouped keyword statement as it ran before the parts were weighed.

    Args:
        store: The store to search.
        own: The exact expression.
        expanded: The expression with the added parts.
        top_k: The limit.
        filter_clause: The caller's ``(fragment, params)`` filter, if any.

    Returns:
        ``(thought_id, score)`` after the part-only scores were scaled, as the grouped
        statement returned them.
    """
    fragment, params = filter_clause if filter_clause is not None else ("", [])
    sql = _UNWEIGHTED_GROUPED_SQL.format(
        filter=f"AND {fragment} " if filter_clause is not None else ""
    )
    instant = datetime.datetime.now(datetime.UTC).isoformat()
    cursor = await store._db.execute(sql, (own, expanded, instant, *params, top_k))
    rows = await cursor.fetchall()
    return _scale_part_only_scores(
        [(row["thought_id"], float(row["score"])) for row in rows],
        [bool(row["exact_hit"]) for row in rows],
    )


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
