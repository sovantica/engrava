"""RetrievalEngine -- hybrid, vector and full-text search for ``SqliteEngravaCore``.

Holds every search entry point (``recall``, ``search_similar``,
``search_fts``, ``search_hybrid``, ``search_reflections_only``) and the private
methods only they call. The facade keeps each entry point's signature and
docstring, with a one-line body that delegates here (see ``engrava_core.py``'s
stubs), so a caller, and an ``SqliteEngravaCore`` subclass overriding one of
the five, work with the facade's methods.

Retrieval is read-only: no method here opens, commits or rolls back a
transaction, so none is on the architecture test's allow-list, unlike the
schema migrator.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import math
import struct
from typing import TYPE_CHECKING, TypeVar

import numpy as np
import numpy.typing as npt

from engrava.domain._page_bounds import require_non_negative_bound
from engrava.domain.enums import EdgeType, LifecycleStatus, Priority, ThoughtType, ThoughtVisibility
from engrava.domain.exceptions import (
    CorruptRecordError,
    InvalidRecencyArgumentError,
    RecencyModeConflictError,
    VectorDimensionMismatchError,
)
from engrava.domain.models.filters import compile_effective_predicate, compile_path_read
from engrava.infrastructure.sqlite.core import _search_notices
from engrava.infrastructure.sqlite.core._logging import CORE_LOGGER_NAME
from engrava.infrastructure.sqlite.core._task_flags import _SUPPRESS_SEARCH_METRICS
from engrava.infrastructure.sqlite.core.collapse import (
    _normalize_collapse_key,
    _retain_ranked_by_unit,
)
from engrava.infrastructure.sqlite.core.embedding_roles import _embed_query
from engrava.infrastructure.sqlite.core.fts_query import (
    _bare_fts_expressions_with_parts,
    _fts_exact_expression,
    _fts_parts_expression,
    _normalize_fts_query,
)
from engrava.infrastructure.sqlite.core.scoring import (
    _normalize_min_max,
    _parse_recency_now,
    _parse_row_timestamp,
    _select_top_scored,
    _sort_scored_descending,
)

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterable, Sequence

    from engrava.domain.models.filters import MetadataFilter, ValidTime, VisibilityQueryFilter
    from engrava.domain.models.search import HybridSearchResult
    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

logger = logging.getLogger(CORE_LOGGER_NAME)

# The exact vector arm scores the fetched rows in chunks whose float64 form is
# about this many bytes, so the scoring working set is one fixed chunk and not a
# multiple of the corpus.
_SCORE_CHUNK_BYTES = 4 * 1024 * 1024

# A scoring pass over at least this many float32 components (about 4 MiB of
# vectors) runs in a worker thread so it does not hold the event loop.
_SCORE_THREAD_COMPONENTS = 2**20

# The weight of a hyphenated word's added parts inside the exact group of a
# grouped keyword statement: a row's score there is ``own + weight * parts``.
_FTS_PART_WEIGHT = 0.5


def _score_rows_chunked(
    blobs: Sequence[bytes],
    dimension: int,
    query_arr: npt.NDArray[np.float64],
    q_norm: float,
) -> npt.NDArray[np.float64]:
    """Return the cosine similarity of every blob row to the query, one chunk at a time.

    Each row is decoded as native ``float32``, widened to ``float64`` and scored
    with an elementwise product and a sum along that row only (no BLAS matrix
    product and no fused reduction, whose summation order can change with the
    dimension), so a row's score does not depend on the other rows or on the
    chunk size. A row with a zero norm scores ``0.0``.
    Pure computation: nothing here touches a connection, so it can run in a
    worker thread.

    Args:
        blobs: One ``dimension * 4``-byte native-endian ``float32`` blob per row.
        dimension: Components per row, at least 1.
        query_arr: The query as a ``float64`` vector of ``dimension`` components.
        q_norm: The query's norm, positive.

    Returns:
        One ``float64`` score per blob, in blob order.

    """
    count = len(blobs)
    scores = np.empty(count, dtype=np.float64)
    chunk_rows = max(1, _SCORE_CHUNK_BYTES // (dimension * 8))
    for start in range(0, count, chunk_rows):
        stop = min(start + chunk_rows, count)
        chunk = (
            np.frombuffer(b"".join(blobs[start:stop]), dtype=np.float32)
            .reshape(stop - start, dimension)
            .astype(np.float64)
        )
        norms = np.sqrt((chunk * chunk).sum(axis=1))
        dot_products = (chunk * query_arr).sum(axis=1)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        scores[start:stop] = np.where(norms > 0.0, dot_products / (safe_norms * q_norm), 0.0)
    return scores


def _query_vector_is_degenerate(query_vector: list[float]) -> bool:
    """Return whether a query vector has no usable cosine direction.

    Cosine similarity is only defined for a vector with a positive, finite
    magnitude. Three shapes have none, and every one of them would otherwise
    make the vector arm *silently* return an empty result (an empty match is
    indistinguishable from "the corpus had no neighbours"):

    * an **empty** vector (no components at all);
    * an **all-zero** vector — a zero magnitude has no direction, and the
      canonical way one arises is auto-embedding empty/stop-word-only text;
    * a vector carrying a **non-finite** component (``NaN``/``±inf``), which a
      provider should never emit but which a caller can pass directly and which
      poisons the whole dot product into ``NaN``.

    These are surfaced through
    :attr:`SqliteEngravaCore.vector_arm_degradation_count` rather than raised,
    because — unlike a wrong *dimension* — a degenerate vector is a run-time
    query-quality condition, not a structural contract violation. The caller
    checks the declared dimension first, so an empty vector reaches this check
    only on a store that declares no embedding dimension.

    Args:
        query_vector: The query embedding to inspect.

    Returns:
        ``True`` when the vector is empty, all-zero, or non-finite; ``False``
        for any vector with at least one finite non-zero component.

    """
    if not query_vector:
        return True
    saw_nonzero = False
    for value in query_vector:
        if not math.isfinite(value):
            return True
        if value != 0.0:
            saw_nonzero = True
    return not saw_nonzero


def _archived_exclusion_sql(*, column: str, include_archived: bool) -> str:
    """Return an ``AND``-prefixed clause excluding archived rows, or empty string.

    Archived thoughts (``lifecycle_status = 'ARCHIVED'``) are removed from the
    default retrieval candidate set — the same eligibility class as expired rows
    and retired REFLECTIONs — so a forgotten thought stops surfacing without
    being deleted. The exclusion is reversible: ``restore_thought`` flips the row
    back to ``ACTIVE`` (eligible again), and an ``include_archived`` query
    re-admits archived rows for this call without restoring them.

    The clause is deliberately narrow — it drops only ``ARCHIVED`` rows and never
    touches the independent retired-REFLECTION freshness floor (a retired
    REFLECTION stays excluded even under ``include_archived=True``, because its
    ``!= 'ACTIVE'`` guard is a separate ``AND``-ed condition).

    Args:
        column: The ``lifecycle_status`` column reference to gate — e.g.
            ``"t.lifecycle_status"`` for a query that aliases ``thought`` as
            ``t``, or ``"lifecycle_status"`` for an unaliased table.
        include_archived: When ``True`` the escape hatch is engaged and this
            returns the empty string (archived rows stay eligible); when
            ``False`` (the default retrieval behaviour) it returns the exclusion
            fragment.

    Returns:
        ``" AND {column} != 'ARCHIVED'"`` when excluding archived rows, otherwise
        the empty string.

    """
    if include_archived:
        return ""
    return f" AND {column} != '{LifecycleStatus.ARCHIVED.value}'"


def _fts_search_sql(*, grouped: bool, archived_sql: str, filter_sql: str) -> str:
    """Return the keyword search statement, with or without the exact-match group.

    The plain statement (``grouped=False``) matches one expression and orders by
    BM25, then ``thought_id``. The grouped one is for a bare query whose expression
    gained parts. The outer ``MATCH`` is the whole expression (the candidates), and
    two ``LEFT JOIN`` subqueries over the whole table (``essence`` and ``content``,
    unlimited) give each candidate ``own``, its ``-bm25`` over the exact
    expression (the query's own terms), and ``parts``, its ``-bm25`` over the added
    parts alone. A row ``own`` matches is in the exact group (``exact_hit``) and
    scores ``own + weight * parts``, with ``0`` for ``parts`` when no part matches
    it; BM25 sums over the OR-ed phrases independently, so at ``weight = 1`` that is
    the row's ``-bm25`` over the whole expression up to floating-point rounding (the
    two sums add in a different order, so a near-tie of two rows can order
    differently). Any other row is found only through the parts and scores its
    ``-bm25`` over the whole expression, which for it is the parts' alone. The order
    is the exact group first, then the score the statement returns (the weighted one
    in the exact group, the raw one among the part-only rows), then ``thought_id``,
    so the ``LIMIT`` never gives a part-only row a slot ahead of an exact match.
    Every filter stays in the outer ``WHERE``, so the group is judged on the rows
    that can be returned.

    Parameters bind in statement order: the weight (grouped only), the exact
    expression (grouped only), the parts expression (grouped only), the whole
    expression, the expiry instant, the filter parameters, the limit.

    Args:
        grouped: ``True`` for the statement with the exact-match group.
        archived_sql: The archived-exclusion clause (see
            :func:`_archived_exclusion_sql`).
        filter_sql: The ``AND``-prefixed caller filter, or the empty string.

    Returns:
        The SQL text.

    """
    # bm25() returns negative values; negate so higher = more relevant.
    score_sql = (
        "CASE WHEN own.rid IS NULL THEN -bm25(thought_fts) "
        "ELSE own.score + ? * COALESCE(parts.score, 0) END AS score, "
        "own.rid IS NOT NULL AS exact_hit"
        if grouped
        else "-bm25(thought_fts) AS score"
    )
    # ``LIMIT -1 OFFSET 0`` is no limit. It keeps SQLite from flattening the two
    # subqueries into the outer join, where each one reopens its FTS5 ``MATCH`` for
    # every candidate row (measured on a store of 6000 thoughts: about 167 ms
    # without the hint and 5 ms with it). With the hint each runs at most once, and
    # the join compares rowids.
    join_sql = (
        "LEFT JOIN (SELECT rowid AS rid, -bm25(thought_fts) AS score FROM thought_fts "
        "WHERE thought_fts MATCH ? LIMIT -1 OFFSET 0) AS own ON own.rid = thought_fts.rowid "
        "LEFT JOIN (SELECT rowid AS rid, -bm25(thought_fts) AS score FROM thought_fts "
        "WHERE thought_fts MATCH ? LIMIT -1 OFFSET 0) AS parts ON parts.rid = thought_fts.rowid "
        if grouped
        else ""
    )
    order_sql = (
        "ORDER BY exact_hit DESC, score DESC, t.thought_id ASC "
        if grouped
        else "ORDER BY score DESC, t.thought_id ASC "
    )
    return (
        f"SELECT t.thought_id, {score_sql} "  # noqa: S608
        "FROM thought_fts "
        "JOIN thought t ON t.rowid = thought_fts.rowid "
        f"{join_sql}"
        "WHERE thought_fts MATCH ? "
        "AND (t.expires_at IS NULL OR t.expires_at > ?) "
        # Freshness floor: retired REFLECTIONs are excluded so a stale
        # synthesis does not out-rank fresh relevant thoughts.
        "AND NOT (t.thought_type = 'REFLECTION' AND t.lifecycle_status != 'ACTIVE')"
        # Archived-exclusion: forgotten (archived) thoughts leave the default
        # candidate set unless the caller opts in via include_archived.
        f"{archived_sql} "
        f"{filter_sql}"
        # Deterministic total order: the exact matches first (grouped only), then
        # the score, then canonical thought_id.
        f"{order_sql}"
        "LIMIT ?"
    )


def _fts_search_request(
    expression: str,
    exact: str | None,
    parts: str | None,
    *,
    archived_sql: str,
    filter_sql: str,
    tail: tuple[object, ...],
) -> tuple[str, tuple[object, ...]]:
    """Return the statement and its parameters for one keyword ``MATCH`` attempt.

    Args:
        expression: The expression to ``MATCH``.
        exact: The exact expression when ``expression`` gained parts, else ``None``
            (the plain statement runs).
        parts: The parts expression when ``expression`` gained parts, else ``None``;
            given exactly when ``exact`` is.
        archived_sql: The archived-exclusion clause.
        filter_sql: The ``AND``-prefixed caller filter, or the empty string.
        tail: The parameters after the expressions: the expiry instant, the filter
            parameters and the limit.

    Returns:
        The SQL text and its bound parameters, in statement order.

    """
    sql = _fts_search_sql(
        grouped=exact is not None, archived_sql=archived_sql, filter_sql=filter_sql
    )
    if exact is None:
        return sql, (expression, *tail)
    return sql, (_FTS_PART_WEIGHT, exact, parts, expression, *tail)


def _fts_search_results(rows: Iterable[sqlite3.Row], *, grouped: bool) -> list[tuple[str, float]]:
    """Return ``(thought_id, score)`` for the rows of a keyword statement.

    A plain statement's scores are its raw BM25 values. A grouped one's rows arrive
    with the exact matches first, each scoring its own terms' BM25 plus the part
    weight times its parts' BM25 (see :func:`_fts_search_sql`).

    Args:
        rows: The statement's rows: ``thought_id`` and ``score``, and ``exact_hit``
            when ``grouped``.
        grouped: ``True`` when the statement was the grouped one.

    Returns:
        The ids with their scores, in the rows' order; the part-only scores of a
        grouped statement scaled as described below.

    """
    fetched = list(rows)
    results = [(row["thought_id"], float(row["score"])) for row in fetched]
    if not grouped:
        return results
    return _scale_part_only_scores(results, [bool(row["exact_hit"]) for row in fetched])


def _scale_part_only_scores(
    results: Sequence[tuple[str, float]], exact_hits: Sequence[bool]
) -> list[tuple[str, float]]:
    """Scale the part-only scores of a grouped keyword statement's rows.

    The rows arrive with the exact matches first. When the returned rows hold both
    groups, ``m`` is the lowest score of the exact matches and ``M`` the highest
    score of the part-only rows; if ``M > m / 2`` every part-only score ``s``
    becomes ``(s / M) * (m / 2)``, so the group's highest is exactly ``m / 2`` and
    its order is kept (two scores can become equal; the rows are not re-sorted).
    Otherwise, and when the rows hold one group, no score changes: a score is
    never raised. ``M > m / 2`` with ``m`` positive (``-bm25`` is positive) keeps
    ``M`` non-zero.

    Args:
        results: The rows' ids and scores, exact matches first; a part-only row's is
            its raw BM25 value.
        exact_hits: Per row, whether the exact expression matches it.

    Returns:
        The ids with their scores, in the rows' order.

    """
    exact_scores = [score for (_, score), hit in zip(results, exact_hits, strict=True) if hit]
    part_scores = [score for (_, score), hit in zip(results, exact_hits, strict=True) if not hit]
    if not exact_scores or not part_scores:
        return list(results)
    half_of_lowest_exact = min(exact_scores) / 2
    highest_part = max(part_scores)
    if highest_part <= half_of_lowest_exact:
        return list(results)
    return [
        (thought_id, score if hit else (score / highest_part) * half_of_lowest_exact)
        for (thought_id, score), hit in zip(results, exact_hits, strict=True)
    ]


def _compile_scoped_search_predicate(
    filters: MetadataFilter | None,
    visibility: VisibilityQueryFilter | None,
    *,
    thought_type: str | None,
    lifecycle_status: str | None,
    priority: str | None,
    metadata_column: str,
    enum_column_prefix: str,
    thought_visibility: str | None = None,
    exclude_thought_visibility: str | None = None,
    valid_time: ValidTime | None = None,
) -> tuple[str, list[object]] | None:
    """Combine the column predicate and the guarded metadata predicate for one alias.

    ``thought_type`` / ``lifecycle_status`` / ``priority`` compile to exact
    equality on the thought's own enum columns -- the same semantics
    ``list_thoughts`` already has -- ``AND``-ed with each other and with the
    effective ``filters`` / ``visibility`` predicate. ``thought_visibility`` and
    ``exclude_thought_visibility`` are the ``visibility`` column's ``=`` and
    ``!=`` (the semantics of ``list_thoughts(visibility=, exclude_visibility=)``),
    and ``valid_time`` is the valid-time predicate over ``valid_from`` /
    ``valid_until``; each is one more column term. The combined fragment is
    ``<column predicate> AND <guarded metadata predicate>`` when both exist:
    the column predicate sits **outside** the ``json_valid`` guard
    :func:`compile_effective_predicate` wraps the metadata half in, so a
    column-only filter still matches a row whose ``metadata_json`` is
    malformed.

    Args:
        filters: Optional metadata conjunction, forwarded to
            :func:`compile_effective_predicate`.
        visibility: Optional bounded visibility group, forwarded to
            :func:`compile_effective_predicate`.
        thought_type: Optional exact-equality filter on the ``thought_type``
            column.
        lifecycle_status: Optional exact-equality filter on the
            ``lifecycle_status`` column.
        priority: Optional exact-equality filter on the ``priority`` column.
        metadata_column: SQL column expression holding the metadata JSON
            document for this alias (e.g. ``t.metadata_json``).
        enum_column_prefix: SQL prefix for the thought's own columns at this
            alias (e.g. ``t.``, or ``""`` for an unaliased ``thought`` query).
        thought_visibility: Optional exact-equality filter on the ``visibility``
            column, already validated against ``ThoughtVisibility``.
        exclude_thought_visibility: Optional inequality filter on the
            ``visibility`` column, already validated.
        valid_time: Optional valid-time predicate over ``valid_from`` /
            ``valid_until``.

    Returns:
        A ``(sql_fragment, params)`` pair ready to ``AND`` into a ``WHERE``
        clause, or ``None`` when nothing constrains anything (column filters,
        ``filters`` and ``visibility`` all absent), so the caller can preserve
        the exact unfiltered query path.

    """
    column_terms: list[str] = []
    column_params: list[object] = []
    if thought_type is not None:
        column_terms.append(f"{enum_column_prefix}thought_type = ?")
        column_params.append(thought_type)
    if lifecycle_status is not None:
        column_terms.append(f"{enum_column_prefix}lifecycle_status = ?")
        column_params.append(lifecycle_status)
    if priority is not None:
        column_terms.append(f"{enum_column_prefix}priority = ?")
        column_params.append(priority)
    if thought_visibility is not None:
        column_terms.append(f"{enum_column_prefix}visibility = ?")
        column_params.append(thought_visibility)
    if exclude_thought_visibility is not None:
        column_terms.append(f"{enum_column_prefix}visibility != ?")
        column_params.append(exclude_thought_visibility)
    if valid_time is not None:
        valid_time_fragment, valid_time_params = valid_time.compile(
            column_prefix=enum_column_prefix
        )
        column_terms.append(valid_time_fragment)
        column_params.extend(valid_time_params)

    metadata_predicate = compile_effective_predicate(filters, visibility, column=metadata_column)

    if not column_terms:
        return metadata_predicate
    column_fragment = " AND ".join(column_terms)
    if metadata_predicate is None:
        return (column_fragment, column_params)
    metadata_fragment, metadata_params = metadata_predicate
    return (
        f"({column_fragment}) AND ({metadata_fragment})",
        [*column_params, *metadata_params],
    )


def _validate_archived_lifecycle_filter(
    lifecycle_status: str | None, *, include_archived: bool
) -> None:
    """Reject ``lifecycle_status="ARCHIVED"`` without the ``include_archived`` escape hatch.

    Shared by :meth:`RetrievalEngine.search_hybrid` and :meth:`RetrievalEngine.recall`
    so the rejection happens **before either entry point issues any query** --
    including ``recall``'s own recency-nudge ``SELECT COUNT(*) FROM thought``
    probe, which runs ahead of its delegation into ``search_hybrid`` and would
    otherwise execute before this check ever ran. Without ``include_archived``,
    every candidate path already excludes ``ARCHIVED`` rows
    (``_archived_exclusion_sql``), so an explicit ``lifecycle_status="ARCHIVED"``
    column filter would otherwise compile to a predicate the archived-exclusion
    clause makes permanently unsatisfiable -- a silent always-empty result
    rather than a clear rejection.

    Args:
        lifecycle_status: The caller's ``lifecycle_status`` argument, checked
            verbatim (no normalisation).
        include_archived: The caller's ``include_archived`` argument.

    Raises:
        ValueError: If ``lifecycle_status == "ARCHIVED"`` and ``include_archived``
            is falsy.

    """
    if lifecycle_status == LifecycleStatus.ARCHIVED.value and not include_archived:
        msg = "lifecycle_status='ARCHIVED' requires include_archived=True to search archived rows"
        raise ValueError(msg)


def _resolve_thought_visibility(
    value: ThoughtVisibility | str | None, *, argument: str
) -> str | None:
    """Return a ``visibility`` column filter value as the stored string, or ``None``.

    A ``ThoughtVisibility`` member and its string spelling both name the stored
    value; any other string is refused at argument time, before any query,
    rather than compiled into a predicate that can match nothing.

    Args:
        value: The caller's ``thought_visibility`` or ``exclude_thought_visibility``.
        argument: That argument's name, for the error message.

    Returns:
        The stored string (``"private"``, ``"selective"`` or ``"public"``), or
        ``None`` when ``value`` is ``None``.

    Raises:
        ValueError: If ``value`` is neither ``None`` nor a ``ThoughtVisibility``
            member or its string value.

    """
    if value is None:
        return None
    try:
        return ThoughtVisibility(value).value
    except ValueError as exc:
        allowed = ", ".join(repr(member.value) for member in ThoughtVisibility)
        msg = f"{argument} must be a ThoughtVisibility or one of {allowed}, got {value!r}"
        raise ValueError(msg) from exc


#: Thought-count above which :meth:`SqliteEngravaCore.recall` emits a one-time
#: DEBUG nudge when called without ``current_cycle`` (so the recency signal is
#: silently inactive). Below this the omission is unremarkable; past it, a store
#: large enough to benefit from recency that never receives a cycle is worth a
#: single diagnostic breadcrumb (never a warning, never repeated).
_RECENCY_NUDGE_THRESHOLD = 25
#: Default transaction-time recency half-life, in wall-clock seconds (7 days).
#: Kept as a name for the re-export; the engine reads the value from
#: ``SearchConfig.recency_now_half_life_seconds`` (a test pins the two equal), which
#: a store without a configuration takes from ``SearchConfig()``. Override per call
#: via ``recency_now_half_life`` or store-wide via that field.
_DEFAULT_RECENCY_NOW_HALF_LIFE_SECONDS = 604800
#: Deterministic minimum transaction-time recency score. A row whose transaction
#: timestamp is missing or malformed (legacy / imported data) is treated as
#: maximally old and scores this — never a crash and never a host-clock read.
_MIN_RECENCY_SCORE = 0.0
#: Absolute upper bound on the over-fetch of the sqlite-vec (vec0) arm: how many
#: neighbours it may pull *beyond* the pool the caller asked for, before the
#: live-row post-filter runs. The vec0 backend can only filter expired/retired
#: rows *after* its ``LIMIT``, so it over-fetches the pool by
#: ``vec0_overfetch_factor`` to give the filter a deeper window to survive from.
#: ``search_hybrid`` may also have widened the pool by ``collapse_pool_factor``;
#: those are two ways to widen one pull, so the pull is the larger of the two
#: (see ``search_similar``), never their product. The cap bounds the over-fetch
#: term only: a caller that asks for more than the cap still gets that many
#: neighbours fetched, never fewer.
_VEC0_OVERFETCH_CAP = 500
#: The largest ``k`` this code sends to the sqlite-vec ``vec0`` virtual table in
#: a nearest-neighbour query. A pull above it is answered by the exact NumPy arm
#: instead.
_VEC0_K_LIMIT = 4096
#: Maximum host parameters bound into a single ``... IN (?, ?, …)`` statement.
#: SQLite's historical compile-time default for ``SQLITE_MAX_VARIABLE_NUMBER``
#: is 999; batched ``IN`` fetches chunk their id lists to this size.
_SQLITE_MAX_VARS = 999

_IdT = TypeVar("_IdT")


def _id_chunks(ids: Iterable[_IdT], *, other_values: int = 0, copies: int = 1) -> list[list[_IdT]]:
    """Split an id list into chunks that one statement can bind.

    SQLite limits the values a statement may bind: ``_SQLITE_MAX_VARS`` is the
    floor of that limit across builds (999 before 3.32). A statement that lists ids
    in ``IN (...)`` keeps its ids, together with every other value it binds, inside
    that budget, so a long list is run as several statements and their results merged.

    Args:
        ids: The ids to bind. A duplicate is dropped (the first of each is kept, in
            input order): an ``IN`` list has no use for it, and it must not count
            twice across a chunk boundary.
        other_values: How many values the statement binds besides its ids (an
            instant, filter values, a row cap).
        copies: How many times the statement binds each chunk (two for a statement
            whose two arms both list the ids).

    Returns:
        Lists of ``(_SQLITE_MAX_VARS - other_values) // copies`` ids each, and at least
        one; the last may be shorter. Empty when ``ids`` is. When the other values
        alone fill the budget (a metadata filter or a collapse key with that many
        values) a chunk holds one id and SQLite's own limit decides, as it did before:
        the ids never add to the overflow, and no splitting of the ids can remove it.

    """
    size = max(1, (_SQLITE_MAX_VARS - other_values) // copies)
    unique = list(dict.fromkeys(ids))
    return [unique[start : start + size] for start in range(0, len(unique), size)]


class RetrievalEngine:
    """Hybrid, vector and full-text search for ``SqliteEngravaCore``.

    Holds only the facade reference (read live, never copied -- the
    facade's connection can be replaced at runtime, so a copied reference
    would keep reading a stale one), exactly like every other collaborator.
    It declares no owned state of its own: every piece of mutable state its
    methods touch (counters, caches, the embedding provider) lives on the
    facade and is read and written through ``self._core``.
    """

    def __init__(self, core: SqliteEngravaCore) -> None:
        self._core = core

    async def recall(
        self,
        query: str,
        *,
        top_k: int = 10,
        current_cycle: int | None = None,
        recency_now: str | None = None,
        recency_now_half_life: int | None = None,
        thought_type: str | None = None,
        lifecycle_status: str | None = None,
        priority: str | None = None,
        filters: MetadataFilter | None = None,
        visibility: VisibilityQueryFilter | None = None,
        valid_time: ValidTime | None = None,
        thought_visibility: ThoughtVisibility | str | None = None,
        exclude_thought_visibility: ThoughtVisibility | str | None = None,
        collapse_key: str | Sequence[str] | None = None,
        collapse_max_per_unit: int | None = None,
        include_archived: bool = False,
    ) -> HybridSearchResult:
        """Body of :meth:`SqliteEngravaCore.recall`; see its docstring."""
        # Refused before the recency-nudge probe below runs its own query.
        require_non_negative_bound("top_k", top_k)

        # The ARCHIVED escape hatch, checked here too -- before any query --
        # so this rejection reaches the caller before the recency-nudge probe
        # below ever runs. Delegating into search_hybrid alone is not enough:
        # that call happens AFTER the nudge's own SELECT COUNT(*), so without
        # this, recall(..., lifecycle_status="ARCHIVED") would execute SQL
        # before raising. See _validate_archived_lifecycle_filter's docstring.
        _validate_archived_lifecycle_filter(lifecycle_status, include_archived=include_archived)
        # The visibility strings are refused here for the same reason: search_hybrid
        # below checks them too, but only after the nudge's own query.
        _resolve_thought_visibility(thought_visibility, argument="thought_visibility")
        _resolve_thought_visibility(
            exclude_thought_visibility, argument="exclude_thought_visibility"
        )

        # The nudge fires only when there is genuinely no recency source: no
        # explicit cycle, no configured provider, AND no transaction-time
        # ``recency_now``. With any of those set, recency is (or can be) active
        # via ``search_hybrid``, so the "you forgot current_cycle" breadcrumb
        # would mislead. With none of them (the default), the nudge can fire.
        if (
            current_cycle is None
            and recency_now is None
            and self._core._cycle_provider is None
            and not self._core._recency_nudge_emitted
        ):
            count_cursor = await self._core._db.execute("SELECT COUNT(*) FROM thought")
            count_row = await count_cursor.fetchone()
            total = int(count_row[0]) if count_row is not None else 0
            if total > _RECENCY_NUDGE_THRESHOLD:
                self._core._recency_nudge_emitted = True
                logger.debug(
                    "recall() called without current_cycle on a store of %d thoughts; "
                    "passing current_cycle enables the recency signal so recent thoughts "
                    "rank higher",
                    total,
                )
        return await self._core.search_hybrid(
            query_text=query,
            top_k=top_k,
            current_cycle=current_cycle,
            recency_now=recency_now,
            recency_now_half_life=recency_now_half_life,
            thought_type=thought_type,
            lifecycle_status=lifecycle_status,
            priority=priority,
            filters=filters,
            visibility=visibility,
            valid_time=valid_time,
            thought_visibility=thought_visibility,
            exclude_thought_visibility=exclude_thought_visibility,
            collapse_key=collapse_key,
            collapse_max_per_unit=collapse_max_per_unit,
            include_archived=include_archived,
        )

    async def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 10,
        threshold: float = 0.0,
        *,
        include_archived: bool = False,
        filters: MetadataFilter | None = None,
        _filter_clause: tuple[str, list[object]] | None = None,
        _pool_before_collapse: int | None = None,
        _expiry_now: str | None = None,
    ) -> list[tuple[str, float]]:
        """Body of :meth:`SqliteEngravaCore.search_similar`; see its docstring."""
        require_non_negative_bound("top_k", top_k)
        # The public ``filters`` is compiled against the arm's ``t`` alias and
        # joins any internal clause, so either one (or both) forces the exact
        # path and is applied before cosine and ``top_k``.
        public_clause = compile_effective_predicate(filters, None, column="t.metadata_json")
        if public_clause is not None:
            _filter_clause = (
                public_clause
                if _filter_clause is None
                else (
                    f"({_filter_clause[0]}) AND ({public_clause[0]})",
                    [*_filter_clause[1], *public_clause[1]],
                )
            )

        import time as _time  # noqa: PLC0415

        _t_start = _time.perf_counter()

        # --- Query-vector contract guard (backend-agnostic, pre-dispatch) ---
        # Enforced once here so both the vec0 and the numpy arm share identical
        # semantics. Order matters: a wrong dimension is checked first, so a
        # structurally invalid vector is rejected regardless of its magnitude (a
        # wrong-length all-zero vector is a dimension error, not a degeneracy).
        # A degenerate vector (empty/all-zero/non-finite) then degrades to an
        # empty result surfaced via the read-only degradation counter, rather
        # than silently returning [] as an ordinary "no neighbours" answer.
        expected_dim = self._core._declared_embedding_dimension()
        if expected_dim is not None and len(query_vector) != expected_dim:
            raise VectorDimensionMismatchError(expected=expected_dim, actual=len(query_vector))
        if _query_vector_is_degenerate(query_vector):
            self._core._vector_arm_degradation_count += 1
            await self._core._metrics.record_search_latency(
                (_time.perf_counter() - _t_start) * 1000
            )
            return []

        if self._core._vector_backend is not None and _filter_clause is None:
            # Bounded over-fetch: vec0 applies its k/LIMIT *before* we can drop
            # expired/retired rows (the live-row filter is a post-MATCH join),
            # so fetching only ``top_k`` would under-fill whenever any of the
            # nearest ``top_k`` neighbours turn out to be non-live. Fetch a
            # bounded multiple instead, filter, sort, then trim to ``top_k`` so
            # the trim keeps the highest-similarity *live* rows. The deeper live
            # pool feeds the hybrid-fusion vector arm more completely; for
            # stores containing expired/retired rows this can shift the fused
            # order. A window that was full and still leaves fewer than ``top_k``
            # live rows is not trusted: the exact NumPy arm answers (below).
            from engrava.config import (  # noqa: PLC0415 -- deferred: the config module imports this one
                SearchConfig as _SearchConfig,
            )

            overfetch_factor = (self._core._search_config or _SearchConfig()).vec0_overfetch_factor
            # One widened pull, not two multiplied: ``top_k`` already carries any
            # collapse widening, and the over-fetch widens the pool as it was
            # before that, so the pull is the larger of the two and never below
            # ``top_k``.
            pool = top_k if _pool_before_collapse is None else _pool_before_collapse
            effective_fetch = max(top_k, min(pool * overfetch_factor, _VEC0_OVERFETCH_CAP))
            if effective_fetch <= _VEC0_K_LIMIT:
                window = await self._core._vector_backend.search(
                    self._core._db,
                    query_vector,
                    effective_fetch,
                    threshold,
                )
                if window is not None:
                    filtered = await self._filter_expired_results(
                        window,
                        include_archived=include_archived,
                        _expiry_now=_expiry_now,
                    )
                    filtered = _sort_scored_descending(filtered)[:top_k]
                    if len(filtered) >= top_k or window.exhausted:
                        await self._core._metrics.record_search_latency(
                            (_time.perf_counter() - _t_start) * 1000
                        )
                        return filtered
            # The exact search answers, from the embedding table, and the sqlite-vec
            # answer is discarded: the index is not current (a write that did not
            # mirror it, or a table that is gone), the pull is above the ``k``
            # sqlite-vec accepts, or the window was full and its live rows are fewer
            # than ``top_k``. A window the index exhausted, or whose farthest row the
            # threshold rejected, is complete as it is, even when short.
        results = await self._search_similar_numpy(
            query_vector,
            top_k,
            threshold,
            include_archived=include_archived,
            _filter_clause=_filter_clause,
            _expiry_now=_expiry_now,
        )
        await self._core._metrics.record_search_latency((_time.perf_counter() - _t_start) * 1000)
        return results

    async def _filter_expired_results(
        self,
        results: list[tuple[str, float]],
        *,
        include_archived: bool = False,
        _expiry_now: str | None = None,
    ) -> list[tuple[str, float]]:
        """Keep only results that positively resolve to a live, eligible thought.

        Used as a post-filter for search backends (e.g. sqlite-vec) that
        cannot natively exclude ineligible rows in their queries. Under the
        rule that a vector is owned by a live thought, a vec0 hit is only
        ever as trustworthy as the ``embedding`` row it was resolved through,
        and that row can outlive its thought on a schema predating the
        core-12 cascade — so this filter does not compute what to *remove*
        from an otherwise-trusted list. It computes what it can **positively
        confirm** — a ``thought`` row that exists, is not expired, is not a
        retired REFLECTION, and (unless ``include_archived``) is not
        archived — and keeps only that. An id absent from ``thought``
        entirely, including a deleted thought whose ``embedding`` row was
        never cleaned up, resolves no confirming row and is dropped by
        construction rather than by a case this filter has to remember to
        add: **absence is a positive exclusion, not an incidental miss.**

        Args:
            results: List of ``(thought_id, similarity_score)`` pairs.
            include_archived: When ``False`` (the default) archived thoughts
                are never confirmed eligible; when ``True`` they may be (the
                retired-REFLECTION, expiry, and existence gates still apply).
            _expiry_now: Internal. The instant an ``expires_at`` is compared
                with, as a canonical UTC ISO-8601 string. ``None`` reads the
                host clock for this call. Supplied by :meth:`search_hybrid`.

        Returns:
            The subset of ``results`` whose thought positively confirms as
            live and eligible under the current gates.

        """
        if not results:
            return results
        now = (
            _expiry_now
            if _expiry_now is not None
            else datetime.datetime.now(datetime.UTC).isoformat()
        )
        ids = [r[0] for r in results]
        # Positive form: keep-form archived gate (``!= 'ARCHIVED'``), matching
        # the arm WHERE clauses.
        archived_clause = (
            ""
            if include_archived
            else f" AND lifecycle_status != '{LifecycleStatus.ARCHIVED.value}'"
        )
        eligible_ids: set[str] = set()
        # The expiry instant is bound once with each chunk of ids.
        for chunk in _id_chunks(ids, other_values=1):
            placeholders = ",".join("?" * len(chunk))
            cursor = await self._core._db.execute(
                f"SELECT thought_id FROM thought "  # noqa: S608
                f"WHERE thought_id IN ({placeholders}) "
                f"AND (expires_at IS NULL OR expires_at > ?) "
                f"AND NOT (thought_type = 'REFLECTION' AND lifecycle_status != 'ACTIVE')"
                f"{archived_clause}",
                [*chunk, now],
            )
            eligible_ids.update(row["thought_id"] for row in await cursor.fetchall())
        if not eligible_ids:
            return []
        return [(tid, score) for tid, score in results if tid in eligible_ids]

    async def _search_similar_numpy(
        self,
        query_vector: list[float],
        top_k: int = 10,
        threshold: float = 0.0,
        *,
        include_archived: bool = False,
        _filter_clause: tuple[str, list[object]] | None = None,
        _expiry_now: str | None = None,
    ) -> list[tuple[str, float]]:
        """Brute-force cosine similarity search (numpy-batched).

        The arm order is mandatory (and the reason a metadata filter forces
        this exhaustive path): SQL-filter the eligible rows, compute cosine
        over **all** of them, then apply top-k. A ``LIMIT`` before cosine
        would surface wrong neighbours.

        Args:
            query_vector: Query embedding vector.
            top_k: Maximum number of results.
            threshold: Exclusive lower bound on the cosine similarity: a
                candidate is kept only when its similarity is strictly greater
                than ``threshold``.
            include_archived: When ``False`` (the default) archived thoughts are
                excluded from the candidate rows before cosine; when ``True``
                they remain eligible.
            _filter_clause: Internal. A compiled ``(sql_fragment, params)``
                metadata predicate (referencing ``t.metadata_json``) injected
                into the ``WHERE`` so cosine runs only over eligible rows.
            _expiry_now: Internal. The instant an ``expires_at`` is compared
                with, as a canonical UTC ISO-8601 string. ``None`` reads the
                host clock for this call. Supplied by :meth:`search_hybrid`.

        Returns:
            List of ``(thought_id, similarity_score)`` sorted descending
            (ties broken by ``thought_id`` ascending).

        """
        filter_sql = ""
        filter_params: list[object] = []
        if _filter_clause is not None:
            filter_fragment, filter_params = _filter_clause
            filter_sql = f"AND {filter_fragment} "
        archived_sql = _archived_exclusion_sql(
            column="t.lifecycle_status",
            include_archived=include_archived,
        )

        # One worker operation runs the statement and fetches every row
        # (``execute_fetchall``), so a write by another task on this connection
        # cannot land between the two and leave a result that mixes both states.
        fetched = await self._core._db.execute_fetchall(
            "SELECT e.owner_id, e.dimension, e.vector_blob "  # noqa: S608
            "FROM embedding e "
            "JOIN thought t ON e.owner_id = t.thought_id "
            "WHERE e.owner_type = 'THOUGHT' "
            "AND (t.expires_at IS NULL OR t.expires_at > ?) "
            # Freshness floor: a retired REFLECTION (an orphan archived once
            # its cluster left the active set) must not over-recall on its
            # now-stale centroid. Only REFLECTIONs are gated on lifecycle
            # here; other thought types keep their existing recall behaviour.
            "AND NOT (t.thought_type = 'REFLECTION' AND t.lifecycle_status != 'ACTIVE')"
            # Archived-exclusion: forgotten (archived) thoughts leave the default
            # candidate set unless the caller opts in via include_archived.
            f"{archived_sql} "
            f"{filter_sql}",
            (
                _expiry_now
                if _expiry_now is not None
                else datetime.datetime.now(datetime.UTC).isoformat(),
                *filter_params,
            ),
        )
        rows = list(fetched)
        if not rows:
            return []

        query_arr = np.asarray(query_vector, dtype=np.float64)
        q_norm = float(np.linalg.norm(query_arr))
        if q_norm == 0.0:
            # Defense-in-depth: an all-zero (zero-norm) query vector has no
            # cosine direction. ``search_similar`` already intercepts every
            # degenerate vector at its boundary and increments the degradation
            # counter, so this branch is not reached on that path; it guards a
            # direct/internal call from dividing by a zero norm below.
            return []

        owner_ids = [str(row["owner_id"]) for row in rows]
        # The dtype is **native-endian** ``np.float32`` (the exact byte layout
        # ``store_embedding`` writes with native ``struct.pack(f"{dim}f", ...)``),
        # so a decode is bit-identical to the per-row ``struct.unpack`` decode
        # below on every platform. When the rows agree on ``dimension`` and every
        # blob has its full length, they are decoded and scored chunk by chunk. If
        # a blob is missing/short (a corrupt or truncated row) or a row has
        # another dimension, the per-row decode below raises.
        first_dimension = int(rows[0]["dimension"])
        if len(query_vector) != first_dimension:
            # Typed rejection instead of an opaque numpy ``matmul`` ValueError.
            # Reached whenever no vector backend is configured, whether or not
            # an embedding provider is: ``search_similar``'s boundary guard
            # compares ``query_vector`` against ``_declared_embedding_dimension()``
            # — the provider's *current* dimension, not what a corpus's rows
            # actually stored — so it lets a query through here whenever it
            # matches the provider's current setting even if the stored rows
            # were embedded at a different dimension. This check compares
            # against the *stored* dimension instead, so it is what actually
            # catches a corpus written under one dimension being queried after
            # the provider's own has since changed.
            raise VectorDimensionMismatchError(expected=first_dimension, actual=len(query_vector))
        expected_bytes = first_dimension * 4
        blobs = [row["vector_blob"] for row in rows]
        uniform = first_dimension > 0 and all(
            int(row["dimension"]) == first_dimension and len(blob) == expected_bytes
            for row, blob in zip(rows, blobs, strict=True)
        )
        scores: npt.NDArray[np.float64]
        if uniform:
            # Decode and score in bounded chunks (``_score_rows_chunked``): no
            # joined byte string and no float64 matrix of the whole pool. A large
            # pool is scored in a worker thread so it does not hold the event
            # loop; the thread only computes, it never touches the connection.
            if len(rows) * first_dimension >= _SCORE_THREAD_COMPONENTS:
                scores = await asyncio.to_thread(
                    _score_rows_chunked, blobs, first_dimension, query_arr, q_norm
                )
            else:
                scores = _score_rows_chunked(blobs, first_dimension, query_arr, q_norm)
        else:
            # A missing or short blob, or a row of another dimension: every such
            # input ends in an exception here (``struct.error`` or ``ValueError``).
            vectors: list[list[float]] = [
                list(struct.unpack(f"{int(row['dimension'])}f", blob))
                for row, blob in zip(rows, blobs, strict=True)
            ]
            matrix = np.asarray(vectors, dtype=np.float64)
            norms = np.linalg.norm(matrix, axis=1)
            dot_products = matrix @ query_arr
            safe_norms = np.where(norms > 0.0, norms, 1.0)
            scores = np.where(norms > 0.0, dot_products / (safe_norms * q_norm), 0.0)

        # Cosine over all eligible rows is complete; threshold, order and cut to
        # top-k in the deterministic total order, without sorting the rows that
        # cannot make the cut.
        return _select_top_scored(owner_ids, scores, threshold, top_k)

    # ------------------------------------------------------------------
    # Full-text search (FTS5 + BM25)
    # ------------------------------------------------------------------

    async def search_fts(
        self,
        query: str,
        top_k: int = 10,
        *,
        include_archived: bool = False,
        _filter_clause: tuple[str, list[object]] | None = None,
        _expiry_now: str | None = None,
    ) -> list[tuple[str, float]]:
        """Body of :meth:`SqliteEngravaCore.search_fts`; see its docstring."""
        require_non_negative_bound("top_k", top_k)

        import time as _time  # noqa: PLC0415
        from sqlite3 import OperationalError  # noqa: PLC0415

        _t_start = _time.perf_counter()
        if not query or not query.strip():
            await self._core._metrics.record_search_latency(
                (_time.perf_counter() - _t_start) * 1000
            )
            return []

        if not self._core._fts_probed:
            await self._core._probe_fts()

        if not self._core._fts_available:
            await self._core._metrics.record_search_latency(
                (_time.perf_counter() - _t_start) * 1000
            )
            return []

        # A bare query whose expression gained parts also gives the exact
        # expression (its own terms without the parts): the rows it matches rank
        # first, each weighing the parts expression (the added parts alone) by
        # _FTS_PART_WEIGHT. An expert query runs its normalized expression
        # ungrouped, and so does a bare one that adds no part.
        normalized_query = _normalize_fts_query(query)
        exact_query = _fts_exact_expression(query)
        parts_query = _fts_parts_expression(query)
        if not normalized_query:
            # The query held no indexable term (e.g. only punctuation); an empty
            # MATCH string is a syntax error in FTS5, so short-circuit to empty.
            await self._core._metrics.record_search_latency(
                (_time.perf_counter() - _t_start) * 1000
            )
            return []

        filter_sql = ""
        filter_params: list[object] = []
        if _filter_clause is not None:
            filter_fragment, filter_params = _filter_clause
            # Injected before LIMIT: out-of-filter rows never consume the
            # arm's budget. ``filter_fragment`` is its own json_valid-guarded
            # CASE expression, safe to AND in directly.
            filter_sql = f"AND {filter_fragment} "

        archived_sql = _archived_exclusion_sql(
            column="t.lifecycle_status",
            include_archived=include_archived,
        )
        now_iso = (
            _expiry_now
            if _expiry_now is not None
            else datetime.datetime.now(datetime.UTC).isoformat()
        )

        request_tail = (now_iso, *filter_params, top_k)

        try:
            cursor = await self._core._db.execute(
                *_fts_search_request(
                    normalized_query,
                    exact_query,
                    parts_query,
                    archived_sql=archived_sql,
                    filter_sql=filter_sql,
                    tail=request_tail,
                )
            )
            rows = await cursor.fetchall()
        except OperationalError as exc:
            # The primary MATCH is invalid FTS5. This branch is REACHABLE by
            # real input, by design: a *balanced* quoted phrase carrying
            # adjacent hazardous punctuation (e.g. ``"forum"?``) classifies as
            # expert, so its primary normalization is a deliberate — but
            # invalid — expert expression. The counter therefore *does* increment
            # for real queries; it is a designed, surfaced recovery, not a
            # "never happens" guard. Surface the failure via the counter, then
            # recover instead of silently degrading: re-normalize the *original*
            # query through the bare (sanitizing) path -- whose output is
            # a syntactically valid MATCH (unsafe characters dropped, wildcards
            # collapsed to legal prefix markers, and any exposed uppercase
            # AND/OR/NOT phrase-quoted so FTS5 cannot read it as an operator) —
            # and retry the MATCH once with it.
            self._core._fts_match_failure_count += 1
            # No query text and no ``exc_info``: SQLite's own FTS5 syntax error
            # names the offending token (e.g. ``fts5: syntax error near
            # "AND"``), which can quote content straight out of the query. A
            # digest was considered and rejected: an unsalted hash of a short,
            # low-entropy search query (often one or two words) is a
            # dictionary lookup away from the plaintext, not a one-way
            # fingerprint. Log only non-content facts -- length, the
            # exception's type, and SQLite's own error name -- so an operator
            # still sees that a fallback happened, how often, and what kind of
            # error caused it.
            logger.warning(
                "FTS MATCH failed for a query of length %d; retrying via "
                "sanitized bare-mode fallback [error type=%s, sqlite error=%s]",
                len(normalized_query),
                type(exc).__name__,
                getattr(exc, "sqlite_errorname", None),
            )
            fallback_query, fallback_exact_query, fallback_parts_query = (
                _bare_fts_expressions_with_parts(query)
            )
            if not fallback_query:
                await self._core._metrics.record_search_latency(
                    (_time.perf_counter() - _t_start) * 1000
                )
                return []
            # The retry has its own exact expression, the fallback's own bare
            # terms without the parts it added, and its own parts expression.
            exact_query = fallback_exact_query
            try:
                cursor = await self._core._db.execute(
                    *_fts_search_request(
                        fallback_query,
                        exact_query,
                        fallback_parts_query,
                        archived_sql=archived_sql,
                        filter_sql=filter_sql,
                        tail=request_tail,
                    )
                )
                rows = await cursor.fetchall()
            except OperationalError as exc:  # pragma: no cover - unreachable for real input
                # Effectively unreachable for real input — unlike the primary
                # failure above, which is a designed, counted recovery. The bare
                # path emits only sanitized, wildcard-collapsed, operator-quoted
                # OR-terms, so its MATCH is expected to be valid FTS5. This is
                # defense-in-depth against an
                # unforeseen residual only: degrade to no FTS hits rather than
                # propagate.
                #
                # Same content discipline as the primary failure above: no
                # query text, no ``exc_info`` (SQLite's own error message can
                # quote the offending token), and no digest either -- an
                # unsalted hash of a short query is reversible by dictionary
                # lookup. Length, exception type and SQLite's error name only.
                logger.warning(
                    "FTS bare-mode fallback also failed for a query of length %d; "
                    "returning no FTS results [error type=%s, sqlite error=%s]",
                    len(fallback_query),
                    type(exc).__name__,
                    getattr(exc, "sqlite_errorname", None),
                )
                await self._core._metrics.record_search_latency(
                    (_time.perf_counter() - _t_start) * 1000
                )
                return []
        results = _fts_search_results(rows, grouped=exact_query is not None)
        await self._core._metrics.record_search_latency((_time.perf_counter() - _t_start) * 1000)
        return results

    def _resolve_hybrid_defaults(
        self,
        *,
        fts_weight: float | None,
        vector_weight: float | None,
        recency_weight: float | None,
        recency_half_life: int | None,
        priority_weight: float | None = None,
        graph_weight: float | None = None,
    ) -> tuple[float, float, float, int, float, float]:
        """Resolve per-call hybrid settings against configured defaults.

        Args:
            fts_weight: Optional per-call FTS weight override.
            vector_weight: Optional per-call vector weight override.
            recency_weight: Optional per-call recency weight override.
            recency_half_life: Optional per-call recency half-life override.
            priority_weight: Optional per-call priority weight override.
            graph_weight: Optional per-call graph signal weight override.

        Returns:
            Resolved ``(fts_weight, vector_weight, recency_weight,
            recency_half_life, priority_weight, graph_weight)``.

        Raises:
            ValueError: If any weight is negative or half-life is invalid.

        """
        # One source for every fallback: a store with no SearchConfig resolves
        # exactly SearchConfig()'s own field defaults, never a literal that could
        # drift from them (see SearchConfig in engrava.config).
        from engrava.config import (  # noqa: PLC0415 -- deferred: the config module imports this one
            SearchConfig as _SearchConfig,
        )

        search_config = self._core._search_config or _SearchConfig()

        resolved_fts_weight = (
            fts_weight if fts_weight is not None else search_config.default_fts_weight
        )
        resolved_vector_weight = (
            vector_weight if vector_weight is not None else search_config.default_vector_weight
        )
        resolved_recency_weight = (
            recency_weight if recency_weight is not None else search_config.default_recency_weight
        )
        resolved_recency_half_life = (
            recency_half_life if recency_half_life is not None else search_config.recency_half_life
        )
        resolved_priority_weight = (
            priority_weight
            if priority_weight is not None
            else search_config.default_priority_weight
        )
        resolved_graph_weight = (
            graph_weight if graph_weight is not None else search_config.default_graph_weight
        )

        if resolved_fts_weight < 0.0:
            msg = "fts_weight must be non-negative"
            raise ValueError(msg)
        if resolved_vector_weight < 0.0:
            msg = "vector_weight must be non-negative"
            raise ValueError(msg)
        if resolved_recency_weight < 0.0:
            msg = "recency_weight must be non-negative"
            raise ValueError(msg)
        if resolved_recency_half_life < 1:
            msg = "recency_half_life must be a positive integer"
            raise ValueError(msg)
        if resolved_priority_weight < 0.0:
            msg = "priority_weight must be non-negative"
            raise ValueError(msg)
        if resolved_graph_weight < 0.0:
            msg = "graph_weight must be non-negative"
            raise ValueError(msg)

        return (
            resolved_fts_weight,
            resolved_vector_weight,
            resolved_recency_weight,
            resolved_recency_half_life,
            resolved_priority_weight,
            resolved_graph_weight,
        )

    @staticmethod
    def _redistribute_hybrid_weights(
        *,
        fts_active: bool,
        vector_active: bool,
        recency_active: bool,
        priority_active: bool = False,
        graph_active: bool = False,
        fts_weight: float,
        vector_weight: float,
        recency_weight: float,
        priority_weight: float = 0.0,
        graph_weight: float = 0.0,
    ) -> tuple[float, float, float, float, float]:
        """Redistribute disabled-signal weights across active components."""
        active_weight = 0.0
        if fts_active:
            active_weight += fts_weight
        if vector_active:
            active_weight += vector_weight
        if recency_active:
            active_weight += recency_weight
        if priority_active:
            active_weight += priority_weight
        if graph_active:
            active_weight += graph_weight

        if active_weight == 0.0:
            return (0.0, 0.0, 0.0, 0.0, 0.0)

        return (
            (fts_weight / active_weight) if fts_active else 0.0,
            (vector_weight / active_weight) if vector_active else 0.0,
            (recency_weight / active_weight) if recency_active else 0.0,
            (priority_weight / active_weight) if priority_active else 0.0,
            (graph_weight / active_weight) if graph_active else 0.0,
        )

    async def _load_recency_scores(
        self,
        *,
        thought_ids: set[str],
        current_cycle: int,
        recency_half_life: int,
    ) -> dict[str, float]:
        """Load recency scores for a candidate set of thought IDs."""
        if not thought_ids:
            return {}

        decay_rate = math.log(2) / recency_half_life
        rows: list[sqlite3.Row] = []
        for chunk in _id_chunks(thought_ids):
            placeholders = ", ".join("?" for _ in chunk)
            sql = (
                f"SELECT thought_id, updated_cycle FROM thought "  # noqa: S608
                f"WHERE thought_id IN ({placeholders})"
            )
            cursor = await self._core._db.execute(sql, chunk)
            rows.extend(await cursor.fetchall())

        scores: dict[str, float] = {}
        for row in rows:
            thought_id = row["thought_id"]
            updated_cycle = int(row["updated_cycle"])
            age = max(current_cycle - updated_cycle, 0)
            scores[thought_id] = math.exp(-decay_rate * age)
        return scores

    async def _load_transaction_recency_scores(
        self,
        *,
        thought_ids: set[str],
        now: datetime.datetime,
        half_life_seconds: float,
    ) -> dict[str, float]:
        """Load transaction-time recency scores for a candidate set of thought IDs.

        The transaction-time analogue of :meth:`_load_recency_scores`: each row's
        freshness is measured from its ``updated_at`` (falling back to
        ``created_at`` when ``updated_at`` is ``NULL``) against the
        caller-supplied ``now`` instant, in wall-clock seconds — the store reads
        no host clock. The score is
        ``exp(-ln2 * age_seconds / half_life_seconds)`` with
        ``age_seconds = max((now - ts), 0)`` (a future-dated row clamps to age
        ``0``), the same exponential-half-life shape the cycle scorer uses.

        A row whose timestamp is missing or malformed (legacy / imported data)
        scores the deterministic minimum (:data:`_MIN_RECENCY_SCORE`) — treated
        as maximally old, never a crash.

        Args:
            thought_ids: Candidate thought IDs to score.
            now: The caller-supplied "now" instant, already UTC-normalised.
            half_life_seconds: Positive wall-clock half-life, in seconds.

        Returns:
            Mapping of ``thought_id`` to a recency score in ``[0.0, 1.0]``.

        """
        if not thought_ids:
            return {}

        decay_rate = math.log(2) / half_life_seconds
        rows: list[sqlite3.Row] = []
        for chunk in _id_chunks(thought_ids):
            placeholders = ", ".join("?" for _ in chunk)
            sql = (
                f"SELECT thought_id, updated_at, created_at FROM thought "  # noqa: S608
                f"WHERE thought_id IN ({placeholders})"
            )
            cursor = await self._core._db.execute(sql, chunk)
            rows.extend(await cursor.fetchall())

        scores: dict[str, float] = {}
        for row in rows:
            thought_id = str(row["thought_id"])
            raw_ts = row["updated_at"] if row["updated_at"] is not None else row["created_at"]
            ts = _parse_row_timestamp(raw_ts)
            if ts is None:
                scores[thought_id] = _MIN_RECENCY_SCORE
                continue
            age_seconds = max((now - ts).total_seconds(), 0.0)
            scores[thought_id] = math.exp(-decay_rate * age_seconds)
        return scores

    async def _load_priority_scores(
        self,
        *,
        thought_ids: set[str],
    ) -> dict[str, float]:
        """Load priority-boost scores for a candidate set of thought IDs.

        Maps each thought's ``priority`` enum value to a boost
        multiplier defined in ``SearchConfig``.  Thoughts whose
        priority is ``NULL`` or unknown receive a neutral score of
        ``0.0``.

        Args:
            thought_ids: Candidate thought IDs to score.

        Returns:
            Mapping of ``thought_id`` → priority boost score in
            ``[0.0, 1.0]``.

        """
        if not thought_ids:
            return {}

        from engrava.config import (  # noqa: PLC0415 -- deferred: the config module imports this one
            SearchConfig as _SearchConfig,
        )

        search_config = self._core._search_config or _SearchConfig()
        boost_map: dict[str, float] = {
            Priority.P1: search_config.priority_boost_p1,
            Priority.P2: search_config.priority_boost_p2,
            Priority.P3: search_config.priority_boost_p3,
            Priority.P4: search_config.priority_boost_p4,
        }

        rows: list[sqlite3.Row] = []
        for chunk in _id_chunks(thought_ids):
            placeholders = ", ".join("?" for _ in chunk)
            sql = (
                f"SELECT thought_id, priority FROM thought "  # noqa: S608
                f"WHERE thought_id IN ({placeholders})"
            )
            cursor = await self._core._db.execute(sql, chunk)
            rows.extend(await cursor.fetchall())

        scores: dict[str, float] = {}
        for row in rows:
            thought_id = row["thought_id"]
            priority_val = row["priority"]
            scores[thought_id] = boost_map.get(priority_val, 0.0)
        return scores

    async def _fetch_candidate_adjacency(
        self,
        all_ids: list[str],
        *,
        max_neighbors: int,
        now_iso: str | None = None,
        _filter_clause: tuple[str, list[object]] | None = None,
    ) -> dict[str, list[tuple[str, float]]]:
        """Fetch each candidate's top-``max_neighbors`` 1-hop neighbours, bounded in SQL.

        The candidate-ID list is queried in chunks sized so that one query binds
        no more than ``_SQLITE_MAX_VARS`` values when the candidate pool is large:
        each chunk is bound twice (once per ``UNION ALL`` arm), next to the
        instants, edge types, filter values and neighbour cap the query also
        binds (see :func:`_id_chunks`). Each chunk's query:

        1. Builds every ``(candidate, neighbour, weight)`` triple touching a
           candidate in that chunk, from either edge direction, leaving out
           self-edges, edges whose ``valid_until`` is at or before now and
           ``SUPERSEDES`` edges (an excluded edge never takes a neighbour
           slot).
        2. Ranks each candidate's triples by ``weight`` descending (ties
           broken by ``edge_id`` for a deterministic order) with a single
           ``ROW_NUMBER() OVER (PARTITION BY candidate_id ...)`` — one window
           per candidate across *both* directions combined, not one per
           direction, so a candidate with strong edges on both sides isn't
           handed up to ``2 * max_neighbors`` rows.
        3. Keeps only rows within the per-candidate rank cutoff, so no more
           than ``max_neighbors`` rows per candidate ever cross back into
           Python — the SQL layer enforces the bound, not a Python-side
           ``sorted(...)[:max_neighbors]`` slice applied after everything
           was already fetched.

        With a metadata predicate (``_filter_clause``) the neighbour must also
        satisfy it, inside both arms and before the ranking: a neighbour the
        filter excludes never takes one of the ``max_neighbors`` slots, so it
        cannot push an included neighbour out of a candidate's list.

        Chunking also fixes cross-chunk double-counting as a structural
        property rather than a post-hoc deduplication step: a candidate ID
        belongs to exactly one chunk (the chunks are a strict partition of
        ``all_ids``), and each chunk's query only ranks/returns rows for
        *its own* candidates — a candidate's neighbour list is therefore
        computed by exactly one chunk's query, however many other chunks'
        `IN` predicates an edge touching it also happens to satisfy.

        Args:
            all_ids: Candidate thought IDs to fetch adjacent edges for.
            max_neighbors: Maximum neighbours kept per candidate, combined
                across both edge directions.
            now_iso: The instant an edge's ``valid_until`` is judged against.
                ``None`` reads the clock once for this call; a search passes
                the instant it also gives the reflection-source expansion.
            _filter_clause: Internal. A compiled ``(sql_fragment, params)``
                metadata predicate (referencing the bare ``metadata_json``
                column of ``thought``). A neighbour that fails it is left out
                before the per-candidate rank cutoff. ``None`` keeps the query
                as it is without a filter.

        Returns:
            Mapping of candidate thought_id to its bounded, weight-ordered
            ``(neighbour_id, edge_weight)`` list.

        """
        adjacency: dict[str, list[tuple[str, float]]] = {}
        # One instant for the whole call, so every chunk judges validity alike.
        if now_iso is None:
            now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        # The metadata predicate tests the neighbour end of each arm: the
        # ``to`` end of the first arm, the ``from`` end of the second. A
        # correlated ``EXISTS`` probes the neighbour by its primary key, only
        # for the edges the arm already matched.
        filter_params: list[object] = []
        outgoing_filter_sql = ""
        incoming_filter_sql = ""
        if _filter_clause is not None:
            filter_fragment, filter_params = _filter_clause
            outgoing_filter_sql = (
                "  AND EXISTS (SELECT 1 FROM thought "  # noqa: S608
                f"WHERE thought_id = edge.to_thought_id AND {filter_fragment}) "
            )
            incoming_filter_sql = (
                "  AND EXISTS (SELECT 1 FROM thought "  # noqa: S608
                f"WHERE thought_id = edge.from_thought_id AND {filter_fragment}) "
            )
        # Per query: the chunk twice (one per arm), the instant and the lineage edge
        # type twice each, the filter values twice and the neighbour cap once. The ids
        # go in sorted, so the chunks cover ascending ranges and the candidates are
        # added in the order one query over every id would return them.
        other_values = 5 + 2 * len(filter_params)
        for chunk in _id_chunks(sorted(set(all_ids)), other_values=other_values, copies=2):
            placeholders = ", ".join("?" for _ in chunk)
            # The exclusions sit inside both arms, before ``ROW_NUMBER()``: an
            # edge that cannot boost never takes one of the ``max_neighbors``
            # slots. A self-edge would also match both arms (counting twice for
            # the one thought it touches), an invalidated edge
            # (``valid_until`` at or before now) is no longer true, and a
            # ``SUPERSEDES`` edge records a replacement, not an association: a
            # boost across it would lift the replaced thought whenever its
            # successor matches. So does a neighbour the metadata predicate
            # excludes: a foreign row must not take a slot from an included one.
            sql = (
                "WITH matched AS ("  # noqa: S608
                "  SELECT from_thought_id AS candidate_id, to_thought_id AS neighbour_id, "
                "         weight, edge_id "
                f"  FROM edge WHERE from_thought_id IN ({placeholders}) "
                "  AND from_thought_id != to_thought_id "
                "  AND (valid_until IS NULL OR valid_until > ?) "
                "  AND edge_type != ? "
                f"{outgoing_filter_sql}"
                "  UNION ALL "
                "  SELECT to_thought_id AS candidate_id, from_thought_id AS neighbour_id, "
                "         weight, edge_id "
                f"  FROM edge WHERE to_thought_id IN ({placeholders}) "
                "  AND from_thought_id != to_thought_id "
                "  AND (valid_until IS NULL OR valid_until > ?) "
                "  AND edge_type != ? "
                f"{incoming_filter_sql}"
                ") "
                "SELECT candidate_id, neighbour_id, weight FROM ("
                "  SELECT candidate_id, neighbour_id, weight, "
                "         ROW_NUMBER() OVER ("
                "             PARTITION BY candidate_id ORDER BY weight DESC, edge_id"
                "         ) AS rn "
                "  FROM matched "
                ") WHERE rn <= ? "
                "ORDER BY candidate_id, weight DESC"
            )
            lineage = EdgeType.SUPERSEDES.value
            params: list[object] = [
                *chunk,
                now_iso,
                lineage,
                *filter_params,
                *chunk,
                now_iso,
                lineage,
                *filter_params,
                max_neighbors,
            ]
            cursor = await self._core._db.execute(sql, params)
            rows = await cursor.fetchall()
            for r in rows:
                candidate_id = str(r["candidate_id"])
                neighbour_id = str(r["neighbour_id"])
                weight = float(r["weight"])
                adjacency.setdefault(candidate_id, []).append((neighbour_id, weight))
        return adjacency

    async def _load_graph_signal(
        self,
        *,
        candidate_scores: dict[str, float],
        graph_edge_decay: float,
        max_neighbors: int,
        now_iso: str | None = None,
        _filter_clause: tuple[str, list[object]] | None = None,
    ) -> dict[str, float]:
        """Compute 1-hop-weighted graph boost for candidate thoughts.

        For each candidate, look up its 1-hop neighbours via edges.
        If a neighbour is also in the candidate pool, propagate its
        semantic base score (``max(fts, vector)``) weighted by
        ``edge.weight * graph_edge_decay``.

        Only content signals (FTS and vector) propagate
        through the graph.  Priority, recency, and graph scores are
        excluded.

        Args:
            candidate_scores: Semantic-only base scores
                (``max(fts, vector)`` per thought) for each candidate.
            graph_edge_decay: Decay factor applied to neighbour boost.
            max_neighbors: Maximum neighbours to consider per candidate.
            now_iso: The instant an edge's ``valid_until`` is judged against,
                forwarded to :meth:`_fetch_candidate_adjacency`.
            _filter_clause: Internal. A compiled ``(sql_fragment, params)``
                metadata predicate, forwarded to
                :meth:`_fetch_candidate_adjacency` so a neighbour the filter
                excludes never takes a neighbour slot.

        Returns:
            Mapping of thought_id to graph boost value.

        """
        if not candidate_scores:
            return {}

        all_ids = list(candidate_scores.keys())
        adjacency = await self._fetch_candidate_adjacency(
            all_ids, max_neighbors=max_neighbors, now_iso=now_iso, _filter_clause=_filter_clause
        )

        # Compute boost per candidate — the adjacency fetched above is
        # already bounded to `max_neighbors` per candidate and ordered by
        # weight, so no further Python-side sorting or slicing is needed.
        boosts: dict[str, float] = {}
        for cid in all_ids:
            boost = 0.0
            for neighbour_id, edge_weight in adjacency.get(cid, []):
                neighbour_base = candidate_scores.get(neighbour_id, 0.0)
                boost += edge_weight * neighbour_base * graph_edge_decay
            if boost > 0.0:
                boosts[cid] = boost

        return boosts

    async def _find_healthy_reflection_seeds(
        self,
        *,
        combined: dict[str, float],
        expansion_top_n: int,
        reflection_source_ceiling: int,
        now_iso: str | None = None,
        _filter_clause: tuple[str, list[object]] | None = None,
    ) -> list[str]:
        """Return top-ranked REFLECTION IDs from ``combined`` that pass the ceiling guard.

        Preserves score order from ``combined`` (SQL ``IN (…)`` does not guarantee
        row order, so the result is re-ranked against the original scores).
        REFLECTIONs with more ``CONSOLIDATED_FROM`` sources than
        ``reflection_source_ceiling`` are excluded to guard against giant-cluster
        pathology. With a metadata predicate, only the sources that pass it count
        toward the ceiling: a source the filter excludes cannot make a
        REFLECTION ineligible. A source whose lineage edge has ended
        (``valid_until`` at or before ``now_iso``) does not count either.

        Args:
            combined: Current score mapping (thought_id → score).
            expansion_top_n: Maximum number of healthy REFLECTION seeds to return.
            reflection_source_ceiling: Skip REFLECTIONs with strictly more
                ``CONSOLIDATED_FROM`` sources than this threshold.
            now_iso: The instant a lineage edge's ``valid_until`` is judged
                against. ``None`` reads the clock once for this call.
            _filter_clause: Internal. A compiled ``(sql_fragment, params)``
                metadata predicate (referencing the bare ``metadata_json``
                column of ``thought``); only sources that pass it are counted.

        Returns:
            Ordered list of healthy REFLECTION IDs (best-scored first),
            up to ``expansion_top_n`` entries. Empty list when none qualify.

        """
        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        window = ranked[: expansion_top_n * 5]
        candidate_ids = [tid for tid, _ in window]

        type_lookup: dict[str, str] = {}
        for chunk in _id_chunks(candidate_ids):
            placeholders = ", ".join("?" for _ in chunk)
            cursor = await self._core._db.execute(
                f"SELECT thought_id, thought_type FROM thought"  # noqa: S608
                f" WHERE thought_id IN ({placeholders})",
                chunk,
            )
            type_lookup.update(
                {str(r["thought_id"]): str(r["thought_type"]) for r in await cursor.fetchall()}
            )
        reflection_candidates = [tid for tid, _ in window if type_lookup.get(tid) == "REFLECTION"][
            :expansion_top_n
        ]

        if not reflection_candidates:
            return []

        if now_iso is None:
            now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        member_filter_sql = ""
        member_filter_params: list[object] = []
        if _filter_clause is not None:
            member_fragment, member_filter_params = _filter_clause
            member_filter_sql = (
                " AND EXISTS (SELECT 1 FROM thought"  # noqa: S608
                f" WHERE thought_id = edge.to_thought_id AND {member_fragment})"
            )
        source_counts: dict[str, int] = {}
        # Chunked on ``from_thought_id``, the ``GROUP BY`` key, so every count is
        # complete within the one chunk that holds its REFLECTION.
        for chunk in _id_chunks(reflection_candidates, other_values=1 + len(member_filter_params)):
            rc_placeholders = ", ".join("?" for _ in chunk)
            cursor = await self._core._db.execute(
                f"SELECT from_thought_id, COUNT(*) AS n FROM edge"  # noqa: S608
                f" WHERE edge_type = 'CONSOLIDATED_FROM'"
                f" AND from_thought_id IN ({rc_placeholders})"
                f" AND (valid_until IS NULL OR valid_until > ?)"
                f"{member_filter_sql}"
                f" GROUP BY from_thought_id",
                [*chunk, now_iso, *member_filter_params],
            )
            source_counts.update(
                {str(r["from_thought_id"]): int(r["n"]) for r in await cursor.fetchall()}
            )
        healthy = [
            rid
            for rid in reflection_candidates
            if source_counts.get(rid, 0) <= reflection_source_ceiling
        ]
        skipped = len(reflection_candidates) - len(healthy)
        if skipped > 0:
            logger.info(
                "expansion guard: skipped %d reflection(s) exceeding "
                "source_ceiling=%d (counts: %s)",
                skipped,
                reflection_source_ceiling,
                {rid: source_counts[rid] for rid in reflection_candidates if rid not in healthy},
            )
        return healthy

    async def _expand_via_consolidated_from(  # noqa: C901
        self,
        *,
        combined: dict[str, float],
        expansion_top_n: int,
        propagation_factor: float,
        max_sources_per_reflection: int,
        reflection_source_ceiling: int,
        expansion_sources: dict[str, str] | None = None,
        include_archived: bool = False,
        now_iso: str | None = None,
        _filter_clause: tuple[str, list[object]] | None = None,
        _expiry_now: str | None = None,
    ) -> int:
        """Expand candidate pool by pulling source OBSERVATIONs from top REFLECTIONs.

        Identifies the top-ranked REFLECTIONs in ``combined`` (preserving their
        score-rank), traverses their outgoing ``CONSOLIDATED_FROM`` edges, and
        adds each **OBSERVATION**-type source to ``combined`` with::

            propagated_score = parent_score * propagation_factor * edge_weight

        If a source is already in ``combined`` the higher score wins.
        Non-OBSERVATION targets (REFLECTION, TASK, …) are silently skipped —
        only factual observations should be pulled through.
        REFLECTIONs with more than ``reflection_source_ceiling`` sources
        are skipped to guard against single-link chaining pathology
        (giant clusters whose centroid is too generic to be useful as an
        expansion seed).
        Only lineage edges whose ``valid_until`` is after ``now_iso`` (or unset)
        are followed or counted,
        as the graph boost reads edges: a source whose edge has ended
        (``valid_until`` at or before that instant) is neither pulled nor
        counted toward the ceiling.

        Args:
            combined: Current score mapping (thought_id → score). Modified
                in place.
            expansion_top_n: How many top-ranked REFLECTIONs to use as seeds.
            propagation_factor: Scalar applied to parent score during
                propagation (< 1.0 keeps sources below the REFLECTION).
            max_sources_per_reflection: At most this many source OBSs are
                pulled per REFLECTION, ordered by descending edge weight.
            reflection_source_ceiling: REFLECTIONs with strictly more sources
                than this value are skipped entirely.
            expansion_sources: Optional output mapping populated with
                ``source_id -> parent_reflection_id`` for candidates that
                were newly introduced by graph expansion.
            include_archived: When ``False`` (the default) archived source
                OBSERVATIONs are never injected into ``combined`` — forwarded to
                :meth:`_filter_observation_ids` so an archived observation cannot
                leak back into the fused set via graph expansion even though the
                seed REFLECTION is ACTIVE. When ``True`` archived sources are
                re-admitted, consistent with the arms' escape hatch.
            now_iso: The instant a lineage edge's ``valid_until`` is judged
                against, for the ceiling count and the traversal alike.
                ``None`` reads the clock once for this call.
            _filter_clause: Internal. A compiled ``(sql_fragment, params)``
                metadata predicate forwarded to :meth:`_filter_observation_ids`
                so expansion-pulled OBSERVATIONs that fall outside the active
                filter are never injected into ``combined``.
            _expiry_now: Internal. The instant a pulled source's ``expires_at``
                is compared with, forwarded to :meth:`_filter_observation_ids`;
                ``None`` reads the host clock there. It is separate from
                ``now_iso``, which judges the lineage edges.

        Returns:
            Number of new or updated entries written into ``combined``.
            Zero means no expansion occurred (no-op).

        """
        if not combined:
            return 0

        if now_iso is None:
            now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        healthy = await self._find_healthy_reflection_seeds(
            combined=combined,
            expansion_top_n=expansion_top_n,
            reflection_source_ceiling=reflection_source_ceiling,
            now_iso=now_iso,
            _filter_clause=_filter_clause,
        )
        if not healthy:
            return 0

        # Traverse CONSOLIDATED_FROM edges (top sources by weight).
        edge_rows: list[sqlite3.Row] = []
        # The ids go in sorted, each chunk's rows come back ``ORDER BY from_thought_id,
        # weight DESC``, and the chunks cover ascending id ranges: together the rows
        # are in the order one statement over every id would return them.
        for chunk in _id_chunks(sorted(healthy), other_values=1):
            h_placeholders = ", ".join("?" for _ in chunk)
            cursor = await self._core._db.execute(
                f"SELECT from_thought_id, to_thought_id, weight FROM edge"  # noqa: S608
                f" WHERE edge_type = 'CONSOLIDATED_FROM'"
                f" AND from_thought_id IN ({h_placeholders})"
                f" AND (valid_until IS NULL OR valid_until > ?)"
                f" ORDER BY from_thought_id, weight DESC",
                [*chunk, now_iso],
            )
            edge_rows.extend(await cursor.fetchall())

        obs_ids = await self._filter_observation_ids(
            [str(r["to_thought_id"]) for r in edge_rows],
            include_archived=include_archived,
            _filter_clause=_filter_clause,
            _expiry_now=_expiry_now,
        )
        if not obs_ids:
            return 0

        # Group by parent and respect per-reflection cap; skip non-OBSERVATION targets.
        per_reflection: dict[str, list[tuple[str, float]]] = {}
        for row in edge_rows:
            parent_id = str(row["from_thought_id"])
            source_id = str(row["to_thought_id"])
            if source_id not in obs_ids:
                continue
            w = float(row["weight"])
            bucket = per_reflection.setdefault(parent_id, [])
            if len(bucket) < max_sources_per_reflection:
                bucket.append((source_id, w))

        # Propagate scores into combined; count newly written entries.
        added = 0
        for parent_id, sources in per_reflection.items():
            parent_score = combined.get(parent_id, 0.0)
            for source_id, edge_weight in sources:
                propagated = parent_score * propagation_factor * edge_weight
                existing = combined.get(source_id, 0.0)
                was_present = source_id in combined
                if propagated > existing:
                    combined[source_id] = propagated
                    added += 1
                    if expansion_sources is not None and not was_present:
                        expansion_sources[source_id] = parent_id

        return added

    async def _filter_observation_ids(
        self,
        candidate_ids: list[str],
        *,
        include_archived: bool = False,
        _filter_clause: tuple[str, list[object]] | None = None,
        _expiry_now: str | None = None,
    ) -> frozenset[str]:
        """Return the subset of ``candidate_ids`` whose thought_type is OBSERVATION.

        Used by ``_expand_via_consolidated_from`` to strip non-factual
        targets (TASK, REFLECTION, …) from the expansion pool before
        propagating scores.

        The CONSOLIDATED_FROM expansion pulls brand-new OBSERVATION rows that
        never passed an arm's ``WHERE``, so the same eligibility gates the arms
        apply must be re-applied here or an ineligible row would be injected into
        the result set:

        * **Expiry** — a source OBSERVATION whose ``expires_at`` has passed is
          dropped, exactly as the FTS and vector arms drop expired rows; the
          "now" instant is read the same way the arms read it.
        * **Archived-exclusion** — an ACTIVE REFLECTION may still point (via
          ``CONSOLIDATED_FROM``) at a source OBSERVATION that has since been
          archived, so without this gate graph expansion would re-inject a
          forgotten observation the arms already excluded (unless
          ``include_archived`` opts it back in).
        * **Metadata predicate** — the effective ``filters`` / ``visibility``
          predicate, re-applied so an out-of-filter OBSERVATION is not injected.

        The retired-REFLECTION freshness floor needs no separate clause here: the
        query already restricts to ``thought_type = 'OBSERVATION'``, so no
        REFLECTION (retired or otherwise) can pass.

        Args:
            candidate_ids: Unfiltered list of target thought IDs.
            include_archived: When ``False`` (the default) archived source
                OBSERVATIONs are excluded from the expansion pool; when ``True``
                they are re-admitted (consistent with the arms' escape hatch).
                Expiry is always enforced regardless of this flag, matching the
                arms.
            _filter_clause: Internal. A compiled ``(sql_fragment, params)``
                metadata predicate (referencing the bare ``metadata_json``
                column) injected into the ``WHERE``.
            _expiry_now: Internal. The instant an ``expires_at`` is compared
                with, as a canonical UTC ISO-8601 string. ``None`` reads the
                host clock for this call. Supplied by :meth:`search_hybrid`.

        Returns:
            Frozenset containing only IDs of OBSERVATION-type thoughts that are
            unexpired and satisfy the active filter (and the archived-exclusion
            unless ``include_archived`` is set). Empty frozenset when
            ``candidate_ids`` is empty.

        """
        unique = list(dict.fromkeys(candidate_ids))  # deduplicate, preserve insertion order
        if not unique:
            return frozenset()
        filter_sql = ""
        filter_params: list[object] = []
        if _filter_clause is not None:
            filter_fragment, filter_params = _filter_clause
            filter_sql = f" AND {filter_fragment}"
        archived_sql = _archived_exclusion_sql(
            column="lifecycle_status",
            include_archived=include_archived,
        )
        now_iso = (
            _expiry_now
            if _expiry_now is not None
            else datetime.datetime.now(datetime.UTC).isoformat()
        )
        found: set[str] = set()
        # The expiry instant and the filter values are bound with each chunk of ids.
        for chunk in _id_chunks(unique, other_values=1 + len(filter_params)):
            placeholders = ", ".join("?" for _ in chunk)
            cursor = await self._core._db.execute(
                f"SELECT thought_id FROM thought"  # noqa: S608
                f" WHERE thought_type = 'OBSERVATION'"
                f" AND thought_id IN ({placeholders})"
                # Expiry gate: an expired source must not be re-injected via
                # expansion any more than the arms would surface it.
                f" AND (expires_at IS NULL OR expires_at > ?)"
                f"{archived_sql}"
                f"{filter_sql}",
                [*chunk, now_iso, *filter_params],
            )
            found.update(str(r["thought_id"]) for r in await cursor.fetchall())
        return frozenset(found)

    async def _fallback_hybrid_results(
        self,
        *,
        top_k: int,
        current_cycle: int | None,
        recency_half_life: int,
        transaction_now: datetime.datetime | None = None,
        transaction_half_life_seconds: float = 0.0,
        filter_clause: tuple[str, list[object]] | None = None,
        include_archived: bool = False,
        include_reflections: bool = True,
        expiry_now: str | None = None,
    ) -> list[tuple[str, float]]:
        """Fallback results when neither FTS nor vector search is usable.

        Ranks the candidate window by whichever recency axis is active:
        transaction time (``transaction_now`` supplied — the row window is
        pre-ordered by ``COALESCE(updated_at, created_at)`` so the truncation
        keeps the most-recently-written rows), cognitive cycle
        (``current_cycle`` supplied — pre-ordered by ``updated_cycle``), or
        neither (a flat ``0.0`` score). The two axes are mutually exclusive by
        the time this runs (``search_hybrid`` rejects both references upfront).

        ``filter_clause`` is the compiled ``filters=`` / ``visibility=``
        predicate; it is applied in-query so this query-less path enforces the
        same eligibility as the FTS and vector arms (an out-of-filter row never
        enters the result set). The predicate is threaded here directly — not
        through the public ``list_thoughts`` — so raw-SQL fragments stay off the
        public API surface.

        ``include_archived`` mirrors the arms' escape hatch: unless it is set,
        archived thoughts are excluded from this query-less window too, so the
        all-signals-off fallback honours the archived-exclusion invariant.

        ``expiry_now`` is the instant an ``expires_at`` is compared with, as a
        canonical UTC ISO-8601 string; ``search_hybrid`` supplies the one instant
        it fixed for the call. ``None`` reads the host clock for this call.

        Every row a call excludes is removed in the query, before ``LIMIT``, so
        it cannot take a slot of the bounded window from an eligible row below
        it. That covers the REFLECTION freshness floor (a REFLECTION that is
        not ``ACTIVE`` is never a candidate, ``include_archived`` or not) and
        ``include_reflections=False`` (no REFLECTION is a candidate). The
        window's size and order are unchanged.
        """
        clauses = ["(expires_at IS NULL OR expires_at > ?)"]
        params: list[object] = [
            expiry_now
            if expiry_now is not None
            else datetime.datetime.now(datetime.UTC).isoformat()
        ]
        if filter_clause is not None:
            fragment, filter_params = filter_clause
            clauses.append(fragment)
            params.extend(filter_params)
        if not include_archived:
            clauses.append(f"lifecycle_status != '{LifecycleStatus.ARCHIVED.value}'")
        # The REFLECTION freshness floor, applied to the window itself: the
        # same rule the FTS and vector arms enforce, independent of the
        # archive clause above (opting in to archived thoughts never admits an
        # archived REFLECTION).
        clauses.append("(thought_type != ? OR lifecycle_status = ?)")
        params.extend([ThoughtType.REFLECTION.value, LifecycleStatus.ACTIVE.value])
        if not include_reflections:
            clauses.append("thought_type != ?")
            params.append(ThoughtType.REFLECTION.value)
        where = " AND ".join(clauses)
        params.append(top_k)
        # Pre-order the truncation window by the active recency axis so the
        # ``LIMIT`` keeps the freshest rows: transaction time orders by the
        # write timestamp (NULLs sort last under DESC), cycle time by the
        # cognitive cycle. The clause is one of two fixed literals — never
        # caller input — so it carries no injection surface.
        order_by = (
            "COALESCE(updated_at, created_at) DESC"
            if transaction_now is not None
            else "updated_cycle DESC"
        )
        cursor = await self._core._db.execute(
            "SELECT thought_id, thought_type, lifecycle_status, updated_cycle, "  # noqa: S608
            f"updated_at, created_at FROM thought WHERE {where} ORDER BY {order_by} LIMIT ?",
            params,
        )
        rows = await cursor.fetchall()
        # The query already applied the REFLECTION freshness floor; checking it
        # again keeps a retired REFLECTION off this path whatever the query
        # admits, as on the FTS and vector paths.
        live = [
            row
            for row in rows
            if not (
                str(row["thought_type"]) == ThoughtType.REFLECTION.value
                and str(row["lifecycle_status"]) != LifecycleStatus.ACTIVE.value
            )
        ]
        if transaction_now is not None:
            decay_rate = math.log(2) / transaction_half_life_seconds
            ranked = []
            for row in live:
                raw_ts = row["updated_at"] if row["updated_at"] is not None else row["created_at"]
                ts = _parse_row_timestamp(raw_ts)
                score = (
                    _MIN_RECENCY_SCORE
                    if ts is None
                    else math.exp(-decay_rate * max((transaction_now - ts).total_seconds(), 0.0))
                )
                ranked.append((str(row["thought_id"]), score))
            ranked.sort(key=lambda item: item[1], reverse=True)
            return ranked
        if current_cycle is None:
            return [(str(row["thought_id"]), 0.0) for row in live]

        decay_rate = math.log(2) / recency_half_life
        ranked = [
            (
                str(row["thought_id"]),
                math.exp(-decay_rate * max(current_cycle - int(row["updated_cycle"]), 0)),
            )
            for row in live
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked

    async def _resolve_hybrid_state(
        self,
        *,
        query_text: str,
        query_vector: list[float] | None,
        current_cycle: int | None,
        transaction_now: datetime.datetime | None,
        recency_weight: float,
        fts_weight: float,
        vector_weight: float,
    ) -> tuple[bool, list[float] | None, bool]:
        """Resolve active hybrid-search components for the current query.

        Recency is active when a reference for **either** axis is present — the
        cognitive ``current_cycle`` or the transaction-time ``transaction_now``
        (never both; the two are mutually exclusive by the time this runs) — and
        the recency weight is positive.

        The FTS and vector arms are each gated on their own resolved weight
        too, the same way recency is gated on its own: a zero ``fts_weight``
        makes ``fts_active`` ``False`` regardless of FTS availability or the
        query text. A zero ``vector_weight`` leaves ``effective_vector``
        ``None`` without reading ``query_vector`` at all and without
        embedding ``query_text`` — an explicit vector is neither used nor
        checked, and no provider call happens.
        """
        if not self._core._fts_probed:
            await self._core._probe_fts()

        fts_active = bool(
            fts_weight > 0.0 and self._core._fts_available and query_text and query_text.strip()
        )

        effective_vector: list[float] | None = None
        if vector_weight > 0.0:
            effective_vector = query_vector
            if (
                effective_vector is None
                and self._core._embedding_provider is not None
                and query_text.strip()
            ):
                await self._core._ensure_query_prefix_pairs()
                effective_vector = await _embed_query(self._core._embedding_provider, query_text)

        recency_reference_present = current_cycle is not None or transaction_now is not None
        recency_active = recency_reference_present and recency_weight > 0.0
        return (fts_active, effective_vector, recency_active)

    async def _fetch_collapse_unit_keys(
        self,
        *,
        thought_ids: list[str],
        paths: tuple[str, ...],
    ) -> dict[str, tuple[object, ...] | None]:
        """Fetch the de-fragmentation unit key per candidate id.

        Issues one ``SELECT thought_id, <path read>[, ...]``
        over the candidate ids (same shape as the existing REFLECTION id
        lookup). Each component is ``json_valid``-guarded, so a row holding
        malformed ``metadata_json`` yields all-NULL components and is treated
        as key-less. A unit key is ``None`` (key-less → its own unit, never
        collapsed) when any component is NULL — a partial composite key is not
        a shared identity.

        Args:
            thought_ids: Candidate ids to look up (the fused candidate set).
            paths: The validated, ordered unit-key paths.

        Returns:
            Map from ``thought_id`` to its unit-key tuple, or ``None`` for a
            key-less / partial-key / malformed-metadata row. Ids absent from
            the table are simply omitted (callers treat missing as ``None``).

        Raises:
            CorruptRecordError: If a candidate's unit key is a string the
                database encoding cannot decode (valid JSON holding a byte
                that is not valid UTF-8). It names the thought and
                ``metadata_json``, never the value.

        """
        if not thought_ids:
            return {}
        # Each path projects ``CASE WHEN json_valid(metadata_json) THEN <read>
        # ELSE NULL END`` so malformed JSON never aborts the query and folds to
        # a NULL component. ``<read>`` is ``compile_path_read``'s expression:
        # an exact key read for a one-key path, ``json_extract`` otherwise.
        # ``paths`` and ``thought_ids`` bind as parameters; the column is a
        # fixed literal.
        reads = [compile_path_read("metadata_json", path) for path in paths]
        projections = ", ".join(
            f"CASE WHEN json_valid(metadata_json) THEN {read_sql} ELSE NULL END AS k{i}"
            for i, (read_sql, _) in enumerate(reads)
        )
        read_params: list[object] = [*(param for _, read_params in reads for param in read_params)]
        # In a UTF-8 database the driver fails a fetch of a TEXT value that is
        # not valid UTF-8, with an error that quotes it. A text component is
        # therefore fetched as bytes and decoded here, where the failure can be
        # named; other types keep their SQL type, as the unit key compares them.
        as_bytes = await self._core._database_codec() == "utf-8"
        outer = ", ".join(
            f"CASE WHEN typeof(k{i}) = 'text' THEN CAST(k{i} AS BLOB) ELSE k{i} END"
            if as_bytes
            else f"k{i}"
            for i in range(len(paths))
        )
        rows: list[sqlite3.Row] = []
        # The paths' read values are bound with each chunk, before its ids.
        for chunk in _id_chunks(thought_ids, other_values=len(read_params)):
            placeholders = ", ".join("?" for _ in chunk)
            cursor = await self._core._db.execute(
                f"SELECT thought_id, {outer} FROM "  # noqa: S608
                f"(SELECT thought_id, {projections} FROM thought"
                f" WHERE thought_id IN ({placeholders}))",
                [*read_params, *chunk],
            )
            rows.extend(await cursor.fetchall())
        unit_keys: dict[str, tuple[object, ...] | None] = {}
        undecodable: set[str] = set()
        n = len(paths)
        for row in rows:
            thought_id = str(row[0])
            raw_components = [row[i + 1] for i in range(n)]
            try:
                components = tuple(
                    c.decode("utf-8") if isinstance(c, bytes) else c for c in raw_components
                )
            except UnicodeDecodeError:
                undecodable.add(thought_id)
                continue
            # Any NULL component ⇒ key-less (own unit, never collapsed).
            unit_keys[thought_id] = None if any(c is None for c in components) else components
        # Raised outside the handler above, naming the first such candidate in
        # the caller's order, so neither the value nor the original error is
        # attached.
        for thought_id in thought_ids:
            if thought_id in undecodable:
                raise CorruptRecordError(
                    record_kind="thought",
                    record_id=thought_id,
                    columns=("metadata_json",),
                    cause_types=("UnicodeDecodeError",),
                )
        return unit_keys

    async def _apply_reflection_filter_boost(
        self,
        *,
        combined: dict[str, float],
        include_reflections: bool,
        resolved_reflection_boost: float,
        needs_reflection_ids: bool,
    ) -> set[str]:
        """Resolve REFLECTION ids for ``combined`` and apply filter/boost.

        Shared by the FTS/vector-active fusion path and the query-less
        fallback: both need the same REFLECTION id lookup, the same
        ``include_reflections=False`` hard filter, and the same
        ``reflection_boost`` scaling before either path computes its own
        (path-specific) ranked order.

        Args:
            combined: Candidate ``thought_id -> score`` map, mutated in
                place — REFLECTION ids are popped (``include_reflections``
                ``False``) or score-scaled (``resolved_reflection_boost !=
                1.0``).
            include_reflections: When ``False``, REFLECTION ids are removed
                from ``combined``.
            resolved_reflection_boost: The already-resolved boost factor
                (see ``search_hybrid``'s ``reflection_boost`` argument).
            needs_reflection_ids: Whether a REFLECTION id lookup is needed
                at all (``False`` short-circuits the query — neither the
                filter, the boost, nor the caller's ``reflection_topk_cap``
                check requires it).

        Returns:
            The resolved REFLECTION id set (empty when none matched or
            ``needs_reflection_ids`` was ``False``).

        """
        reflection_ids: set[str] = set()
        if needs_reflection_ids and combined:
            for chunk in _id_chunks(list(combined)):
                placeholders = ", ".join("?" for _ in chunk)
                cursor = await self._core._db.execute(
                    f"SELECT thought_id FROM thought"  # noqa: S608
                    f" WHERE thought_type = 'REFLECTION'"
                    f" AND thought_id IN ({placeholders})",
                    chunk,
                )
                reflection_ids.update(str(r["thought_id"]) for r in await cursor.fetchall())

        if not include_reflections:
            for rid in reflection_ids:
                combined.pop(rid, None)
        elif resolved_reflection_boost != 1.0 and reflection_ids:
            for rid in reflection_ids:
                if rid in combined:
                    combined[rid] = combined[rid] * resolved_reflection_boost
        return reflection_ids

    async def _apply_collapse_and_topk_cap(
        self,
        *,
        ranked: list[tuple[str, float]],
        collapse_paths: tuple[str, ...] | None,
        collapse_max_per_unit: int | None,
        reflection_ids: set[str],
        resolved_reflection_topk_cap: float,
        include_reflections: bool,
        top_k: int,
    ) -> tuple[list[tuple[str, float]], int]:
        """Apply collapse-by-unit retention, then ``reflection_topk_cap``.

        ``ranked`` must already be in the caller's deterministic total
        order (score descending, under whatever tie-break rule that path
        uses). Shared by the FTS/vector-active fusion path and the
        query-less fallback, so a caller-requested ``collapse_key`` /
        ``reflection_topk_cap`` is honoured identically regardless of which
        arms produced the candidates.

        Args:
            ranked: Candidates already sorted into the caller's total
                order.
            collapse_paths: Validated de-fragmentation unit-key paths, or
                ``None`` to leave ``ranked`` unchanged.
            collapse_max_per_unit: Intra-unit retention depth (see
                ``search_hybrid``'s docstring); inert unless
                ``collapse_paths`` is also set.
            reflection_ids: REFLECTION ids among ``ranked`` (from
                :meth:`_apply_reflection_filter_boost`).
            resolved_reflection_topk_cap: The already-resolved cap fraction.
            include_reflections: When ``False`` the cap step is skipped —
                REFLECTIONs were already removed upstream.
            top_k: Maximum number of final results.

        Returns:
            The ``(final_results, reflections_evicted)`` pair.

        """
        # --- De-fragmentation retention-by-unit + backfill ---
        # Runs AFTER fusion/ranking and REFLECTION boost, BEFORE the
        # ``[:top_k]`` truncation and BEFORE reflection_topk_cap — the same
        # locus and shape as the cap's evict-and-backfill. It touches no
        # score and no candidate set: it only removes surplus lower-ranked
        # members of the same caller-defined unit so deeper distinct units
        # in ``ranked[top_k:]`` flow up into the window. ``collapse_max_per_unit``
        # sets how many members of a unit are kept: ``None`` => 1
        # (single-keeper collapse), an integer keeps that many.
        if collapse_paths is not None and ranked:
            unit_keys = await self._fetch_collapse_unit_keys(
                thought_ids=[tid for tid, _ in ranked],
                paths=collapse_paths,
            )
            ranked = _retain_ranked_by_unit(
                ranked,
                unit_keys,
                max_per_unit=1 if collapse_max_per_unit is None else collapse_max_per_unit,
            )
        final = ranked[:top_k]

        # --- reflection_topk_cap enforcement ---
        # Runs on the (possibly collapsed) ``ranked`` so the single backfill
        # source is the collapsed off-list pool — no unit is double-counted.
        reflections_evicted = 0
        if include_reflections and resolved_reflection_topk_cap < 1.0 and reflection_ids:
            _max_ref_slots = max(0, int(top_k * resolved_reflection_topk_cap))
            if resolved_reflection_topk_cap > 0.0 and top_k >= 1:
                # A positive cap never rounds down to "no REFLECTION at all":
                # at a small ``top_k`` the product is below one, and the best
                # matching REFLECTION would otherwise always be evicted. Only a
                # cap of exactly 0 means no slot.
                _max_ref_slots = max(1, _max_ref_slots)
            _ref_in_final = [
                (i, tid, s) for i, (tid, s) in enumerate(final) if tid in reflection_ids
            ]
            if len(_ref_in_final) > _max_ref_slots:
                _excess = len(_ref_in_final) - _max_ref_slots
                # Lowest score first; among equal scores the worst-placed first
                # (the largest position in ``final``), so the best-placed
                # reflections of a tie straddling the cap are the ones kept.
                _to_evict = {
                    tid
                    for _, tid, _ in sorted(_ref_in_final, key=lambda x: (x[2], -x[0]))[:_excess]
                }
                _off_list_obs = [(tid, s) for tid, s in ranked[top_k:] if tid not in reflection_ids]
                if len(_off_list_obs) < _excess:
                    logger.warning(
                        "reflection_topk_cap: %d excess REFLECTION(s) to evict but only %d "
                        "off-list non-REFLECTION candidates available — partial enforcement",
                        _excess,
                        len(_off_list_obs),
                    )
                _fill = _off_list_obs[:_excess]
                _survivor_ids = {tid for tid, _ in final if tid not in _to_evict}
                _survivor_ids.update(tid for tid, _ in _fill)
                # Rebuild from ``ranked`` — the caller's own total order,
                # already collapse-retained above — instead of re-sorting the
                # survivors by ``(score, id)``. For the FTS/vector arms
                # ``ranked`` already *is* that ``(score desc, id asc)`` order
                # (built by ``_sort_scored_descending`` at the call site
                # below), so filtering it reproduces exactly what the re-sort
                # produced. The query-less fallback's ``ranked`` carries a
                # different order — recency- or priority-ranked, ties broken
                # by the DB's own pre-order — which a ``(score, id)`` re-sort
                # would silently discard in favour of id order. Filtering
                # ``ranked`` in place keeps whichever order it already
                # carries, for either caller.
                final = [item for item in ranked if item[0] in _survivor_ids][:top_k]
                # ``_to_evict`` REFLECTIONs are removed from the window
                # unconditionally (independent of how many backfill candidates
                # were available), so the evicted count is the excess.
                reflections_evicted = len(_to_evict)
                logger.info(
                    "reflection_topk_cap: evicted %d REFLECTION(s) from the top-%d window "
                    "(cap=%.3f, max reflection slots=%d)",
                    reflections_evicted,
                    top_k,
                    resolved_reflection_topk_cap,
                    _max_ref_slots,
                )

        return final, reflections_evicted

    async def search_hybrid(  # noqa: C901, PLR0912, PLR0915
        self,
        query_text: str,
        query_vector: list[float] | None = None,
        *,
        top_k: int = 10,
        fts_weight: float | None = None,
        vector_weight: float | None = None,
        recency_weight: float | None = None,
        recency_half_life: int | None = None,
        current_cycle: int | None = None,
        recency_now: str | None = None,
        recency_now_half_life: int | None = None,
        fts_top_k: int = 50,
        vector_top_k: int = 50,
        priority_weight: float | None = None,
        graph_weight: float | None = None,
        graph_edge_decay: float | None = None,
        include_reflections: bool = True,
        reflection_boost: float | None = None,
        thought_type: str | None = None,
        lifecycle_status: str | None = None,
        priority: str | None = None,
        filters: MetadataFilter | None = None,
        visibility: VisibilityQueryFilter | None = None,
        valid_time: ValidTime | None = None,
        thought_visibility: ThoughtVisibility | str | None = None,
        exclude_thought_visibility: ThoughtVisibility | str | None = None,
        collapse_key: str | Sequence[str] | None = None,
        collapse_max_per_unit: int | None = None,
        include_archived: bool = False,
    ) -> HybridSearchResult:
        """Body of :meth:`SqliteEngravaCore.search_hybrid`; see its docstring."""
        with _search_notices.taking_collector() as notice_sink:
            require_non_negative_bound("top_k", top_k)
            require_non_negative_bound("fts_top_k", fts_top_k)
            require_non_negative_bound("vector_top_k", vector_top_k)

            import time as _time  # noqa: PLC0415

            from engrava.domain.models.search import HybridSearchResult  # noqa: PLC0415

            _t_start = _time.perf_counter()

            # The ARCHIVED escape hatch, checked at argument time before any
            # query -- see _validate_archived_lifecycle_filter's docstring.
            _validate_archived_lifecycle_filter(lifecycle_status, include_archived=include_archived)

            # The visibility-column strings, validated at argument time too: an unknown
            # one is a caller error, not a predicate that quietly matches nothing.
            thought_visibility_value = _resolve_thought_visibility(
                thought_visibility, argument="thought_visibility"
            )
            exclude_thought_visibility_value = _resolve_thought_visibility(
                exclude_thought_visibility, argument="exclude_thought_visibility"
            )

            # One source for every fallback below: a store with no SearchConfig resolves
            # exactly SearchConfig()'s own field defaults, never a literal that could
            # drift from them (the same idiom as _resolve_hybrid_defaults).
            from engrava.config import (  # noqa: PLC0415 -- deferred: the config module imports this one
                SearchConfig as _SearchConfig,
            )

            search_config = self._core._search_config or _SearchConfig()

            # --- Recency axis selection (cognitive cycle XOR transaction time) ---
            # Two separately-typed recency references; a query selects exactly one.
            # Precedence is explicit-wins, and a configured cycle_provider is PASSIVE:
            #   * explicit recency_now  -> transaction-time recency; the provider is
            #     NOT consulted and current_cycle stays None;
            #   * explicit current_cycle -> cognitive-cycle recency;
            #   * neither explicit reference -> a configured provider supplies the
            #     cycle (else None, recency off).
            # Supplying BOTH explicit references is a conflicting request rejected
            # with a stable typed error — the axes measure age against incomparable
            # clocks and are never silently combined. The conflict is checked on the
            # RAW arguments (before provider resolution), so a store that configures a
            # provider can still opt into transaction recency by passing recency_now.
            if current_cycle is not None and recency_now is not None:
                conflict = (
                    "pass current_cycle for cognitive-cycle recency or recency_now for "
                    "transaction-time recency, never both"
                )
                raise RecencyModeConflictError(conflict)
            transaction_now: datetime.datetime | None = None
            resolved_recency_now_half_life = 0.0
            if recency_now is not None:
                # Transaction recency wins; the passive cycle_provider is NOT consulted
                # (current_cycle stays None). Parse + UTC-normalise the caller's "now"
                # at the boundary (naive => UTC; host tz never read); a malformed value
                # is a bad API argument — the store never invents a clock for this axis.
                transaction_now = _parse_recency_now(recency_now)
                resolved_recency_now_half_life = float(
                    recency_now_half_life
                    if recency_now_half_life is not None
                    else search_config.recency_now_half_life_seconds
                )
                if resolved_recency_now_half_life <= 0.0:
                    msg = "recency_now_half_life must be a positive number of seconds"
                    raise InvalidRecencyArgumentError(msg)
            else:
                # No transaction reference: resolve the cognitive cycle once (an
                # explicit current_cycle wins even at 0; else a configured provider;
                # else None). Reassigning the local here means every downstream
                # consumer (_resolve_hybrid_state, _fallback_hybrid_results,
                # _load_recency_scores) sees the resolved value.
                current_cycle = self._core._resolve_current_cycle(current_cycle)

            # One instant for every ``expires_at`` filter of this call (the FTS and
            # vector arms, the query-less window and the graph expansion), fixed here
            # before any await: the caller's ``recency_now`` when it is given, whatever
            # the recency weight, else one host-clock read. No filter reads the clock
            # on its own a moment later. Edge validity (``valid_until``) is the
            # valid-time axis and keeps its own instant below.
            expiry_now = (
                transaction_now.isoformat()
                if transaction_now is not None
                else datetime.datetime.now(datetime.UTC).isoformat()
            )

            # Compile the effective metadata predicate once per column alias:
            # the arms join ``thought t`` (t.metadata_json); the expansion stage
            # queries ``thought`` unaliased (metadata_json). ``None`` when neither
            # argument constrains anything, so the unfiltered query path has
            # no extra predicate.
            # thought_type / lifecycle_status / priority compile to a column
            # predicate combined into the SAME tuple -- see
            # ``_compile_scoped_search_predicate`` -- so every site below that
            # already consumes ``filter_clause_t`` / ``filter_clause_plain``
            # applies the three column filters with no further change. The
            # visibility-column filters and the valid-time predicate ride in the
            # same tuple, so they reach every one of those sites too.
            filter_clause_t = _compile_scoped_search_predicate(
                filters,
                visibility,
                thought_type=thought_type,
                lifecycle_status=lifecycle_status,
                priority=priority,
                metadata_column="t.metadata_json",
                enum_column_prefix="t.",
                thought_visibility=thought_visibility_value,
                exclude_thought_visibility=exclude_thought_visibility_value,
                valid_time=valid_time,
            )
            filter_clause_plain = _compile_scoped_search_predicate(
                filters,
                visibility,
                thought_type=thought_type,
                lifecycle_status=lifecycle_status,
                priority=priority,
                metadata_column="metadata_json",
                enum_column_prefix="",
                thought_visibility=thought_visibility_value,
                exclude_thought_visibility=exclude_thought_visibility_value,
                valid_time=valid_time,
            )

            # Validate the intra-unit retention depth at argument time (never
            # mid-query), mirroring the collapse-key path-validation contract. A
            # value below 1 has no meaning as a retention count, so reject it with a
            # typed error. ``None`` keeps the single-keeper behaviour. The param is
            # inert unless ``collapse_key`` is also set (no unit to retain-by), so
            # it does not perturb the ``collapse_key=None`` byte-identical path.
            if collapse_max_per_unit is not None and collapse_max_per_unit < 1:
                from engrava.domain.exceptions import InvalidFilterError  # noqa: PLC0415

                msg = f"collapse_max_per_unit must be >= 1, got {collapse_max_per_unit}"
                raise InvalidFilterError(msg)

            # Per-arm floor: each arm's candidate pool is at least ``top_k``, so a
            # ``top_k`` above the default (or caller-supplied) pool size does not
            # silently cap the merged result below what actually matches. Applied
            # here, before any collapse-pool widening below — that widening then
            # multiplies the already-floored value, same as it multiplies a
            # caller-supplied pool larger than ``top_k``. A ``top_k`` at or below
            # the pool leaves both ``max()`` calls a no-op.
            fts_top_k = max(fts_top_k, top_k)
            vector_top_k = max(vector_top_k, top_k)

            # Validate the de-fragmentation unit key (if any) at argument time —
            # never mid-query (reuses the shared metadata path grammar). ``None``
            # takes the plain candidate/score/order path.
            collapse_paths: tuple[str, ...] | None = None
            collapse_pool_factor = search_config.collapse_pool_factor
            pool_before_collapse: int | None = None
            if collapse_key is not None:
                collapse_paths = _normalize_collapse_key(collapse_key)
                # Bounded candidate-pool widening: when collapsing, fragments of
                # few units can dominate the per-arm budgets, so widen each arm by
                # a small, config-backed factor to give backfill a deeper distinct
                # -unit pool. Bounded (small int) — never unbounded over-fetch.
                pool_before_collapse = vector_top_k
                fts_top_k = fts_top_k * collapse_pool_factor
                vector_top_k = vector_top_k * collapse_pool_factor

            # Resolve the REFLECTION cap/boost once, up front, so the query-less
            # fallback below can size its own row window with the same backfill
            # headroom the FTS/vector arms already get for free from their much
            # larger ``fts_top_k`` / ``vector_top_k`` defaults.
            resolved_reflection_boost = (
                reflection_boost if reflection_boost is not None else search_config.reflection_boost
            )
            resolved_reflection_topk_cap = search_config.reflection_topk_cap
            needs_reflection_ids = (
                not include_reflections
                or resolved_reflection_boost != 1.0
                or resolved_reflection_topk_cap < 1.0
            )

            # The query-less fallback has no arm to over-fetch from, so give its
            # own row window the same bounded, config-backed headroom that
            # collapse-by-unit backfill and reflection_topk_cap eviction-backfill
            # both need — both draw replacement candidates from beyond ``top_k``.
            # Only widen when finalization can actually use the extra depth: with
            # ``collapse_key=None`` and the cap disabled (``>= 1.0``) the fallback
            # fetches exactly ``top_k`` rows.
            fallback_fetch_top_k = top_k
            if collapse_paths is not None or resolved_reflection_topk_cap < 1.0:
                fallback_fetch_top_k = top_k * collapse_pool_factor

            backends_used: set[str] = set()
            (
                resolved_fts_weight,
                resolved_vector_weight,
                resolved_recency_weight,
                resolved_recency_half_life,
                resolved_priority_weight,
                resolved_graph_weight,
            ) = self._resolve_hybrid_defaults(
                fts_weight=fts_weight,
                vector_weight=vector_weight,
                recency_weight=recency_weight,
                recency_half_life=recency_half_life,
                priority_weight=priority_weight,
                graph_weight=graph_weight,
            )

            resolved_graph_edge_decay = (
                graph_edge_decay if graph_edge_decay is not None else search_config.graph_edge_decay
            )
            resolved_max_neighbors = search_config.max_neighbors_per_candidate

            # --- Determine active signals and redistribute weights ---
            fts_active, effective_vector, recency_active = await self._resolve_hybrid_state(
                query_text=query_text,
                query_vector=query_vector,
                current_cycle=current_cycle,
                transaction_now=transaction_now,
                recency_weight=resolved_recency_weight,
                fts_weight=resolved_fts_weight,
                vector_weight=resolved_vector_weight,
            )
            vector_active = effective_vector is not None
            if (
                resolved_vector_weight > 0.0
                and query_vector is None
                and query_text.strip()
                and self._core._embedding_provider is None
            ):
                _search_notices.announce_provider_missing(notice_sink)
            priority_active = resolved_priority_weight > 0.0
            graph_active = resolved_graph_weight > 0.0

            (
                eff_fts_w,
                eff_vec_w,
                eff_rec_w,
                eff_pri_w,
                eff_gra_w,
            ) = self._redistribute_hybrid_weights(
                fts_active=fts_active,
                vector_active=vector_active,
                recency_active=recency_active,
                priority_active=priority_active,
                graph_active=graph_active,
                fts_weight=resolved_fts_weight,
                vector_weight=resolved_vector_weight,
                recency_weight=resolved_recency_weight,
                priority_weight=resolved_priority_weight,
                graph_weight=resolved_graph_weight,
            )

            if not fts_active and not vector_active:
                # The widened window is bound to a statement as it is, so it gets the
                # same bound as ``top_k`` itself. Checked here, not where it is
                # computed: the arms below never use it.
                require_non_negative_bound("top_k", fallback_fetch_top_k)
                if recency_active:
                    backends_used.add("recency")
                # Gate BOTH recency references on ``recency_active`` so a weight-0
                # reference stays inert on this query-less path too, on either
                # axis: passing ``current_cycle=None`` / ``transaction_now=None``
                # when recency is inactive falls the fallback through to its
                # neutral (flat-score, updated_cycle-ordered) branch, byte-identical
                # to a query with no recency reference.
                fallback = await self._fallback_hybrid_results(
                    top_k=fallback_fetch_top_k,
                    current_cycle=current_cycle if recency_active else None,
                    recency_half_life=resolved_recency_half_life,
                    transaction_now=transaction_now if recency_active else None,
                    transaction_half_life_seconds=resolved_recency_now_half_life,
                    filter_clause=filter_clause_plain,
                    include_archived=include_archived,
                    include_reflections=include_reflections,
                    expiry_now=expiry_now,
                )
                if recency_active:
                    # Weigh this query-less window's recency term by the same
                    # redistributed weight the main path applies to its recency
                    # signal, before priority is added -- so a candidate here
                    # scores what a main-path candidate with no arm contribution
                    # and no graph boost would score, not the raw decay alone.
                    fallback = [(tid, score * eff_rec_w) for tid, score in fallback]
                if priority_active and fallback:
                    backends_used.add("priority")
                    priority_scores = await self._load_priority_scores(
                        thought_ids={tid for tid, _ in fallback},
                    )
                    fallback = [
                        (tid, score + priority_scores.get(tid, 0.0) * eff_pri_w)
                        for tid, score in fallback
                    ]
                    fallback.sort(key=lambda x: x[1], reverse=True)

                # Route the fallback's raw (tid, score) pairs through the same
                # REFLECTION filter/boost, collapse-by-unit, and
                # reflection_topk_cap finalization the FTS/vector-active path
                # applies below — a fallback result is still a result, and this
                # path enforces the same per-call limits.
                fallback_combined = dict(fallback)
                reflection_ids = await self._apply_reflection_filter_boost(
                    combined=fallback_combined,
                    include_reflections=include_reflections,
                    resolved_reflection_boost=resolved_reflection_boost,
                    needs_reflection_ids=needs_reflection_ids,
                )
                # Preserve the fallback's own deterministic order (recency- and
                # priority-scored, DB pre-order on ties) instead of re-deriving
                # one from dict/scan order — only the filter/boost step above
                # needed dict semantics. A stable sort by score alone keeps that
                # relative order for every tie the boost left untouched, and only
                # re-positions ids whose score the boost actually changed.
                ranked = sorted(
                    (
                        (tid, fallback_combined[tid])
                        for tid, _ in fallback
                        if tid in fallback_combined
                    ),
                    key=lambda item: -item[1],
                )
                final, reflections_evicted = await self._apply_collapse_and_topk_cap(
                    ranked=ranked,
                    collapse_paths=collapse_paths,
                    collapse_max_per_unit=collapse_max_per_unit,
                    reflection_ids=reflection_ids,
                    resolved_reflection_topk_cap=resolved_reflection_topk_cap,
                    include_reflections=include_reflections,
                    top_k=top_k,
                )

                await self._core._metrics.record_search_latency(
                    (_time.perf_counter() - _t_start) * 1000
                )

                self._core._buffer_accesses([tid for tid, _ in final])
                return HybridSearchResult(
                    results=final,
                    backends_used=frozenset(backends_used),
                    reflections_evicted=reflections_evicted,
                )

            token = _SUPPRESS_SEARCH_METRICS.set(True)
            try:
                # --- Gather FTS results ---
                if fts_active:
                    backends_used.add("fts5")
                    fts_results = await self._core.search_fts(
                        query_text,
                        top_k=fts_top_k,
                        include_archived=include_archived,
                        _filter_clause=filter_clause_t,
                        _expiry_now=expiry_now,
                    )
                else:
                    fts_results = []

                # --- Gather vector results ---
                vec_results: list[tuple[str, float]] = []
                if effective_vector is not None:
                    vec_results = await self._core.search_similar(
                        effective_vector,
                        top_k=vector_top_k,
                        include_archived=include_archived,
                        _filter_clause=filter_clause_t,
                        _pool_before_collapse=pool_before_collapse,
                        _expiry_now=expiry_now,
                    )
                    backends_used.add("vector")
            finally:
                _SUPPRESS_SEARCH_METRICS.reset(token)

            # A vector arm that ran with a usable vector and found nothing, on a store
            # that holds no vector at all, looks like a miss and is not one. A
            # degenerate vector is the degradation counter's own case.
            if (
                effective_vector is not None
                and not vec_results
                and not _query_vector_is_degenerate(effective_vector)
            ):
                await _search_notices.announce_no_embeddings(self._core._db, notice_sink)

            # --- Fuse scores ---
            # Intentional, accepted arm-scale asymmetry: the FTS arm is min-max
            # normalized to [0, 1] per query, while the vector arm is blended at its
            # raw cosine scale (naturally [0, 1] with a non-negative threshold). The
            # arms are deliberately NOT put on a common scale here: min-maxing the
            # vector arm too would be a per-query re-scale that destroys the
            # cross-query comparability of cosine (a strong 0.92 and a weak 0.40
            # would both stretch to span [0, 1] within their own result set).
            # Symmetric re-scaling is therefore not done here.
            fts_normalized = _normalize_min_max(fts_results)

            # Semantic-only base scores for graph signal (max(fts, vector))
            semantic_base: dict[str, float] = {}
            for tid, score in fts_normalized:
                semantic_base[tid] = max(semantic_base.get(tid, 0.0), score)
            for tid, score in vec_results:
                semantic_base[tid] = max(semantic_base.get(tid, 0.0), score)

            combined: dict[str, float] = {}
            for tid, score in fts_normalized:
                combined[tid] = combined.get(tid, 0.0) + score * eff_fts_w
            for tid, score in vec_results:
                combined[tid] = combined.get(tid, 0.0) + score * eff_vec_w

            # --- Recency signal (the one active axis: transaction time or cycle) ---
            if recency_active:
                backends_used.add("recency")
                if transaction_now is not None:
                    recency_scores = await self._load_transaction_recency_scores(
                        thought_ids=set(combined.keys()),
                        now=transaction_now,
                        half_life_seconds=resolved_recency_now_half_life,
                    )
                else:
                    recency_scores = await self._load_recency_scores(
                        thought_ids=set(combined.keys()),
                        current_cycle=current_cycle if current_cycle is not None else 0,
                        recency_half_life=resolved_recency_half_life,
                    )
                for thought_id, recency_score in recency_scores.items():
                    combined[thought_id] = combined.get(thought_id, 0.0) + recency_score * eff_rec_w

            # --- Priority signal ---
            if priority_active and combined:
                backends_used.add("priority")
                priority_scores = await self._load_priority_scores(
                    thought_ids=set(combined.keys()),
                )
                for thought_id, priority_score in priority_scores.items():
                    combined[thought_id] = (
                        combined.get(thought_id, 0.0) + priority_score * eff_pri_w
                    )

            # One instant for the graph signal and the expansion below, so an edge
            # is judged valid or ended the same way by the boost, the ceiling count
            # and the traversal.
            edge_validity_now = datetime.datetime.now(datetime.UTC).isoformat()

            # --- Graph signal (1-hop-weighted, semantic base only) ---
            if graph_active and combined:
                graph_boosts = await self._load_graph_signal(
                    candidate_scores=semantic_base,
                    graph_edge_decay=resolved_graph_edge_decay,
                    max_neighbors=resolved_max_neighbors,
                    now_iso=edge_validity_now,
                    _filter_clause=filter_clause_plain,
                )
                if graph_boosts:
                    backends_used.add("graph")
                    for thought_id, graph_boost in graph_boosts.items():
                        combined[thought_id] = (
                            combined.get(thought_id, 0.0) + graph_boost * eff_gra_w
                        )

            # --- Candidate expansion via CONSOLIDATED_FROM ---
            if search_config.graph_expansion_enabled and combined:
                _added = await self._expand_via_consolidated_from(
                    combined=combined,
                    expansion_top_n=search_config.graph_expansion_top_n,
                    propagation_factor=search_config.graph_expansion_propagation_factor,
                    max_sources_per_reflection=search_config.graph_expansion_max_sources_per_reflection,
                    reflection_source_ceiling=search_config.graph_expansion_reflection_source_ceiling,
                    expansion_sources=None,
                    include_archived=include_archived,
                    now_iso=edge_validity_now,
                    _filter_clause=filter_clause_plain,
                    _expiry_now=expiry_now,
                )
                if _added > 0:
                    backends_used.add("graph_expansion")

            # --- REFLECTION filter + boost + collapse-by-unit + top-K cap ---
            # Shared with the query-less fallback path above, so both paths
            # enforce the same per-call limits regardless of which arms produced
            # ``combined``.
            reflection_ids = await self._apply_reflection_filter_boost(
                combined=combined,
                include_reflections=include_reflections,
                resolved_reflection_boost=resolved_reflection_boost,
                needs_reflection_ids=needs_reflection_ids,
            )
            # Deterministic total order: score descending, canonical thought_id
            # ascending — invariant to dict/scan order.
            ranked = _sort_scored_descending(list(combined.items()))
            final, reflections_evicted = await self._apply_collapse_and_topk_cap(
                ranked=ranked,
                collapse_paths=collapse_paths,
                collapse_max_per_unit=collapse_max_per_unit,
                reflection_ids=reflection_ids,
                resolved_reflection_topk_cap=resolved_reflection_topk_cap,
                include_reflections=include_reflections,
                top_k=top_k,
            )

            await self._core._metrics.record_search_latency(
                (_time.perf_counter() - _t_start) * 1000
            )

            self._core._buffer_accesses([tid for tid, _ in final])
            return HybridSearchResult(
                results=final,
                backends_used=frozenset(backends_used),
                reflections_evicted=reflections_evicted,
            )

    async def _batch_fetch_embedding_blobs(
        self, thought_ids: list[str]
    ) -> dict[str, tuple[int, bytes]]:
        """Fetch ``(dimension, vector_blob)`` for many thoughts in one pass.

        Fetches the rows with a single ``... IN (...)`` query per chunk. This
        helper's own limit, ``_SQLITE_MAX_VARS`` (999), caps the ids bound into
        one statement, so a longer id list is chunked. Ids with
        no embedding row are simply absent from the result -- the caller maps
        them to a zero score.

        The default ``embedding_id`` is a deterministic function of the owner
        (``uuid5(thought_id)``), so a thought normally has one embedding row. To
        stay faithful even to the pathological case of a caller writing several
        rows for one owner under explicit distinct ``embedding_id`` values, rows
        are ordered by ``rowid`` and the first per owner is kept -- the same
        lowest-``rowid`` row a bare ``get_embedding`` ``fetchone()`` returns.

        Args:
            thought_ids: Thought ids whose embeddings to fetch.

        Returns:
            Mapping of ``thought_id`` to ``(dimension, vector_blob)`` for every
            id that has a ``THOUGHT`` embedding row.

        """
        embeddings_by_id: dict[str, tuple[int, bytes]] = {}
        for chunk_start in range(0, len(thought_ids), _SQLITE_MAX_VARS):
            id_chunk = thought_ids[chunk_start : chunk_start + _SQLITE_MAX_VARS]
            placeholders = ", ".join("?" for _ in id_chunk)
            cursor = await self._core._db.execute(
                f"SELECT owner_id, dimension, vector_blob FROM embedding"  # noqa: S608
                f" WHERE owner_type = 'THOUGHT' AND owner_id IN ({placeholders})"
                f" ORDER BY rowid",
                id_chunk,
            )
            for row in await cursor.fetchall():
                # ``setdefault`` keeps the first (lowest-rowid) row per owner,
                # matching ``get_embedding``'s ``fetchone()`` under duplicates.
                embeddings_by_id.setdefault(
                    str(row["owner_id"]),
                    (int(row["dimension"]), row["vector_blob"]),
                )
        return embeddings_by_id

    async def search_reflections_only(
        self,
        query_text: str,
        query_vector: list[float] | None = None,
        *,
        top_k: int = 10,
        current_cycle: int | None = None,
    ) -> HybridSearchResult:
        """Body of :meth:`SqliteEngravaCore.search_reflections_only`; see its docstring."""
        require_non_negative_bound("top_k", top_k)

        import math  # noqa: PLC0415
        import time as _time  # noqa: PLC0415

        from engrava.domain.models.search import HybridSearchResult  # noqa: PLC0415

        _t_start = _time.perf_counter()
        # Pin the expiry boundary before the optional provider await so a slow
        # embedding call cannot change eligibility during this search.
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()

        # Resolve effective query vector (auto-embed if provider available)
        effective_vector = query_vector
        if (
            effective_vector is None
            and self._core._embedding_provider is not None
            and query_text.strip()
        ):
            await self._core._ensure_query_prefix_pairs()
            effective_vector = await _embed_query(self._core._embedding_provider, query_text)

        # Fetch all eligible REFLECTION thought IDs directly — complete, no
        # pagination gap. Capture the wall-clock boundary once so every row is
        # evaluated against the same instant. Retired REFLECTIONs and expired
        # rows are excluded by the same freshness floors the general ranked
        # paths apply.
        cursor = await self._core._db.execute(
            "SELECT thought_id FROM thought "
            "WHERE thought_type = 'REFLECTION' AND lifecycle_status = 'ACTIVE' "
            "AND (expires_at IS NULL OR expires_at > ?) "
            "ORDER BY thought_id ASC",
            (now_iso,),
        )
        rows = await cursor.fetchall()
        reflection_ids = [str(r["thought_id"]) for r in rows]

        if not reflection_ids:
            await self._core._metrics.record_search_latency(
                (_time.perf_counter() - _t_start) * 1000
            )
            return HybridSearchResult(results=[], backends_used=frozenset())

        if effective_vector is None:
            # No scoring available — return unranked, capped at top_k
            await self._core._metrics.record_search_latency(
                (_time.perf_counter() - _t_start) * 1000
            )
            self._core._buffer_accesses(reflection_ids[:top_k])
            return HybridSearchResult(
                results=[(rid, 0.0) for rid in reflection_ids[:top_k]],
                backends_used=frozenset(),
            )

        # Score each REFLECTION by cosine similarity to the query vector
        q_norm = math.sqrt(sum(x * x for x in effective_vector))
        if q_norm == 0.0:
            await self._core._metrics.record_search_latency(
                (_time.perf_counter() - _t_start) * 1000
            )
            self._core._buffer_accesses(reflection_ids[:top_k])
            return HybridSearchResult(
                results=[(rid, 0.0) for rid in reflection_ids[:top_k]],
                backends_used=frozenset({"vector"}),
            )

        backends_used_set: set[str] = {"vector"}
        # Batch-fetch every REFLECTION embedding in one pass; an id with no
        # embedding row is scored 0.0.
        embeddings_by_id = await self._batch_fetch_embedding_blobs(reflection_ids)

        scores = self._cosine_score_reflections(
            reflection_ids, effective_vector, q_norm, embeddings_by_id
        )

        # Optional recency blend when current_cycle is provided. One source for
        # the fallback: a store with no SearchConfig resolves exactly
        # SearchConfig()'s own field defaults, the same as search_hybrid's
        # _resolve_hybrid_defaults (see SearchConfig in engrava.config).
        if current_cycle is not None:
            backends_used_set.add("recency")
            from engrava.config import (  # noqa: PLC0415 -- deferred: the config module imports this one
                SearchConfig as _SearchConfig,
            )

            search_config = self._core._search_config or _SearchConfig()
            recency_weight = search_config.default_recency_weight
            recency_half_life = search_config.recency_half_life
            if recency_weight > 0.0:
                recency_scores = await self._load_recency_scores(
                    thought_ids={rid for rid, _ in scores},
                    current_cycle=current_cycle,
                    recency_half_life=recency_half_life,
                )
                vec_w = 1.0 - recency_weight
                scores = [
                    (rid, sim * vec_w + recency_scores.get(rid, 0.0) * recency_weight)
                    for rid, sim in scores
                ]

        scores = _sort_scored_descending(scores)
        await self._core._metrics.record_search_latency((_time.perf_counter() - _t_start) * 1000)
        final_scores = scores[:top_k]
        self._core._buffer_accesses([rid for rid, _ in final_scores])
        return HybridSearchResult(
            results=final_scores,
            backends_used=frozenset(backends_used_set),
        )

    @staticmethod
    def _cosine_score_reflections(
        reflection_ids: list[str],
        query_vector: list[float],
        query_norm: float,
        embeddings_by_id: dict[str, tuple[int, bytes]],
    ) -> list[tuple[str, float]]:
        """Score each reflection id by cosine similarity to the query vector.

        A reflection with no stored embedding, or a zero-norm embedding, scores
        ``0.0`` — matching the per-row behaviour of the general ranked
        retrieval paths.

        Args:
            reflection_ids: REFLECTION thought ids to score, in output order.
            query_vector: The effective (auto-embedded or supplied) query vector.
            query_norm: Precomputed L2 norm of ``query_vector`` (non-zero).
            embeddings_by_id: Batch-fetched ``(dimension, blob)`` per id.

        Returns:
            ``(reflection_id, cosine_score)`` pairs in ``reflection_ids`` order.

        """
        scores: list[tuple[str, float]] = []
        for rid in reflection_ids:
            emb = embeddings_by_id.get(rid)
            if emb is None:
                scores.append((rid, 0.0))
                continue
            dimension, blob = emb
            vec = list(struct.unpack(f"{dimension}f", blob))
            v_norm = math.sqrt(sum(x * x for x in vec))
            if v_norm == 0.0:
                scores.append((rid, 0.0))
                continue
            dot = sum(a * b for a, b in zip(query_vector, vec, strict=False))
            scores.append((rid, dot / (query_norm * v_norm)))
        return scores
