"""Metadata and visibility filters for the ranked retrieval path.

These value objects let a caller scope a ranked query (``search_hybrid`` /
``recall``) to rows whose ``metadata_json`` satisfies a typed predicate —
**without** dropping to raw SQL (which loses hybrid ranking) or
over-fetching and post-filtering (which starves ``top_k``).

Scope (binding): this is a **query capability, not a security boundary.**
The filter narrows what a ranked query *considers*; it performs no
authentication, authorization, ownership validation, or write enforcement.
For cross-agent / cross-tenant isolation use a store per tenant
(:class:`~engrava.infrastructure.service_manager.EngravaManager`); for
shared-corpus access control use the commercial RBAC tier.

Two parameters, by design:

* :class:`MetadataFilter` — an ``AND``-conjunction of
  :class:`FieldPredicate` (operators :attr:`FieldOp.EQ` and
  :attr:`FieldOp.IN`). An empty ``MetadataFilter`` is a match-all no-op,
  equivalent to passing ``None``.
* :class:`VisibilityQueryFilter` — the bounded ``(visibility IN … [OR
  owner = …])`` shape. Its all-empty form is *rejected*, because an
  all-empty visibility predicate matches nothing — a silent trap.

The effective predicate is their conjunction
``P_filters AND ( P_visibility )`` with the visibility ``OR`` always
parenthesised, and the whole per-row predicate guarded by
``CASE WHEN json_valid(metadata_json) THEN (...) ELSE 0 END`` so a row
holding malformed JSON is non-matching and never aborts the query.

:class:`ValidTime` is a separate value object, not part of that conjunction: a
valid-time predicate over the thought's own ``valid_from`` / ``valid_until``
columns (``at``, ``within``, ``between``), with the same meaning as the
MindQL predicates of those names. It is applied beside the metadata
predicate and outside its ``json_valid`` guard.

Value semantics are **SQLite value equality**, not strict JSON-type
matching: SQLite's JSON1 stores booleans as integers, so ``EQ True``
aliases ``EQ 1`` and ``EQ False`` aliases ``EQ 0``. This is documented
behaviour, chosen to avoid a per-row ``json_type`` cost on the
exhaustive vector arm.
"""

from __future__ import annotations

import enum
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from engrava.domain.exceptions import InvalidFilterError, InvalidFilterPathError
from engrava.domain.models._temporal import canonical_timestamp, parse_iso8601_to_utc

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Allowed leaf-value domain for an ``EQ`` value and each ``IN`` element.
#: Mirrors the JSON scalar domain; values bind as SQL parameters and
#: compare under SQLite value equality.
FilterScalar = str | int | float | bool | None

#: JSONPath grammar accepted by :class:`FieldPredicate`. Restricts paths to
#: a ``$`` root followed by dot-identifiers (``.key``) and bracketed array
#: indices (``[0]``). Anything else is rejected with
#: :class:`~engrava.domain.exceptions.InvalidFilterPathError`. The path is
#: *also* bound as a SQL parameter (defence in depth), so this grammar is
#: a contract check, not the sole injection guard.
_PATH_RE: Final = re.compile(r"^\$(\.[A-Za-z0-9_]+|\[[0-9]+\])*$")

#: A path that names one key of the top-level object (``$.scope``). Such a path
#: is read key by key (see :meth:`FieldPredicate.compile`), because SQLite's path
#: lookup treats a key with an escaped NUL as equal to the key it starts with.
_SINGLE_KEY_PATH_RE: Final = re.compile(r"^\$\.([A-Za-z0-9_]+)$")

#: SQLite stores integers in a signed 64-bit cell. A Python ``int`` outside
#: this range cannot bind and would fail at execution time, so it is
#: rejected at construction to preserve the "never mid-query" contract.
_INT64_MIN: Final = -(2**63)
_INT64_MAX: Final = 2**63 - 1

#: Upper bound on the total number of field predicates in one effective
#: predicate. ``json_each`` removes the per-element bind-variable cost of
#: ``IN``, but it does not lift SQLite's statement-variable / expression
#: limits, so a pathologically large conjunction is rejected at
#: construction against this documented maximum (never mid-query). Well
#: above any realistic hand-written filter.
MAX_PREDICATE_COUNT: Final = 250


def _validate_scalar(value: FilterScalar, *, context: str) -> None:
    """Validate that ``value`` is in the allowed scalar domain.

    ``bool`` is intentionally accepted (it aliases ``int`` under SQLite
    value equality — documented in the module docstring). ``int`` is
    range-checked against SQLite's signed 64-bit cell; ``float`` is
    rejected when non-finite (``NaN``/``±inf`` cannot round-trip JSON or
    bind meaningfully).

    Args:
        value: The candidate scalar.
        context: Human-readable origin for the error message (e.g.
            ``"EQ value"`` or ``"IN element"``).

    Raises:
        InvalidFilterError: If ``value`` is out of the allowed domain.

    """
    # Order matters: ``bool`` is a subclass of ``int``, so test it first to
    # avoid range-checking ``True``/``False`` as integers (harmless, but the
    # message would mislead).
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int):
        if not (_INT64_MIN <= value <= _INT64_MAX):
            msg = (
                f"{context} integer {value} is outside SQLite's signed "
                f"64-bit range [{_INT64_MIN}, {_INT64_MAX}]"
            )
            raise InvalidFilterError(msg)
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            msg = f"{context} float must be finite, got {value!r}"
            raise InvalidFilterError(msg)
        return
    if isinstance(value, str):
        return
    msg = f"{context} must be one of str, int, float, bool, or None; got {type(value).__name__}"
    raise InvalidFilterError(msg)


def _validate_path(path: object) -> None:
    """Validate a JSONPath against the restricted grammar.

    Uses ``fullmatch`` rather than ``match`` so a trailing newline (which
    ``$`` would otherwise admit) is rejected — the grammar must match the
    *entire* string. A non-string path is also rejected as a typed error
    (never a bare ``TypeError``), preserving the "construction-time only"
    contract.

    Args:
        path: The candidate path (must be a ``str``).

    Raises:
        InvalidFilterPathError: If ``path`` is not a string, or does not
            match the grammar exactly.

    """
    if not isinstance(path, str) or not _PATH_RE.fullmatch(path):
        raise InvalidFilterPathError(path if isinstance(path, str) else repr(path))


def compile_path_read(column: str, path: str) -> tuple[str, list[object]]:
    """Return the SQL expression that reads ``path`` from ``column``, and its params.

    The one place a metadata path is read in SQL. A path that names one key of the
    top-level object (``$.k``) is read **exactly**: SQLite's path lookup treats a
    key that starts with ``k`` and goes on with an escaped NUL character as the
    key ``k``, which Python does not, so a reader that used it alone could report
    another value than the decoded record carries. A document without the
    six-character escape for NUL cannot hold such a key, so the cheap
    ``json_extract`` is exact for it; a document with the escape is read key by
    key over ``json_each`` (the first value of a repeated key counts, as in the
    decoded record). The test for the escape is a ``GLOB``, which SQLite scans
    faster than ``instr`` and which has no escape character of its own, so the
    backslash in the pattern is literal. Only a TEXT value takes the cheap path:
    a SQLite built with ``LIKE_DOESNT_MATCH_BLOBS`` (the system library of some
    Linux distributions) never lets ``GLOB`` match a BLOB, so the test cannot
    see the escape in one. A BLOB, which only hand-written SQL stores, is read
    key by key, which is exact for it in any database encoding; a NULL reads as
    NULL on either path. Every other path (more than one segment, or an index)
    is read with ``json_extract``.

    The caller guards the expression with ``json_valid`` where the column may
    hold malformed JSON.

    Args:
        column: SQL column expression holding the JSON document.
        path: A JSONPath already checked against the filter path grammar.

    Returns:
        A ``(sql_expression, params)`` pair; ``params`` are positional, in
        expression order.

    """
    single = _SINGLE_KEY_PATH_RE.fullmatch(path)
    if single is None:
        return (f"json_extract({column}, ?)", [path])
    sql = (
        f"CASE WHEN typeof({column}) = 'text' AND {column} NOT GLOB '*\\u0000*' "  # noqa: S608
        f"THEN json_extract({column}, ?) "
        f"ELSE (SELECT value FROM json_each({column}) WHERE key = ? LIMIT 1) END"
    )
    return (sql, [path, single.group(1)])


class FieldOp(enum.Enum):
    """Operator for a :class:`FieldPredicate`.

    Only equality and membership are expressible in this version.
    Negation/inequality (``!=``, ``NOT IN``) and ranges
    (``>``/``<``/``BETWEEN``) are intentionally not supported; attempting
    any other operator raises
    :class:`~engrava.domain.exceptions.InvalidFilterError` at construction.

    Attributes:
        EQ: Equality against a single scalar. ``EQ None`` matches both a
            missing path and a JSON ``null`` (compiles to ``IS NULL``).
        IN: Membership in a collection of scalars. An empty collection
            matches nothing.

    """

    EQ = "EQ"
    IN = "IN"


@dataclass(frozen=True)
class FieldPredicate:
    """A single typed predicate over one ``metadata_json`` path.

    Construction validates the path grammar and the value domain so an
    invalid predicate can never reach query compilation.

    Args:
        path: JSONPath of the restricted shape ``$``, ``$.key`` or
            ``$[0]`` (dot-identifiers and bracketed indices only).
        op: The operator (:attr:`FieldOp.EQ` or :attr:`FieldOp.IN`).
        value: For :attr:`FieldOp.EQ`, a single scalar
            (``str | int | float | bool | None``). For :attr:`FieldOp.IN`,
            a collection of such scalars (an empty collection matches
            nothing). Collections are normalised to a tuple so the
            predicate stays hashable/frozen.

    Raises:
        InvalidFilterPathError: If ``path`` violates the grammar.
        InvalidFilterError: If ``op`` is unsupported, or any value is
            outside the allowed scalar domain (non-finite float,
            out-of-range int, unsupported type).

    Examples:
        >>> FieldPredicate("$.session_id", FieldOp.EQ, "s-1").op.value
        'EQ'
        >>> FieldPredicate("$.role", FieldOp.IN, ("user", "system")).value
        ('user', 'system')

    """

    path: str
    op: FieldOp
    value: FilterScalar | tuple[FilterScalar, ...]

    def __init__(
        self,
        path: str,
        op: FieldOp,
        value: FilterScalar | Iterable[FilterScalar],
    ) -> None:
        """Validate and freeze the predicate (see class docstring)."""
        _validate_path(path)
        if not isinstance(op, FieldOp):
            msg = (
                f"unsupported filter operator {op!r}: only FieldOp.EQ and FieldOp.IN are supported"
            )
            raise InvalidFilterError(msg)

        normalized: FilterScalar | tuple[FilterScalar, ...]
        if op is FieldOp.IN:
            if isinstance(value, str | bytes) or not isinstance(value, Iterable):
                msg = "FieldOp.IN value must be a collection of scalars"
                raise InvalidFilterError(msg)
            elements = tuple(value)
            for element in elements:
                _validate_scalar(element, context="IN element")
            normalized = elements
        else:
            if isinstance(value, Iterable) and not isinstance(value, str | bytes):
                msg = "FieldOp.EQ value must be a single scalar, not a collection"
                raise InvalidFilterError(msg)
            # The Iterable branch above has already excluded every non-scalar.
            _validate_scalar(value, context="EQ value")  # type: ignore[arg-type]  # narrowed above
            normalized = value  # type: ignore[assignment]  # narrowed to a scalar above

        # Frozen dataclass: bypass the blocked setattr to store fields.
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "op", op)
        object.__setattr__(self, "value", normalized)

    def compile(self, *, column: str) -> tuple[str, list[object]]:
        """Compile this predicate to an inner SQL fragment and its params.

        The fragment references ``column`` (the JSON-bearing column, e.g.
        ``t.metadata_json``) and is *not* itself ``json_valid``-guarded —
        the caller wraps the whole effective predicate once (see
        :func:`compile_effective_predicate`).

        The path is read through :func:`compile_path_read`: a one-key path
        (``$.k``) matches the key exactly, so a filter cannot select a row whose
        decoded ``k`` is another value, or none; every other path is read with
        ``json_extract``.

        Args:
            column: SQL column expression holding the JSON document.

        Returns:
            A ``(sql_fragment, params)`` pair. ``params`` are positional,
            in fragment order.

        """
        value_sql, value_params = compile_path_read(column, self.path)
        if self.op is FieldOp.IN:
            elements = self.value if isinstance(self.value, tuple) else ()
            # Empty IN matches nothing. Use a contradiction rather than an
            # empty ``IN ()`` (a syntax error in SQLite).
            if not elements:
                return ("0 = 1", [])
            non_null = [e for e in elements if e is not None]
            has_null = len(non_null) != len(elements)
            terms: list[str] = []
            params: list[object] = []
            if non_null:
                # Bind the whole collection as ONE JSON-array parameter via
                # json_each — no per-element bind-variable cost. ``column`` is
                # a fixed internal literal (never user input); the path and
                # values are bound parameters.
                terms.append(f"{value_sql} IN (SELECT value FROM json_each(?))")  # noqa: S608
                params.extend(value_params)
                params.append(json.dumps(non_null))
            if has_null:
                # A NULL member folds into the IS NULL branch (the lookup
                # yields NULL for both a missing path and a JSON null).
                terms.append(f"{value_sql} IS NULL")
                params.extend(value_params)
            fragment = "(" + " OR ".join(terms) + ")"
            return (fragment, params)

        # EQ
        if self.value is None:
            # SQL ``NULL = NULL`` is NULL, so EQ None must compile to IS NULL.
            return (f"{value_sql} IS NULL", value_params)
        return (f"{value_sql} = ?", [*value_params, self.value])


@dataclass(frozen=True)
class MetadataFilter:
    """An ``AND``-conjunction of :class:`FieldPredicate` over ``metadata_json``.

    An empty ``MetadataFilter`` (zero predicates) is a **match-all no-op**,
    equivalent to passing ``None`` — ``AND`` of nothing is conventionally
    ``TRUE``, and the common "start empty, append from request params"
    pattern expects an empty filter to *widen*, not narrow. (Deliberately
    the opposite of :class:`VisibilityQueryFilter`, whose all-empty form is
    rejected.)

    This is a query refinement, **not** a security boundary (see module
    docstring).

    Args:
        predicates: The field predicates to ``AND`` together. Normalised to
            a tuple so the filter stays hashable/frozen.

    Raises:
        InvalidFilterError: If the predicate count exceeds
            :data:`MAX_PREDICATE_COUNT`.

    Examples:
        >>> f = MetadataFilter(
        ...     [FieldPredicate("$.session_id", FieldOp.EQ, "s-1")]
        ... )
        >>> f.is_empty()
        False
        >>> MetadataFilter([]).is_empty()
        True

    """

    predicates: tuple[FieldPredicate, ...]

    def __init__(self, predicates: Sequence[FieldPredicate] = ()) -> None:
        """Validate the elements + predicate count and freeze the filter."""
        try:
            normalized = tuple(predicates)
        except TypeError as exc:
            # A non-iterable ``predicates`` (e.g. None) must surface as the
            # typed construction error, never a bare TypeError.
            msg = (
                "MetadataFilter predicates must be an iterable of "
                f"FieldPredicate; got {predicates!r}"
            )
            raise InvalidFilterError(msg) from exc
        for predicate in normalized:
            if not isinstance(predicate, FieldPredicate):
                msg = (
                    "MetadataFilter predicates must be FieldPredicate "
                    f"instances; got {type(predicate).__name__}"
                )
                raise InvalidFilterError(msg)
        if len(normalized) > MAX_PREDICATE_COUNT:
            msg = (
                f"MetadataFilter has {len(normalized)} predicates, exceeding "
                f"the maximum of {MAX_PREDICATE_COUNT}"
            )
            raise InvalidFilterError(msg)
        object.__setattr__(self, "predicates", normalized)

    def is_empty(self) -> bool:
        """Return ``True`` when the filter holds no predicates (match-all).

        Returns:
            ``True`` when this filter is the match-all no-op.

        """
        return len(self.predicates) == 0

    def compile(self, *, column: str) -> tuple[str, list[object]]:
        """Compile the conjunction to an inner SQL fragment and its params.

        Args:
            column: SQL column expression holding the JSON document.

        Returns:
            A ``(sql_fragment, params)`` pair. The fragment is ``"1 = 1"``
            (match-all) when the filter is empty.

        """
        if self.is_empty():
            return ("1 = 1", [])
        fragments: list[str] = []
        params: list[object] = []
        for predicate in self.predicates:
            fragment, predicate_params = predicate.compile(column=column)
            fragments.append(fragment)
            params.extend(predicate_params)
        return ("(" + " AND ".join(fragments) + ")", params)


@dataclass(frozen=True)
class VisibilityQueryFilter:
    """Bounded ``(visibility IN … [OR owner = …])`` query refinement.

    Reads ``$.visibility`` and ``$.owner`` from ``metadata_json`` and
    compiles to a parenthesised group so its ``OR`` can never bind looser
    than the surrounding ``AND``.

    **This is a query filter, NOT access control.** It performs no
    authentication, authorization, ownership validation, or write
    enforcement. The caller supplies (and can forge) ``owner`` and the
    stored ``visibility``; the filter is bypassable by passing
    ``visibility=None``, by using another API, or by issuing raw SQL. It
    **must not** be used to protect tenant data — for cross-tenant
    isolation use a store per tenant
    (:class:`~engrava.infrastructure.service_manager.EngravaManager`); for
    shared-corpus access control use the commercial RBAC tier. ``visibility``
    intent is only as trustworthy as the metadata the application writes;
    this filter neither stamps nor enforces it.

    Args:
        allowed: Visibility values to admit (matched against
            ``$.visibility``). Normalised to a ``frozenset``.
        owner: When provided, rows whose ``$.owner`` equals this value are
            also admitted (the ``OR`` branch) — the "public-or-mine"
            pattern. When ``None`` the ``OR`` branch is omitted.

    Raises:
        InvalidFilterError: If the all-empty form
            (``allowed=frozenset(), owner=None``) is used — it would match
            nothing, and a loud error beats silently returning zero rows.

    Examples:
        >>> v = VisibilityQueryFilter(frozenset({"public"}), owner="alice")
        >>> v.owner
        'alice'

    """

    allowed: frozenset[str]
    owner: str | None

    def __init__(self, allowed: Iterable[str], owner: str | None = None) -> None:
        """Validate types + non-emptiness and freeze the filter.

        Raises:
            InvalidFilterError: If ``allowed`` is a bare ``str`` (a common
                mistake that would silently iterate characters), if any
                ``allowed`` member is not a ``str``, if ``owner`` is neither
                ``str`` nor ``None``, or if the filter is all-empty.

        """
        if isinstance(allowed, str | bytes):
            msg = "VisibilityQueryFilter.allowed must be a collection of strings, not a bare string"
            raise InvalidFilterError(msg)
        try:
            normalized = frozenset(allowed)
        except TypeError as exc:
            # A non-iterable ``allowed`` (e.g. None) or an unhashable member
            # (e.g. a list) must surface as the typed construction error.
            msg = (
                "VisibilityQueryFilter.allowed must be a collection of "
                f"hashable strings; got {allowed!r}"
            )
            raise InvalidFilterError(msg) from exc
        for value in normalized:
            if not isinstance(value, str):
                msg = (
                    f"VisibilityQueryFilter.allowed members must be str; got {type(value).__name__}"
                )
                raise InvalidFilterError(msg)
        if owner is not None and not isinstance(owner, str):
            msg = f"VisibilityQueryFilter.owner must be str or None; got {type(owner).__name__}"
            raise InvalidFilterError(msg)
        if not normalized and owner is None:
            msg = (
                "VisibilityQueryFilter is empty (allowed=frozenset(), "
                "owner=None): an all-empty visibility filter matches nothing"
            )
            raise InvalidFilterError(msg)
        object.__setattr__(self, "allowed", normalized)
        object.__setattr__(self, "owner", owner)

    def compile(self, *, column: str) -> tuple[str, list[object]]:
        """Compile to a parenthesised SQL group and its params.

        Args:
            column: SQL column expression holding the JSON document.

        Returns:
            A ``(sql_fragment, params)`` pair. The fragment is always
            wrapped in parentheses so its ``OR`` is precedence-safe.

        """
        terms: list[str] = []
        params: list[object] = []
        if self.allowed:
            # Sorted for a deterministic, stable bound JSON-array param.
            # ``column`` is a fixed internal literal; ``$.visibility`` is a
            # constant path, read like any other one-key path; the array is a
            # bound parameter.
            visibility_sql, visibility_params = compile_path_read(column, "$.visibility")
            terms.append(f"{visibility_sql} IN (SELECT value FROM json_each(?))")  # noqa: S608
            params.extend(visibility_params)
            params.append(json.dumps(sorted(self.allowed)))
        if self.owner is not None:
            owner_sql, owner_params = compile_path_read(column, "$.owner")
            terms.append(f"{owner_sql} = ?")
            params.extend(owner_params)
            params.append(self.owner)
        return ("(" + " OR ".join(terms) + ")", params)


def compile_effective_predicate(
    filters: MetadataFilter | None,
    visibility: VisibilityQueryFilter | None,
    *,
    column: str,
) -> tuple[str, list[object]] | None:
    """Compile ``filters`` and ``visibility`` into one guarded SQL predicate.

    Produces the per-row predicate
    ``CASE WHEN json_valid(<column>) THEN ( P_filters AND ( P_visibility ) )
    ELSE 0 END`` — the ``json_valid`` guard wraps the **whole** predicate
    (including the visibility group), so a row holding malformed JSON is
    non-matching for every predicate and never aborts the query.

    Args:
        filters: Optional metadata conjunction. ``None`` or an empty filter
            contributes ``TRUE``.
        visibility: Optional bounded visibility group. ``None`` contributes
            ``TRUE``.
        column: SQL column expression holding the JSON document (e.g.
            ``t.metadata_json``).

    Returns:
        A ``(sql_fragment, params)`` pair ready to ``AND`` into a ``WHERE``
        clause, or ``None`` when neither argument constrains anything (so
        the caller can preserve the exact unfiltered query path).

    """
    has_filters = filters is not None and not filters.is_empty()
    has_visibility = visibility is not None
    if not has_filters and not has_visibility:
        return None

    conjuncts: list[str] = []
    params: list[object] = []
    if has_filters and filters is not None:
        fragment, filter_params = filters.compile(column=column)
        conjuncts.append(fragment)
        params.extend(filter_params)
    if has_visibility and visibility is not None:
        fragment, visibility_params = visibility.compile(column=column)
        conjuncts.append(fragment)
        params.extend(visibility_params)

    inner = " AND ".join(conjuncts)
    guarded = f"CASE WHEN json_valid({column}) THEN ({inner}) ELSE 0 END"
    return (guarded, params)


class ValidTimeKind(enum.Enum):
    """The shape of a :class:`ValidTime` predicate.

    Attributes:
        AT: The thought's interval contains one instant.
        WITHIN: The thought's interval overlaps a half-open window.
        BETWEEN: The thought's interval lies inside a closed range.

    """

    AT = "AT"
    WITHIN = "WITHIN"
    BETWEEN = "BETWEEN"


def _canonical_bound(value: object, *, name: str) -> str:
    """Return a :class:`ValidTime` argument in the canonical UTC form.

    Args:
        value: The caller's timestamp. A naive value is read as UTC.
        name: The argument's name, for the error message.

    Returns:
        The canonical string form the store keeps, so a plain text comparison
        against a stored ``valid_from`` / ``valid_until`` orders by instant.

    Raises:
        TypeError: If ``value`` is not a ``str``.
        ValueError: If ``value`` is not ISO-8601, or has no UTC form within the
            supported ``datetime`` range.

    """
    if not isinstance(value, str):
        msg = f"ValidTime {name} must be an ISO-8601 string, got {type(value).__name__}"
        raise TypeError(msg)
    try:
        return canonical_timestamp(value)
    except ValueError as exc:
        msg = f"ValidTime {name}: {exc}"
        raise ValueError(msg) from exc


@dataclass(frozen=True)
class ValidTime:
    """A valid-time predicate over the thought's own ``valid_from`` / ``valid_until``.

    Build one with :meth:`at`, :meth:`within` or :meth:`between`. Each carries the
    meaning of the MindQL predicate of the same name, and a ``NULL`` bound is open
    (negative infinity for ``valid_from``, positive infinity for ``valid_until``):

    * ``at(t)`` selects the thoughts whose interval contains ``t``:
      ``valid_from`` is open or ``<= t``, and ``valid_until`` is open or ``> t``.
    * ``within(start, end)`` selects the thoughts whose interval overlaps the
      half-open window ``[start, end)``: ``valid_from`` is open or ``< end``, and
      ``valid_until`` is open or ``> start``.
    * ``between(start, end)`` selects the thoughts whose interval lies inside the
      closed range ``[start, end]``: both bounds are set, ``valid_from >= start``
      and ``valid_until <= end``. A thought with an open bound never matches.

    Timestamps go through the store's own timestamp validator: a naive value is
    read as UTC, an aware value is converted to UTC, and the value is held in
    the canonical form the store writes, so two spellings of one instant select
    the same thoughts. Equal ``start`` and ``end`` are allowed and keep the
    meaning above (``within(t, t)`` selects the thoughts whose interval has ``t``
    strictly inside, an open bound included).

    One restriction beyond MindQL, which accepts a reversed window and lets it
    match unbounded and wide thoughts: ``within`` and ``between`` raise
    ``ValueError`` when ``start`` is after ``end``, because a reversed window in
    an API call is a caller error.

    The predicate is taken by ``search_hybrid``, ``recall``, ``list_thoughts``
    and ``count_thoughts`` as ``valid_time=``. A query that passes ``None``
    behaves as it did before.

    Args:
        kind: The predicate shape.
        start: The instant (``AT``) or the lower bound.
        end: The upper bound; ``None`` for ``AT``, required otherwise.

    Raises:
        TypeError: If ``kind`` is not a :class:`ValidTimeKind`, or a timestamp is
            not a ``str``.
        ValueError: If a timestamp is not ISO-8601, ``AT`` is given an ``end``,
            another kind is given none, or ``start`` is after ``end``.

    Examples:
        >>> ValidTime.at("2026-03-15").start
        '2026-03-15T00:00:00+00:00'
        >>> ValidTime.within("2026-01-01", "2026-02-01").kind.value
        'WITHIN'

    """

    kind: ValidTimeKind
    start: str
    end: str | None

    def __init__(self, kind: ValidTimeKind, start: str, end: str | None = None) -> None:
        """Validate and freeze the predicate (see class docstring)."""
        if not isinstance(kind, ValidTimeKind):
            msg = f"ValidTime kind must be a ValidTimeKind, got {type(kind).__name__}"
            raise TypeError(msg)
        canonical_start = _canonical_bound(start, name="start")
        canonical_end: str | None = None
        if kind is ValidTimeKind.AT:
            if end is not None:
                msg = "ValidTime.at takes one instant: end must be None"
                raise ValueError(msg)
        else:
            if end is None:
                msg = f"ValidTime.{kind.value.lower()} needs both start and end"
                raise ValueError(msg)
            canonical_end = _canonical_bound(end, name="end")
            if parse_iso8601_to_utc(canonical_start) > parse_iso8601_to_utc(canonical_end):
                msg = (
                    f"ValidTime.{kind.value.lower()} start ({canonical_start!r}) must not be "
                    f"after end ({canonical_end!r}): a reversed window is rejected"
                )
                raise ValueError(msg)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "start", canonical_start)
        object.__setattr__(self, "end", canonical_end)

    @classmethod
    def at(cls, instant: str) -> ValidTime:
        """Select thoughts whose interval contains ``instant``.

        Args:
            instant: ISO-8601 timestamp; a naive value is read as UTC.

        Returns:
            The predicate.

        Raises:
            TypeError: If ``instant`` is not a ``str``.
            ValueError: If ``instant`` is not ISO-8601.

        """
        return cls(ValidTimeKind.AT, instant)

    @classmethod
    def within(cls, start: str, end: str) -> ValidTime:
        """Select thoughts whose interval overlaps the half-open window ``[start, end)``.

        Args:
            start: ISO-8601 lower bound; a naive value is read as UTC.
            end: ISO-8601 upper bound (exclusive); a naive value is read as UTC.

        Returns:
            The predicate.

        Raises:
            TypeError: If a bound is not a ``str``.
            ValueError: If a bound is not ISO-8601, or ``start`` is after ``end``.

        """
        return cls(ValidTimeKind.WITHIN, start, end)

    @classmethod
    def between(cls, start: str, end: str) -> ValidTime:
        """Select thoughts whose interval lies inside the closed range ``[start, end]``.

        Args:
            start: ISO-8601 lower bound; a naive value is read as UTC.
            end: ISO-8601 upper bound (inclusive); a naive value is read as UTC.

        Returns:
            The predicate.

        Raises:
            TypeError: If a bound is not a ``str``.
            ValueError: If a bound is not ISO-8601, or ``start`` is after ``end``.

        """
        return cls(ValidTimeKind.BETWEEN, start, end)

    def compile(self, *, column_prefix: str = "") -> tuple[str, list[object]]:
        """Compile the predicate to a parenthesised SQL fragment and its params.

        The fragment tests ``valid_from`` and ``valid_until`` of the ``thought``
        table and is safe to ``AND`` into a ``WHERE`` clause as it is. It carries
        no ``json_valid`` guard, since it reads no JSON.

        Args:
            column_prefix: Text put before each column name, such as ``"t."`` for
                a query that aliases ``thought`` as ``t``. The caller's own
                literal, never user input.

        Returns:
            A ``(sql_fragment, params)`` pair. ``params`` are positional, in
            fragment order.

        """
        valid_from = f"{column_prefix}valid_from"
        valid_until = f"{column_prefix}valid_until"
        open_or_before = f"({valid_from} IS NULL OR {valid_from} <= ?)"
        open_or_after = f"({valid_until} IS NULL OR {valid_until} > ?)"
        if self.kind is ValidTimeKind.AT:
            return (f"({open_or_before} AND {open_or_after})", [self.start, self.start])
        if self.kind is ValidTimeKind.WITHIN:
            starts_before_end = f"({valid_from} IS NULL OR {valid_from} < ?)"
            return (f"({starts_before_end} AND {open_or_after})", [self.end, self.start])
        contained = (
            f"{valid_from} IS NOT NULL AND {valid_from} >= ? "
            f"AND {valid_until} IS NOT NULL AND {valid_until} <= ?"
        )
        return (f"({contained})", [self.start, self.end])
