"""MindQL parser — parse MindQL queries into an executable plan.

Supports three query forms:

1. **FIND** — retrieve rows::

       FIND thoughts WHERE lifecycle_status = 'ACTIVE' LIMIT 10
       FIND edges WHERE from_thought_id = 'abc'

2. **COUNT** — aggregate count::

       COUNT thoughts WHERE priority = 'P1'

3. **SELECT** — passthrough SQL (read-only)::

       SELECT thought_id, essence FROM thought WHERE lifecycle_status = 'ACTIVE'

4. **Extension commands** — routed to registered handlers::

       CUSTOM_CMD arg

5. **Mutations** -- create, update, delete or invalidate one thought, edge or
   action named by id::

       CREATE THOUGHT 't1' SET essence = 'a  b', priority = P1, metadata.k.v = 1
       UPDATE EDGE 'e1' SET weight = 0.5 EXPECT REVISION 'rev-1'
       DELETE THOUGHT 't1' EXPECT REVISION 'rev-1'
       INVALIDATE EDGE 'e1' AT '2026-03-01T00:00:00+00:00'

   The parser only builds the plan. The executor refuses a mutation, and the
   store's ``execute_mindql`` dispatches it to the store's own public method,
   after checking the plan again. See :func:`parse`.

The WHERE clause also accepts opt-in **temporal predicates** that filter rows
by their valid-time interval (the ``valid_from`` / ``valid_until`` columns on
the ``thought`` and ``edge`` tables). They are NULL-tolerant: a row with an
open lower or upper bound stays visible::

       FIND thoughts WHERE valid_now
       FIND edges WHERE valid_at '2025-01-01T00:00:00+00:00'
       FIND thoughts WHERE priority = 'P1' AND valid_within '2025-01-01' '2025-02-01'
       FIND edges WHERE valid_between '2025-01-01' '2025-12-31'

A WHERE clause may combine operands with ``AND``, ``OR``, and parenthesised
grouping, following SQLite-standard precedence (``AND`` binds tighter than
``OR``)::

       FIND thoughts WHERE priority = 'P1' OR lifecycle_status = 'ACTIVE'
       FIND thoughts WHERE (priority = 'P1' OR priority = 'P2') AND source = 'x'
       FIND thoughts WHERE thought_type IN ('BELIEF', 'OBSERVATION')

A ``FIND`` may additionally carry ``ORDER BY`` and ``OFFSET`` clauses, and any
read query may be prefixed with ``EXPLAIN`` to return the compiled SQL and
bound parameters *without executing it*::

       FIND thoughts WHERE priority = 'P1' ORDER BY created_cycle DESC LIMIT 10 OFFSET 20
       EXPLAIN FIND thoughts WHERE thought_type IN ('BELIEF')

Grammar (simplified BNF)::

    query          := [ "EXPLAIN" ] ( find_query | count_query
                    | select_query ) | extension_query
    find_query     := "FIND" table_name [where_clause] [order_by_clause]
                      [limit_clause] [offset_clause]
    count_query    := "COUNT" table_name [where_clause]
    select_query   := "SELECT" <raw SQL>
    extension_query:= COMMAND_NAME [args...]
    mutation       := ( "CREATE" entity id set_clause
                    | "UPDATE" entity id set_clause [revision_clause]
                    | "DELETE" entity id [revision_clause]
                    | "INVALIDATE" entity id at_clause [revision_clause] )
    entity         := "thought" | "thoughts" | "edge" | "edges"
                    | "action" | "actions"
    id             := quoted_string (not empty)
    set_clause     := "SET" assignment ("," assignment)*
    assignment     := path "=" set_value
    path           := identifier | "metadata" ("." identifier)+
    set_value      := quoted_string | number | "TRUE" | "FALSE" | "NULL"
                    | bare_word | "JSON" quoted_string
    at_clause      := "AT" quoted_string (ISO-8601)
    revision_clause:= "EXPECT" "REVISION" quoted_string

    table_name     := "thoughts" | "thought" | "edges" | "edge"
                    | "embeddings" | "embedding" | "actions" | "action"
    where_clause   := "WHERE" bool_expr
    bool_expr      := or_expr
    or_expr        := and_expr ("OR" and_expr)*
    and_expr       := operand ("AND" operand)*
    operand        := "(" bool_expr ")" | condition | in_condition
                    | temporal_predicate
    condition      := field_name operator value
    in_condition   := field_name "IN" "(" value ("," value)* ")"
    temporal_pred  := "valid_now"
                    | "valid_at" timestamp
                    | "valid_within" timestamp timestamp
                    | "valid_between" timestamp timestamp
    operator       := "=" | "!=" | ">" | "<" | ">=" | "<="
    value          := quoted_string | number
    timestamp      := quoted_string | bare_iso8601_token
    quoted_string  := "'" <chars> "'"
    order_by_clause:= "ORDER" "BY" sort_item ("," sort_item)*
    sort_item      := field_name [ "ASC" | "DESC" ]
    limit_clause   := "LIMIT" integer
    offset_clause  := "OFFSET" integer

A WHERE that uses **only** simple comparisons and/or temporal predicates joined
by ``AND`` (no ``OR``, no parentheses, no ``IN``) populates the flat
``conditions`` + ``temporal_predicates`` lists and leaves ``where`` as ``None``,
so execution takes the flat path. Any use of ``OR``,
parentheses, or ``IN`` instead populates the ``where`` boolean-expression tree.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, TypeAlias

from engrava.domain.models._temporal import canonical_timestamp, validate_iso8601_nullable

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


class MindQLCommand(StrEnum):
    """Supported MindQL command verbs.

    ``FIND``, ``COUNT``, ``SELECT`` and ``EXTENSION`` read. ``CREATE``,
    ``UPDATE``, ``DELETE`` and ``INVALIDATE`` are mutations: each names one
    thought, edge or action by id. The parser produces them, and the store's
    ``execute_mindql`` dispatches each to the store's own public method (not to
    SQL), re-checking the plan first. :class:`~engrava.mindql.executor.MindQLExecutor`
    stays read-only and refuses them. A caller that exposes MindQL over a wire
    and wants reads only must still check ``query.command`` before executing,
    and code that matches on this enum exhaustively must handle the four members.
    """

    FIND = "FIND"
    COUNT = "COUNT"
    SELECT = "SELECT"
    EXTENSION = "EXTENSION"
    CREATE = "CREATE"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    INVALIDATE = "INVALIDATE"


#: The four commands that change a thought, an edge or an action by id. The parser
#: produces them and the executor refuses them: ``execute_mindql`` dispatches each to the
#: store's own public method, after re-validating the plan. A tuple, so a membership test
#: compares and never hashes a hand-built command.
MUTATION_COMMANDS: tuple[MindQLCommand, ...] = (
    MindQLCommand.CREATE,
    MindQLCommand.UPDATE,
    MindQLCommand.DELETE,
    MindQLCommand.INVALIDATE,
)

_MUTATION_BY_VERB: dict[str, MindQLCommand] = {
    command.value: command for command in MUTATION_COMMANDS
}


class MindQLOperator(StrEnum):
    """Comparison operators for WHERE conditions."""

    EQ = "="
    NE = "!="
    GT = ">"
    LT = "<"
    GE = ">="
    LE = "<="


# Canonical table names (plural → actual SQLite table)
_TABLE_MAP: dict[str, str] = {
    "thoughts": "thought",
    "thought": "thought",
    "edges": "edge",
    "edge": "edge",
    "embeddings": "embedding",
    "embedding": "embedding",
    "actions": "action",
    "action": "action",
}


@dataclass(frozen=True)
class Condition:
    """A single WHERE condition.

    Attributes:
        field: Column name.
        operator: Comparison operator.
        value: Comparison value (string, int, or float).

    """

    field: str
    operator: MindQLOperator
    value: str | int | float


class TemporalPredicateKind(StrEnum):
    """Kinds of valid-time predicate supported in a WHERE clause.

    Each kind filters rows by their valid-time interval — the
    ``valid_from`` / ``valid_until`` columns present on the ``thought`` and
    ``edge`` tables — without referencing those columns as ordinary
    filterable values.
    """

    VALID_NOW = "valid_now"
    VALID_AT = "valid_at"
    VALID_WITHIN = "valid_within"
    VALID_BETWEEN = "valid_between"


@dataclass(frozen=True)
class TemporalPredicate:
    """A single valid-time predicate in a WHERE clause.

    Attributes:
        kind: Which temporal predicate this is.
        start: First ISO-8601 timestamp argument, or ``None`` for
            ``valid_now`` (which carries no argument and resolves against
            the current instant at execution time).
        end: Second ISO-8601 timestamp argument, present only for the
            two-argument predicates (``valid_within`` / ``valid_between``).

    """

    kind: TemporalPredicateKind
    start: str | None = None
    end: str | None = None


@dataclass(frozen=True)
class Comparison:
    """A ``field op value`` operand in a WHERE boolean-expression tree.

    This mirrors :class:`Condition` but is a distinct node type so the flat
    ``conditions`` list (flat path) and the ``where`` tree (tree path)
    never share mutable state.

    Attributes:
        field: Column name (allowlist-checked at execution time).
        operator: Comparison operator.
        value: Comparison value (string, int, or float).

    """

    field: str
    operator: MindQLOperator
    value: str | int | float


@dataclass(frozen=True)
class InCondition:
    """A ``field IN (v1, v2, …)`` operand in a WHERE boolean-expression tree.

    Attributes:
        field: Column name (allowlist-checked at execution time).
        values: The tuple of membership values. Each follows the same quoting
            rules as a comparison value: single-quoted stays a verbatim string,
            unquoted is coerced to ``int`` / ``float`` / ``str``. Never empty
            (an empty ``IN ()`` is a parse error).

    """

    field: str
    values: tuple[str | int | float, ...]


@dataclass(frozen=True)
class BoolExpr:
    """A boolean combination of WHERE operands.

    Grouping (parentheses) in the source is represented by nesting: a
    parenthesised sub-expression becomes a nested :class:`BoolExpr`. SQLite
    precedence (``AND`` binds tighter than ``OR``) is encoded structurally —
    an ``OR`` node's operands are the ``AND`` groups.

    Attributes:
        op: The boolean operator joining the operands (``"AND"`` or ``"OR"``).
        operands: The joined operands, in source order. Always at least two.

    """

    op: Literal["AND", "OR"]
    operands: tuple[WhereNode, ...]


# A node in the WHERE boolean-expression tree. Leaves are comparisons,
# ``IN`` conditions, and temporal predicates; interior nodes are ``BoolExpr``.
WhereNode = Comparison | InCondition | TemporalPredicate | BoolExpr


#: A value a mutation assigns: a JSON-compatible scalar, list or mapping.
#:
#: A bare word in a ``SET`` list is a string, ``int``, ``float``, ``bool`` or
#: ``None``; the ``JSON '...'`` form also yields lists and mappings, nested.
MindQLValue: TypeAlias = (
    "str | int | float | bool | list[MindQLValue] | dict[str, MindQLValue] | None"
)


@dataclass(frozen=True)
class MindQLAssignment:
    """One ``path = value`` assignment of a ``SET`` list.

    The parser hands over a plan in which the assignments of one ``SET`` never
    conflict: no path repeats, and no path is a prefix of another. The
    parser decides no types and no field names; ``execute_mindql`` re-validates
    the plan and the record model decides whether a value fits.

    Attributes:
        path: The field, as its segments. ``("essence",)`` for a plain field.
            ``("metadata", "a", "b")`` for ``metadata.a.b``, which means the
            nested key ``{"a": {"b": ...}}`` inside ``metadata``. Only
            ``metadata`` has more than one segment.
        value: The assigned value. ``None`` is ``NULL``.

    """

    path: tuple[str, ...]
    value: MindQLValue


@dataclass(frozen=True)
class MindQLQuery:
    """Parsed MindQL query plan.

    Attributes:
        command: The MindQL command verb.
        table: Target table (canonical name, e.g. ``"thought"``). For a
            mutation, the canonical entity: ``"thought"``, ``"edge"`` or
            ``"action"``.
        conditions: Flat WHERE conditions. Populated only on the flat
            pure-``AND`` path (``where`` is ``None``); empty when the query
            uses the boolean-expression tree.
        temporal_predicates: Valid-time predicates parsed from the WHERE
            clause. Populated only on the flat pure-``AND`` path
            (``where`` is ``None``); empty when the query uses the tree.
        where: The WHERE boolean-expression tree, or ``None``. It is ``None``
            whenever the WHERE uses only simple comparisons and/or temporal
            predicates joined by ``AND`` (the flat grammar), in which
            case ``conditions`` + ``temporal_predicates`` are populated instead
            and execution follows the flat path. It is a
            tree only when the WHERE contains ``OR``, parentheses, or ``IN``.
        order_by: Ordered ``(field, direction)`` sort keys where direction is
            ``"ASC"`` or ``"DESC"``. FIND only; empty when absent.
        limit: Optional LIMIT clause.
        offset: Optional OFFSET clause (FIND only). ``None`` when absent.
        explain: When ``True`` the query is compiled to its SQL and bound
            parameters and returned as data *without being executed*.
        raw_sql: Original SQL for SELECT passthrough.
        select_params: Optional bound parameters for a SELECT passthrough. Set
            programmatically by the caller (never parsed from MQL text). When
            ``None`` the SELECT runs with no bound parameters.
        extension_name: Extension command name (for EXTENSION type).
        extension_args: Extension command arguments.
        entity_id: The id of the thought, edge or action a mutation names.
            ``None`` for every other command.
        assignments: The ``SET`` assignments of ``CREATE`` and ``UPDATE``, in
            source order. Empty for every other command.
        valid_until: The canonical UTC instant of an ``INVALIDATE ... AT``.
            ``None`` for every other command.
        expected_revision: The revision token of an ``EXPECT REVISION`` clause
            on ``UPDATE``, ``DELETE`` or ``INVALIDATE``, or ``None``. A
            ``CREATE`` never carries one.

    """

    command: MindQLCommand
    table: str | None = None
    conditions: list[Condition] = field(default_factory=list)
    temporal_predicates: list[TemporalPredicate] = field(default_factory=list)
    where: WhereNode | None = None
    order_by: tuple[tuple[str, str], ...] = ()
    limit: int | None = None
    offset: int | None = None
    explain: bool = False
    raw_sql: str | None = None
    select_params: tuple[object, ...] | None = None
    extension_name: str | None = None
    extension_args: list[str] = field(default_factory=list)
    entity_id: str | None = None
    assignments: tuple[MindQLAssignment, ...] = ()
    valid_until: str | None = None
    expected_revision: str | None = None


class MindQLParseError(Exception):
    """Raised when a MindQL query cannot be parsed.

    Args:
        message: Human-readable description of the parse error.

    """


# Regex for tokenizing conditions: field op value. The quoted alternative's
# body, ``(?:[^']|'')*``, accepts the SQL ``''`` escape (two quotes together
# mean one literal quote) as well as ordinary non-quote characters, so the
# match only ends at a *lone* closing quote. The raw capture still contains
# any ``''`` pairs verbatim; callers unescape with ``.replace("''", "'")``.
_CONDITION_RE = re.compile(
    r"(\w+)\s*(!=|>=|<=|=|>|<)\s*(?:'((?:[^']|'')*)'|(\S+))",
)

# Matches the verb and table-name tokens at the start of a FIND/COUNT query,
# plus the whitespace that separates the table name from whatever follows.
# Used to locate the verbatim clause remainder without re-splitting the whole
# query on whitespace (which would collapse whitespace inside a quoted
# value). Only the verb and table name are read through this pattern; they
# are always bare words, never quoted.
_VERB_AND_TABLE_RE = re.compile(r"\S+\s+\S+\s*")

# Number of timestamp arguments each temporal predicate carries.
_TEMPORAL_ARITY: dict[TemporalPredicateKind, int] = {
    TemporalPredicateKind.VALID_NOW: 0,
    TemporalPredicateKind.VALID_AT: 1,
    TemporalPredicateKind.VALID_WITHIN: 2,
    TemporalPredicateKind.VALID_BETWEEN: 2,
}

# A timestamp argument: a single-quoted string OR a bare whitespace-free token.
_TIMESTAMP_ARG_RE = re.compile(r"'([^']*)'|(\S+)")

_OPERATOR_MAP: dict[str, MindQLOperator] = {
    "=": MindQLOperator.EQ,
    "!=": MindQLOperator.NE,
    ">": MindQLOperator.GT,
    "<": MindQLOperator.LT,
    ">=": MindQLOperator.GE,
    "<=": MindQLOperator.LE,
}


def _table_remainder(stripped: str, verb: str) -> str:
    """Return the verbatim clause tail that follows the table token.

    Only the verb and table-name tokens are read through whitespace
    splitting — both are always bare words, never quoted. Everything after
    them is returned exactly as written (only the whitespace separating it
    from the table name is stripped), so a run of whitespace inside a later
    quoted value is never collapsed.

    Args:
        stripped: The full query text with only its outer whitespace
            trimmed. The caller has already confirmed it splits into at
            least two whitespace-separated tokens.
        verb: The command verb, used only to phrase the defensive error
            below.

    Returns:
        The clause tail (WHERE / ORDER BY / LIMIT / OFFSET text), or an
        empty string when nothing follows the table name.

    Raises:
        MindQLParseError: Defensively, if no verb+table head can be found.
            Unreachable in practice: the caller only calls this once it has
            confirmed at least two tokens exist.

    """
    head_match = _VERB_AND_TABLE_RE.match(stripped)
    if head_match is None:  # pragma: no cover - defensive, see docstring
        msg = f"{verb} requires a table name"
        raise MindQLParseError(msg)
    return stripped[head_match.end() :]


def _strip_explain_prefix(stripped: str) -> tuple[bool, str]:
    """Split an optional ``EXPLAIN`` prefix off a trimmed query.

    Args:
        stripped: The query text with its outer whitespace trimmed.

    Returns:
        Whether the prefix was present, and the query text after it.

    Raises:
        MindQLParseError: If ``EXPLAIN`` is not followed by a query.

    """
    explain_match = re.match(r"EXPLAIN(\s+|$)", stripped, re.IGNORECASE)
    if explain_match is None:
        return False, stripped
    rest = stripped[explain_match.end() :].strip()
    if not rest:
        msg = "EXPLAIN requires a query"
        raise MindQLParseError(msg)
    return True, rest


def parse(
    mql: str,
    *,
    known_extensions: set[str] | None = None,
) -> MindQLQuery:
    """Parse a MindQL query string into a ``MindQLQuery`` plan.

    **Mutations.** ``CREATE``, ``UPDATE``, ``DELETE`` and ``INVALIDATE`` name
    one thought, edge or action by a quoted id. The ten pairs are all four verbs
    for a thought and an edge, and ``CREATE`` and ``UPDATE`` for an action;
    ``DELETE ACTION``, ``INVALIDATE ACTION`` and any ``embedding`` entity are
    refused. Keywords and entity names are case-insensitive; field names are
    not. The clauses come in a fixed order, and nothing may follow the last::

        CREATE     entity 'id' SET path = value [, path = value ...]
        UPDATE     entity 'id' SET path = value [, ...] [EXPECT REVISION 'token']
        DELETE     entity 'id' [EXPECT REVISION 'token']
        INVALIDATE entity 'id' AT 'iso-8601' [EXPECT REVISION 'token']

    A ``SET`` value is a quoted string (whitespace kept, a doubled quote is one
    quote), an integer, a float, a bare ``TRUE``, ``FALSE`` or ``NULL`` (any
    case; quoted, they are strings), or any other bare word, which is coerced as
    a ``WHERE`` value is: ``int``, then ``float``, else a string. A bare word
    that reads as a non-finite number (``nan``, ``inf``, ``1e999``) is refused;
    quote it to assign the text. ``JSON '<text>'`` is the value that text
    decodes to, so a mapping or a list is written
    ``metadata = JSON '{"k": 1}'``. The decoder is strict: it refuses text that
    is not JSON, ``NaN``, ``Infinity``, a number outside the range of a float,
    an integer past the interpreter's digit limit, and nesting deeper than 64
    levels (checked before decoding). A path is a field name, or ``metadata``
    followed by dotted identifiers that name nested keys: ``metadata.a.b = 1``
    means ``{"a": {"b": 1}}``, with at most 64 segments after ``metadata``, the
    depth cap of a ``JSON`` value. A key that is not an identifier needs the ``JSON`` form.
    In one ``SET`` no path repeats and no path is a prefix of another,
    ``metadata`` and ``metadata.x`` included. The parser decides no field names
    and no types; ``execute_mindql`` re-validates the plan and the record model
    decides the types.

    ``AT`` takes a quoted ISO-8601 instant, stored in the canonical UTC form.
    ``EXPECT REVISION`` is refused on ``CREATE``, which has no revision to
    expect. ``EXPLAIN`` is refused before a mutation. The four mutation verbs
    are reserved: they are recognised before ``known_extensions`` is consulted,
    so an extension cannot capture one. The built-in read verbs keep their
    precedence: an extension named ``FIND`` still shadows ``FIND``.

    Args:
        mql: The MindQL query string.
        known_extensions: Set of registered extension command names
            (uppercase). Used to detect extension queries.

    Returns:
        A parsed ``MindQLQuery`` ready for execution. For a mutation, ``table``
        is the canonical entity and ``entity_id``, ``assignments``,
        ``valid_until`` and ``expected_revision`` carry the rest. A mutation
        plan is not executed by :class:`~engrava.mindql.executor.MindQLExecutor`,
        which refuses it.

    Raises:
        MindQLParseError: If the query is malformed. Each message names the
            problem. A mutation raises no other exception.

    """
    stripped = mql.strip()
    if not stripped:
        msg = "Empty query"
        raise MindQLParseError(msg)

    # --- Optional EXPLAIN prefix (non-executing) ---
    explain, stripped = _strip_explain_prefix(stripped)

    upper = stripped.upper()

    # --- SELECT passthrough ---
    if upper.startswith("SELECT"):
        return MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql=stripped,
            explain=explain,
        )

    tokens = stripped.split()
    verb = tokens[0].upper()

    # --- Mutation verbs: reserved ahead of extensions ---
    mutation = _MUTATION_BY_VERB.get(verb)
    if mutation is not None:
        return _parse_mutation(stripped, mutation, len(tokens[0]), explain=explain)

    # --- Extension command ---
    extensions = known_extensions or set()
    if verb in extensions:
        if explain:
            msg = "EXPLAIN is only supported for FIND, COUNT, and SELECT queries"
            raise MindQLParseError(msg)
        return MindQLQuery(
            command=MindQLCommand.EXTENSION,
            extension_name=verb,
            extension_args=tokens[1:],
        )

    # --- FIND / COUNT ---
    if verb not in ("FIND", "COUNT"):
        msg = (
            f"Unknown command: {tokens[0]!r}. Expected FIND, COUNT, SELECT, CREATE, UPDATE, "
            "DELETE, INVALIDATE, or extension command."
        )
        raise MindQLParseError(msg)

    command = MindQLCommand(verb)

    if len(tokens) < 2:  # noqa: PLR2004
        msg = f"{verb} requires a table name"
        raise MindQLParseError(msg)

    table_raw = tokens[1].lower()
    if table_raw not in _TABLE_MAP:
        msg = f"Unknown table: {tokens[1]!r}. Expected: {', '.join(sorted(_TABLE_MAP))}"
        raise MindQLParseError(msg)
    table = _TABLE_MAP[table_raw]

    # Parse remainder for WHERE / ORDER BY / LIMIT / OFFSET. Take the verbatim
    # text after the table token instead of re-joining the whitespace-split
    # ``tokens`` — a re-join collapses every run of whitespace (including one
    # inside a quoted value, such as a double space, a tab, or a newline) to a
    # single space, which silently changes what a quoted literal matches.
    remainder = _table_remainder(stripped, verb)
    parsed = _parse_clauses(remainder, command=command)

    return MindQLQuery(
        command=command,
        table=table,
        conditions=parsed.conditions,
        temporal_predicates=parsed.temporal_predicates,
        where=parsed.where,
        order_by=parsed.order_by,
        limit=parsed.limit,
        offset=parsed.offset,
        explain=explain,
    )


@dataclass(frozen=True)
class _ParsedClauses:
    """The parsed WHERE / ORDER BY / LIMIT / OFFSET tail of a FIND/COUNT query.

    Attributes:
        conditions: Flat conditions (populated only on the pure-``AND`` path).
        temporal_predicates: Flat temporal predicates (pure-``AND`` path only).
        where: The boolean-expression tree, or ``None`` on the pure-``AND``
            path.
        order_by: Ordered sort keys, empty when no ORDER BY was present.
        limit: The LIMIT value, or ``None``.
        offset: The OFFSET value, or ``None``.

    """

    conditions: list[Condition]
    temporal_predicates: list[TemporalPredicate]
    where: WhereNode | None
    order_by: tuple[tuple[str, str], ...]
    limit: int | None
    offset: int | None


def _parse_clauses(text: str, *, command: MindQLCommand) -> _ParsedClauses:
    """Parse the WHERE / ORDER BY / LIMIT / OFFSET tail of a FIND/COUNT query.

    ORDER BY and OFFSET are FIND-only; COUNT returns a scalar and rejects both.
    The WHERE clause takes the flat path (populating ``conditions`` +
    ``temporal_predicates`` with ``where`` left ``None``) when it uses only
    simple comparisons and/or temporal predicates joined by ``AND``; any use of
    ``OR``, parentheses, or ``IN`` instead produces a boolean-expression
    ``where`` tree and leaves the flat lists empty.

    Args:
        text: Everything after the table name.
        command: The owning command (``FIND`` or ``COUNT``), used to gate the
            FIND-only ORDER BY and OFFSET clauses.

    Returns:
        The parsed clause bundle.

    Raises:
        MindQLParseError: If a clause is malformed, or an ORDER BY / OFFSET is
            used with COUNT.

    """
    if not text.strip():
        return _ParsedClauses(
            conditions=[],
            temporal_predicates=[],
            where=None,
            order_by=(),
            limit=None,
            offset=None,
        )

    where_text, order_by, limit, offset = _strip_trailing_clauses(text, command)

    conditions: list[Condition] = []
    temporal_predicates: list[TemporalPredicate] = []
    where: WhereNode | None = None

    upper = where_text.upper()
    if upper.startswith("WHERE"):
        body = where_text[5:].strip()  # skip "WHERE"
        if not body:
            msg = "WHERE requires at least one condition"
            raise MindQLParseError(msg)
        if _needs_tree(body):
            where = _parse_bool_expr(body)
        else:
            conditions, temporal_predicates = _parse_flat_where(body)
    elif where_text.strip():
        msg = f"Expected WHERE, ORDER BY, LIMIT, or OFFSET, got: {where_text.strip()!r}"
        raise MindQLParseError(msg)

    check_where_limits(conditions, temporal_predicates, where)

    return _ParsedClauses(
        conditions=conditions,
        temporal_predicates=temporal_predicates,
        where=where,
        order_by=order_by,
        limit=limit,
        offset=offset,
    )


def _strip_trailing_clauses(
    text: str,
    command: MindQLCommand,
) -> tuple[str, tuple[tuple[str, str], ...], int | None, int | None]:
    """Peel the trailing OFFSET / LIMIT / ORDER BY clauses off a FIND/COUNT tail.

    Clauses are stripped from the end in reverse source order (OFFSET, then
    LIMIT, then ORDER BY) so what remains is exactly the WHERE clause. ORDER BY
    and OFFSET are FIND-only.

    The three keywords are searched for on a single quote-masked copy of
    ``text`` (see :func:`_mask_quoted`), built once up front, so a clause
    keyword that merely appears *inside* a quoted WHERE value —
    ``essence = 'ORDER BY priority'`` names no real ``ORDER BY`` — is never
    mistaken for a real trailing clause. Match indices from the masked copy
    line up with ``text`` exactly (masking preserves length), so every
    substring actually extracted still comes from ``text``. As each clause is
    cut off the end of ``text``, the same prefix is cut from the masked copy,
    so the next search still scans a mask of exactly what remains: masking
    only ever replaces interior literal characters, never the quote marks or
    anything outside a literal, so a prefix of the full mask is always the
    mask of that same prefix.

    Args:
        text: Everything after the table name.
        command: The owning command, used to gate the FIND-only clauses.

    Returns:
        Tuple of (remaining WHERE text, order_by pairs, limit, offset).

    Raises:
        MindQLParseError: If ORDER BY / OFFSET is used with COUNT.

    """
    masked = _mask_quoted(text)

    offset: int | None = None
    offset_match = re.search(r"\bOFFSET\s+(\d+)\s*$", masked, re.IGNORECASE)
    if offset_match:
        if command is not MindQLCommand.FIND:
            msg = "OFFSET is only supported for FIND queries"
            raise MindQLParseError(msg)
        offset = int(text[offset_match.start(1) : offset_match.end(1)])
        text = text[: offset_match.start()].strip()
        masked = masked[: offset_match.start()].strip()

    limit: int | None = None
    limit_match = re.search(r"\bLIMIT\s+(\d+)\s*$", masked, re.IGNORECASE)
    if limit_match:
        limit = int(text[limit_match.start(1) : limit_match.end(1)])
        text = text[: limit_match.start()].strip()
        masked = masked[: limit_match.start()].strip()

    order_by: tuple[tuple[str, str], ...] = ()
    # DOTALL: the sort-item list is the verbatim source text, so a
    # newline used as a separator (outside any literal) must stay part of
    # ``.`` instead of stopping the match, exactly as a space or tab would.
    order_match = re.search(r"\bORDER\s+BY\s+(.+?)\s*$", masked, re.IGNORECASE | re.DOTALL)
    if order_match:
        if command is not MindQLCommand.FIND:
            msg = "ORDER BY is only supported for FIND queries"
            raise MindQLParseError(msg)
        order_by = _parse_order_by(text[order_match.start(1) : order_match.end(1)])
        text = text[: order_match.start()].strip()

    return text, order_by, limit, offset


def _parse_flat_where(
    where_text: str,
) -> tuple[list[Condition], list[TemporalPredicate]]:
    """Parse a pure-``AND`` WHERE into flat condition + temporal-predicate lists.

    This is the flat path: each ``AND``-separated fragment is tried as a
    temporal predicate first, then as an ordinary condition. Splitting on
    ``AND`` itself is quote-aware (see :func:`_split_unquoted_and`) and rejects
    a dangling or doubled ``AND`` rather than silently dropping it. Reached
    only when the WHERE contains no ``OR``, parentheses, or ``IN`` outside a
    literal.

    Args:
        where_text: The WHERE clause body (``WHERE`` keyword already stripped).

    Returns:
        Tuple of (conditions, temporal_predicates) in source order.

    Raises:
        MindQLParseError: If a fragment is neither a temporal predicate nor a
            valid condition, or ``AND`` is dangling or doubled.

    """
    conditions: list[Condition] = []
    temporal_predicates: list[TemporalPredicate] = []
    for fragment in _split_unquoted_and(where_text):
        # Recognise temporal predicates before the ordinary condition
        # grammar — they carry keyword + bare timestamp args (no operator)
        # and so never match ``_CONDITION_RE``.
        temporal = _try_parse_temporal_predicate(fragment)
        if temporal is not None:
            temporal_predicates.append(temporal)
            continue
        conditions.append(_parse_condition(fragment))
    return conditions, temporal_predicates


# A boolean keyword at a fixed scan position (used to split the flat-path
# WHERE on ``AND``), bounded on both sides so it matches only a whole word.
_AND_KEYWORD_RE = re.compile(r"\bAND\b", re.IGNORECASE)


def _split_unquoted_and(where_text: str) -> list[str]:
    r"""Split a pure-``AND`` WHERE body on ``AND`` outside any quoted literal.

    This never splits inside a single-quoted value -- ``essence = 'a AND b'``
    stays one fragment -- and a leading, trailing, or doubled ``AND`` is rejected
    rather than producing an empty fragment.

    Args:
        where_text: The WHERE clause body. Reached only once the caller has
            confirmed it needs the flat, pure-``AND`` path (no ``OR``,
            parentheses, or ``IN`` outside a literal), so any ``'`` here is
            already known to be balanced.

    Returns:
        The ``AND``-separated fragments, in source order, each stripped of
        surrounding whitespace; never an empty string.

    Raises:
        MindQLParseError: If ``AND`` is leading, trailing, or has no operand
            between two occurrences.

    """
    masked = _mask_quoted(where_text)
    fragments: list[str] = []
    pos = 0
    for match in _AND_KEYWORD_RE.finditer(masked):
        fragment = where_text[pos : match.start()].strip()
        if not fragment:
            msg = "Dangling 'AND' in WHERE clause"
            raise MindQLParseError(msg)
        fragments.append(fragment)
        pos = match.end()
    trailing = where_text[pos:].strip()
    if not trailing:
        msg = "Dangling 'AND' in WHERE clause"
        raise MindQLParseError(msg)
    fragments.append(trailing)
    return fragments


def strip_string_literals(text: str) -> str:
    """Return ``text`` with single-quoted string literals blanked out.

    Used by lexical scans — tree-path detection and the SELECT single-statement
    guard — so that grammar keywords or statement separators appearing *inside*
    a quoted literal (for example ``'A OR B'`` or ``';'``) are never mistaken
    for real grammar. The SQL doubled-quote escape (``''`` inside a literal) is
    handled: it stays part of the string and does not close it.

    Args:
        text: The raw MindQL / SQL fragment.

    Returns:
        ``text`` with the contents of every single-quoted literal (and the
        surrounding quotes) removed, so only the non-string "skeleton" remains.

    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    # Doubled '' — an escaped quote; stays inside the literal.
                    i += 2
                    continue
                in_str = False
            i += 1
            continue
        if ch == "'":
            in_str = True
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _has_unterminated_string(text: str) -> bool:
    """Report whether ``text`` ends with a single-quoted literal left open.

    Walks the same way as :func:`strip_string_literals` (honouring the ``''``
    escape) and reports whether a string literal was opened but never closed.
    An unterminated literal must take the boolean-tree path so the tokeniser
    raises the precise ``Unterminated string`` error rather than the lenient
    flat path silently accepting the dangling quote as part of a value.

    Args:
        text: The raw MindQL / SQL fragment.

    Returns:
        ``True`` when a string literal is left unterminated, otherwise
        ``False``.

    """
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                in_str = False
        elif ch == "'":
            in_str = True
        i += 1
    return in_str


# Placeholder for a masked character inside a literal. Never alphanumeric or
# ``_``, so it can never itself complete a ``\b``-bounded keyword match, and
# it is not whitespace, so it cannot be mistaken for a separator either.
_MASK_CHAR = "\x00"


def _mask_quoted(text: str) -> str:
    r"""Return a copy of ``text`` safe to scan with a word-boundary regex.

    Replaces the interior of every single-quoted literal with
    :data:`_MASK_CHAR`, preserving length and the position of every other
    character. A plain ``\b``-bounded regex search (for ``AND``, ``ORDER BY``,
    ``LIMIT``, or ``OFFSET``) must never match text that is actually inside a
    quoted value — for example ``essence = 'ORDER BY priority'`` names no real
    ``ORDER BY`` clause. Searching the masked text instead finds only matches
    outside literals, while every match index still lines up with ``text``:
    the quote marks themselves are never masked, so an adjacency like
    ``'x'AND`` still reads as a real keyword boundary. Honours the SQL ``''``
    escape the same way :func:`strip_string_literals` and
    :func:`_has_unterminated_string` do: a doubled quote stays inside the
    literal rather than ending it. An unterminated literal masks through to
    the end of ``text`` — callers on the tree path reject that case
    precisely via :func:`_has_unterminated_string` before relying on a scan
    like this one; masking it harmlessly here is enough for the flat path.

    Args:
        text: The raw MindQL fragment.

    Returns:
        A same-length string safe to scan with word-boundary regexes.

    """
    out = list(text)
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    out[i] = _MASK_CHAR
                    out[i + 1] = _MASK_CHAR
                    i += 2
                    continue
                in_str = False
                i += 1
                continue
            out[i] = _MASK_CHAR
            i += 1
            continue
        if ch == "'":
            in_str = True
        i += 1
    return "".join(out)


def _needs_tree(where_text: str) -> bool:
    """Report whether a WHERE clause needs the boolean-expression tree path.

    The tree path is required whenever the WHERE contains ``OR``, a parenthesis,
    or an ``IN`` operator (word-boundary matched, case-insensitive) **outside of
    a quoted string literal**, or contains an **unterminated** string literal
    (which the tree tokeniser rejects with a precise error). A WHERE that uses
    only simple comparisons and/or temporal predicates joined by ``AND`` takes
    the flat path instead -- including when a string value happens to
    contain the text ``OR`` / ``IN`` / parentheses (those live inside a literal
    and are ignored).

    Args:
        where_text: The WHERE clause body.

    Returns:
        ``True`` when the tree path is required, otherwise ``False``.

    """
    if _has_unterminated_string(where_text):
        return True
    skeleton = strip_string_literals(where_text)
    if "(" in skeleton or ")" in skeleton:
        return True
    return re.search(r"\b(OR|IN)\b", skeleton, re.IGNORECASE) is not None


def _parse_order_by(text: str) -> tuple[tuple[str, str], ...]:
    """Parse the body of an ORDER BY clause into ``(field, direction)`` pairs.

    Args:
        text: Everything after ``ORDER BY`` (comma-separated sort items).

    Returns:
        Ordered ``(field, direction)`` pairs; direction is ``"ASC"`` or
        ``"DESC"`` (default ``"ASC"``). Field identifiers are validated against
        the table allowlist at execution time, never bound as parameters.

    Raises:
        MindQLParseError: If a sort item is empty or malformed.

    """
    items: list[tuple[str, str]] = []
    for raw in text.split(","):
        tokens = raw.split()
        if not tokens:
            msg = "Malformed ORDER BY clause"
            raise MindQLParseError(msg)
        field_name = tokens[0]
        if not re.fullmatch(r"\w+", field_name):
            msg = f"Invalid ORDER BY field: {field_name!r}"
            raise MindQLParseError(msg)
        direction = "ASC"
        if len(tokens) == 2:  # noqa: PLR2004
            direction_token = tokens[1].upper()
            if direction_token not in ("ASC", "DESC"):
                msg = f"Invalid ORDER BY direction: {tokens[1]!r}"
                raise MindQLParseError(msg)
            direction = direction_token
        elif len(tokens) > 2:  # noqa: PLR2004
            msg = f"Malformed ORDER BY item: {raw.strip()!r}"
            raise MindQLParseError(msg)
        items.append((field_name, direction))
    return tuple(items)


def _parse_condition(part: str) -> Condition:
    """Parse a single ``field op value`` WHERE condition.

    Args:
        part: One ``AND``-separated WHERE fragment.

    Returns:
        The parsed condition.

    Raises:
        MindQLParseError: If the fragment is not a valid condition.

    """
    match = _CONDITION_RE.fullmatch(part)
    if not match:
        msg = f"Invalid condition: {part!r}"
        raise MindQLParseError(msg)
    field_name = match.group(1)
    op_str = match.group(2)
    # group 3 = quoted value, group 4 = unquoted value. A single-quoted literal
    # is taken verbatim as a string; only the unquoted bare value is coerced to
    # int/float, so e.g. ``'007'`` stays the string ``"007"`` instead of int 7.
    # A quoted value may carry the SQL ``''`` escape (one literal quote).
    quoted_value = match.group(3)
    value: str | int | float = (
        quoted_value.replace("''", "'")
        if quoted_value is not None
        else _coerce_value(match.group(4))
    )
    return Condition(
        field=field_name,
        operator=_OPERATOR_MAP[op_str],
        value=value,
    )


# --- Boolean-expression (tree) WHERE parser --------------------------------
#
# Used only when the WHERE clause contains ``OR``, parentheses, or ``IN``.
# The clause is tokenised into structural tokens (``(``, ``)``, ``AND``, ``OR``)
# and operand fragments, then parsed by recursive descent as OR-of-ANDs with
# parenthesised grouping (SQLite precedence: AND binds tighter than OR).

# Matches ``field IN (`` at the start of an operand, so the parenthesised value
# list is consumed as part of the operand rather than mistaken for grouping.
_IN_HEAD_RE = re.compile(r"\w+\s+IN\s*\(", re.IGNORECASE)

# A single value inside an ``IN (...)`` list: single-quoted string (honouring
# the SQL ``''`` escape, same as ``_CONDITION_RE``) or a bare token.
_IN_VALUE_RE = re.compile(r"\s*(?:'((?:[^']|'')*)'|([^,()'\s]+))\s*")


# A structural boolean keyword (``AND`` / ``OR``) at the current scan
# position. Bounded on *both* sides so it matches only a whole word: without
# the leading ``\b`` a value ending in "or"/"and" (e.g. ``vendor``) would be
# mistaken for the operator when it is scanned mid-word.
_BOOL_KEYWORD_RE = re.compile(r"\b(AND|OR)\b", re.IGNORECASE)

# Maximum parenthesis nesting depth a WHERE boolean expression may use; deeper
# nesting is rejected with a ``MindQLParseError`` by the explicit check below.
_MAX_WHERE_NESTING_DEPTH = 256

# Maximum number of leaf conditions (comparisons, ``IN`` conditions and
# temporal predicates) one WHERE clause may hold, counted over the whole clause
# on the flat and the tree path alike.
_MAX_WHERE_CONDITIONS = 256

# Maximum number of values across every ``IN`` list of one query.
_MAX_IN_VALUES = 10_000

# The fewest operands an ``AND`` / ``OR`` node may join.
_MIN_BOOL_OPERANDS = 2


def _refuse_over_caps(leaves: int, in_values: int) -> None:
    """Raise if the leaf conditions or ``IN`` values counted so far exceed their cap."""
    if leaves > _MAX_WHERE_CONDITIONS:
        msg = f"WHERE clause has too many conditions (limit {_MAX_WHERE_CONDITIONS})"
        raise MindQLParseError(msg)
    if in_values > _MAX_IN_VALUES:
        msg = f"IN lists have too many values (limit {_MAX_IN_VALUES} in total)"
        raise MindQLParseError(msg)


def check_where_limits(
    conditions: Sequence[Condition],
    temporal_predicates: Sequence[TemporalPredicate],
    where: WhereNode | None,
) -> None:
    """Refuse a WHERE clause that is too large or malformed for the executor.

    The parser calls this once the clause is built and the executor calls it
    again before it runs any SQL, because a :class:`MindQLQuery` can be built
    by hand. The tree is walked with an explicit stack, never recursively, so a
    hand-built tree thousands of levels deep is refused without a
    ``RecursionError``.

    Args:
        conditions: The flat comparisons of the pure-``AND`` path.
        temporal_predicates: The flat temporal predicates of that path.
        where: The boolean-expression tree, or ``None`` on the flat path.

    Raises:
        MindQLParseError: If the tree nests deeper than
            :data:`_MAX_WHERE_NESTING_DEPTH`, a boolean node has fewer than two
            operands, the clause holds more than :data:`_MAX_WHERE_CONDITIONS`
            leaf conditions, or its ``IN`` lists hold more than
            :data:`_MAX_IN_VALUES` values in total.

    """
    leaves = len(conditions) + len(temporal_predicates)
    in_values = 0
    # Each frame is an operand iterator and the number of boolean groups above it.
    # Operands are read lazily and the walk stops at the first proof that a cap
    # is exceeded, so a tree that shares one subtree between operands (a small
    # object that expands to astronomically many leaves) is refused after at
    # most a few hundred nodes, and a group is never expanded into a list.
    stack: list[tuple[Iterator[WhereNode], int]] = []
    if where is not None:
        stack.append((iter((where,)), 0))
    while True:
        _refuse_over_caps(leaves, in_values)
        if not stack:
            return
        operands, groups = stack[-1]
        node = next(operands, None)
        if node is None:
            stack.pop()
        elif isinstance(node, BoolExpr):
            groups += 1
            if groups > _MAX_WHERE_NESTING_DEPTH:
                msg = f"WHERE clause nested too deeply (limit {_MAX_WHERE_NESTING_DEPTH})"
                raise MindQLParseError(msg)
            if len(node.operands) < _MIN_BOOL_OPERANDS:
                msg = "AND/OR needs at least two operands"
                raise MindQLParseError(msg)
            stack.append((iter(node.operands), groups))
        else:
            leaves += 1
            if isinstance(node, InCondition):
                in_values += len(node.values)


class _WhereTokenizer:
    """Split a WHERE clause into structural tokens and operand fragments.

    The output stream contains the literal tokens ``"("``, ``")"``, ``"AND"``,
    and ``"OR"`` (uppercased) plus operand fragments (comparison / ``IN`` /
    temporal-predicate text) as raw substrings. Single-quoted strings are
    scanned atomically so a quoted value containing a parenthesis or the words
    ``AND`` / ``OR`` is never split. An ``IN (...)`` value list is captured
    whole as part of its operand fragment, so its parentheses are not confused
    with grouping.

    Args:
        text: The WHERE clause body.

    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._pos = 0
        self._tokens: list[str] = []
        self._operand_start: int | None = None

    def _flush(self, end: int) -> None:
        """Emit any pending operand fragment ending at ``end``."""
        if self._operand_start is not None:
            fragment = self._text[self._operand_start : end].strip()
            if fragment:
                self._tokens.append(fragment)
            self._operand_start = None

    def _skip_quoted(self) -> None:
        """Advance past a single-quoted string, which belongs to an operand."""
        if self._operand_start is None:
            self._operand_start = self._pos
        end_quote = self._text.find("'", self._pos + 1)
        if end_quote == -1:
            msg = "Unterminated string literal in WHERE clause"
            raise MindQLParseError(msg)
        self._pos = end_quote + 1

    def _try_in_head(self) -> bool:
        """Consume an ``IN (...)`` operand head atomically. Return whether one hit."""
        if self._operand_start is not None:
            return False
        in_match = _IN_HEAD_RE.match(self._text, self._pos)
        if not in_match:
            return False
        self._operand_start = self._pos
        self._pos = _consume_in_list(self._text, in_match.end())
        return True

    def _try_paren(self, char: str) -> bool:
        """Emit a grouping parenthesis token. Return whether one was emitted."""
        if char not in "()":
            return False
        self._flush(self._pos)
        self._tokens.append(char)
        self._pos += 1
        return True

    def _try_keyword(self) -> bool:
        """Emit a boolean keyword token. Return whether one was emitted."""
        keyword_match = _BOOL_KEYWORD_RE.match(self._text, self._pos)
        if not keyword_match:
            return False
        # A keyword only breaks the stream when not inside an operand fragment.
        self._flush(self._pos)
        self._tokens.append(keyword_match.group(1).upper())
        self._pos = keyword_match.end()
        return True

    def tokenize(self) -> list[str]:
        """Run the scan and return the token stream.

        Returns:
            The token stream.

        Raises:
            MindQLParseError: If a single-quoted string is unterminated.

        """
        length = len(self._text)
        while self._pos < length:
            char = self._text[self._pos]
            if char.isspace():
                self._pos += 1
                continue
            if self._try_in_head():
                continue
            if self._try_paren(char):
                continue
            if char == "'":
                self._skip_quoted()
                continue
            if self._try_keyword():
                continue
            if self._operand_start is None:
                self._operand_start = self._pos
            self._pos += 1
        self._flush(length)
        return self._tokens


def _tokenize_where(text: str) -> list[str]:
    """Tokenise a WHERE clause into structural tokens and operand fragments.

    Args:
        text: The WHERE clause body.

    Returns:
        The token stream (see :class:`_WhereTokenizer`).

    Raises:
        MindQLParseError: If a single-quoted string is unterminated.

    """
    return _WhereTokenizer(text).tokenize()


def _consume_in_list(text: str, start: int) -> int:
    """Return the index just past the closing ``)`` of an ``IN (...)`` list.

    Args:
        text: The full WHERE clause body.
        start: Index just after the opening ``(`` of the value list.

    Returns:
        Index immediately after the matching closing ``)``.

    Raises:
        MindQLParseError: If the list is unterminated or a quoted value is
            unterminated.

    """
    pos = start
    length = len(text)
    while pos < length:
        char = text[pos]
        if char == "'":
            end_quote = text.find("'", pos + 1)
            if end_quote == -1:
                msg = "Unterminated string literal in WHERE clause"
                raise MindQLParseError(msg)
            pos = end_quote + 1
            continue
        if char == ")":
            return pos + 1
        pos += 1
    msg = "Unterminated IN clause"
    raise MindQLParseError(msg)


def _parse_bool_expr(where_text: str) -> WhereNode:
    """Parse a WHERE clause into a boolean-expression tree.

    Implements a small recursive-descent parser over the token stream from
    :func:`_tokenize_where`, honouring SQLite precedence (``AND`` binds tighter
    than ``OR``) and parenthesised grouping. Operands are parsed by the shared
    condition / ``IN`` / temporal-predicate grammar.

    Args:
        where_text: The WHERE clause body (``WHERE`` keyword already stripped).

    Returns:
        The root :class:`WhereNode`.

    Raises:
        MindQLParseError: If the expression is malformed (empty, unbalanced
            parentheses, dangling operators, or an invalid operand).

    """
    tokens = _tokenize_where(where_text)
    if not tokens:  # pragma: no cover - defensive: reached only via tree path
        msg = "WHERE requires at least one condition"
        raise MindQLParseError(msg)
    parser = _BoolExprParser(tokens)
    node = parser.parse_or()
    if not parser.at_end():  # pragma: no cover - defensive: parse_or drains tokens
        remaining = parser.peek()
        msg = f"Unexpected token in WHERE clause: {remaining!r}"
        raise MindQLParseError(msg)
    return node


class _BoolExprParser:
    """Recursive-descent parser for the WHERE boolean-expression grammar.

    Tracks the current parenthesis nesting depth so it can reject a WHERE
    nested deeper than :data:`_MAX_WHERE_NESTING_DEPTH` with a precise
    :class:`MindQLParseError` well before the input could ever exhaust
    Python's own call-stack depth (``RecursionError``).

    Args:
        tokens: The token stream from :func:`_tokenize_where`.

    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def at_end(self) -> bool:
        """Return whether all tokens have been consumed."""
        return self._pos >= len(self._tokens)

    def peek(self) -> str | None:
        """Return the current token without consuming it, or ``None`` at end."""
        if self.at_end():
            return None
        return self._tokens[self._pos]

    def _advance(self) -> str:
        current = self._tokens[self._pos]
        self._pos += 1
        return current

    def parse_or(self) -> WhereNode:
        """Parse an OR-expression (lowest precedence)."""
        operands = [self.parse_and()]
        while self.peek() == "OR":
            self._advance()
            operands.append(self.parse_and())
        if len(operands) == 1:
            return operands[0]
        return BoolExpr(op="OR", operands=tuple(operands))

    def parse_and(self) -> WhereNode:
        """Parse an AND-expression (binds tighter than OR)."""
        operands = [self.parse_operand()]
        while self.peek() == "AND":
            self._advance()
            operands.append(self.parse_operand())
        if len(operands) == 1:
            return operands[0]
        return BoolExpr(op="AND", operands=tuple(operands))

    def parse_operand(self) -> WhereNode:
        """Parse a single operand: a parenthesised group or a leaf fragment."""
        current = self.peek()
        if current is None:
            msg = "Expected a condition in WHERE clause"
            raise MindQLParseError(msg)
        if current == "(":
            self._depth += 1
            if self._depth > _MAX_WHERE_NESTING_DEPTH:
                msg = f"WHERE clause nested too deeply (limit {_MAX_WHERE_NESTING_DEPTH})"
                raise MindQLParseError(msg)
            self._advance()
            node = self.parse_or()
            if self.peek() != ")":
                msg = "Unbalanced parentheses in WHERE clause"
                raise MindQLParseError(msg)
            self._advance()
            self._depth -= 1
            return node
        if current in ("AND", "OR", ")"):
            msg = f"Unexpected token in WHERE clause: {current!r}"
            raise MindQLParseError(msg)
        self._advance()
        return _parse_operand_fragment(current)


def _parse_operand_fragment(fragment: str) -> WhereNode:
    """Parse a single WHERE operand fragment into a leaf node.

    Tries the operand grammars in order: temporal predicate, ``IN`` condition,
    then ordinary comparison.

    Args:
        fragment: One operand substring from the tokeniser.

    Returns:
        The parsed leaf node.

    Raises:
        MindQLParseError: If the fragment matches none of the operand grammars.

    """
    temporal = _try_parse_temporal_predicate(fragment)
    if temporal is not None:
        return temporal
    in_condition = _try_parse_in_condition(fragment)
    if in_condition is not None:
        return in_condition
    condition = _parse_condition(fragment)
    return Comparison(
        field=condition.field,
        operator=condition.operator,
        value=condition.value,
    )


def _try_parse_in_condition(fragment: str) -> InCondition | None:
    """Recognise and parse a ``field IN (v1, v2, …)`` operand.

    Args:
        fragment: One operand substring.

    Returns:
        The parsed :class:`InCondition` when ``fragment`` is an ``IN`` operand,
        otherwise ``None`` so the caller can fall through.

    Raises:
        MindQLParseError: If ``fragment`` is an ``IN`` operand whose value list
            is empty or malformed.

    """
    match = re.match(r"(\w+)\s+IN\s*\((.*)\)\s*$", fragment, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    field_name = match.group(1)
    body = match.group(2)
    values = _parse_in_values(body)
    if not values:
        msg = "IN requires at least one value"
        raise MindQLParseError(msg)
    return InCondition(field=field_name, values=values)


def _parse_in_values(body: str) -> tuple[str | int | float, ...]:
    """Parse the comma-separated value list inside an ``IN (...)`` clause.

    Each value follows the same quoting rules as a comparison value: a
    single-quoted literal is kept verbatim as a string (honouring the SQL
    ``''`` escape for a literal quote), a bare token is coerced to
    ``int`` / ``float`` / ``str``.

    Args:
        body: The text between the ``IN`` parentheses.

    Returns:
        The parsed values in source order (possibly empty).

    Raises:
        MindQLParseError: If the value list is malformed.

    """
    values: list[str | int | float] = []
    pos = 0
    length = len(body)
    expect_value = True
    while pos < length:
        if body[pos].isspace():
            pos += 1
            continue
        if body[pos] == ",":
            if expect_value:
                msg = "Malformed IN value list"
                raise MindQLParseError(msg)
            expect_value = True
            pos += 1
            continue
        if not expect_value:
            msg = "Malformed IN value list"
            raise MindQLParseError(msg)
        value_match = _IN_VALUE_RE.match(body, pos)
        if not value_match or value_match.end() == pos:
            msg = "Malformed IN value list"
            raise MindQLParseError(msg)
        quoted = value_match.group(1)
        bare = value_match.group(2)
        if quoted is not None:
            values.append(quoted.replace("''", "'"))
        else:
            values.append(_coerce_value(bare))
        pos = value_match.end()
        expect_value = False
    if expect_value and values:
        msg = "Malformed IN value list"
        raise MindQLParseError(msg)
    return tuple(values)


def _try_parse_temporal_predicate(part: str) -> TemporalPredicate | None:
    """Recognise and parse a temporal predicate WHERE fragment.

    Args:
        part: One ``AND``-separated WHERE fragment.

    Returns:
        The parsed :class:`TemporalPredicate` when ``part`` begins with a
        temporal keyword, otherwise ``None`` so the caller can fall through
        to the ordinary condition grammar.

    Raises:
        MindQLParseError: If ``part`` names a temporal keyword but its
            timestamp arguments are missing, surplus, or not ISO-8601. The
            message is intentionally generic and never echoes the keyword
            list.

    """
    tokens = part.split(None, 1)
    keyword = tokens[0].lower()
    try:
        kind = TemporalPredicateKind(keyword)
    except ValueError:
        return None

    rest = tokens[1] if len(tokens) > 1 else ""
    raw_args = _TIMESTAMP_ARG_RE.findall(rest)
    # Each match is a ``(quoted, bare)`` pair; exactly one group is non-empty.
    args = [quoted or bare for quoted, bare in raw_args]

    expected = _TEMPORAL_ARITY[kind]
    if len(args) != expected:
        msg = "Malformed temporal predicate"
        raise MindQLParseError(msg)

    validated = [_require_iso8601(arg) for arg in args]
    start = validated[0] if expected >= 1 else None
    end = validated[1] if expected >= 2 else None  # noqa: PLR2004
    return TemporalPredicate(kind=kind, start=start, end=end)


def _require_iso8601(arg: str) -> str:
    """Validate that a temporal-predicate argument is a non-empty ISO-8601 value.

    Unlike :func:`validate_iso8601_nullable`, a missing or empty value is an
    error here: temporal predicates that take an argument require a real
    timestamp.

    Args:
        arg: The raw timestamp token (quotes already stripped).

    Returns:
        The validated, UTC-normalised timestamp string.

    Raises:
        MindQLParseError: If the argument is empty or not valid ISO-8601. The
            message is generic and public-safe.

    """
    if not arg.strip():
        msg = "Malformed temporal predicate"
        raise MindQLParseError(msg)
    try:
        validated = validate_iso8601_nullable(arg)
    except ValueError as exc:
        msg = "Malformed temporal predicate"
        raise MindQLParseError(msg) from exc
    # ``validate_iso8601_nullable`` only returns ``None`` for a ``None`` input,
    # which cannot happen here, but narrow the type for the caller.
    if validated is None:  # pragma: no cover - defensive, unreachable
        msg = "Malformed temporal predicate"
        raise MindQLParseError(msg)
    return validated


def _coerce_value(raw: str) -> str | int | float:
    """Coerce a raw string value to int, float, or leave as string.

    Args:
        raw: The raw token value.

    Returns:
        Coerced value.

    """
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


# ---------------------------------------------------------------------------
# Identity-addressed mutations: CREATE, UPDATE, DELETE and INVALIDATE
# ---------------------------------------------------------------------------

# The entity words a mutation takes (singular and plural), by canonical entity.
# ``embedding`` is deliberately absent: it is not a mutation target.
_MUTATION_ENTITIES: dict[str, str] = {
    "thought": "thought",
    "thoughts": "thought",
    "edge": "edge",
    "edges": "edge",
    "action": "action",
    "actions": "action",
}

# The entities each verb takes. An action has no delete and no invalidate.
_VERB_ENTITIES: dict[MindQLCommand, frozenset[str]] = {
    MindQLCommand.CREATE: frozenset({"thought", "edge", "action"}),
    MindQLCommand.UPDATE: frozenset({"thought", "edge", "action"}),
    MindQLCommand.DELETE: frozenset({"thought", "edge"}),
    MindQLCommand.INVALIDATE: frozenset({"thought", "edge"}),
}

_SUPPORTED_MUTATIONS = (
    "CREATE, UPDATE, DELETE and INVALIDATE for THOUGHT and EDGE; CREATE and UPDATE for ACTION"
)

# The clauses of each verb, in their fixed order, with whether each is required.
_CLAUSE_ORDER: dict[MindQLCommand, tuple[tuple[str, bool], ...]] = {
    MindQLCommand.CREATE: (("SET", True),),
    MindQLCommand.UPDATE: (("SET", True), ("EXPECT", False)),
    MindQLCommand.DELETE: (("EXPECT", False),),
    MindQLCommand.INVALIDATE: (("AT", True), ("EXPECT", False)),
}
_CLAUSE_KEYWORDS = frozenset({"SET", "AT", "EXPECT"})

# A bare ``SET`` value that is not a number or a string.
_BARE_CONSTANTS: dict[str, bool | None] = {"TRUE": True, "FALSE": False, "NULL": None}

# The only field that takes a dotted path, and so a nested key.
_NESTED_ROOT = "metadata"

# The deepest nesting a mutation takes, for a ``JSON '...'`` value (checked before it is
# decoded) and for the segments of a dotted path after ``metadata``.
_MAX_NESTING_DEPTH = 64

_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_WORD_RE = re.compile(r"\S+")
_BARE_VALUE_RE = re.compile(r"[^\s,']+")
_WHITESPACE_RE = re.compile(r"\s*")
_JSON_STRUCTURE_RE = re.compile(r'[\[\]{}"\\]')

_SNIPPET_LIMIT = 40


@dataclass
class _Cursor:
    """A position in the text of one mutation.

    Attributes:
        text: The mutation text, outer whitespace trimmed.
        pos: The index of the next unread character.

    """

    text: str
    pos: int


@dataclass
class _MutationClauses:
    """The clauses a mutation carried.

    Attributes:
        assignments: The ``SET`` assignments, in source order.
        valid_until: The canonical ``AT`` instant, or ``None``.
        expected_revision: The ``EXPECT REVISION`` token, or ``None``.

    """

    assignments: tuple[MindQLAssignment, ...] = ()
    valid_until: str | None = None
    expected_revision: str | None = None


class _JsonRefusedError(ValueError):
    """A ``JSON '...'`` value the strict decoder refuses, with the reason."""


def _snippet(text: str) -> str:
    """Return a bounded ``repr`` of user text for an error message.

    Args:
        text: The text to show.

    Returns:
        The ``repr`` of ``text``, cut to a fixed length with a trailing ``...``.

    """
    shown = text if len(text) <= _SNIPPET_LIMIT else text[:_SNIPPET_LIMIT] + "..."
    return repr(shown)


def _skip_space(cur: _Cursor) -> None:
    """Advance the cursor past any whitespace.

    Args:
        cur: The cursor to move.

    """
    match = _WHITESPACE_RE.match(cur.text, cur.pos)
    if match is not None:  # pragma: no branch - the pattern matches the empty string
        cur.pos = match.end()


def _peek_word(cur: _Cursor) -> str:
    """Return the next whitespace-delimited word without consuming it.

    Args:
        cur: The cursor to read from.

    Returns:
        The word, or an empty string at the end of the text.

    """
    _skip_space(cur)
    match = _WORD_RE.match(cur.text, cur.pos)
    return match.group() if match is not None else ""


def _next_word(cur: _Cursor) -> str:
    """Consume and return the next whitespace-delimited word.

    Args:
        cur: The cursor to read from.

    Returns:
        The word, or an empty string at the end of the text.

    """
    word = _peek_word(cur)
    cur.pos += len(word)
    return word


def _read_quoted(cur: _Cursor, what: str) -> str:
    """Consume a single-quoted string that starts at the cursor.

    A quote doubled inside stands for one quote, and whitespace inside is kept
    verbatim. The closing quote must be followed by whitespace, a comma or the end
    of the text.

    Args:
        cur: The cursor, on the opening quote.
        what: What the string is, for the error message.

    Returns:
        The unescaped text between the quotes.

    Raises:
        MindQLParseError: If the string is not closed, or text is glued to its
            closing quote.

    """
    parts: list[str] = []
    i = cur.pos + 1
    while True:
        j = cur.text.find("'", i)
        if j < 0:
            msg = f"Unterminated quoted string in {what}"
            raise MindQLParseError(msg)
        parts.append(cur.text[i:j])
        if cur.text.startswith("''", j):
            parts.append("'")
            i = j + 2
            continue
        end = j + 1
        break
    if end < len(cur.text) and not (cur.text[end].isspace() or cur.text[end] == ","):
        msg = f"Unexpected text after the quoted string in {what}: {_snippet(cur.text[end:])}"
        raise MindQLParseError(msg)
    cur.pos = end
    return "".join(parts)


def _json_nesting_exceeds(text: str, limit: int) -> bool:
    """Tell whether JSON text nests brackets deeper than ``limit``.

    A linear scan that skips string contents, so the check needs no recursion and
    runs before the decoder can. Malformed text may count wrongly; the decoder
    refuses it afterwards.

    Args:
        text: The JSON text.
        limit: The deepest nesting allowed.

    Returns:
        ``True`` when an opening bracket takes the depth past ``limit``.

    """
    depth = 0
    in_string = False
    escaped_at = -1
    for match in _JSON_STRUCTURE_RE.finditer(text):
        char = match.group()
        if in_string:
            if match.start() == escaped_at:
                continue
            if char == "\\":
                escaped_at = match.start() + 1
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > limit:
                return True
        elif char in "]}":
            depth -= 1
    return False


def _json_refuse_constant(name: str) -> object:
    """Refuse ``NaN``, ``Infinity`` and ``-Infinity``, which are not JSON.

    Args:
        name: The constant the decoder met.

    Raises:
        _JsonRefusedError: Always.

    """
    msg = f"{name} is not valid JSON"
    raise _JsonRefusedError(msg)


def _json_finite_float(text: str) -> float:
    """Decode a JSON number with a fraction or exponent, refusing a non-finite one.

    Args:
        text: The number as written.

    Returns:
        The float.

    Raises:
        _JsonRefusedError: If the number is outside the range of a float (``1e999``).

    """
    value = float(text)
    if not math.isfinite(value):
        msg = "a number outside the range of a float"
        raise _JsonRefusedError(msg)
    return value


def _json_bounded_int(text: str) -> int:
    """Decode a JSON integer, refusing one the interpreter's digit limit refuses.

    Args:
        text: The integer as written.

    Returns:
        The integer.

    Raises:
        _JsonRefusedError: If the interpreter refuses to convert it.

    """
    try:
        return int(text)
    except ValueError as exc:
        msg = "an integer past the interpreter's digit limit"
        raise _JsonRefusedError(msg) from exc


def _decode_json(text: str, name: str) -> MindQLValue:
    """Decode the text of a ``JSON '...'`` value with the strict decoder.

    Args:
        text: The JSON text, quotes already removed.
        name: The assigned path, for the error message.

    Returns:
        The decoded value.

    Raises:
        MindQLParseError: If the text is not valid JSON, holds ``NaN``,
            ``Infinity`` or a number outside the range of a float or the
            interpreter's digit limit, or nests deeper than the cap.

    """
    if _json_nesting_exceeds(text, _MAX_NESTING_DEPTH):
        msg = f"JSON value of {name!r} is nested deeper than {_MAX_NESTING_DEPTH} levels"
        raise MindQLParseError(msg)
    try:
        decoded: MindQLValue = json.loads(
            text,
            parse_int=_json_bounded_int,
            parse_float=_json_finite_float,
            parse_constant=_json_refuse_constant,
        )
    except _JsonRefusedError as exc:
        msg = f"JSON value of {name!r} is refused: {exc}"
        raise MindQLParseError(msg) from exc
    except ValueError as exc:
        detail = ""
        if isinstance(exc, json.JSONDecodeError):
            detail = f": {exc.msg} at position {exc.pos}"
        msg = f"JSON value of {name!r} is not valid JSON{detail}"
        raise MindQLParseError(msg) from exc
    except RecursionError as exc:
        msg = f"JSON value of {name!r} is nested too deeply to decode"
        raise MindQLParseError(msg) from exc
    return decoded


def _read_path(cur: _Cursor) -> tuple[str, ...]:
    """Read the field path of one assignment.

    Args:
        cur: The cursor, before the path.

    Returns:
        The path segments. Only ``metadata`` may have more than one.

    Raises:
        MindQLParseError: If no field name starts here, a segment is not an
            identifier, a dotted path is not under ``metadata``, or more than the
            nesting cap of segments follow ``metadata``.

    """
    _skip_space(cur)
    match = _IDENTIFIER_RE.match(cur.text, cur.pos)
    if match is None:
        found = _snippet(cur.text[cur.pos :]) if cur.pos < len(cur.text) else "the end of the text"
        msg = f"Expected a field name in SET, found {found}"
        raise MindQLParseError(msg)
    segments = [match.group()]
    cur.pos = match.end()
    while cur.text.startswith(".", cur.pos):
        if segments[0] != _NESTED_ROOT:
            msg = f"A dotted path is only allowed under {_NESTED_ROOT}, not under {segments[0]!r}"
            raise MindQLParseError(msg)
        match = _IDENTIFIER_RE.match(cur.text, cur.pos + 1)
        if match is None:
            msg = (
                f"A path segment after '.' in {'.'.join(segments)!r} must be an identifier; "
                "write other keys with metadata = JSON '{...}'"
            )
            raise MindQLParseError(msg)
        segments.append(match.group())
        cur.pos = match.end()
        if len(segments) > _MAX_NESTING_DEPTH + 1:
            msg = (
                f"The path {_snippet('.'.join(segments))} nests deeper than "
                f"{_MAX_NESTING_DEPTH} levels under {_NESTED_ROOT}"
            )
            raise MindQLParseError(msg)
    return tuple(segments)


def _coerce_bare_value(word: str, name: str) -> str | int | float:
    """Coerce a bare word as a WHERE value is, refusing a non-finite number.

    Args:
        word: The bare word.
        name: The assigned path, for the error message.

    Returns:
        An ``int``, a ``float`` or the word itself.

    Raises:
        MindQLParseError: If the word reads as ``nan``, ``inf`` or a number past
            the range of a float. Quote the word to assign it as text.

    """
    value = _coerce_value(word)
    if isinstance(value, float) and not math.isfinite(value):
        msg = f"Value {word!r} for {name!r} is not a finite number; quote it to assign the text"
        raise MindQLParseError(msg)
    return value


def _read_value(cur: _Cursor, name: str) -> MindQLValue:
    """Read the value of one assignment.

    A quoted string is kept verbatim. A bare ``TRUE``, ``FALSE`` or ``NULL`` is
    ``True``, ``False`` or ``None``. ``JSON '<text>'`` is decoded strictly. Any
    other bare word is coerced as a WHERE value is.

    Args:
        cur: The cursor, after the ``=``.
        name: The assigned path, for the error message.

    Returns:
        The value.

    Raises:
        MindQLParseError: If there is no value, text is glued to a bare word, or
            a ``JSON`` value is refused.

    """
    _skip_space(cur)
    if cur.pos >= len(cur.text) or cur.text[cur.pos] == ",":
        msg = f"Assignment to {name!r} has no value"
        raise MindQLParseError(msg)
    if cur.text[cur.pos] == "'":
        return _read_quoted(cur, f"the value of {name!r}")
    match = _BARE_VALUE_RE.match(cur.text, cur.pos)
    if match is None:  # pragma: no cover - a quote, a comma and the end are handled above
        msg = f"Assignment to {name!r} has no value"
        raise MindQLParseError(msg)
    word = match.group()
    cur.pos = match.end()
    if cur.text.startswith("'", cur.pos):
        msg = f"Unexpected quote after {word!r} in the assignment to {name!r}"
        raise MindQLParseError(msg)
    upper = word.upper()
    if upper == "JSON":
        after_word = cur.pos
        _skip_space(cur)
        if cur.text.startswith("'", cur.pos):
            return _decode_json(_read_quoted(cur, f"the JSON value of {name!r}"), name)
        cur.pos = after_word
    if upper in _BARE_CONSTANTS:
        return _BARE_CONSTANTS[upper]
    return _coerce_bare_value(word, name)


def _parse_assignment(cur: _Cursor, *, first: bool) -> MindQLAssignment:
    """Parse one ``path = value`` assignment.

    Args:
        cur: The cursor, before the path.
        first: Whether this is the first assignment of the ``SET``, which is
            where an empty ``SET`` shows.

    Returns:
        The assignment.

    Raises:
        MindQLParseError: If the SET is empty, or the assignment is malformed.

    """
    if first and not _peek_word(cur):
        msg = "SET requires at least one assignment"
        raise MindQLParseError(msg)
    path = _read_path(cur)
    name = ".".join(path)
    _skip_space(cur)
    if not cur.text.startswith("=", cur.pos):
        if first and len(path) == 1 and path[0].upper() in _CLAUSE_KEYWORDS:
            msg = "SET requires at least one assignment"
        else:
            msg = f"Expected '=' after {name!r} in SET"
        raise MindQLParseError(msg)
    cur.pos += 1
    return MindQLAssignment(path=path, value=_read_value(cur, name))


@dataclass
class _PathNode:
    """A node of the tree that checks the paths of one ``SET`` against each other.

    Attributes:
        children: The next segments seen under this node.
        terminal: Whether an assignment ends exactly here.

    """

    children: dict[str, _PathNode] = field(default_factory=dict)
    terminal: bool = False


def _check_paths(assignments: list[MindQLAssignment]) -> None:
    """Refuse a ``SET`` whose assignments repeat or overlap.

    A path may not repeat, and no path may be a prefix of another, in either
    order. That includes ``metadata`` with any ``metadata.*`` path. What remains
    can be assembled into one mapping without choosing between assignments.

    Args:
        assignments: The assignments of one ``SET``, in source order.

    Raises:
        MindQLParseError: If two assignments repeat or overlap.

    """
    root = _PathNode()
    for assignment in assignments:
        name = ".".join(assignment.path)
        node = root
        for depth, segment in enumerate(assignment.path):
            if node.terminal:
                prefix = ".".join(assignment.path[:depth])
                msg = f"Assignments to {prefix!r} and {name!r} overlap in one SET"
                raise MindQLParseError(msg)
            node = node.children.setdefault(segment, _PathNode())
        if node.terminal:
            msg = f"Duplicate assignment to {name!r} in one SET"
            raise MindQLParseError(msg)
        if node.children:
            deeper = [name]
            while node.children:
                segment, node = next(iter(node.children.items()))
                deeper.append(segment)
            msg = f"Assignments to {name!r} and {'.'.join(deeper)!r} overlap in one SET"
            raise MindQLParseError(msg)
        node.terminal = True


def _parse_set(cur: _Cursor) -> tuple[MindQLAssignment, ...]:
    """Parse the assignments after ``SET``.

    Args:
        cur: The cursor, after the ``SET`` keyword.

    Returns:
        The assignments, in source order, checked against each other.

    Raises:
        MindQLParseError: If the list is empty, an assignment is malformed, or two
            assignments repeat or overlap.

    """
    assignments = [_parse_assignment(cur, first=True)]
    _skip_space(cur)
    while cur.text.startswith(",", cur.pos):
        cur.pos += 1
        assignments.append(_parse_assignment(cur, first=False))
        _skip_space(cur)
    _check_paths(assignments)
    return tuple(assignments)


def _parse_at(cur: _Cursor) -> str:
    """Parse the quoted instant after ``AT``.

    Args:
        cur: The cursor, after the ``AT`` keyword.

    Returns:
        The instant in the canonical UTC form the store keeps.

    Raises:
        MindQLParseError: If the instant is unquoted or not ISO-8601.

    """
    _skip_space(cur)
    if not cur.text.startswith("'", cur.pos):
        msg = "AT requires a quoted ISO-8601 timestamp"
        raise MindQLParseError(msg)
    raw = _read_quoted(cur, "AT")
    try:
        return canonical_timestamp(raw)
    except ValueError as exc:
        msg = f"AT requires a valid ISO-8601 timestamp, got {_snippet(raw)}"
        raise MindQLParseError(msg) from exc


def _parse_expect(cur: _Cursor) -> str:
    """Parse ``REVISION '<token>'`` after ``EXPECT``.

    Args:
        cur: The cursor, after the ``EXPECT`` keyword.

    Returns:
        The revision token, verbatim.

    Raises:
        MindQLParseError: If ``REVISION`` or the quoted token is missing.

    """
    if _next_word(cur).upper() != "REVISION":
        msg = "EXPECT must be followed by REVISION and a quoted revision token"
        raise MindQLParseError(msg)
    _skip_space(cur)
    if not cur.text.startswith("'", cur.pos):
        msg = "EXPECT REVISION requires a quoted revision token"
        raise MindQLParseError(msg)
    return _read_quoted(cur, "EXPECT REVISION")


def _clause_label(keyword: str) -> str:
    """Return how a clause keyword reads in a message.

    Args:
        keyword: ``SET``, ``AT`` or ``EXPECT``.

    Returns:
        The keyword, with ``REVISION`` after ``EXPECT``.

    """
    return "EXPECT REVISION" if keyword == "EXPECT" else keyword


def _misplaced_clause(command: MindQLCommand, keyword: str) -> MindQLParseError:
    """Build the error for a clause keyword that is not where the grammar puts it.

    Args:
        command: The mutation verb.
        keyword: The upper-case clause keyword that was found.

    Returns:
        An error that says whether the verb takes the clause at all, or the clause
        is out of order or repeated.

    """
    verb = command.value
    order = " ".join(
        _clause_label(name) if required else f"[{_clause_label(name)}]"
        for name, required in _CLAUSE_ORDER[command]
    )
    label = _clause_label(keyword)
    if keyword in dict(_CLAUSE_ORDER[command]):
        msg = f"{label} is out of order or repeated; {verb} takes {order}"
    else:
        msg = f"{label} is not allowed on {verb}; {verb} takes {order}"
    return MindQLParseError(msg)


def _parse_mutation_clauses(command: MindQLCommand, cur: _Cursor) -> _MutationClauses:
    """Parse the clauses after the id, in the verb's fixed order.

    Args:
        command: The mutation verb.
        cur: The cursor, after the id.

    Returns:
        The clauses the mutation carried.

    Raises:
        MindQLParseError: If a required clause is missing, a clause is not allowed
            on the verb or is out of order, or text follows the last clause.

    """
    clauses = _MutationClauses()
    for keyword, required in _CLAUSE_ORDER[command]:
        word = _peek_word(cur)
        if word.upper() != keyword:
            if word.upper() in _CLAUSE_KEYWORDS:
                raise _misplaced_clause(command, word.upper())
            if required:
                found = f", found {_snippet(word)}" if word else ""
                msg = f"{command.value} requires {_clause_label(keyword)}{found}"
                raise MindQLParseError(msg)
            continue
        _next_word(cur)
        if keyword == "SET":
            clauses.assignments = _parse_set(cur)
        elif keyword == "AT":
            clauses.valid_until = _parse_at(cur)
        else:
            clauses.expected_revision = _parse_expect(cur)
    word = _peek_word(cur)
    if word:
        if word.upper() in _CLAUSE_KEYWORDS:
            raise _misplaced_clause(command, word.upper())
        msg = f"Unexpected text after the {command.value} statement: {_snippet(word)}"
        raise MindQLParseError(msg)
    return clauses


def _resolve_entity(command: MindQLCommand, word: str) -> str:
    """Map an entity word to its canonical entity for the verb.

    Args:
        command: The mutation verb.
        word: The word after the verb.

    Returns:
        ``"thought"``, ``"edge"`` or ``"action"``.

    Raises:
        MindQLParseError: If the word is not an entity, or the verb does not take it.

    """
    verb = command.value
    if not word:
        msg = f"{verb} requires an entity: THOUGHT, EDGE, or ACTION"
        raise MindQLParseError(msg)
    entity = _MUTATION_ENTITIES.get(word.lower())
    if entity is None:
        msg = f"Unknown entity: {_snippet(word)}. Expected THOUGHT, EDGE, or ACTION"
        if word.lower() in ("embedding", "embeddings"):
            msg = "An embedding cannot be a mutation target. Expected THOUGHT, EDGE, or ACTION"
        raise MindQLParseError(msg)
    if entity not in _VERB_ENTITIES[command]:
        msg = f"{verb} {entity.upper()} is not supported. Supported: {_SUPPORTED_MUTATIONS}"
        raise MindQLParseError(msg)
    return entity


def _parse_mutation(
    stripped: str,
    command: MindQLCommand,
    verb_length: int,
    *,
    explain: bool,
) -> MindQLQuery:
    """Parse ``<verb> <entity> '<id>' <clauses>`` into a mutation plan.

    Args:
        stripped: The query text after any ``EXPLAIN`` prefix, outer whitespace
            trimmed, starting with the verb.
        command: The mutation verb.
        verb_length: The length of the verb token at the start of ``stripped``.
        explain: Whether the query carried an ``EXPLAIN`` prefix, which a mutation
            refuses.

    Returns:
        The plan: the command, the canonical entity as ``table``, the id, and the
        assignments, instant and revision the clauses carried.

    Raises:
        MindQLParseError: If the query carries ``EXPLAIN`` or the statement does
            not follow the grammar.

    """
    if explain:
        msg = "EXPLAIN is only supported for FIND, COUNT, and SELECT queries"
        raise MindQLParseError(msg)
    cur = _Cursor(stripped, verb_length)
    entity = _resolve_entity(command, _next_word(cur))
    _skip_space(cur)
    if not cur.text.startswith("'", cur.pos):
        msg = f"{command.value} {entity.upper()} requires a quoted id"
        raise MindQLParseError(msg)
    entity_id = _read_quoted(cur, "the id")
    if not entity_id:
        msg = "The id must not be empty"
        raise MindQLParseError(msg)
    clauses = _parse_mutation_clauses(command, cur)
    return MindQLQuery(
        command=command,
        table=entity,
        entity_id=entity_id,
        assignments=clauses.assignments,
        valid_until=clauses.valid_until,
        expected_revision=clauses.expected_revision,
    )
