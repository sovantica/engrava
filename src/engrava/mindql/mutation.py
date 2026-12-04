"""Re-validation of a MindQL mutation plan, where the store executes it.

:func:`~engrava.mindql.parser.parse` builds a mutation plan that already follows the
grammar, but :class:`~engrava.mindql.parser.MindQLQuery` is a public dataclass, so a
caller can build one by hand and hand it straight to ``execute_mindql``. The store
therefore checks every part of a plan as if no parser had run, before it makes any
domain call. This module holds those checks.

:func:`validate_mutation_plan` turns a plan into a :class:`MutationPlan`: the entity
and id, one value per assigned field (``metadata.*`` paths assembled into one mapping),
the instant of an invalidation and the revision expectation. :func:`build_record` turns
the plan of a ``CREATE`` into the record the store persists. Both raise
:class:`~engrava.mindql.parser.MindQLParseError` and nothing else for a bad plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, cast

from pydantic import BaseModel, ValidationError

from engrava.domain.models._temporal import canonical_timestamp
from engrava.domain.models.action import ActionRecord
from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.thought import ThoughtRecord
from engrava.mindql.parser import (
    _IDENTIFIER_RE,
    _MAX_NESTING_DEPTH,
    _NESTED_ROOT,
    _VERB_ENTITIES,
    MUTATION_COMMANDS,
    MindQLAssignment,
    MindQLCommand,
    MindQLParseError,
    MindQLQuery,
    MindQLValue,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

#: The three entities a mutation names.
MutationEntity: TypeAlias = Literal["thought", "edge", "action"]

#: The record model a ``CREATE`` builds, by entity.
_RECORD_MODELS: Final[dict[str, type[BaseModel]]] = {
    "thought": ThoughtRecord,
    "edge": EdgeRecord,
    "action": ActionRecord,
}

#: The only fields ``UPDATE ACTION`` takes: the two ``update_action`` has keywords for.
_ACTION_UPDATE_FIELDS: Final = ("status", "verification_status")

#: The names of the verbs an extension may not register.
_RESERVED_VERBS: Final = frozenset(command.value for command in MUTATION_COMMANDS)

#: Longest text a refusal quotes from a plan, so a message stays short.
_QUOTE_LIMIT: Final = 40

_SUPPORTED_PAIRS: Final = (
    "CREATE, UPDATE, DELETE and INVALIDATE for THOUGHT and EDGE; CREATE and UPDATE for ACTION"
)


@dataclass(frozen=True)
class MutationPlan:
    """A mutation plan the store has checked, ready to dispatch.

    Attributes:
        command: The mutation verb.
        entity: ``"thought"``, ``"edge"`` or ``"action"``.
        entity_id: The id the statement names; never empty.
        fields: One value per assigned field, in source order. The ``metadata.*``
            paths of one statement are assembled into a single ``metadata`` mapping.
            Empty for ``DELETE`` and ``INVALIDATE``.
        valid_until: The instant of an ``INVALIDATE``, or ``None``.
        expected_revision: The revision token of an ``EXPECT REVISION`` clause, or
            ``None``.

    """

    command: MindQLCommand
    entity: MutationEntity
    entity_id: str
    fields: dict[str, MindQLValue]
    valid_until: str | None
    expected_revision: str | None


def _quote(value: object) -> str:
    """Render a value of a plan for a message without trusting its type.

    Args:
        value: Anything a hand-built plan holds.

    Returns:
        A short quoted string for a ``str``, otherwise the name of its type.

    """
    if isinstance(value, str):
        text = str.__str__(value)
        return repr(text if len(text) <= _QUOTE_LIMIT else f"{text[:_QUOTE_LIMIT]}...")
    return f"a {type(value).__name__}"


def _check_command_and_entity(query: MindQLQuery) -> tuple[MindQLCommand, MutationEntity]:
    """Check that the command and table form one of the ten mutation pairs.

    Args:
        query: The plan.

    Returns:
        The command and the canonical entity.

    Raises:
        MindQLParseError: If the pair is not one of the ten.

    """
    if query.command not in MUTATION_COMMANDS:
        msg = f"{_quote(query.command)} is not a mutation command"
        raise MindQLParseError(msg)
    command = MindQLCommand(query.command)
    table = query.table
    if not isinstance(table, str) or table not in _VERB_ENTITIES[command]:
        msg = f"{command.value} {_quote(table)} is not supported. Supported: {_SUPPORTED_PAIRS}"
        raise MindQLParseError(msg)
    return command, cast("MutationEntity", table)


def _check_value(value: object, name: str) -> None:
    """Check that a value is a ``MindQLValue``, nested no deeper than the parser allows.

    A walk with an explicit stack, so a deeply nested or self-containing value is
    refused instead of overflowing the interpreter's stack.

    Args:
        value: The assigned value.
        name: The dotted path it is assigned to, for the message.

    Raises:
        MindQLParseError: If the value holds anything but ``str``, ``int``, ``float``
            (finite), ``bool``, ``None``, a ``list`` or a ``dict`` with ``str`` keys,
            or nests containers deeper than the cap a ``JSON`` value has.

    """
    visited: dict[int, int] = {}
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if _is_scalar(item, name):
            continue
        if type(item) is not list and type(item) is not dict:
            msg = f"The value of {name!r} holds {_quote(item)}, which MindQL cannot assign"
            raise MindQLParseError(msg)
        if depth + 1 > _MAX_NESTING_DEPTH:
            msg = f"The value of {name!r} is nested deeper than {_MAX_NESTING_DEPTH} levels"
            raise MindQLParseError(msg)
        # A container met again no deeper than before has been checked with at most as
        # much room, so a value that shares one many times is walked once. Met again
        # deeper, it is walked again, which is also what ends a value that contains itself.
        previous = visited.get(id(item))
        if previous is not None and previous >= depth:
            continue
        visited[id(item)] = depth
        stack.extend((member, depth + 1) for member in _members(item, name))


def _is_scalar(item: object, name: str) -> bool:
    """Tell whether an item is a scalar value, refusing a non-finite number.

    Args:
        item: One node of an assigned value.
        name: The dotted path it is assigned to, for the message.

    Returns:
        ``True`` for ``None``, a ``str``, an ``int`` (``bool`` included) or a finite
        ``float``; ``False`` for anything else.

    Raises:
        MindQLParseError: If the item is a ``float`` that is not finite.

    """
    if item is None or isinstance(item, str | int):
        return True
    if isinstance(item, float):
        if not math.isfinite(item):
            msg = f"The value of {name!r} holds a number that is not finite"
            raise MindQLParseError(msg)
        return True
    return False


def _members(container: object, name: str) -> list[object]:
    """List the members of a ``list`` or ``dict`` value, checking a mapping's keys.

    Args:
        container: A ``list`` or a ``dict``.
        name: The dotted path it is assigned to, for the message.

    Returns:
        The elements of a list, or the values of a mapping.

    Raises:
        MindQLParseError: If a mapping has a key that is not a ``str``.

    """
    if isinstance(container, dict):
        if not all(isinstance(key, str) for key in container):
            msg = f"The value of {name!r} has a key that is not a string"
            raise MindQLParseError(msg)
        return list(container.values())
    return list(cast("list[object]", container))


def _check_path(path: object) -> tuple[str, ...]:
    """Check that an assignment path is a tuple of identifiers, dotted only under ``metadata``.

    Args:
        path: The path of one assignment.

    Returns:
        The path, now known to be a tuple of strings.

    Raises:
        MindQLParseError: If the path is empty, a segment is not an identifier, a
            dotted path is not under ``metadata``, or it nests past the parser's cap.

    """
    if type(path) is not tuple or not path:
        msg = "An assignment path must be a non-empty tuple of field names"
        raise MindQLParseError(msg)
    for segment in path:
        if not isinstance(segment, str) or _IDENTIFIER_RE.fullmatch(segment) is None:
            msg = f"An assignment path segment must be an identifier, not {_quote(segment)}"
            raise MindQLParseError(msg)
    if len(path) > 1 and path[0] != _NESTED_ROOT:
        msg = f"A dotted path is only allowed under {_NESTED_ROOT}, not under {_quote(path[0])}"
        raise MindQLParseError(msg)
    if len(path) > _MAX_NESTING_DEPTH + 1:
        msg = f"A path under {_NESTED_ROOT} nests deeper than {_MAX_NESTING_DEPTH} levels"
        raise MindQLParseError(msg)
    return path


def _check_path_conflicts(paths: list[tuple[str, ...]]) -> None:
    """Check that no path repeats and no path is a strict prefix of another.

    Args:
        paths: The paths of one ``SET`` list, each already checked.

    Raises:
        MindQLParseError: On a repeated path, ``metadata`` together with a
            ``metadata.*`` path, or an ancestor together with its descendant.

    """
    seen: set[tuple[str, ...]] = set()
    for path in paths:
        if path in seen:
            msg = f"The field {'.'.join(path)!r} is assigned twice"
            raise MindQLParseError(msg)
        seen.add(path)
    for path in paths:
        for length in range(1, len(path)):
            if path[:length] in seen:
                ancestor = ".".join(path[:length])
                msg = f"The field {ancestor!r} is assigned together with {'.'.join(path)!r}"
                raise MindQLParseError(msg)


def _assemble_fields(assignments: tuple[MindQLAssignment, ...]) -> dict[str, MindQLValue]:
    """Turn checked assignments into one value per field.

    The ``metadata.a.b = 1`` paths of one statement build nested keys inside a single
    ``metadata`` mapping. The conflict check has already ruled out a path that is
    another's prefix, so no assignment can overwrite or descend into another's value.

    Args:
        assignments: The checked assignments, in source order.

    Returns:
        The field values, in the order each field first appears.

    """
    fields: dict[str, MindQLValue] = {}
    for assignment in assignments:
        path = assignment.path
        if len(path) == 1:
            fields[path[0]] = assignment.value
            continue
        node = cast("dict[str, MindQLValue]", fields.setdefault(_NESTED_ROOT, {}))
        for key in path[1:-1]:
            # No path is a prefix of another, so what sits at ``key`` is a mapping this
            # loop built and not a value an assignment supplied.
            node = cast("dict[str, MindQLValue]", node.setdefault(key, {}))
        node[path[-1]] = assignment.value
    return fields


def _check_shape(query: MindQLQuery, command: MindQLCommand) -> None:
    """Check the fields a mutation plan must leave unset or hold in one shape.

    Args:
        query: The plan.
        command: Its verb, already checked.

    Raises:
        MindQLParseError: If a field a read plan uses is set (``explain`` included, since
            a mutation cannot be previewed), ``valid_until`` is not exactly for
            ``INVALIDATE``, or ``expected_revision`` is not a string or ``None`` (and
            ``None`` for ``CREATE``).

    """
    if query.explain is not False:
        msg = "EXPLAIN is only supported for FIND, COUNT, and SELECT queries"
        raise MindQLParseError(msg)
    read_fields = {
        "where": query.where is None,
        "conditions": type(query.conditions) is list and not query.conditions,
        "temporal_predicates": (
            type(query.temporal_predicates) is list and not query.temporal_predicates
        ),
        "order_by": type(query.order_by) is tuple and not query.order_by,
        "limit": query.limit is None,
        "offset": query.offset is None,
        "raw_sql": query.raw_sql is None,
        "select_params": query.select_params is None,
        "extension_name": query.extension_name is None,
        "extension_args": type(query.extension_args) is list and not query.extension_args,
    }
    for name, unset in read_fields.items():
        if not unset:
            msg = f"{command.value} does not take {name}; that field belongs to a read query"
            raise MindQLParseError(msg)
    _check_valid_until(query.valid_until, command)
    _check_expected_revision(query.expected_revision, command)


def _check_valid_until(valid_until: object, command: MindQLCommand) -> None:
    """Check that ``valid_until`` is an ISO-8601 string for ``INVALIDATE`` and ``None`` otherwise.

    Args:
        valid_until: The plan's ``valid_until``.
        command: The verb.

    Raises:
        MindQLParseError: On a missing, malformed or misplaced instant.

    """
    if command is not MindQLCommand.INVALIDATE:
        if valid_until is not None:
            msg = f"{command.value} does not take valid_until; only INVALIDATE does"
            raise MindQLParseError(msg)
        return
    if not isinstance(valid_until, str):
        msg = "INVALIDATE requires valid_until, an ISO-8601 timestamp"
        raise MindQLParseError(msg)
    try:
        canonical_timestamp(valid_until)
    except ValueError as exc:
        msg = f"INVALIDATE requires a valid ISO-8601 timestamp, got {_quote(valid_until)}"
        raise MindQLParseError(msg) from exc


def _check_expected_revision(revision: object, command: MindQLCommand) -> None:
    """Check that ``expected_revision`` is ``None`` on ``CREATE``, else a string or ``None``.

    Args:
        revision: The plan's ``expected_revision``.
        command: The verb.

    Raises:
        MindQLParseError: On a revision for a ``CREATE``, or one that is not a string.

    """
    if revision is None:
        return
    if command is MindQLCommand.CREATE:
        msg = "CREATE does not take a revision expectation: a new entity has no revision"
        raise MindQLParseError(msg)
    if not isinstance(revision, str):
        msg = f"expected_revision must be a string or None, not {_quote(revision)}"
        raise MindQLParseError(msg)


def _check_field_names(command: MindQLCommand, entity: str, fields: Mapping[str, object]) -> None:
    """Refuse the field names the dispatcher cannot hand to the domain call.

    Which fields a record takes is the domain's rule on an ``UPDATE`` of a thought or an
    edge, so an unknown name passes through to be refused there. Three names cannot pass
    through: the entity's own id and ``expected_revision`` would be bound twice, and
    ``self`` is the method's own argument. A ``CREATE`` builds the record here, and the
    record model ignores a name it does not have, so the dispatcher refuses one instead
    of dropping the assignment. An ``UPDATE ACTION`` takes the two fields
    ``update_action`` has keywords for.

    Args:
        command: The verb.
        entity: The canonical entity.
        fields: The assembled fields.

    Raises:
        MindQLParseError: On any of the above.

    """
    id_field = f"{entity}_id"
    if command is MindQLCommand.CREATE:
        model = _RECORD_MODELS[entity]
        if id_field in fields:
            msg = f"The id of a CREATE is named by the statement; {id_field} cannot be assigned"
            raise MindQLParseError(msg)
        unknown = sorted(name for name in fields if name not in model.model_fields)
        if unknown:
            label = "field" if len(unknown) == 1 else "fields"
            names = ", ".join(repr(name) for name in unknown)
            msg = f"{model.__name__} has no {label} named {names}"
            raise MindQLParseError(msg)
    elif command is MindQLCommand.UPDATE and entity == "action":
        extra = sorted(name for name in fields if name not in _ACTION_UPDATE_FIELDS)
        if extra:
            names = ", ".join(repr(name) for name in extra)
            msg = (
                f"UPDATE ACTION assigns only {' and '.join(_ACTION_UPDATE_FIELDS)}; "
                f"cannot assign {names}"
            )
            raise MindQLParseError(msg)
    elif command is MindQLCommand.UPDATE:
        bound = sorted(name for name in fields if name in (id_field, "expected_revision", "self"))
        if bound:
            names = ", ".join(repr(name) for name in bound)
            msg = (
                f"UPDATE cannot assign {names}: the id is named by the statement and the "
                "revision by EXPECT REVISION"
            )
            raise MindQLParseError(msg)


def validate_mutation_plan(query: MindQLQuery) -> MutationPlan:
    """Check a mutation plan as if no parser had run.

    Args:
        query: A plan whose command is one of the four mutation verbs.

    Returns:
        The checked plan.

    Raises:
        MindQLParseError: If the command and table are not one of the ten pairs; the
            id is not a non-empty string; ``assignments`` is not a tuple of
            ``MindQLAssignment`` (non-empty for ``CREATE`` and ``UPDATE``, empty for
            ``DELETE`` and ``INVALIDATE``); a path or value breaks the rules above or a
            path repeats or overlaps another; ``valid_until`` or ``expected_revision``
            has the wrong shape; or any field a read query uses is set.

    """
    command, entity = _check_command_and_entity(query)
    entity_id = query.entity_id
    if not isinstance(entity_id, str) or not entity_id:
        msg = "The id of a mutation must be a non-empty string"
        raise MindQLParseError(msg)
    assignments = query.assignments
    if type(assignments) is not tuple:
        msg = "assignments must be a tuple of MindQLAssignment"
        raise MindQLParseError(msg)
    takes_assignments = command in (MindQLCommand.CREATE, MindQLCommand.UPDATE)
    if takes_assignments and not assignments:
        msg = f"{command.value} requires at least one assignment"
        raise MindQLParseError(msg)
    if not takes_assignments and assignments:
        msg = f"{command.value} does not take assignments"
        raise MindQLParseError(msg)
    paths: list[tuple[str, ...]] = []
    for assignment in assignments:
        if not isinstance(assignment, MindQLAssignment):
            msg = f"An assignment must be a MindQLAssignment, not {_quote(assignment)}"
            raise MindQLParseError(msg)
        path = _check_path(assignment.path)
        _check_value(assignment.value, ".".join(path))
        paths.append(path)
    _check_path_conflicts(paths)
    _check_shape(query, command)
    fields = _assemble_fields(assignments)
    _check_field_names(command, entity, fields)
    return MutationPlan(
        command=command,
        entity=entity,
        entity_id=entity_id,
        fields=fields,
        valid_until=query.valid_until,
        expected_revision=query.expected_revision,
    )


def build_record(plan: MutationPlan) -> ThoughtRecord | EdgeRecord | ActionRecord:
    """Build the record a ``CREATE`` persists from its id and assigned fields.

    Args:
        plan: The checked plan of a ``CREATE``.

    Returns:
        The record. The model's defaults fill every field the statement leaves out.

    Raises:
        MindQLParseError: If the record model refuses a value. The message names each
            field and what is wrong with it.

    """
    model = _RECORD_MODELS[plan.entity]
    try:
        record = model(**{f"{plan.entity}_id": plan.entity_id}, **plan.fields)
    except ValidationError as exc:
        # One entry per refused field, with the model's first complaint about it: a union
        # field such as ``metadata`` otherwise reports once per branch of the union.
        first: dict[str, str] = {}
        for error in exc.errors(include_url=False, include_context=False, include_input=False):
            first.setdefault(str(error["loc"][0]) if error["loc"] else "the record", error["msg"])
        problems = "; ".join(f"{name}: {message}" for name, message in first.items())
        msg = f"CREATE {plan.entity.upper()} was refused by the record model: {problems}"
        raise MindQLParseError(msg) from exc
    if not isinstance(record, ThoughtRecord | EdgeRecord | ActionRecord):  # pragma: no cover
        msg = f"Unexpected record type {type(record).__name__}"
        raise MindQLParseError(msg)
    return record


def refuse_reserved_extension_names(extensions: Mapping[str, object] | None) -> None:
    """Refuse an extension map that registers a mutation verb.

    ``CREATE``, ``UPDATE``, ``DELETE`` and ``INVALIDATE`` are reserved: the parser
    recognises them ahead of any extension, so a handler registered under one could
    never run, and a caller who registered it expected otherwise. Names compare without
    regard to case.

    Args:
        extensions: The extension map a caller passed, or ``None``.

    Raises:
        MindQLParseError: If a name in the map is one of the four verbs.

    """
    if not extensions:
        return
    for name in extensions:
        if isinstance(name, str) and name.upper() in _RESERVED_VERBS:
            msg = (
                f"{_quote(name)} is reserved for a mutation and cannot be registered as an "
                "extension command"
            )
            raise MindQLParseError(msg)
