"""A mutation plan is re-checked where it executes: a hand-built malformed plan is refused first.

``MindQLQuery`` is a public dataclass, so a caller can skip ``parse()``. Every rule the store
checks is exercised here with a hand-built plan that breaks exactly that rule. Each must raise
``MindQLParseError`` before any of the ten domain methods is called and leave the stored state as
it was. Valid hand-built plans run as the control, and they do call the matching method.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from engrava.mindql.mutation import validate_mutation_plan
from engrava.mindql.parser import (
    MindQLAssignment,
    MindQLParseError,
    MindQLQuery,
    TemporalPredicate,
    TemporalPredicateKind,
)
from tests._mindql_mutation_support import (
    FUTURE,
    hand_built,
    journal_types,
    seeded_store,
    table_rows,
)
from tests._token_support import spy_on

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

    from engrava import SqliteEngravaCore

_TEN_METHODS = (
    "create_thought",
    "update_thought",
    "delete_thought",
    "invalidate_thought",
    "create_edge",
    "update_edge",
    "delete_edge",
    "invalidate_edge",
    "create_action",
    "update_action",
)

_NEW_THOUGHT_FIELDS = (
    ("thought_type", "OBSERVATION"),
    ("essence", "new"),
    ("content", "body"),
    ("priority", "P2"),
    ("lifecycle_status", "ACTIVE"),
    ("source", "mql"),
)


def _assign(*pairs: tuple[str | tuple[str, ...], object]) -> tuple[MindQLAssignment, ...]:
    """Build assignments from ``(path, value)`` pairs; a ``str`` path is one segment."""
    return tuple(
        MindQLAssignment(path=(path,) if isinstance(path, str) else path, value=value)  # type: ignore[arg-type]  # the tests pass values a plan may not hold
        for path, value in pairs
    )


def _valid(verb: str, entity: str) -> MindQLQuery:
    """A well-formed hand-built plan for one of the ten pairs."""
    if verb == "CREATE":
        fields = {
            "thought": _NEW_THOUGHT_FIELDS,
            "edge": (
                ("from_thought_id", "t-2"),
                ("to_thought_id", "t-3"),
                ("edge_type", "ASSOCIATED"),
                ("weight", 0.5),
                ("created_cycle", 0),
            ),
            "action": (
                ("source_thought_id", "t-1"),
                ("action_type", "TOOL_CALL"),
                ("intent", "go"),
                ("status", "PLANNED"),
                ("verification_status", "PENDING"),
            ),
        }[entity]
        return hand_built("CREATE", entity, "new-1", assignments=_assign(*fields))
    existing = {"thought": "t-1", "edge": "e-1", "action": "a-1"}[entity]
    if verb == "UPDATE":
        field = {"thought": "essence", "edge": "weight", "action": "status"}[entity]
        value = {"thought": "changed", "edge": 0.9, "action": "EXECUTING"}[entity]
        return hand_built("UPDATE", entity, existing, assignments=_assign((field, value)))
    if verb == "INVALIDATE":
        return hand_built("INVALIDATE", entity, existing, valid_until=FUTURE)
    return hand_built("DELETE", entity, "t-3" if entity == "thought" else existing)


_TEN_PAIRS = [
    ("CREATE", "thought"),
    ("UPDATE", "thought"),
    ("DELETE", "thought"),
    ("INVALIDATE", "thought"),
    ("CREATE", "edge"),
    ("UPDATE", "edge"),
    ("DELETE", "edge"),
    ("INVALIDATE", "edge"),
    ("CREATE", "action"),
    ("UPDATE", "action"),
]

_UPDATE = _valid("UPDATE", "thought")
_CREATE = _valid("CREATE", "thought")
_DELETE = _valid("DELETE", "thought")
_INVALIDATE = _valid("INVALIDATE", "thought")


def _with(plan: MindQLQuery, **fields: object) -> MindQLQuery:
    """Return *plan* with fields replaced, even by a value the type does not allow."""
    return dataclasses.replace(plan, **fields)  # type: ignore[arg-type]  # the tests build plans that break the types


def _deep_list(levels: int) -> object:
    """A list nested *levels* deep."""
    value: object = []
    for _ in range(levels - 1):
        value = [value]
    return value


def _self_containing() -> object:
    cycle: list[object] = []
    cycle.append(cycle)
    return cycle


_BAD_PLANS: dict[str, MindQLQuery] = {
    # The pair is one of the ten.
    "delete action": hand_built("DELETE", "action", "a-1"),
    "invalidate action": hand_built("INVALIDATE", "action", "a-1", valid_until=FUTURE),
    "embedding entity": _with(_CREATE, table="embedding"),
    "unknown entity": _with(_UPDATE, table="graph"),
    "no entity": _with(_UPDATE, table=None),
    "entity that is not a string": _with(_UPDATE, table=7),
    # The id.
    "empty id": _with(_UPDATE, entity_id=""),
    "missing id": _with(_UPDATE, entity_id=None),
    "id that is not a string": _with(_UPDATE, entity_id=123),
    # The shape of the assignments.
    "assignments as a list": _with(_UPDATE, assignments=[MindQLAssignment(("essence",), "x")]),
    "entry that is not an assignment": _with(_UPDATE, assignments=(("essence", "x"),)),
    "create without assignments": _with(_CREATE, assignments=()),
    "update without assignments": _with(_UPDATE, assignments=()),
    "assignments on delete": _with(_DELETE, assignments=_assign(("essence", "x"))),
    "assignments on invalidate": _with(_INVALIDATE, assignments=_assign(("essence", "x"))),
    # Paths.
    "empty path": _with(_UPDATE, assignments=_assign(((), "x"))),
    "path that is a list": _with(_UPDATE, assignments=_assign((["essence"], "x"))),  # type: ignore[arg-type]
    "segment that is empty": _with(_UPDATE, assignments=_assign((("",), "x"))),
    "segment that is not an identifier": _with(_UPDATE, assignments=_assign((("a b",), "x"))),
    "segment that is not a string": _with(_UPDATE, assignments=_assign(((5,), "x"))),
    "dotted path outside metadata": _with(_UPDATE, assignments=_assign((("essence", "x"), 1))),
    "path nested past the cap": _with(
        _UPDATE, assignments=_assign((("metadata", *(["k"] * 65)), 1))
    ),
    "repeated path": _with(_UPDATE, assignments=_assign(("essence", "a"), ("essence", "b"))),
    "metadata with a metadata path": _with(
        _UPDATE, assignments=_assign(("metadata", {}), (("metadata", "x"), 1))
    ),
    "ancestor then descendant": _with(
        _UPDATE, assignments=_assign((("metadata", "a"), 1), (("metadata", "a", "b"), 2))
    ),
    "descendant then ancestor": _with(
        _UPDATE, assignments=_assign((("metadata", "a", "b"), 2), (("metadata", "a"), 1))
    ),
    # Values.
    "value that is a set": _with(_UPDATE, assignments=_assign(("metadata", {1, 2}))),
    "value that is a tuple": _with(_UPDATE, assignments=_assign(("metadata", (1, 2)))),
    "value that is bytes": _with(_UPDATE, assignments=_assign(("essence", b"x"))),
    "value that is an object": _with(_UPDATE, assignments=_assign(("essence", object()))),
    "dict with a non-string key": _with(_UPDATE, assignments=_assign(("metadata", {1: "x"}))),
    "nested dict with a non-string key": _with(
        _UPDATE, assignments=_assign(("metadata", {"a": [{2: "x"}]}))
    ),
    "value that is not finite": _with(_UPDATE, assignments=_assign(("priority", float("nan")))),
    "value that is infinite in a list": _with(
        _UPDATE, assignments=_assign(("metadata", {"a": [float("inf")]}))
    ),
    "value nested past the cap": _with(
        _UPDATE, assignments=_assign(("consolidated_from", _deep_list(65)))
    ),
    "value that contains itself": _with(
        _UPDATE, assignments=_assign(("consolidated_from", _self_containing()))
    ),
    # Revision and instant.
    "revision that is an integer": _with(_UPDATE, expected_revision=123),
    "revision on delete that is a list": _with(_DELETE, expected_revision=["x"]),
    "revision on create": _with(_CREATE, expected_revision="rv1.x"),
    "invalidate without an instant": _with(_INVALIDATE, valid_until=None),
    "invalidate with a text that is not a time": _with(_INVALIDATE, valid_until="not a time"),
    "invalidate with an instant that is not a string": _with(_INVALIDATE, valid_until=123),
    "instant on update": _with(_UPDATE, valid_until=FUTURE),
    "instant on delete": _with(_DELETE, valid_until=FUTURE),
    "instant on create": _with(_CREATE, valid_until=FUTURE),
    # Fields a read plan uses.
    "explain": _with(_UPDATE, explain=True),
    "where": _with(_DELETE, where=object()),
    "conditions": _with(_DELETE, conditions=[object()]),
    "temporal predicates": _with(
        _DELETE,
        temporal_predicates=[TemporalPredicate(kind=TemporalPredicateKind.VALID_NOW)],
    ),
    "order by": _with(_DELETE, order_by=(("essence", "ASC"),)),
    "limit": _with(_DELETE, limit=1),
    "offset": _with(_DELETE, offset=1),
    "raw sql": _with(_DELETE, raw_sql="SELECT 1"),
    "select params": _with(_DELETE, select_params=(1,)),
    "extension name": _with(_DELETE, extension_name="PING"),
    "extension args": _with(_DELETE, extension_args=["x"]),
    # Field names the dispatcher cannot hand on.
    "create that assigns its own id": _with(
        _CREATE, assignments=(*_CREATE.assignments, MindQLAssignment(("thought_id",), "other"))
    ),
    "update that assigns the id": _with(_UPDATE, assignments=_assign(("thought_id", "other"))),
    "update that assigns the revision": _with(
        _UPDATE, assignments=_assign(("expected_revision", "x"))
    ),
    "update action with a field it lacks": _with(
        _valid("UPDATE", "action"), assignments=_assign(("intent", "x"))
    ),
}


@pytest.fixture
async def spied() -> AsyncIterator[
    tuple[
        aiosqlite.Connection,
        SqliteEngravaCore,
        dict[str, list[tuple[tuple[object, ...], dict[str, object]]]],
    ]
]:
    """A seeded store whose ten domain methods are spied on."""
    conn, store, _ = await seeded_store()
    calls = {name: spy_on(store, name) for name in _TEN_METHODS}
    yield conn, store, calls
    await conn.close()


async def _state(conn: aiosqlite.Connection) -> object:
    return [
        await table_rows(conn, "thought"),
        await table_rows(conn, "edge"),
        await table_rows(conn, "action"),
        await journal_types(conn),
    ]


class TestAMalformedPlanIsRefusedBeforeAnyCall:
    """Each rule of the re-check, broken by a hand-built plan."""

    @pytest.mark.parametrize("name", list(_BAD_PLANS))
    async def test_it_raises_and_no_domain_method_is_called(
        self,
        spied: tuple[
            aiosqlite.Connection,
            SqliteEngravaCore,
            dict[str, list[tuple[tuple[object, ...], dict[str, object]]]],
        ],
        name: str,
    ) -> None:
        """A ``MindQLParseError``, no call to any of the ten methods, and no state change."""
        conn, store, calls = spied
        before = await _state(conn)

        with pytest.raises(MindQLParseError):
            await store.execute_mindql(_BAD_PLANS[name])

        assert {method: recorded for method, recorded in calls.items() if recorded} == {}, name
        assert await _state(conn) == before, name

    async def test_the_table_has_a_case_for_every_failure_mode_it_lists(self) -> None:
        """A guard on the table above: each listed failure mode appears in it."""
        required = {
            "delete action",
            "empty id",
            "id that is not a string",
            "assignments as a list",
            "entry that is not an assignment",
            "empty path",
            "dotted path outside metadata",
            "repeated path",
            "metadata with a metadata path",
            "ancestor then descendant",
            "descendant then ancestor",
            "value that is a set",
            "dict with a non-string key",
            "revision that is an integer",
            "assignments on delete",
            "invalidate without an instant",
            "revision on create",
            "where",
            "explain",
        }
        assert required <= set(_BAD_PLANS)

    async def test_a_message_names_the_problem_and_not_the_stored_data(
        self,
        spied: tuple[
            aiosqlite.Connection,
            SqliteEngravaCore,
            dict[str, list[tuple[tuple[object, ...], dict[str, object]]]],
        ],
    ) -> None:
        """The text says what was wrong, so a caller can fix the plan."""
        _, store, _ = spied

        with pytest.raises(MindQLParseError, match="assigned twice"):
            await store.execute_mindql(_BAD_PLANS["repeated path"])
        with pytest.raises(MindQLParseError, match="non-empty string"):
            await store.execute_mindql(_BAD_PLANS["empty id"])
        with pytest.raises(MindQLParseError, match="only allowed under metadata"):
            await store.execute_mindql(_BAD_PLANS["dotted path outside metadata"])


class TestAWellFormedHandBuiltPlanRuns:
    """The control: the plans the table above breaks run when left whole."""

    @pytest.mark.parametrize(("verb", "entity"), _TEN_PAIRS)
    async def test_each_pair_calls_exactly_its_domain_method(
        self,
        spied: tuple[
            aiosqlite.Connection,
            SqliteEngravaCore,
            dict[str, list[tuple[tuple[object, ...], dict[str, object]]]],
        ],
        verb: str,
        entity: str,
    ) -> None:
        """One call to ``<verb>_<entity>``, and none to the creates, deletes or other entities."""
        _, store, calls = spied

        result = await store.execute_mindql(_valid(verb, entity))

        called = {method: len(recorded) for method, recorded in calls.items() if recorded}
        assert called[f"{verb.lower()}_{entity}"] == 1
        # ``invalidate_*`` writes through ``update_*``; no other method is called.
        others = set(called) - {f"{verb.lower()}_{entity}", f"update_{entity}"}
        assert others == set()
        assert result.rows[0]["command"] == verb

    async def test_a_plan_with_a_text_command_runs_as_the_enum_does(
        self,
        spied: tuple[
            aiosqlite.Connection,
            SqliteEngravaCore,
            dict[str, list[tuple[tuple[object, ...], dict[str, object]]]],
        ],
    ) -> None:
        """A plan whose ``command`` is the plain text of the verb is dispatched too."""
        _, store, calls = spied

        await store.execute_mindql(_with(_DELETE, command="DELETE"))

        assert len(calls["delete_thought"]) == 1

    def test_shared_substructure_is_checked_once_and_accepted(self) -> None:
        """A value that reuses one list 2**40 times over is valid and checked without a blow-up."""
        shared: object = []
        for _ in range(40):
            shared = [shared, shared]
        plan = _with(_UPDATE, assignments=_assign(("consolidated_from", shared)))

        checked = validate_mutation_plan(plan)

        assert checked.fields["consolidated_from"] is shared
