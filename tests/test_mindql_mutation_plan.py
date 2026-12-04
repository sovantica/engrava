"""The MindQL plan object carries a mutation as well as a read.

``MindQLQuery`` is a public top-level export, so a caller can build one without ``parse()``.
The four mutation verbs and the four fields that describe them have defaults: a read
construction needs none of them, and a hand-built mutation is a complete plan.
"""

from __future__ import annotations

import dataclasses

import pytest

import engrava
from engrava.mindql import parser as parser_module
from engrava.mindql.parser import MindQLAssignment, MindQLCommand, MindQLQuery

_MUTATION_VERBS = ("CREATE", "UPDATE", "DELETE", "INVALIDATE")


class TestCommandMembers:
    """The enum holds the four read commands and the four mutation verbs."""

    def test_the_first_four_members_are_the_read_commands(self) -> None:
        assert [m.value for m in MindQLCommand][:4] == ["FIND", "COUNT", "SELECT", "EXTENSION"]

    @pytest.mark.parametrize("verb", _MUTATION_VERBS)
    def test_mutation_member(self, verb: str) -> None:
        member = MindQLCommand(verb)
        assert member.name == verb
        assert member == verb

    def test_exactly_eight_members(self) -> None:
        assert len(MindQLCommand) == 8


class TestQueryDefaults:
    """The mutation fields default, so a read construction needs none of them."""

    def test_the_mutation_fields_default_to_empty(self) -> None:
        query = MindQLQuery(command=MindQLCommand.FIND)
        assert query.entity_id is None
        assert query.assignments == ()
        assert query.valid_until is None
        assert query.expected_revision is None

    def test_the_read_fields_come_first_and_only_command_is_required(self) -> None:
        fields = {f.name: f for f in dataclasses.fields(MindQLQuery)}
        assert list(fields)[:12] == [
            "command",
            "table",
            "conditions",
            "temporal_predicates",
            "where",
            "order_by",
            "limit",
            "offset",
            "explain",
            "raw_sql",
            "select_params",
            "extension_name",
        ]
        # ``command`` is the one field without a default.
        required = [
            name
            for name, f in fields.items()
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        ]
        assert required == ["command"]

    def test_the_mutation_fields_come_last(self) -> None:
        names = [f.name for f in dataclasses.fields(MindQLQuery)]
        assert names[-5:] == [
            "extension_args",
            "entity_id",
            "assignments",
            "valid_until",
            "expected_revision",
        ]

    def test_a_hand_built_mutation_is_a_complete_plan(self) -> None:
        assignment = MindQLAssignment(path=("metadata", "a"), value={"b": [1, None]})
        query = MindQLQuery(
            command=MindQLCommand.UPDATE,
            table="thought",
            entity_id="t1",
            assignments=(assignment,),
            expected_revision="r1",
        )
        assert query.assignments[0].path == ("metadata", "a")
        assert query.assignments[0].value == {"b": [1, None]}
        assert query.entity_id == "t1"
        assert query.expected_revision == "r1"
        assert query.valid_until is None
        assert query.explain is False


class TestAssignment:
    """``MindQLAssignment`` is a frozen path and value pair."""

    def test_fields(self) -> None:
        assert [f.name for f in dataclasses.fields(MindQLAssignment)] == ["path", "value"]

    def test_frozen(self) -> None:
        assignment = MindQLAssignment(path=("essence",), value="x")
        with pytest.raises(dataclasses.FrozenInstanceError):
            assignment.value = "y"  # type: ignore[misc]

    def test_equality_is_by_path_and_value(self) -> None:
        assert MindQLAssignment(("a",), 1) == MindQLAssignment(("a",), 1)
        assert MindQLAssignment(("a",), 1) != MindQLAssignment(("a",), 2)
        assert MindQLAssignment(("a",), 1) != MindQLAssignment(("b",), 1)

    def test_value_alias_is_importable(self) -> None:
        assert hasattr(parser_module, "MindQLValue")


class TestTopLevelExport:
    """The assignment is exported beside the query."""

    def test_importable_from_the_package_root_and_identical(self) -> None:
        assert engrava.MindQLAssignment is MindQLAssignment

    def test_listed_in_all(self) -> None:
        assert "MindQLAssignment" in engrava.__all__
        assert "MindQLQuery" in engrava.__all__
