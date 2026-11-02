"""MindQL parses the ten identity-addressed mutations into one plan.

The ten pairs are CREATE, UPDATE, DELETE and INVALIDATE for a thought and an edge, plus
CREATE and UPDATE for an action. Each form parses to an exact plan, and every malformed form
is a ``MindQLParseError`` that names the problem. The executor refusal lives in
``test_mindql_mutation_refused.py``.
"""

# ruff: noqa: S608 -- the strings below are MindQL text built as parser input, not SQL
from __future__ import annotations

import contextlib
import itertools
import json
import random

import pytest

from engrava.mindql.parser import (
    MindQLAssignment,
    MindQLCommand,
    MindQLParseError,
    MindQLQuery,
    parse,
)

_ENTITIES = ("thought", "edge", "action")
_PAIRS = [
    (verb, entity)
    for verb in ("CREATE", "UPDATE", "DELETE", "INVALIDATE")
    for entity in _ENTITIES
    if not (verb in ("DELETE", "INVALIDATE") and entity == "action")
]


def _assign(path: str, value: object) -> MindQLAssignment:
    """Build an assignment from a dotted path."""
    return MindQLAssignment(path=tuple(path.split(".")), value=value)  # type: ignore[arg-type]


def _typed(query: MindQLQuery) -> list[tuple[tuple[str, ...], type, object]]:
    """Return each assignment with the exact type of its value, so ``True`` is not ``1``."""
    return [(a.path, type(a.value), a.value) for a in query.assignments]


def _refused(text: str, fragment: str) -> None:
    """Assert that ``text`` is a parse error whose message contains ``fragment``."""
    with pytest.raises(MindQLParseError) as caught:
        parse(text)
    assert fragment in str(caught.value), str(caught.value)


class TestTheTenForms:
    """Each pair parses to the exact plan."""

    def test_create_thought(self) -> None:
        query = parse("CREATE THOUGHT 't1' SET essence = 'plain', priority = P1")
        assert query == MindQLQuery(
            command=MindQLCommand.CREATE,
            table="thought",
            entity_id="t1",
            assignments=(_assign("essence", "plain"), _assign("priority", "P1")),
        )

    def test_update_thought_with_revision(self) -> None:
        query = parse("UPDATE THOUGHT 't1' SET essence = 'new' EXPECT REVISION 'rev-1'")
        assert query == MindQLQuery(
            command=MindQLCommand.UPDATE,
            table="thought",
            entity_id="t1",
            assignments=(_assign("essence", "new"),),
            expected_revision="rev-1",
        )

    def test_update_without_revision(self) -> None:
        query = parse("UPDATE THOUGHT 't1' SET essence = 'new'")
        assert query.expected_revision is None

    def test_delete_thought(self) -> None:
        assert parse("DELETE THOUGHT 't1'") == MindQLQuery(
            command=MindQLCommand.DELETE,
            table="thought",
            entity_id="t1",
        )

    def test_delete_thought_with_revision(self) -> None:
        assert parse("DELETE THOUGHT 't1' EXPECT REVISION 'r'") == MindQLQuery(
            command=MindQLCommand.DELETE,
            table="thought",
            entity_id="t1",
            expected_revision="r",
        )

    def test_invalidate_thought(self) -> None:
        assert parse("INVALIDATE THOUGHT 't1' AT '2026-03-01T10:00:00+00:00'") == MindQLQuery(
            command=MindQLCommand.INVALIDATE,
            table="thought",
            entity_id="t1",
            valid_until="2026-03-01T10:00:00+00:00",
        )

    def test_invalidate_thought_with_revision(self) -> None:
        query = parse("INVALIDATE THOUGHT 't1' AT '2026-03-01T10:00:00+00:00' EXPECT REVISION 'r'")
        assert query.valid_until == "2026-03-01T10:00:00+00:00"
        assert query.expected_revision == "r"
        assert query.assignments == ()

    def test_create_edge(self) -> None:
        query = parse(
            "CREATE EDGE 'e1' SET from_thought_id = 'a', to_thought_id = 'b', weight = 0.5"
        )
        assert query == MindQLQuery(
            command=MindQLCommand.CREATE,
            table="edge",
            entity_id="e1",
            assignments=(
                _assign("from_thought_id", "a"),
                _assign("to_thought_id", "b"),
                _assign("weight", 0.5),
            ),
        )

    def test_update_edge(self) -> None:
        query = parse("UPDATE EDGE 'e1' SET weight = 2 EXPECT REVISION 'r'")
        assert query == MindQLQuery(
            command=MindQLCommand.UPDATE,
            table="edge",
            entity_id="e1",
            assignments=(_assign("weight", 2),),
            expected_revision="r",
        )

    def test_delete_edge(self) -> None:
        assert parse("DELETE EDGE 'e1'") == MindQLQuery(
            command=MindQLCommand.DELETE,
            table="edge",
            entity_id="e1",
        )

    def test_invalidate_edge(self) -> None:
        assert parse("INVALIDATE EDGE 'e1' AT '2026-03-01'") == MindQLQuery(
            command=MindQLCommand.INVALIDATE,
            table="edge",
            entity_id="e1",
            valid_until="2026-03-01T00:00:00+00:00",
        )

    def test_create_action(self) -> None:
        query = parse("CREATE ACTION 'a1' SET action_type = TOOL_CALL, status = PENDING")
        assert query == MindQLQuery(
            command=MindQLCommand.CREATE,
            table="action",
            entity_id="a1",
            assignments=(_assign("action_type", "TOOL_CALL"), _assign("status", "PENDING")),
        )

    def test_update_action(self) -> None:
        query = parse("UPDATE ACTION 'a1' SET status = 'DONE' EXPECT REVISION 'r'")
        assert query == MindQLQuery(
            command=MindQLCommand.UPDATE,
            table="action",
            entity_id="a1",
            assignments=(_assign("status", "DONE"),),
            expected_revision="r",
        )

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    def test_every_pair_parses_to_its_command_and_table(self, verb: str, entity: str) -> None:
        tail = {
            "CREATE": " SET a = 1",
            "UPDATE": " SET a = 1",
            "DELETE": "",
            "INVALIDATE": " AT '2026-01-01'",
        }[verb]
        query = parse(f"{verb} {entity} 'x'{tail}")
        assert query.command is MindQLCommand(verb)
        assert query.table == entity
        assert query.entity_id == "x"
        assert query.explain is False

    def test_ten_pairs(self) -> None:
        assert len(_PAIRS) == 10


class TestCaseAndPlurals:
    """Keywords and entity names are case-insensitive; entity names may be plural."""

    @pytest.mark.parametrize(
        "text",
        [
            "CREATE THOUGHT 'x' SET a = 1",
            "create thought 'x' set a = 1",
            "Create Thought 'x' Set a = 1",
            "cReAtE tHoUgHt 'x' sEt a = 1",
        ],
    )
    def test_mixed_case_is_one_plan(self, text: str) -> None:
        assert parse(text) == parse("CREATE THOUGHT 'x' SET a = 1")

    @pytest.mark.parametrize(
        ("word", "table"),
        [
            ("thought", "thought"),
            ("THOUGHTS", "thought"),
            ("Edge", "edge"),
            ("edges", "edge"),
            ("action", "action"),
            ("ACTIONS", "action"),
        ],
    )
    def test_plural_and_singular_entity_names(self, word: str, table: str) -> None:
        assert parse(f"UPDATE {word} 'x' SET a = 1").table == table

    def test_clause_keywords_in_any_case(self) -> None:
        query = parse("update thought 'x' set a = 1 expect revision 'r'")
        assert query.expected_revision == "r"
        query = parse("invalidate edge 'x' at '2026-01-01' expect revision 'r'")
        assert query.valid_until == "2026-01-01T00:00:00+00:00"

    def test_field_names_are_case_sensitive(self) -> None:
        query = parse("UPDATE thought 'x' SET Essence = 1, essence = 2")
        assert [a.path for a in query.assignments] == [("Essence",), ("essence",)]

    def test_whitespace_between_tokens_is_free(self) -> None:
        text = "  UPDATE\tTHOUGHT\n'x'  SET  a=1 ,\n b  =  2   EXPECT   REVISION  'r'  "
        query = parse(text)
        assert [(a.path, a.value) for a in query.assignments] == [(("a",), 1), (("b",), 2)]
        assert query.expected_revision == "r"


class TestQuotedValues:
    """A quoted value keeps its whitespace verbatim, and a doubled quote is one quote."""

    def test_two_inner_spaces_and_a_doubled_quote(self) -> None:
        query = parse("CREATE THOUGHT 'x' SET essence = 'a  b''c   d'")
        assert query.assignments == (_assign("essence", "a  b'c   d"),)

    def test_tab_and_newline_inside_a_value_are_kept(self) -> None:
        query = parse("CREATE THOUGHT 'x' SET essence = 'a\tb\nc'")
        assert query.assignments == (_assign("essence", "a\tb\nc"),)

    def test_id_keeps_its_whitespace_and_doubled_quote(self) -> None:
        query = parse("DELETE THOUGHT 'it''s  here'")
        assert query.entity_id == "it's  here"

    def test_revision_keeps_its_whitespace_and_doubled_quote(self) -> None:
        query = parse("DELETE THOUGHT 'x' EXPECT REVISION 'r  1''z'")
        assert query.expected_revision == "r  1'z"

    def test_value_with_comma_equals_and_keywords_inside(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET essence = 'a, b = c EXPECT REVISION d'")
        assert query.assignments == (_assign("essence", "a, b = c EXPECT REVISION d"),)
        assert query.expected_revision is None

    def test_empty_quoted_value_is_an_empty_string(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET essence = ''")
        assert _typed(query) == [(("essence",), str, "")]

    def test_value_that_is_only_a_doubled_quote(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET essence = ''''")
        assert query.assignments == (_assign("essence", "'"),)

    def test_non_ascii_value(self) -> None:
        text = "za\u017c\u00f3\u0142\u0107 g\u0119\u015bl\u0105"
        query = parse(f"UPDATE THOUGHT 'x' SET essence = '{text}'")
        assert query.assignments == (_assign("essence", text),)


class TestValueKinds:
    """Every value kind of the grammar, with its exact type."""

    def test_every_kind_in_one_set(self) -> None:
        query = parse(
            "CREATE THOUGHT 'x' SET s = 'text', i = 42, n = -7, f = 1.5, e = 1e3, t = TRUE, "
            "u = false, z = NULL, w = OBSERVATION, q = 'TRUE', r = 'NULL', k = '42'"
        )
        assert _typed(query) == [
            (("s",), str, "text"),
            (("i",), int, 42),
            (("n",), int, -7),
            (("f",), float, 1.5),
            (("e",), float, 1000.0),
            (("t",), bool, True),
            (("u",), bool, False),
            (("z",), type(None), None),
            (("w",), str, "OBSERVATION"),
            (("q",), str, "TRUE"),
            (("r",), str, "NULL"),
            (("k",), str, "42"),
        ]

    @pytest.mark.parametrize("word", ["TRUE", "true", "True", "tRuE"])
    def test_bare_true_is_a_bool_in_any_case(self, word: str) -> None:
        assert parse(f"UPDATE THOUGHT 'x' SET a = {word}").assignments[0].value is True

    @pytest.mark.parametrize("word", ["FALSE", "false", "False"])
    def test_bare_false_is_a_bool_in_any_case(self, word: str) -> None:
        assert parse(f"UPDATE THOUGHT 'x' SET a = {word}").assignments[0].value is False

    @pytest.mark.parametrize("word", ["NULL", "null", "Null"])
    def test_bare_null_is_none_in_any_case(self, word: str) -> None:
        assert parse(f"UPDATE THOUGHT 'x' SET a = {word}").assignments[0].value is None

    @pytest.mark.parametrize("word", ["TRUE", "FALSE", "NULL", "true", "null"])
    def test_quoted_constant_is_a_string(self, word: str) -> None:
        value = parse(f"UPDATE THOUGHT 'x' SET a = '{word}'").assignments[0].value
        assert value == word
        assert type(value) is str

    @pytest.mark.parametrize(
        "word",
        [
            "5",
            "-5",
            "+5",
            "0",
            "007",
            "1.5",
            "-0.25",
            "1e3",
            "1E-2",
            "2.",
            ".5",
            "0x10",
            "abc",
            "a-b",
        ],
    )
    def test_bare_word_is_coerced_as_a_where_value_is(self, word: str) -> None:
        from engrava.mindql.parser import _coerce_value

        value = parse(f"UPDATE THOUGHT 'x' SET a = {word}").assignments[0].value
        expected = _coerce_value(word)
        assert value == expected
        assert type(value) is type(expected)

    def test_bare_json_word_is_a_string_when_no_quote_follows(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET a = JSON, b = json")
        assert query.assignments == (_assign("a", "JSON"), _assign("b", "json"))

    @pytest.mark.parametrize(
        "word", ["nan", "NaN", "inf", "-inf", "Infinity", "-infinity", "1e999"]
    )
    def test_bare_word_that_reads_as_a_non_finite_number_is_refused(self, word: str) -> None:
        _refused(f"UPDATE THOUGHT 'x' SET a = {word}", "not a finite number")

    @pytest.mark.parametrize("word", ["nan", "inf", "1e999"])
    def test_quoted_non_finite_word_is_text(self, word: str) -> None:
        assert parse(f"UPDATE THOUGHT 'x' SET a = '{word}'").assignments == (_assign("a", word),)

    def test_bare_integer_past_the_digit_limit_is_refused(self) -> None:
        _refused(f"UPDATE THOUGHT 'x' SET a = {'9' * 5000}", "not a finite number")

    def test_no_space_around_equals_or_comma(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET a=1,b='two',c=TRUE")
        assert [(a.path, a.value) for a in query.assignments] == [
            (("a",), 1),
            (("b",), "two"),
            (("c",), True),
        ]

    def test_order_of_assignments_is_source_order(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET z = 1, a = 2, m = 3")
        assert [a.path for a in query.assignments] == [("z",), ("a",), ("m",)]

    def test_any_identifier_is_accepted_as_a_field(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET not_a_real_field = 1, _x9 = 2")
        assert [a.path for a in query.assignments] == [("not_a_real_field",), ("_x9",)]

    def test_a_field_named_like_a_clause_keyword_is_a_field(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET at = 1, expect = 2, set = 3")
        assert [a.path for a in query.assignments] == [("at",), ("expect",), ("set",)]


class TestPaths:
    """A dotted path builds nested keys, and only under ``metadata``."""

    def test_nested_metadata_path(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET metadata.a.b = 1")
        assert query.assignments == (MindQLAssignment(path=("metadata", "a", "b"), value=1),)

    def test_sibling_metadata_paths(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET metadata.a = 1, metadata.b.c = 2, metadata.b.d = 3")
        assert [a.path for a in query.assignments] == [
            ("metadata", "a"),
            ("metadata", "b", "c"),
            ("metadata", "b", "d"),
        ]

    def test_whole_metadata_mapping_is_one_path(self) -> None:
        query = parse("UPDATE THOUGHT 'x' SET metadata = JSON '{\"a\": 1}'")
        assert query.assignments == (MindQLAssignment(path=("metadata",), value={"a": 1}),)

    def test_metadata_path_beside_ordinary_fields(self) -> None:
        query = parse("UPDATE EDGE 'x' SET weight = 1, metadata.k = 'v'")
        assert [a.path for a in query.assignments] == [("weight",), ("metadata", "k")]


class TestPathDepthCap:
    """A dotted path nests at most as deep as a ``JSON`` value: 64 segments after ``metadata``."""

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    def test_64_segments_after_metadata_parse(self, verb: str) -> None:
        path = "metadata" + ".a" * 64
        query = parse(f"{verb} thought 'x' SET {path} = 1")
        assert query.assignments == (MindQLAssignment(path=("metadata", *["a"] * 64), value=1),)

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    def test_65_segments_after_metadata_are_refused(self, verb: str) -> None:
        path = "metadata" + ".a" * 65
        _refused(f"{verb} thought 'x' SET {path} = 1", "nests deeper than 64 levels")

    def test_the_message_names_the_assignment(self) -> None:
        path = "metadata.first" + ".a" * 70
        with pytest.raises(MindQLParseError) as caught:
            parse(f"UPDATE thought 'x' SET weight = 1, {path} = 1")
        message = str(caught.value)
        assert "metadata.first.a" in message
        assert len(message) < 200

    def test_a_100000_segment_path_is_refused(self) -> None:
        path = "metadata" + ".a" * 100_000
        _refused(f"UPDATE thought 'x' SET {path} = 1", "nests deeper than 64 levels")

    def test_several_paths_at_the_cap_parse(self) -> None:
        first = "metadata" + ".a" * 64
        second = "metadata" + ".b" * 64
        query = parse(f"UPDATE thought 'x' SET {first} = 1, {second} = 2")
        assert [len(a.path) for a in query.assignments] == [65, 65]

    def test_a_path_past_the_cap_is_refused_beside_valid_ones(self) -> None:
        path = "metadata" + ".c" * 65
        _refused(f"UPDATE thought 'x' SET weight = 1, metadata.a = 2, {path} = 3", "64 levels")

    def test_the_cap_is_the_json_nesting_cap(self) -> None:
        from engrava.mindql import parser

        assert parser._MAX_NESTING_DEPTH == 64
        deep_json = "[" * 64 + "]" * 64
        assert parse(f"UPDATE thought 'x' SET a = JSON '{deep_json}'").assignments
        deep_path = "metadata" + ".a" * 64
        assert parse(f"UPDATE thought 'x' SET {deep_path} = 1").assignments


class TestStructuredValues:
    """``JSON '<text>'`` expresses mappings and lists, so every record field is writable."""

    def test_empty_metadata_mapping(self) -> None:
        query = parse("CREATE THOUGHT 'x' SET metadata = JSON '{}'")
        assert _typed(query) == [(("metadata",), dict, {})]

    def test_nested_empty_mapping(self) -> None:
        query = parse("CREATE THOUGHT 'x' SET metadata = JSON '{\"a\": {\"b\": {}}}'")
        assert query.assignments[0].value == {"a": {"b": {}}}

    def test_keys_with_a_space_and_a_dot(self) -> None:
        query = parse(
            """CREATE THOUGHT 'x' SET metadata = JSON '{"scope": "a b", "k.v": {}, "x y": 1}'"""
        )
        assert query.assignments[0].value == {"scope": "a b", "k.v": {}, "x y": 1}

    def test_provenance_null_and_object(self) -> None:
        query = parse("""CREATE THOUGHT 'x' SET provenance = NULL""")
        assert _typed(query) == [(("provenance",), type(None), None)]
        query = parse("""CREATE THOUGHT 'x' SET provenance = JSON '{"source": "s", "n": 2}'""")
        assert query.assignments[0].value == {"source": "s", "n": 2}

    def test_consolidated_from_null_and_array(self) -> None:
        query = parse("CREATE THOUGHT 'x' SET consolidated_from = NULL")
        assert _typed(query) == [(("consolidated_from",), type(None), None)]
        query = parse("""CREATE THOUGHT 'x' SET consolidated_from = JSON '["t1", "t2"]'""")
        assert _typed(query) == [(("consolidated_from",), list, ["t1", "t2"])]

    def test_empty_array(self) -> None:
        assert parse("CREATE THOUGHT 'x' SET a = JSON '[]'").assignments[0].value == []

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("true", True),
            ("false", False),
            ("null", None),
            ("7", 7),
            ("-7", -7),
            ("1.5", 1.5),
            ("1e3", 1000.0),
            ('"a b"', "a b"),
            ('""', ""),
        ],
    )
    def test_json_scalars(self, text: str, expected: object) -> None:
        value = parse(f"CREATE THOUGHT 'x' SET a = JSON '{text}'").assignments[0].value
        assert value == expected
        assert type(value) is type(expected)

    def test_json_string_that_looks_like_a_constant_stays_a_string(self) -> None:
        value = parse("""CREATE THOUGHT 'x' SET a = JSON '"TRUE"'""").assignments[0].value
        assert value == "TRUE"
        assert type(value) is str

    def test_a_doubled_quote_inside_the_json_text(self) -> None:
        query = parse("""CREATE THOUGHT 'x' SET metadata = JSON '{"k": "it''s"}'""")
        assert query.assignments[0].value == {"k": "it's"}

    def test_json_in_any_case_and_with_free_spacing(self) -> None:
        query = parse("""CREATE THOUGHT 'x' SET a = json   '[1]' , b = Json '{}' """)
        assert [a.value for a in query.assignments] == [[1], {}]

    def test_json_with_brackets_inside_a_string_is_not_nesting(self) -> None:
        text = "[" * 200
        query = parse(f"""CREATE THOUGHT 'x' SET a = JSON '{json.dumps({"k": text})}'""")
        assert query.assignments[0].value == {"k": text}

    def test_json_string_with_escapes_and_brackets(self) -> None:
        value = {"k": 'a"' + "[" * 100 + "\\", "j": "}" * 100}
        query = parse(f"CREATE THOUGHT 'x' SET a = JSON '{json.dumps(value)}'")
        assert query.assignments[0].value == value

    def test_a_string_ending_in_an_escaped_backslash_closes(self) -> None:
        # The string `\\` ends at its closing quote, so the 65 levels after it still count.
        text = '["\\\\",' + "[" * 64 + "]" * 64 + "]"
        assert json.loads(text)[0] == "\\"
        _refused(f"CREATE THOUGHT 'x' SET a = JSON '{text}'", "nested deeper than 64 levels")

    def test_64_levels_parse(self) -> None:
        text = "[" * 64 + "]" * 64
        value = parse(f"CREATE THOUGHT 'x' SET a = JSON '{text}'").assignments[0].value
        depth = 0
        while isinstance(value, list) and value:
            value = value[0]
            depth += 1
        assert depth == 63
        assert value == []

    def test_64_levels_of_objects_parse(self) -> None:
        text = '{"a":' * 64 + "1" + "}" * 64
        value = parse(f"CREATE THOUGHT 'x' SET a = JSON '{text}'").assignments[0].value
        assert isinstance(value, dict)
        assert json.loads(text) == value

    def test_large_valid_json_parses(self) -> None:
        payload = {"items": [{"i": i, "s": "v" * 20} for i in range(2000)]}
        query = parse(f"CREATE THOUGHT 'x' SET metadata = JSON '{json.dumps(payload)}'")
        assert query.assignments[0].value == payload

    def test_a_big_but_allowed_integer_parses(self) -> None:
        digits = "9" * 400
        query = parse(f"CREATE THOUGHT 'x' SET a = JSON '{digits}'")
        assert query.assignments[0].value == int(digits)

    def test_json_value_beside_other_assignments_and_clauses(self) -> None:
        query = parse(
            """UPDATE THOUGHT 'x' SET a = 1, m = JSON '{"k": [1, 2]}', b = 'z' """
            "EXPECT REVISION 'r'"
        )
        assert [a.path for a in query.assignments] == [("a",), ("m",), ("b",)]
        assert query.assignments[1].value == {"k": [1, 2]}
        assert query.expected_revision == "r"


_TAILS = {
    "CREATE": " SET a = 1",
    "UPDATE": " SET a = 1",
    "DELETE": "",
    "INVALIDATE": " AT '2026-01-01'",
}


class TestRefusedPairs:
    """The pairs outside the ten, and what is not an entity."""

    @pytest.mark.parametrize("word", ["ACTION", "action", "ACTIONS"])
    def test_delete_action(self, word: str) -> None:
        _refused(f"DELETE {word} 'a'", "DELETE ACTION is not supported")

    @pytest.mark.parametrize("word", ["ACTION", "action", "ACTIONS"])
    def test_invalidate_action(self, word: str) -> None:
        _refused(f"INVALIDATE {word} 'a' AT '2026-01-01'", "INVALIDATE ACTION is not supported")

    def test_the_message_names_the_supported_pairs(self) -> None:
        with pytest.raises(MindQLParseError) as caught:
            parse("DELETE ACTION 'a'")
        message = str(caught.value)
        assert "CREATE, UPDATE, DELETE and INVALIDATE for THOUGHT and EDGE" in message
        assert "CREATE and UPDATE for ACTION" in message

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE", "DELETE", "INVALIDATE"])
    @pytest.mark.parametrize("word", ["embedding", "EMBEDDINGS"])
    def test_embedding_is_not_an_entity(self, verb: str, word: str) -> None:
        _refused(f"{verb} {word} 'x'{_TAILS[verb]}", "embedding cannot be a mutation target")

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE", "DELETE", "INVALIDATE"])
    def test_unknown_entity(self, verb: str) -> None:
        _refused(f"{verb} widget 'x'{_TAILS[verb]}", "Unknown entity: 'widget'")

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE", "DELETE", "INVALIDATE"])
    def test_missing_entity(self, verb: str) -> None:
        _refused(verb, f"{verb} requires an entity")


class TestRefusedIds:
    """The id is a quoted, non-empty string."""

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    def test_unquoted_id(self, verb: str, entity: str) -> None:
        _refused(f"{verb} {entity} abc{_TAILS[verb]}", "requires a quoted id")

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    def test_double_quoted_id(self, verb: str, entity: str) -> None:
        _refused(f'{verb} {entity} "abc"{_TAILS[verb]}', "requires a quoted id")

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    def test_empty_id(self, verb: str, entity: str) -> None:
        _refused(f"{verb} {entity} ''{_TAILS[verb]}", "id must not be empty")

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    def test_missing_id(self, verb: str, entity: str) -> None:
        _refused(f"{verb} {entity}", "requires a quoted id")

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    def test_unterminated_id(self, verb: str, entity: str) -> None:
        _refused(f"{verb} {entity} 'abc", "Unterminated quoted string")

    def test_text_glued_to_the_closing_quote_of_the_id(self) -> None:
        _refused(
            "DELETE THOUGHT 'abc'EXPECT REVISION 'r'", "Unexpected text after the quoted string"
        )

    def test_id_glued_to_the_entity(self) -> None:
        _refused("DELETE THOUGHT'abc'", "Unknown entity")


class TestRefusedSet:
    """The SET list: empty, repeated, overlapping, malformed."""

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    @pytest.mark.parametrize("entity", _ENTITIES)
    def test_empty_set(self, verb: str, entity: str) -> None:
        _refused(f"{verb} {entity} 'x' SET", "SET requires at least one assignment")

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    def test_set_followed_by_a_clause_is_empty(self, verb: str) -> None:
        tail = "EXPECT REVISION 'r'" if verb == "UPDATE" else "EXPECT"
        _refused(f"{verb} thought 'x' SET {tail}", "SET requires at least one assignment")

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    @pytest.mark.parametrize("entity", _ENTITIES)
    def test_missing_set(self, verb: str, entity: str) -> None:
        _refused(f"{verb} {entity} 'x'", f"{verb} requires SET")

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    @pytest.mark.parametrize("entity", _ENTITIES)
    def test_duplicate_path(self, verb: str, entity: str) -> None:
        _refused(f"{verb} {entity} 'x' SET a = 1, b = 2, a = 3", "Duplicate assignment to 'a'")

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    def test_duplicate_nested_path(self, verb: str) -> None:
        _refused(
            f"{verb} thought 'x' SET metadata.a.b = 1, metadata.a.b = 2",
            "Duplicate assignment to 'metadata.a.b'",
        )

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    def test_duplicate_whole_metadata(self, verb: str) -> None:
        _refused(f"{verb} thought 'x' SET metadata = NULL, metadata = NULL", "Duplicate assignment")

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    @pytest.mark.parametrize("entity", _ENTITIES)
    def test_metadata_with_a_metadata_path(self, verb: str, entity: str) -> None:
        _refused(
            f"{verb} {entity} 'x' SET metadata = JSON '{{}}', metadata.x = 1",
            "'metadata' and 'metadata.x' overlap",
        )

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    def test_metadata_path_then_whole_metadata(self, verb: str) -> None:
        _refused(
            f"{verb} thought 'x' SET metadata.x = 1, metadata = JSON '{{}}'",
            "'metadata' and 'metadata.x' overlap",
        )

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    def test_ancestor_then_descendant(self, verb: str) -> None:
        _refused(
            f"{verb} thought 'x' SET metadata.a = 1, metadata.a.b = 2",
            "'metadata.a' and 'metadata.a.b' overlap",
        )

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    def test_descendant_then_ancestor(self, verb: str) -> None:
        _refused(
            f"{verb} thought 'x' SET metadata.a.b = 2, metadata.a = 1",
            "'metadata.a' and 'metadata.a.b' overlap",
        )

    def test_overlap_is_found_across_other_assignments(self) -> None:
        _refused(
            "UPDATE thought 'x' SET metadata.a.b.c = 1, weight = 2, metadata.a.b = 3",
            "overlap",
        )

    def test_siblings_with_a_shared_prefix_are_fine(self) -> None:
        query = parse("UPDATE thought 'x' SET metadata.a = 1, metadata.ab = 2, metadata.a_b = 3")
        assert len(query.assignments) == 3

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    @pytest.mark.parametrize(
        "path", ["essence.x", "a.b.c", "Metadata.a", "metadataa.b", "weight.0"]
    )
    def test_dotted_path_outside_metadata(self, verb: str, path: str) -> None:
        _refused(f"{verb} thought 'x' SET {path} = 1", "only allowed under metadata")

    @pytest.mark.parametrize(
        "path", ["metadata.", "metadata..a", "metadata.a.", "metadata.1x", "metadata.a-b"]
    )
    def test_a_path_segment_that_is_not_an_identifier(self, path: str) -> None:
        with pytest.raises(MindQLParseError) as caught:
            parse(f"UPDATE thought 'x' SET {path} = 1")
        assert "JSON" in str(caught.value) or "Expected '='" in str(caught.value)

    def test_segment_error_points_at_the_json_form(self) -> None:
        _refused("UPDATE thought 'x' SET metadata.1x = 1", "write other keys with metadata = JSON")

    @pytest.mark.parametrize("path", ["'a'", "1", "-x", "=", ",", "(a)"])
    def test_a_path_that_is_not_a_field_name(self, path: str) -> None:
        _refused(f"UPDATE thought 'x' SET {path} = 1", "Expected a field name in SET")

    def test_missing_equals(self) -> None:
        _refused("UPDATE thought 'x' SET a 1", "Expected '=' after 'a'")

    def test_missing_value_at_the_end(self) -> None:
        _refused("UPDATE thought 'x' SET a =", "Assignment to 'a' has no value")

    def test_missing_value_before_a_comma(self) -> None:
        _refused("UPDATE thought 'x' SET a = , b = 1", "Assignment to 'a' has no value")

    def test_trailing_comma(self) -> None:
        _refused("UPDATE thought 'x' SET a = 1,", "Expected a field name in SET")

    def test_leading_comma(self) -> None:
        _refused("UPDATE thought 'x' SET , a = 1", "Expected a field name in SET")

    def test_missing_comma_between_assignments(self) -> None:
        _refused("UPDATE thought 'x' SET a = 1 b = 2", "Unexpected text after the UPDATE statement")

    def test_unterminated_value(self) -> None:
        _refused("UPDATE thought 'x' SET a = 'open", "Unterminated quoted string")

    def test_text_glued_to_a_bare_word_quote(self) -> None:
        _refused("UPDATE thought 'x' SET a = ab'cd'", "Unexpected quote after 'ab'")

    def test_text_glued_to_a_closing_quote(self) -> None:
        _refused("UPDATE thought 'x' SET a = 'ab'cd", "Unexpected text after the quoted string")

    def test_json_keyword_glued_to_its_quote(self) -> None:
        _refused("UPDATE thought 'x' SET a = JSON'[]'", "Unexpected quote after 'JSON'")


class TestRefusedClauses:
    """SET, AT and EXPECT REVISION only where the verb takes them, in the fixed order."""

    @pytest.mark.parametrize("entity", ["thought", "edge"])
    @pytest.mark.parametrize("verb", ["DELETE", "INVALIDATE"])
    def test_set_is_not_allowed(self, verb: str, entity: str) -> None:
        text = f"{verb} {entity} 'x'{_TAILS[verb]} SET a = 1"
        _refused(text, f"SET is not allowed on {verb}")
        _refused(f"{verb} {entity} 'x' SET a = 1{_TAILS[verb]}", f"SET is not allowed on {verb}")

    @pytest.mark.parametrize("entity", _ENTITIES)
    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE"])
    def test_at_is_not_allowed_on_create_and_update(self, verb: str, entity: str) -> None:
        _refused(f"{verb} {entity} 'x' SET a = 1 AT '2026-01-01'", f"AT is not allowed on {verb}")
        _refused(f"{verb} {entity} 'x' AT '2026-01-01' SET a = 1", f"AT is not allowed on {verb}")

    @pytest.mark.parametrize("entity", ["thought", "edge"])
    def test_at_is_not_allowed_on_delete(self, entity: str) -> None:
        _refused(f"DELETE {entity} 'x' AT '2026-01-01'", "AT is not allowed on DELETE")
        _refused(
            f"DELETE {entity} 'x' EXPECT REVISION 'r' AT '2026-01-01'",
            "AT is not allowed on DELETE",
        )

    @pytest.mark.parametrize("entity", _ENTITIES)
    def test_expect_revision_is_not_allowed_on_create(self, entity: str) -> None:
        _refused(
            f"CREATE {entity} 'x' SET a = 1 EXPECT REVISION 'r'",
            "EXPECT REVISION is not allowed on CREATE",
        )
        _refused(
            f"CREATE {entity} 'x' EXPECT REVISION 'r' SET a = 1",
            "EXPECT REVISION is not allowed on CREATE",
        )

    @pytest.mark.parametrize("entity", ["thought", "edge"])
    def test_invalidate_without_at(self, entity: str) -> None:
        _refused(f"INVALIDATE {entity} 'x'", "INVALIDATE requires AT")

    @pytest.mark.parametrize("entity", ["thought", "edge"])
    def test_invalidate_with_only_a_revision(self, entity: str) -> None:
        with pytest.raises(MindQLParseError):
            parse(f"INVALIDATE {entity} 'x' EXPECT REVISION 'r'")

    @pytest.mark.parametrize("entity", ["thought", "edge"])
    @pytest.mark.parametrize("stamp", ["nope", "2026-13-45", "yesterday", "", "  ", "2026-02-30"])
    def test_invalidate_with_a_non_iso_at(self, entity: str, stamp: str) -> None:
        _refused(f"INVALIDATE {entity} 'x' AT '{stamp}'", "AT requires a valid ISO-8601 timestamp")

    @pytest.mark.parametrize("stamp", ["2026-01-01", "2026-01-01T00:00:00Z"])
    def test_invalidate_with_an_unquoted_at(self, stamp: str) -> None:
        _refused(f"INVALIDATE thought 'x' AT {stamp}", "AT requires a quoted ISO-8601 timestamp")

    def test_invalidate_with_an_empty_at(self) -> None:
        _refused("INVALIDATE thought 'x' AT", "AT requires a quoted ISO-8601 timestamp")

    @pytest.mark.parametrize("verb", ["UPDATE", "DELETE", "INVALIDATE"])
    def test_unquoted_revision(self, verb: str) -> None:
        _refused(
            f"{verb} thought 'x'{_TAILS[verb]} EXPECT REVISION r1",
            "EXPECT REVISION requires a quoted revision token",
        )

    @pytest.mark.parametrize("verb", ["UPDATE", "DELETE", "INVALIDATE"])
    def test_expect_without_revision(self, verb: str) -> None:
        _refused(
            f"{verb} thought 'x'{_TAILS[verb]} EXPECT 'r1'", "EXPECT must be followed by REVISION"
        )

    @pytest.mark.parametrize("verb", ["UPDATE", "DELETE", "INVALIDATE"])
    def test_revision_without_a_token(self, verb: str) -> None:
        _refused(
            f"{verb} thought 'x'{_TAILS[verb]} EXPECT REVISION",
            "EXPECT REVISION requires a quoted revision token",
        )

    def test_at_value_is_canonical_utc(self) -> None:
        query = parse("INVALIDATE thought 'x' AT '2026-03-01T12:30:00+02:00'")
        assert query.valid_until == "2026-03-01T10:30:00+00:00"

    @pytest.mark.parametrize("verb", ["UPDATE", "DELETE", "INVALIDATE"])
    @pytest.mark.parametrize("entity", ["thought", "edge"])
    def test_a_repeated_revision_clause(self, verb: str, entity: str) -> None:
        _refused(
            f"{verb} {entity} 'x'{_TAILS[verb]} EXPECT REVISION 'a' EXPECT REVISION 'b'",
            "out of order or repeated",
        )

    def test_a_repeated_set_clause(self) -> None:
        _refused("UPDATE thought 'x' SET a = 1 SET b = 2", "SET is out of order or repeated")

    def test_a_repeated_at_clause(self) -> None:
        _refused(
            "INVALIDATE thought 'x' AT '2026-01-01' AT '2026-01-02'",
            "AT is out of order or repeated",
        )

    def test_update_with_the_revision_before_set(self) -> None:
        _refused(
            "UPDATE thought 'x' EXPECT REVISION 'r' SET a = 1",
            "EXPECT REVISION is out of order or repeated",
        )

    def test_invalidate_with_the_revision_before_at(self) -> None:
        _refused(
            "INVALIDATE thought 'x' EXPECT REVISION 'r' AT '2026-01-01'",
            "out of order or repeated",
        )

    def test_clauses_out_of_order_never_parse_into_a_plan(self) -> None:
        for text in (
            "UPDATE thought 'x' EXPECT REVISION 'r' SET a = 1",
            "INVALIDATE thought 'x' EXPECT REVISION 'r' AT '2026-01-01'",
            "UPDATE thought 'x' SET a = 1 EXPECT REVISION 'r' SET b = 2",
        ):
            with pytest.raises(MindQLParseError):
                parse(text)

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    def test_trailing_text_after_the_last_clause(self, verb: str, entity: str) -> None:
        _refused(f"{verb} {entity} 'x'{_TAILS[verb]} trailing", "Unexpected text after")
        _refused(
            f"{verb} {entity} 'x'{_TAILS[verb]} ; DROP TABLE thought",
            "Unexpected text after",
        )

    @pytest.mark.parametrize("verb", ["UPDATE", "DELETE", "INVALIDATE"])
    def test_trailing_text_after_the_revision(self, verb: str) -> None:
        _refused(
            f"{verb} thought 'x'{_TAILS[verb]} EXPECT REVISION 'r' WHERE a = 1",
            "Unexpected text after",
        )

    @pytest.mark.parametrize("entity", ["thought", "edge"])
    def test_a_trailing_semicolon_after_a_quoted_last_clause(self, entity: str) -> None:
        _refused(f"DELETE {entity} 'x';", "Unexpected text after the quoted string")
        _refused(f"INVALIDATE {entity} 'x' AT '2026-01-01';", "Unexpected text after the quoted")

    def test_a_where_clause_is_not_part_of_a_mutation(self) -> None:
        _refused("DELETE thought WHERE a = 1", "requires a quoted id")

    def test_an_unknown_word_where_a_clause_is_required(self) -> None:
        _refused("UPDATE thought 'x' FROM 'y'", "UPDATE requires SET, found 'FROM'")

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE", "DELETE", "INVALIDATE"])
    def test_explain_before_each_verb(self, verb: str) -> None:
        text = f"EXPLAIN {verb} thought 'x'{_TAILS[verb]}"
        _refused(text, "EXPLAIN is only supported for FIND, COUNT, and SELECT queries")
        _refused(text.lower(), "EXPLAIN is only supported for FIND, COUNT, and SELECT queries")

    def test_explain_before_a_malformed_mutation_names_explain(self) -> None:
        _refused("EXPLAIN CREATE", "EXPLAIN is only supported")


class TestRefusedJson:
    """The strict decoder: malformed text, non-finite numbers, oversized integers, deep nesting."""

    @pytest.mark.parametrize(
        "text", ["", "   ", "{", "[1,", "{a: 1}", '{"a": }', "nul", "1 2", "[1] x"]
    )
    def test_text_that_is_not_json(self, text: str) -> None:
        _refused(f"UPDATE thought 'x' SET a = JSON '{text}'", "'a' is not valid JSON")

    def test_the_message_says_where_the_text_stops_being_json(self) -> None:
        _refused("UPDATE thought 'x' SET a = JSON '[1,'", "Expecting value at position 3")

    def test_the_message_names_the_assignment(self) -> None:
        _refused("UPDATE thought 'x' SET metadata.k = JSON '{'", "JSON value of 'metadata.k'")

    @pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
    def test_non_finite_constant_at_the_top_level(self, constant: str) -> None:
        _refused(
            f"UPDATE thought 'x' SET a = JSON '{constant}'",
            f"{constant.lstrip('-')} is not valid JSON",
        )

    @pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
    @pytest.mark.parametrize(
        "template",
        ["[{c}]", '{{"k": {c}}}', '{{"k": [1, {{"j": {c}}}]}}', "[[[{c}]]]"],
    )
    def test_non_finite_constant_nested(self, constant: str, template: str) -> None:
        text = template.format(c=constant)
        _refused(f"UPDATE thought 'x' SET a = JSON '{text}'", "is not valid JSON")

    @pytest.mark.parametrize("number", ["1e999", "-1e999", "1.5e400", '{"k": 1e999}'])
    def test_number_outside_the_range_of_a_float(self, number: str) -> None:
        _refused(f"UPDATE thought 'x' SET a = JSON '{number}'", "outside the range of a float")

    def test_integer_past_the_digit_limit(self) -> None:
        _refused(f"UPDATE thought 'x' SET a = JSON '{'9' * 5000}'", "digit limit")

    def test_integer_past_the_digit_limit_nested(self) -> None:
        _refused(f"UPDATE thought 'x' SET a = JSON '[{'9' * 5000}]'", "digit limit")

    def test_negative_integer_past_the_digit_limit(self) -> None:
        _refused(f"UPDATE thought 'x' SET a = JSON '-{'9' * 5000}'", "digit limit")

    @pytest.mark.parametrize("opener", ["[", '{"a":'])
    def test_valid_nesting_of_10000_levels(self, opener: str) -> None:
        closer = "]" if opener == "[" else "}"
        text = opener * 10_000 + ("1" if opener != "[" else "") + closer * 10_000
        _refused(f"UPDATE thought 'x' SET a = JSON '{text}'", "nested deeper than 64 levels")

    @pytest.mark.parametrize("opener", ["[", '{"a":'])
    def test_malformed_nesting_of_10000_levels(self, opener: str) -> None:
        text = opener * 10_000
        _refused(f"UPDATE thought 'x' SET a = JSON '{text}'", "nested deeper than 64 levels")

    def test_malformed_deep_nesting_with_stray_closers(self) -> None:
        text = "]" * 100 + "[" * 10_000
        with pytest.raises(MindQLParseError):
            parse(f"UPDATE thought 'x' SET a = JSON '{text}'")

    @pytest.mark.parametrize("opener", ["[", '{"a":'])
    def test_65_levels_are_refused(self, opener: str) -> None:
        closer = "]" if opener == "[" else "}"
        text = opener * 65 + ("1" if opener != "[" else "") + closer * 65
        _refused(f"UPDATE thought 'x' SET a = JSON '{text}'", "nested deeper than 64 levels")

    def test_64_levels_parse_and_65_do_not_in_the_same_value(self) -> None:
        inner = "[" * 64 + "]" * 64
        assert parse(f"UPDATE thought 'x' SET a = JSON '{inner}'").assignments
        with pytest.raises(MindQLParseError):
            parse(f"UPDATE thought 'x' SET a = JSON '[{inner}]'")

    def test_deep_nesting_inside_a_string_does_not_count(self) -> None:
        text = json.dumps("[" * 5000 + "{" * 5000)
        assert parse(f"UPDATE thought 'x' SET a = JSON '{text}'").assignments

    def test_a_decoder_recursion_error_is_a_parse_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*args: object, **kwargs: object) -> object:
            raise RecursionError

        monkeypatch.setattr(json, "loads", boom)
        _refused("UPDATE thought 'x' SET a = JSON '[1]'", "nested too deeply to decode")

    def test_any_decoder_value_error_is_a_parse_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*args: object, **kwargs: object) -> object:
            msg = "not a JSONDecodeError"
            raise ValueError(msg)

        monkeypatch.setattr(json, "loads", boom)
        _refused("UPDATE thought 'x' SET a = JSON '[1]'", "'a' is not valid JSON")

    def test_only_parse_errors_leave_parse_for_hostile_json(self) -> None:
        hostile = [
            "[" * 100_000,
            "{" * 100_000,
            '"\\ud800"' * 3,
            "9" * 10_000,
            "-" * 10_000,
            "1e" + "9" * 10_000,
            "0." + "0" * 10_000 + "1",
            '"' + "\\" * 1001 + '"',
            "\x00",
            chr(0xFEFF) + "[]",
        ]
        for text in hostile:
            escaped = text.replace("'", "''")
            with contextlib.suppress(MindQLParseError):
                parse(f"UPDATE thought 'x' SET a = JSON '{escaped}'")


_EXTENSIONS = {"CREATE", "UPDATE", "DELETE", "INVALIDATE", "PING"}


class TestPrecedence:
    """The four verbs are reserved ahead of extensions; the existing verbs are not."""

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE", "DELETE", "INVALIDATE"])
    def test_a_mutation_verb_registered_as_an_extension_still_parses_as_a_mutation(
        self, verb: str
    ) -> None:
        text = f"{verb} thought 'x'{_TAILS[verb]}"
        query = parse(text, known_extensions=_EXTENSIONS)
        assert query.command is MindQLCommand(verb)
        assert query.extension_name is None
        assert query == parse(text)

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE", "DELETE", "INVALIDATE"])
    def test_the_registered_verb_alone_is_a_mutation_error_not_an_extension(
        self, verb: str
    ) -> None:
        with pytest.raises(MindQLParseError, match="requires an entity"):
            parse(verb, known_extensions={verb})

    @pytest.mark.parametrize("verb", ["create", "Update", "dElEtE", "invalidate"])
    def test_a_mutation_verb_in_any_case(self, verb: str) -> None:
        text = f"{verb} thought 'x'{_TAILS[verb.upper()]}"
        assert parse(text, known_extensions=_EXTENSIONS).command is MindQLCommand(verb.upper())

    def test_ping_is_still_an_extension(self) -> None:
        query = parse("PING x", known_extensions=_EXTENSIONS)
        assert query.command is MindQLCommand.EXTENSION
        assert query.extension_name == "PING"
        assert query.extension_args == ["x"]

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE", "DELETE", "INVALIDATE"])
    def test_a_mutation_verb_is_unknown_to_nothing_when_no_extension_is_registered(
        self, verb: str
    ) -> None:
        query = parse(f"{verb} thought 'x'{_TAILS[verb]}", known_extensions=None)
        assert query.command is MindQLCommand(verb)

    def test_an_extension_named_find_still_shadows_find(self) -> None:
        query = parse("FIND thoughts", known_extensions={"FIND"})
        assert query.command is MindQLCommand.EXTENSION
        assert query.extension_name == "FIND"

    def test_an_extension_named_count_still_shadows_count(self) -> None:
        query = parse("COUNT thoughts", known_extensions={"COUNT"})
        assert query.command is MindQLCommand.EXTENSION

    def test_find_and_count_parse_as_before_with_other_extensions(self) -> None:
        assert parse("FIND thoughts", known_extensions=_EXTENSIONS).command is MindQLCommand.FIND
        assert parse("COUNT edges", known_extensions=_EXTENSIONS).command is MindQLCommand.COUNT


class TestOtherCommandsUnchanged:
    """FIND, COUNT, SELECT and extensions parse as before; only the unknown-command text grew."""

    def test_unknown_command_lists_the_new_verbs(self) -> None:
        with pytest.raises(MindQLParseError) as caught:
            parse("DROP thoughts")
        assert str(caught.value) == (
            "Unknown command: 'DROP'. Expected FIND, COUNT, SELECT, CREATE, UPDATE, DELETE, "
            "INVALIDATE, or extension command."
        )

    def test_find_still_carries_no_mutation_fields(self) -> None:
        query = parse("FIND thoughts WHERE a = 1 LIMIT 3")
        assert query.entity_id is None
        assert query.assignments == ()
        assert query.valid_until is None
        assert query.expected_revision is None

    def test_select_passthrough_is_untouched(self) -> None:
        query = parse("SELECT 1")
        assert query.command is MindQLCommand.SELECT
        assert query.raw_sql == "SELECT 1"

    def test_explain_of_a_read_is_untouched(self) -> None:
        assert parse("EXPLAIN FIND thoughts").explain is True

    def test_explain_with_nothing_after_it_is_still_that_error(self) -> None:
        with pytest.raises(MindQLParseError, match="EXPLAIN requires a query"):
            parse("EXPLAIN")

    def test_a_word_that_only_starts_with_a_verb_is_unknown(self) -> None:
        with pytest.raises(MindQLParseError, match="Unknown command"):
            parse("CREATED thought 'x' SET a = 1")

    def test_empty_query_is_still_empty(self) -> None:
        with pytest.raises(MindQLParseError, match="Empty query"):
            parse("   ")


class TestOnlyParseErrorsEscape:
    """Mangled mutation text either parses or is a ``MindQLParseError``; nothing else leaks."""

    _SEEDS = (
        "CREATE thought 't1' SET essence = 'a  b', n = 1, f = 1.5, b = TRUE, z = NULL",
        "UPDATE edge 'e''1' SET metadata.a.b = 1, metadata = JSON '{\"k\": [1, {\"j\": null}]}'",
        "UPDATE action 'a' SET status = DONE EXPECT REVISION 'r  1'",
        "DELETE thought 'x' EXPECT REVISION 'r'",
        "INVALIDATE edge 'x' AT '2026-03-01T10:00:00+02:00' EXPECT REVISION 'r'",
    )
    _ALPHABET = "'\",.=\\ \t\n;[]{}()-+eE09aZ_\x00" + chr(0xE9)

    def test_random_edits_of_valid_statements(self) -> None:
        rng = random.Random(427)  # noqa: S311 -- a seeded fuzz, not a secret
        for _ in range(3000):
            text = list(rng.choice(self._SEEDS))
            for _edit in range(rng.randint(1, 4)):
                position = rng.randrange(len(text) + 1)
                action = rng.choice(("insert", "delete", "replace"))
                if action == "insert" or not text:
                    text.insert(position, rng.choice(self._ALPHABET))
                elif position < len(text):
                    if action == "delete":
                        del text[position]
                    else:
                        text[position] = rng.choice(self._ALPHABET)
            try:
                query = parse("".join(text))
            except MindQLParseError:
                continue
            assert query.command in (
                MindQLCommand.CREATE,
                MindQLCommand.UPDATE,
                MindQLCommand.DELETE,
                MindQLCommand.INVALIDATE,
                MindQLCommand.FIND,
                MindQLCommand.COUNT,
                MindQLCommand.SELECT,
            )

    def test_every_prefix_of_every_seed(self) -> None:
        for seed in self._SEEDS:
            for end in range(len(seed) + 1):
                try:
                    parse(seed[:end])
                except MindQLParseError:
                    continue

    def test_a_valid_statement_parses_and_all_its_parts_are_reachable(self) -> None:
        pairs = itertools.product(("CREATE", "UPDATE"), _ENTITIES)
        for verb, entity in pairs:
            assert parse(f"{verb} {entity} 'x' SET a = 1").command is MindQLCommand(verb)
