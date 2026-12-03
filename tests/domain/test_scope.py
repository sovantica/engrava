"""Unit tests for the memory-scope convention in ``engrava.domain.scope``.

The module is pure: the grammar check, the partition key of a stored value and
the selector that picks a key's rows. The last group executes each selector
against SQLite, so the Python partition key and the SQL filter cannot disagree.
"""

from __future__ import annotations

import inspect
import json
import sqlite3
import sys

import pytest

from engrava.domain.models.filters import (
    FieldOp,
    FieldPredicate,
    MetadataFilter,
    compile_effective_predicate,
)
from engrava.domain.scope import (
    _DEFAULT_JSON_MAX_DEPTH,
    DEFAULT_SCOPE_KEY,
    MALFORMED_SCOPE_KEY,
    SCOPE_GRAMMAR,
    ScopeJsonType,
    ScopeKey,
    first_pair_wins,
    is_scope_name,
    require_valid_scope,
    scope_key_of_json,
    scope_key_of_metadata,
    scope_key_of_value,
    scope_of,
)
from tests._json_nesting_support import (
    SHAPES,
    nested_objects,
    python_decodes,
    scope_a_where_decoded,
    scope_beside_a_deep_key,
    with_siblings,
)

_LONGEST_VALID = "a" + "b" * 63
_TOO_LONG = "a" + "b" * 64


class TestTheGrammar:
    @pytest.mark.parametrize(
        "name",
        ["a", "0", "team", "team.ops:1", "a_b-c", "role-a", "9lives", "a.b.c", _LONGEST_VALID],
    )
    def test_a_string_within_the_grammar_is_a_scope_name(self, name: str) -> None:
        assert is_scope_name(name) is True

    @pytest.mark.parametrize(
        "name",
        [
            "",
            "A",
            "-a",
            "_a",
            ".a",
            ":a",
            "a b",
            "a/b",
            "a\n",
            "\na",
            "caf\u00e9",
            "\u0661",
            "a\x00b",
            _TOO_LONG,
        ],
    )
    def test_a_string_outside_the_grammar_is_not(self, name: str) -> None:
        assert is_scope_name(name) is False

    @pytest.mark.parametrize("value", [None, 7, 1.5, True, False, {}, [], {"a": 1}, ["a"], b"a"])
    def test_a_value_that_is_not_a_string_is_not_a_scope_name(self, value: object) -> None:
        assert is_scope_name(value) is False

    def test_the_documented_grammar_is_the_one_applied(self) -> None:
        assert SCOPE_GRAMMAR == "^[a-z0-9][a-z0-9_.:-]{0,63}$"
        assert len(_LONGEST_VALID) == 64
        assert len(_TOO_LONG) == 65


class TestRequireValidScope:
    @pytest.mark.parametrize("name", ["a", "team.ops:1", _LONGEST_VALID])
    def test_a_valid_name_is_returned_as_it_is(self, name: str) -> None:
        assert require_valid_scope(name) == name

    def test_null_is_the_default_scope(self) -> None:
        assert require_valid_scope(None) is None

    @pytest.mark.parametrize(
        "value",
        [7, 0, 1.5, True, False, {}, {"a": "b"}, [], ["a"], "", "A", "-a", _TOO_LONG],
    )
    def test_every_other_value_is_refused_naming_it(self, value: object) -> None:
        with pytest.raises(ValueError, match="scope") as caught:
            require_valid_scope(value)

        assert repr(value)[:60] in str(caught.value)

    def test_a_very_long_value_is_shown_cut_short(self) -> None:
        with pytest.raises(ValueError, match="scope") as caught:
            require_valid_scope("X" * 5000)

        assert len(str(caught.value)) < 300


class TestScopeOfMetadata:
    def test_an_absent_key_is_the_default_scope(self) -> None:
        assert scope_of({}) is None
        assert scope_of({"other": "x"}) is None

    def test_a_null_value_is_the_default_scope(self) -> None:
        assert scope_of({"scope": None}) is None

    def test_a_valid_value_is_returned(self) -> None:
        assert scope_of({"scope": "team.ops:1"}) == "team.ops:1"

    def test_an_invalid_value_is_refused(self) -> None:
        with pytest.raises(ValueError, match="scope"):
            scope_of({"scope": 7})

    def test_only_the_top_level_key_counts(self) -> None:
        assert scope_of({"nested": {"scope": 7}}) is None


class TestThePartitionKey:
    def test_the_absent_key_and_null_are_the_default_key(self) -> None:
        assert scope_key_of_metadata({}) == DEFAULT_SCOPE_KEY
        assert scope_key_of_metadata({"scope": None}) == DEFAULT_SCOPE_KEY
        assert scope_key_of_value(None) == DEFAULT_SCOPE_KEY
        assert DEFAULT_SCOPE_KEY.is_default

    def test_a_string_is_keyed_by_its_json_text(self) -> None:
        key = scope_key_of_value("a")

        assert key == ScopeKey(ScopeJsonType.STRING, '"a"')
        assert key.name == "a"
        assert not key.is_default

    def test_equal_strings_share_a_key_and_different_strings_do_not(self) -> None:
        assert scope_key_of_value("a") == scope_key_of_value("a")
        assert scope_key_of_value("a") != scope_key_of_value("b")

    def test_true_and_one_stay_apart(self) -> None:
        """SQLite's json_extract returns 1 for both, and Python has True == 1."""
        assert scope_key_of_value(True) != scope_key_of_value(1)
        assert scope_key_of_value(False) != scope_key_of_value(0)
        assert scope_key_of_value(True).json_type is ScopeJsonType.BOOLEAN
        assert scope_key_of_value(1).json_type is ScopeJsonType.INTEGER

    def test_the_integer_one_and_the_real_one_stay_apart(self) -> None:
        assert scope_key_of_value(1) != scope_key_of_value(1.0)
        assert scope_key_of_value(1.0).json_type is ScopeJsonType.REAL

    def test_a_number_and_the_string_of_it_stay_apart(self) -> None:
        assert scope_key_of_value(7) != scope_key_of_value("7")

    def test_an_object_is_keyed_by_its_canonical_text(self) -> None:
        first = scope_key_of_value({"b": 1, "a": [1, 2]})
        second = scope_key_of_value({"a": [1, 2], "b": 1})

        assert first == second
        assert first.text == '{"a":[1,2],"b":1}'
        assert first.json_type is ScopeJsonType.OBJECT
        assert scope_key_of_value([1, 2]).json_type is ScopeJsonType.ARRAY
        assert scope_key_of_value([1, 2]) != scope_key_of_value([2, 1])

    def test_a_key_works_as_a_mapping_key(self) -> None:
        partitions = {scope_key_of_value("a"): 1, scope_key_of_value(True): 2}

        assert partitions[scope_key_of_value("a")] == 1
        assert partitions[scope_key_of_value(True)] == 2
        assert scope_key_of_value(1) not in partitions

    def test_a_value_json_cannot_hold_gets_the_malformed_key(self) -> None:
        assert scope_key_of_value({1, 2}) == MALFORMED_SCOPE_KEY
        assert scope_key_of_value(object()) == MALFORMED_SCOPE_KEY
        assert scope_key_of_value(b"a") == MALFORMED_SCOPE_KEY

    def test_validity_follows_the_grammar(self) -> None:
        assert DEFAULT_SCOPE_KEY.is_valid
        assert scope_key_of_value("team.ops:1").is_valid
        for bad in ("", "A", _TOO_LONG, 7, True, 1.5, {}, [], {"a": 1}):
            assert not scope_key_of_value(bad).is_valid, bad
        assert not MALFORMED_SCOPE_KEY.is_valid

    def test_the_name_of_a_key(self) -> None:
        assert DEFAULT_SCOPE_KEY.name is None
        assert scope_key_of_value("a").name == "a"

    @pytest.mark.parametrize("bad", ["A", 7, True, {}, []])
    def test_an_off_grammar_key_has_no_name(self, bad: object) -> None:
        with pytest.raises(ValueError, match="scope"):
            _ = scope_key_of_value(bad).name

    def test_the_malformed_key_has_no_name(self) -> None:
        with pytest.raises(ValueError, match="scope"):
            _ = MALFORMED_SCOPE_KEY.name


class TestThePartitionKeyOfAStoredColumn:
    def test_a_document_without_the_key_or_with_null_is_the_default_key(self) -> None:
        assert scope_key_of_json("{}") == DEFAULT_SCOPE_KEY
        assert scope_key_of_json('{"scope": null}') == DEFAULT_SCOPE_KEY
        assert scope_key_of_json('{"other": 1}') == DEFAULT_SCOPE_KEY

    def test_a_valid_string_is_keyed_like_the_decoded_value(self) -> None:
        assert scope_key_of_json('{"scope": "a"}') == scope_key_of_value("a")

    def test_a_legacy_value_keeps_its_json_type(self) -> None:
        assert scope_key_of_json('{"scope": true}') == scope_key_of_value(True)
        assert scope_key_of_json('{"scope": 1}') == scope_key_of_value(1)
        assert scope_key_of_json('{"scope": true}') != scope_key_of_json('{"scope": 1}')
        assert scope_key_of_json('{"scope": {"b": 1, "a": 2}}') == scope_key_of_value(
            {"a": 2, "b": 1}
        )

    def test_a_repeated_scope_key_counts_once_as_sqlite_reads_it(self) -> None:
        """Only hand-written SQL can store one; the first value wins, as in json_extract."""
        assert scope_key_of_json('{"scope": "a", "scope": "b"}') == scope_key_of_value("a")
        assert scope_key_of_json('{"scope": 7, "scope": "a"}') == scope_key_of_value(7)
        assert scope_key_of_json('{"scope": null, "scope": "a"}') == DEFAULT_SCOPE_KEY

    @pytest.mark.parametrize(
        "document",
        [
            '{"scope": "a"}\x00garbage',
            '{"scope": "a"}\x00',
            "{}\x00garbage",
            '\x00{"scope": "a"}',
            '{"scope": "a"}\x00{"scope": "a"}',
        ],
    )
    def test_text_with_a_nul_byte_is_malformed_though_sqlite_reads_the_prefix(
        self, document: str
    ) -> None:
        """SQLite stops at the NUL and may call the prefix valid; the text cannot be decoded."""
        with pytest.raises(json.JSONDecodeError):
            json.loads(document)

        assert scope_key_of_json(document) == MALFORMED_SCOPE_KEY

    def test_sqlite_calls_a_nul_suffixed_document_valid_and_reads_its_scope(self) -> None:
        """The premise of the by-hash lookup's NUL guard, measured on this SQLite."""
        connection = sqlite3.connect(":memory:")
        document = '{"scope": "a"}\x00garbage'

        valid, scope = connection.execute(
            "SELECT json_valid(?), json_extract(?, '$.scope')", (document, document)
        ).fetchone()

        assert (valid, scope) == (1, "a")
        assert scope_key_of_json(document).is_malformed

    @pytest.mark.parametrize(
        "document",
        ["{bad", "", "not json", '{"scope": }', "{'scope': 'a'}", '{"scope": NaN}', "[Infinity]"],
    )
    def test_text_that_is_not_valid_json_gets_the_one_malformed_key(self, document: str) -> None:
        assert scope_key_of_json(document) == MALFORMED_SCOPE_KEY
        assert MALFORMED_SCOPE_KEY.is_malformed

    def test_a_null_column_gets_the_malformed_key(self) -> None:
        assert scope_key_of_json(None) == MALFORMED_SCOPE_KEY

    def test_a_valid_document_that_is_not_an_object_has_no_scope_key(self) -> None:
        """json_extract reads a missing path as NULL, so such a row is the default scope."""
        for document in ("[]", '["scope"]', "7", '"scope"', "null", "true"):
            assert scope_key_of_json(document) == DEFAULT_SCOPE_KEY, document


class TestFirstPairWins:
    """The ``object_pairs_hook`` that decodes a stored document the way json_extract reads it."""

    def test_a_repeated_key_keeps_its_first_value(self) -> None:
        assert first_pair_wins([("k", 1), ("other", 0), ("k", 2)]) == {"k": 1, "other": 0}

    def test_a_document_without_a_repeat_is_unchanged(self) -> None:
        assert first_pair_wins([("a", 1), ("b", 2)]) == {"a": 1, "b": 2}
        assert first_pair_wins([]) == {}

    def test_the_order_of_the_keys_is_the_order_of_first_appearance(self) -> None:
        assert list(first_pair_wins([("b", 1), ("a", 2), ("b", 3)])) == ["b", "a"]

    def test_as_a_decoder_hook_it_reaches_every_depth(self) -> None:
        decoded = json.loads(
            '{"k": 1, "k": 2, "n": {"x": "first", "x": "second", "y": [{"z": 1, "z": 2}]}}',
            object_pairs_hook=first_pair_wins,
        )

        assert decoded == {"k": 1, "n": {"x": "first", "y": [{"z": 1}]}}

    def test_it_agrees_with_sqlite_on_which_value_a_path_reads(self) -> None:
        connection = sqlite3.connect(":memory:")
        document = '{"k": "first", "k": "second", "n": {"x": 1, "x": 2}}'

        k, x = connection.execute(
            "SELECT json_extract(?, '$.k'), json_extract(?, '$.n.x')", (document, document)
        ).fetchone()
        decoded = json.loads(document, object_pairs_hook=first_pair_wins)

        assert (decoded["k"], decoded["n"]["x"]) == (k, x) == ("first", 1)


class TestTheSelector:
    def test_the_default_key_selects_a_null_scope(self) -> None:
        selector = DEFAULT_SCOPE_KEY.selector()

        assert selector == MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, None)])

    def test_a_valid_key_selects_its_string(self) -> None:
        selector = scope_key_of_value("team.ops:1").selector()

        assert selector == MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "team.ops:1")])

    @pytest.mark.parametrize("bad", ["A", "", _TOO_LONG, 7, 0, True, False, 1.5, {}, [], {"a": 1}])
    def test_an_off_grammar_key_carries_no_selector(self, bad: object) -> None:
        assert scope_key_of_value(bad).selector() is None

    def test_the_malformed_key_carries_no_selector(self) -> None:
        assert MALFORMED_SCOPE_KEY.selector() is None


_DOCUMENTS = [
    "{}",
    '{"x": 1}',
    '{"scope": null}',
    '{"scope": "a"}',
    '{"scope": "b"}',
    '{"scope": "team.ops:1"}',
    '{"scope": "A"}',
    '{"scope": ""}',
    '{"scope": 1}',
    '{"scope": 0}',
    '{"scope": true}',
    '{"scope": false}',
    '{"scope": 1.5}',
    '{"scope": {"a": 1}}',
    '{"scope": []}',
    '{"scope": ["a"]}',
    '{"nested": {"scope": "a"}}',
    '{"scope": "a", "scope": "b"}',
    '{"scope": 7, "scope": "a"}',
    json.dumps({"scope\x00": "a", "scope": "b"}),
    json.dumps({"scope\x00": "a"}),
    json.dumps({"scope\x00x": "b", "scope": "a"}),
    json.dumps({"\x00scope": "a", "scope": "b"}),
    '{"scope": "a", "scope\\u0000": "x", "scope": "b"}',
    "[]",
    "{bad",
    "",
]


class TestTheSelectorAgreesWithSqlite:
    """The Python key and the SQL filter select the same rows, for every selectable key."""

    @staticmethod
    def _rows() -> sqlite3.Connection:
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, metadata_json TEXT NOT NULL)")
        connection.executemany(
            "INSERT INTO t (id, metadata_json) VALUES (?, ?)", list(enumerate(_DOCUMENTS))
        )
        return connection

    def test_each_selectable_key_selects_exactly_the_rows_of_its_partition(self) -> None:
        connection = self._rows()
        keys = {scope_key_of_json(document) for document in _DOCUMENTS}
        selectable = [key for key in keys if key.selector() is not None]
        assert len(selectable) >= 4  # default, "a", "b", "team.ops:1"

        for key in selectable:
            selector = key.selector()
            compiled = compile_effective_predicate(selector, None, column="metadata_json")
            assert compiled is not None
            fragment, params = compiled
            selected = {
                row[0]
                for row in connection.execute(f"SELECT id FROM t WHERE {fragment}", params)  # noqa: S608
            }
            in_partition = {
                index
                for index, document in enumerate(_DOCUMENTS)
                if scope_key_of_json(document) == key
            }
            assert selected == in_partition, key

    def test_the_default_selector_misses_a_malformed_row_and_the_key_agrees(self) -> None:
        """A malformed row is neither in the default partition nor selected by its filter."""
        malformed = {i for i, d in enumerate(_DOCUMENTS) if scope_key_of_json(d).is_malformed}
        assert malformed == {_DOCUMENTS.index("{bad"), _DOCUMENTS.index("")}
        connection = self._rows()
        compiled = compile_effective_predicate(
            DEFAULT_SCOPE_KEY.selector(), None, column="metadata_json"
        )
        assert compiled is not None
        fragment, params = compiled

        selected = {
            row[0]
            for row in connection.execute(f"SELECT id FROM t WHERE {fragment}", params)  # noqa: S608
        }

        assert selected.isdisjoint(malformed)

    def test_the_documents_cover_every_json_type_of_a_scope_value(self) -> None:
        types = {scope_key_of_json(document).json_type for document in _DOCUMENTS}

        assert types == set(ScopeJsonType)

    def test_the_documents_that_parse_are_the_ones_sqlite_calls_valid(self) -> None:
        connection = sqlite3.connect(":memory:")
        for document in _DOCUMENTS:
            valid = connection.execute("SELECT json_valid(?)", (document,)).fetchone()[0]
            assert (not scope_key_of_json(document).is_malformed) == bool(valid), document


class TestTheNestingLimitOfSqliteJson:
    """A document nested deeper than SQLite accepts is malformed, as ``json_valid`` reads it.

    The limit is a parameter: it differs between SQLite releases, and this module reads
    no database. The tests against ``json_valid`` itself are in ``test_json_depth``.

    A document the interpreter cannot decode within its recursion limit is malformed too
    (Python 3.11 near 1000 levels), so a document within the limit is expected to keep its
    scope only where ``json.loads`` decodes it here.
    """

    @pytest.mark.parametrize("limit", [3, 1000, 1500, 2000])
    @pytest.mark.parametrize("shape", sorted(SHAPES))
    @pytest.mark.parametrize("padded", [False, True], ids=["bare", "with-siblings"])
    @pytest.mark.parametrize("offset", [-1, 0, 1], ids=["limit-1", "limit", "limit+1"])
    def test_a_document_is_malformed_only_past_the_limit(
        self, limit: int, shape: str, padded: bool, offset: int
    ) -> None:
        """``with-siblings`` has more brackets than the limit at any depth, so it is scanned."""
        depth = limit + offset
        document = with_siblings(SHAPES[shape], depth, limit) if padded else SHAPES[shape](depth)

        key = scope_key_of_json(document, max_depth=limit)

        assert key.is_malformed == (offset > 0 or not python_decodes(document))

    def test_the_default_limit_is_the_one_of_sqlite_3_42_and_later(self) -> None:
        at_the_limit = scope_beside_a_deep_key(1000)

        assert _DEFAULT_JSON_MAX_DEPTH == 1000
        assert scope_key_of_json(at_the_limit) == scope_a_where_decoded(at_the_limit)
        assert scope_key_of_json(scope_beside_a_deep_key(1001)).is_malformed

    def test_a_valid_document_at_the_limit_keeps_its_scope(self) -> None:
        document = scope_beside_a_deep_key(1500)

        assert scope_key_of_json(document, max_depth=1500) == scope_a_where_decoded(document)
        assert scope_key_of_json(document) == MALFORMED_SCOPE_KEY

    def test_the_document_one_level_too_deep_is_the_malformed_key_with_no_selector(self) -> None:
        key = scope_key_of_json(scope_beside_a_deep_key(1001))

        assert key == MALFORMED_SCOPE_KEY
        assert key.selector() is None

    def test_a_thousand_objects_below_another_key_are_malformed(self) -> None:
        """A scope of ``a`` and 1,000 nested objects beneath another key."""
        document = '{"scope": "a", "x": ' + '{"y": ' * 1000 + "1" + "}" * 1000 + "}"

        assert scope_key_of_json(document) == MALFORMED_SCOPE_KEY

    def test_brackets_inside_strings_are_not_nesting(self) -> None:
        document = json.dumps({"scope": "a", "s": "[" * 5000, "t": '\\"' + "{" * 5000 + '"'})

        assert scope_key_of_json(document, max_depth=3) == scope_key_of_value("a")

    def test_many_siblings_are_not_nesting(self) -> None:
        document = '{"scope": "a", "x": [' + ",".join(["[]"] * 3000) + "]}"

        assert scope_key_of_json(document, max_depth=3) == scope_key_of_value("a")

    def test_the_depth_is_read_without_the_recursion_limit(self) -> None:
        too_deep = nested_objects(10 * _DEFAULT_JSON_MAX_DEPTH)
        at_the_limit = scope_beside_a_deep_key(_DEFAULT_JSON_MAX_DEPTH)
        previous = sys.getrecursionlimit()
        sys.setrecursionlimit(len(inspect.stack()) + 40)
        try:
            deep = scope_key_of_json(too_deep)
            limit = scope_key_of_json(at_the_limit)
        finally:
            sys.setrecursionlimit(previous)

        assert deep == MALFORMED_SCOPE_KEY
        assert limit in {scope_key_of_value("a"), MALFORMED_SCOPE_KEY}

    @pytest.mark.parametrize("failing", ["loads", "dumps"])
    def test_a_document_python_cannot_decode_is_malformed_not_an_error(
        self, monkeypatch: pytest.MonkeyPatch, failing: str
    ) -> None:
        def refuse(*_args: object, **_kwargs: object) -> object:
            raise RecursionError

        document = '{"scope": ["a"]}'
        with monkeypatch.context() as patched:
            patched.setattr(json, failing, refuse)
            key = scope_key_of_json(document)

        assert key == MALFORMED_SCOPE_KEY
