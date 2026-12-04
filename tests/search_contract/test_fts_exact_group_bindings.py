"""Fixed cases of the grouped statement's three bindings, and the term identity they rest on.

A grouped keyword statement binds the weight and three expressions: the exact one, the
parts alone and the whole. The added parts are the terms the bare normalizer emits for the
parts of a hyphenated or underscored word, de-duplicated by an identity that folds the 26
ASCII capitals and nothing else. A step that dropped or merged a part from the parts binding
alone, or from both bindings, would take its score from the exact rows that hold it, so
the cases here pin the bindings against text written out by hand, not computed by the
generator or the implementation, and the weighted score against an oracle that runs
plain FTS5 queries over the hand-written expressions:

* an archived row that matches the exact expression and also holds a part, with archived
  thoughts admitted;
* spellings that FTS5 keeps apart but a wider fold, ``str.lower()``, a normalization or a
  stripping of leading zeroes or a mapping of decimal characters would merge (the sharp s,
  the Cherokee pair, the Hangul jamo and syllable, ``007`` and ``7``, an Arabic-Indic seven
  and ``7``);
* the term identity itself: its source, every code point, and the two call sites that feed
  it.

Every fixed case runs on the bare path and on the fallback. Everything runs against
in-memory SQLite.
"""

from __future__ import annotations

import ast
import pathlib
import string
from typing import NamedTuple

import pytest

from engrava.infrastructure.sqlite.core import fts_query
from tests.search_contract.exact_rank_support import (
    PART_WEIGHT,
    Doc,
    StatementTrace,
    bound,
    expected_grouped,
    fillers,
    mark,
    open_store,
    original_search,
)

#: Both ways into the grouped statement: a bare query, and the same words as a query FTS5
#: rejects first (a balanced quote followed by ``?``), so the bare fallback retries it.
_BOTH_PATHS = pytest.mark.parametrize("retry", [False, True], ids=["primary", "retry"])


def _query(words: str, *, retry: bool) -> str:
    """Return ``words`` as a bare query, or as the input the bare fallback retries."""
    return f'"{words}"?' if retry else words


class Fixed(NamedTuple):
    """A query, the three bindings written out by hand, and the rows it runs against.

    Args:
        words: The query's words.
        own: The exact expression the statement must bind.
        parts: The parts expression the statement must bind.
        expanded: The whole expression the statement must bind.
        docs: The rows to store.
    """

    words: str
    own: str
    parts: str
    expanded: str
    docs: tuple[Doc, ...]


#: An archived thought holding an own term and a part (``c`` and ``a``), next to an active
#: row holding two own terms and a row holding only the exact token.
_ARCHIVED_ROW = Fixed(
    "a-b c",
    '"a-b" OR c',
    "a OR b",
    '"a-b" OR a OR b OR c',
    (
        Doc("p", "c a x"),
        Doc("q", "a-b c x"),
        Doc("r", "a-b x x"),
        *fillers(8),
    ),
)

#: ``Stra\u00dfe`` and ``STRASSE`` differ for FTS5 but ``str.casefold()`` maps them to the
#: same text. Both parts stay in the parts binding, and the row holding ``STRASSE c`` keeps
#: ``STRASSE``'s part score.
_SHARP_S = Fixed(
    "Stra\u00dfe-zed STRASSE-box c",
    '"Stra\u00dfe-zed" OR "STRASSE-box" OR c',
    "Stra\u00dfe OR zed OR STRASSE OR box",
    '"Stra\u00dfe-zed" OR Stra\u00dfe OR zed OR "STRASSE-box" OR STRASSE OR box OR c',
    (
        Doc("strasse", "STRASSE c"),
        Doc("sharp", "Stra\u00dfe c"),
        Doc("zed", "zed c"),
        Doc("exact-1", "Stra\u00dfe-zed x"),
        Doc("exact-2", "STRASSE-box x"),
        *fillers(8),
    ),
)

#: The Cherokee capital letter A (U+13A0) and small letter A (U+AB70) differ for FTS5 but
#: ``str.lower()`` maps the first to the second.
_CHEROKEE = Fixed(
    "\u13a0-zed \uab70-box c",
    '"\u13a0-zed" OR "\uab70-box" OR c',
    "\u13a0 OR zed OR \uab70 OR box",
    '"\u13a0-zed" OR \u13a0 OR zed OR "\uab70-box" OR \uab70 OR box OR c',
    (
        Doc("small", "\uab70 c"),
        Doc("capital", "\u13a0 c"),
        Doc("exact-1", "\u13a0-zed x"),
        Doc("exact-2", "\uab70-box x"),
        *fillers(8),
    ),
)

#: The Hangul jamo ``\u1100\u1161`` and the syllable ``\uac00`` differ for FTS5 but
#: normalize to the same text. Both stay in both bindings; the row holding only the syllable
#: is part-only.
_HANGUL = Fixed(
    "\u1100\u1161-zed \uac00-box c",
    '"\u1100\u1161-zed" OR "\uac00-box" OR c',
    "\u1100\u1161 OR zed OR \uac00 OR box",
    '"\u1100\u1161-zed" OR \u1100\u1161 OR zed OR "\uac00-box" OR \uac00 OR box OR c',
    (
        Doc("only-syllable", "\uac00"),
        Doc("syllable-c", "\uac00 c"),
        Doc("jamo-c", "\u1100\u1161 c"),
        Doc("exact-1", "\u1100\u1161-zed x"),
        Doc("exact-2", "\uac00-box x"),
        *fillers(8),
    ),
)

#: The jamo as an own term and the syllable as a part. A key that normalized the own term
#: would see the part as a repeat and drop it from both bindings.
_JAMO_OWN_SYLLABLE_PART = Fixed(
    "\u1100\u1161 \uac00-box c",
    '\u1100\u1161 OR "\uac00-box" OR c',
    "\uac00 OR box",
    '\u1100\u1161 OR "\uac00-box" OR \uac00 OR box OR c',
    (
        Doc("only-syllable", "\uac00"),
        Doc("syllable-c", "\uac00 c"),
        Doc("jamo-c", "\u1100\u1161 c"),
        Doc("exact-2", "\uac00-box x"),
        *fillers(8),
    ),
)


#: ``007`` and ``7`` are different tokens to FTS5. A key that stripped leading zeroes would
#: see the part ``007`` as a repeat of the own term ``7`` and drop it from both bindings.
_LEADING_ZEROES = Fixed(
    "7 x-007 c",
    '7 OR "x-007" OR c',
    "x OR 007",
    '7 OR "x-007" OR x OR 007 OR c',
    (
        Doc("only-007", "007"),
        Doc("c-007", "c 007"),
        Doc("seven", "7"),
        Doc("seven-c", "7 c"),
        Doc("exact", "x-007 y"),
        *[Doc(f"pad-{index}", "y") for index in range(8)],
    ),
)


#: The reverse: the own term ``007`` and the part ``7``. A step that stripped leading zeroes
#: from the own terms would turn ``007`` into ``7`` and make the part a repeat of it.
_LEADING_ZEROES_OWN = Fixed(
    "007 x-7 c",
    '007 OR "x-7" OR c',
    "x OR 7",
    '007 OR "x-7" OR x OR 7 OR c',
    (
        Doc("only-7", "7"),
        Doc("c-7", "c 7"),
        Doc("zeroes", "007"),
        Doc("zeroes-c", "007 c"),
        Doc("exact", "x-7 y"),
        *[Doc(f"pad-{index}", "y") for index in range(8)],
    ),
)


#: The Arabic-Indic digit seven (U+0667) and ``7`` are different tokens to FTS5. A step that
#: mapped decimal characters to ASCII digits anywhere between the identity and the final join
#: would turn the part ``\u0667`` into ``7``, a repeat of the own term.
_ARABIC_INDIC_DIGIT = Fixed(
    "7 x-\u0667 c",
    '7 OR "x-\u0667" OR c',
    "x OR \u0667",
    '7 OR "x-\u0667" OR x OR \u0667 OR c',
    (
        Doc("only-arabic", "\u0667"),
        Doc("c-arabic", "c \u0667"),
        Doc("seven", "7"),
        Doc("seven-c", "7 c"),
        Doc("exact", "x-\u0667 y"),
        *[Doc(f"pad-{index}", "y") for index in range(8)],
    ),
)


async def _search_and_check(
    fixed: Fixed, *, retry: bool, include_archived: bool = False, archived: tuple[str, ...] = ()
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    """Search once; check the three bindings and the whole result against the oracle.

    Args:
        fixed: The case.
        retry: ``True`` to send the query through the bare fallback.
        include_archived: Whether archived thoughts are admitted.
        archived: The ids to archive before the search.

    Returns:
        The results, and the score of each row the exact expression matches under a
        plain FTS5 query.
    """
    async with open_store(fixed.docs) as store:
        for thought_id in archived:
            await mark(store, thought_id, lifecycle_status="ARCHIVED")
        trace = StatementTrace(store)
        with trace.recording():
            results = await store.search_fts(
                _query(fixed.words, retry=retry), top_k=20, include_archived=include_archived
            )
        expected = await expected_grouped(
            store, fixed.own, fixed.parts, fixed.expanded, 20, include_archived=include_archived
        )
        own = dict(await original_search(store, fixed.own, include_archived=include_archived))
        assert store.fts_match_failure_count == (1 if retry else 0)

    leading = bound(trace.calls[-1][1])
    assert type(leading.weight) is float
    assert leading == (PART_WEIGHT, fixed.own, fixed.parts, fixed.expanded)
    assert results == expected
    return results, own


class TestAnArchivedRowThatHoldsAPart:
    """With archived thoughts admitted, an archived exact row keeps its part."""

    @_BOTH_PATHS
    async def test_the_archived_row_is_in_the_first_group_with_its_weighted_score(
        self, *, retry: bool
    ) -> None:
        """The archived ``p`` (``c`` and the part ``a``), admitted, scores ``own + 0.5 * parts``."""
        results, own = await _search_and_check(
            _ARCHIVED_ROW, retry=retry, include_archived=True, archived=("p",)
        )
        async with open_store(_ARCHIVED_ROW.docs) as store:
            parts = dict(await original_search(store, _ARCHIVED_ROW.parts))

        by_id = dict(results)
        assert [i for i, _ in results] == ["q", "p", "r"]
        assert "p" in own  # the exact expression matches it, so it is in the first group
        assert parts["p"] > 0  # and it holds a part
        assert by_id["p"] == own["p"] + 0.5 * parts["p"]
        assert by_id["p"] > own["p"]

    @_BOTH_PATHS
    async def test_without_the_opt_in_the_archived_row_is_not_returned(
        self, *, retry: bool
    ) -> None:
        """The same store with archived thoughts excluded returns neither the row nor its part."""
        async with open_store(_ARCHIVED_ROW.docs) as store:
            await mark(store, "p", lifecycle_status="ARCHIVED")
            results = await store.search_fts(_query(_ARCHIVED_ROW.words, retry=retry), top_k=20)

        assert [i for i, _ in results] == ["q", "r"]


class TestSpellingsThatFTS5KeepsApart:
    """Two spellings that FTS5 keeps apart both stay, in the bindings and in the scores."""

    @_BOTH_PATHS
    async def test_the_sharp_s_and_strasse_both_stay_in_the_parts_binding(
        self, *, retry: bool
    ) -> None:
        """The row holding ``STRASSE c`` keeps ``STRASSE``'s part score."""
        results, own = await _search_and_check(_SHARP_S, retry=retry)
        async with open_store(_SHARP_S.docs) as store:
            strasse = dict(await original_search(store, "STRASSE"))
            sharp = dict(await original_search(store, "Stra\u00dfe"))

        by_id = dict(results)
        assert strasse["strasse"] > 0
        assert by_id["strasse"] == own["strasse"] + 0.5 * strasse["strasse"]
        assert by_id["sharp"] == own["sharp"] + 0.5 * sharp["sharp"]

    @_BOTH_PATHS
    async def test_the_cherokee_capital_and_small_letter_both_stay_in_the_parts_binding(
        self, *, retry: bool
    ) -> None:
        """``str.lower()`` maps the pair to one text; the row holding ``\\uab70`` keeps its part."""
        results, own = await _search_and_check(_CHEROKEE, retry=retry)
        async with open_store(_CHEROKEE.docs) as store:
            small = dict(await original_search(store, "\uab70"))
            capital = dict(await original_search(store, "\u13a0"))

        by_id = dict(results)
        assert small["small"] > 0
        assert by_id["small"] == own["small"] + 0.5 * small["small"]
        assert by_id["capital"] == own["capital"] + 0.5 * capital["capital"]

    @_BOTH_PATHS
    async def test_the_hangul_jamo_and_syllable_both_stay_in_both_bindings(
        self, *, retry: bool
    ) -> None:
        """The row holding only the syllable is part-only; the row holding it and ``c`` keeps it."""
        results, own = await _search_and_check(_HANGUL, retry=retry)
        async with open_store(_HANGUL.docs) as store:
            syllable = dict(await original_search(store, "\uac00"))

        by_id = dict(results)
        assert "only-syllable" in by_id
        assert "only-syllable" not in own  # no own term matches it: it is part-only
        assert syllable["syllable-c"] > 0
        assert by_id["syllable-c"] == own["syllable-c"] + 0.5 * syllable["syllable-c"]

    @_BOTH_PATHS
    async def test_a_part_with_leading_zeroes_is_not_a_repeat_of_the_own_term(
        self, *, retry: bool
    ) -> None:
        """``7 x-007 c``: the row holding only ``007`` is returned, the ``c 007`` row keeps it."""
        results, own = await _search_and_check(_LEADING_ZEROES, retry=retry)
        async with open_store(_LEADING_ZEROES.docs) as store:
            zeroes = dict(await original_search(store, "007"))

        by_id = dict(results)
        assert "only-007" in by_id
        assert "only-007" not in own  # no own term matches it: it is part-only
        assert zeroes["c-007"] > 0
        assert by_id["c-007"] == own["c-007"] + 0.5 * zeroes["c-007"]

    @_BOTH_PATHS
    async def test_an_own_term_with_leading_zeroes_is_kept_as_written(self, *, retry: bool) -> None:
        """``007 x-7 c``: the row holding only ``7`` is part-only; ``c 7`` keeps its part score."""
        results, own = await _search_and_check(_LEADING_ZEROES_OWN, retry=retry)
        async with open_store(_LEADING_ZEROES_OWN.docs) as store:
            seven = dict(await original_search(store, "7"))

        by_id = dict(results)
        assert "only-7" in by_id
        assert "only-7" not in own  # no own term matches it: it is part-only
        assert seven["c-7"] > 0
        assert by_id["c-7"] == own["c-7"] + 0.5 * seven["c-7"]

    @_BOTH_PATHS
    async def test_an_arabic_indic_digit_part_is_not_mapped_to_an_ascii_digit(
        self, *, retry: bool
    ) -> None:
        """``7 x-\u0667 c``: the row holding only ``\u0667`` returns; ``c \u0667`` keeps it."""
        results, own = await _search_and_check(_ARABIC_INDIC_DIGIT, retry=retry)
        async with open_store(_ARABIC_INDIC_DIGIT.docs) as store:
            arabic = dict(await original_search(store, "\u0667"))

        by_id = dict(results)
        assert "only-arabic" in by_id
        assert "only-arabic" not in own  # no own term matches it: it is part-only
        assert arabic["c-arabic"] > 0
        assert by_id["c-arabic"] == own["c-arabic"] + 0.5 * arabic["c-arabic"]

    @_BOTH_PATHS
    async def test_a_jamo_own_term_does_not_hide_the_syllable_part(self, *, retry: bool) -> None:
        """The jamo own term and the syllable part keep both: the syllable-only row returns."""
        results, own = await _search_and_check(_JAMO_OWN_SYLLABLE_PART, retry=retry)
        async with open_store(_JAMO_OWN_SYLLABLE_PART.docs) as store:
            syllable = dict(await original_search(store, "\uac00"))

        by_id = dict(results)
        assert "only-syllable" in by_id
        assert "only-syllable" not in own
        assert by_id["syllable-c"] == own["syllable-c"] + 0.5 * syllable["syllable-c"]


# ---------------------------------------------------------------------------
# The term identity of the de-duplication: the 26 ASCII capitals, and nothing else
# ---------------------------------------------------------------------------

_SOURCE = pathlib.Path(fts_query.__file__)


def _module() -> ast.Module:
    return ast.parse(_SOURCE.read_text(encoding="utf-8"))


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, name
    return found[0]


def _without_docstring(function: ast.FunctionDef) -> list[ast.stmt]:
    body = list(function.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    return body


class TestTheTermIdentitySource:
    """The identity is one translation by one table."""

    def test_the_body_is_exactly_the_one_translation(self) -> None:
        """``return term.translate(_ASCII_LOWERCASE_TABLE)``, and nothing before or after."""
        body = _without_docstring(_function(_module(), "_fts_term_identity"))
        expected = ast.parse("return term.translate(_ASCII_LOWERCASE_TABLE)", mode="exec")
        # ``return`` outside a function does not compile, but it parses.
        assert [ast.dump(statement) for statement in body] == [
            ast.dump(statement) for statement in expected.body
        ]

    def test_the_table_maps_the_26_ascii_capitals_to_their_lowercase_letters_only(self) -> None:
        """Twenty-six entries, each ``ord(capital) -> ord(lowercase letter)``."""
        table = fts_query._ASCII_LOWERCASE_TABLE
        assert isinstance(table, dict)
        assert table == {
            ord(capital): ord(small)
            for capital, small in zip(string.ascii_uppercase, string.ascii_lowercase, strict=True)
        }
        assert len(table) == 26

    def test_the_table_is_assigned_once_and_the_helper_is_defined_once(self) -> None:
        """Nothing rebinds the table or the identity helper later in the module."""
        tree = _module()
        stores = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id in {"_ASCII_LOWERCASE_TABLE", "_fts_term_identity"}
        ]
        assert [node.id for node in stores] == ["_ASCII_LOWERCASE_TABLE"]
        assert len([n for n in tree.body if getattr(n, "name", None) == "_fts_term_identity"]) == 1


class TestTheTermIdentityOverEveryCodePoint:
    """The identity equals the text translated by the 26 mappings, for every code point."""

    def test_every_code_point_alone_and_between_two_ascii_letters(self) -> None:
        """Each code point alone, between ``a`` and ``b``, and between ``A`` and ``Z``.

        Surrogates included. A key that maps one code point differently differs here. A key that
        reads the code points beside it (composing adjacent jamo) or rewrites a whole term
        (leading zeroes stripped) is left to the source pins and the fixed cases.
        """
        identity = fts_query._fts_term_identity
        failures: list[int] = []
        for code_point in range(0x110000):
            character = chr(code_point)
            mapped = chr(code_point + 32) if 0x41 <= code_point <= 0x5A else character
            if (
                identity(character) != mapped
                or identity("a" + character + "b") != "a" + mapped + "b"
                or identity("A" + character + "Z") != "a" + mapped + "z"
            ):
                failures.append(code_point)
        assert failures == []


class TestTheTermIdentityInputs:
    """Both de-duplication call sites pass the emitted spelling to the identity unchanged."""

    def test_the_two_call_sites_pass_the_entry_term_and_the_part_as_emitted(self) -> None:
        """``_fts_term_identity(entry.term)`` and ``_fts_term_identity(part)``, and no other."""
        tree = _module()
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_fts_term_identity"
        ]
        dumps = sorted(ast.dump(call.args[0]) for call in calls if len(call.args) == 1)
        assert len(calls) == 2
        assert dumps == sorted(
            [
                ast.dump(ast.parse("entry.term", mode="eval").body),
                ast.dump(ast.parse("part", mode="eval").body),
            ]
        )
        # The function that holds them emits those same objects, unchanged.
        function = _function(tree, "_split_bare_fts_terms")
        appended = sorted(
            ast.unparse(node.args[0])
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "append"
            and len(node.args) == 1
        )
        assert appended == ["entry.term", "part", "part"]  # terms.append x2, added.append

    @_BOTH_PATHS
    async def test_a_jamo_own_term_and_a_syllable_part_return_the_syllable_only_row(
        self, *, retry: bool
    ) -> None:
        """``\\u1100\\u1161 \\uac00-box c``: the syllable-only row is returned, as part-only."""
        async with open_store(_JAMO_OWN_SYLLABLE_PART.docs) as store:
            results = await store.search_fts(
                _query(_JAMO_OWN_SYLLABLE_PART.words, retry=retry), top_k=20
            )

        assert "only-syllable" in {thought_id for thought_id, _ in results}
