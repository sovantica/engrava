"""A hyphenated or underscored word in a bare keyword query also matches its parts.

The index tokenizer (``unicode61 tokenchars '-_'``) keeps ``-`` and ``_`` inside
a token, so ``metrics-router`` is one index token and a phrase-quoted query for
it used to miss text written ``metrics router``. A bare query (and the bare
execution-time fallback) now emits the exact form first and then the parts
between the ``-``/``_`` runs as extra ``OR`` terms. This suite locks:

* the exact MATCH expressions, wildcard shapes across a split boundary
  included, on the bare path and on the fallback path;
* the de-duplication rule: only an *added* part is de-duplicated, the caller's
  own terms stay exactly as typed, repeats included;
* expert syntax staying byte-for-byte as it was;
* that every expression the normalizer emits is accepted by FTS5 on a table
  built with the index's own tokenizer;
* the same shapes as real ``search_fts`` calls, once on the primary path and
  once forced through the bare fallback, and the one-directional rule (a query
  for the separate words does not find the joined token).

Everything runs against in-memory SQLite; there is no network, model, or
dataset dependency.
"""

from __future__ import annotations

import itertools
import sqlite3
from typing import TYPE_CHECKING, NamedTuple

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.enums import (
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
    ThoughtVisibility,
)
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.engrava_core import (
    _normalize_fts_query,
    _normalize_fts_query_bare,
    _normalize_fts_token,
    _query_is_expert_syntax,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Mapping

#: The index's own tokenizer, as written in the schema.
_INDEX_TOKENIZER = "unicode61 tokenchars '-_'"


class Shape(NamedTuple):
    """A bare query and the exact MATCH expression it normalizes to.

    Args:
        query: The raw user-facing query.
        expression: The expected normalized expression.
    """

    query: str
    expression: str


#: Queries whose expression gains parts. Each is a failing case before the
#: change: the expression used to be the exact fragment alone.
_EXPANDING_SHAPES: tuple[Shape, ...] = (
    Shape("metrics-router cutover", '"metrics-router" OR metrics OR router OR cutover'),
    Shape("metrics-rout*", '"metrics-rout"* OR metrics OR rout*'),
    Shape("snake_case", "snake_case OR snake OR case"),
    Shape("a-OR-b", '"a-OR-b" OR a OR "OR" OR b'),
    Shape("a-NOT-b*", '"a-NOT-b"* OR a OR "NOT" OR b*'),
    Shape("router metrics-router", 'router OR "metrics-router" OR metrics'),
    Shape("metrics-router router", '"metrics-router" OR metrics OR router'),
    Shape("foo-*bar", '"foo-*bar" OR foo OR bar'),
    Shape("a-*-b", '"a-*-b" OR a OR b'),
    Shape("a*-*", '"a*-"* OR a*'),
    Shape("metrics-*", '"metrics-"* OR metrics'),
    Shape("x-y* y", '"x-y"* OR x OR y* OR y'),
    # The index folds case, so a part that differs from a term only by case is
    # the same term and is not added; the caller's own terms stay as typed.
    Shape("Metrics-Router router", '"Metrics-Router" OR Metrics OR router'),
    Shape("metrics-router METRICS", '"metrics-router" OR router OR METRICS'),
    Shape("a-B b*", '"a-B" OR a OR B OR b*'),
    Shape("Foo-bar foo-BAR", '"Foo-bar" OR Foo OR bar OR "foo-BAR"'),
    Shape("foo FOO", "foo OR FOO"),
    # Only ASCII case is folded. The tokenizer keeps a word with a German sharp s
    # apart from its SS capitals, so a part must not be dropped for matching a
    # term under full case folding. The dotted capital I is a control: full
    # folding would add a combining dot, which no emitted term can hold.
    Shape(
        "Stra\u00dfe-zed STRASSE",
        '"Stra\u00dfe-zed" OR Stra\u00dfe OR zed OR STRASSE',
    ),
    Shape(
        "Stra\u00dfe-zed STRASSE-box",
        '"Stra\u00dfe-zed" OR Stra\u00dfe OR zed OR "STRASSE-box" OR STRASSE OR box',
    ),
    Shape("\u0130-x i", '"\u0130-x" OR \u0130 OR x OR i'),
    # The tokenizer's case table does not cover every script Python's lower()
    # does (Cherokee capitals here), so lower() on non-ASCII could merge terms
    # the index keeps apart.
    Shape("\u13a0-x \uab70", '"\u13a0-x" OR \u13a0 OR x OR \uab70'),
    # The safe direction: a non-ASCII case variant stays a distinct term even
    # though the tokenizer merges it. That costs a duplicate term, not a match.
    Shape("\u00c9cole-x \u00e9cole", '"\u00c9cole-x" OR \u00c9cole OR x OR \u00e9cole'),
    Shape("a-b-a", '"a-b-a" OR a OR b'),
    Shape("foo-bar foo-baz", '"foo-bar" OR foo OR bar OR "foo-baz" OR baz'),
    Shape("a-b a-b", '"a-b" OR a OR b OR "a-b"'),
    Shape("foo_bar-baz", '"foo_bar-baz" OR foo OR bar OR baz'),
    Shape("a__b", "a__b OR a OR b"),
    Shape("_private", "_private OR private"),
    Shape("(well-being)", '"well-being" OR well OR being'),
    Shape("state-of-the-art system", '"state-of-the-art" OR state OR of OR the OR art OR system'),
)

#: Queries that must not change: the caller's repeats, nothing but separators,
#: separate words (the rule is one-directional), and words with no separator.
_UNCHANGED_SHAPES: tuple[Shape, ...] = (
    Shape("foo foo bar", "foo OR foo OR bar"),
    Shape("--", ""),
    Shape("__", "__"),
    Shape("metrics router", "metrics OR router"),
    Shape("what was my sister doing", "what OR was OR my OR sister OR doing"),
    Shape("sister's car", "sister OR s OR car"),
    Shape("neur*", "neur*"),
)

#: Expert queries: each normalizes exactly as it did before the change.
_EXPERT_SHAPES: tuple[Shape, ...] = (
    Shape('"x" REQ-FUNC*', '"x" "REQ-FUNC"*'),
    Shape('"metrics-router"', '"metrics-router"'),
    Shape('"metrics-router" snake_case', '"metrics-router" snake_case'),
    Shape("REQ-FUNC AND well-known", '"REQ-FUNC" AND "well-known"'),
    Shape("content:memory AND REQ-FUNC*", 'content:memory AND "REQ-FUNC"*'),
    Shape("cats AND snake_case", "cats AND snake_case"),
)


class TestBareQueryExpression:
    """The bare query emits the exact form, then the parts."""

    @pytest.mark.parametrize("shape", _EXPANDING_SHAPES, ids=lambda shape: shape.query)
    def test_expanding_shape(self, shape: Shape) -> None:
        """A hyphenated or underscored word gains its parts after the exact form."""
        assert _normalize_fts_query(shape.query) == shape.expression

    @pytest.mark.parametrize("shape", _UNCHANGED_SHAPES, ids=lambda shape: shape.query)
    def test_unchanged_shape(self, shape: Shape) -> None:
        """A query with no separator, or only separators, normalizes as before."""
        assert _normalize_fts_query(shape.query) == shape.expression

    @pytest.mark.parametrize("shape", _EXPERT_SHAPES, ids=lambda shape: shape.query)
    def test_expert_syntax_is_unchanged(self, shape: Shape) -> None:
        """Expert syntax keeps exact matching: no part is ever added to it."""
        assert _normalize_fts_query(shape.query) == shape.expression

    def test_no_bare_boolean_operator_reaches_the_expression(self) -> None:
        """A part that is ``AND``/``OR``/``NOT`` is phrase-quoted, never a keyword."""
        for operator in ("AND", "OR", "NOT"):
            expression = _normalize_fts_query(f"a-{operator}-b")
            assert f" OR {operator} OR " not in expression
            assert expression.endswith(f'"{operator}" OR b')


class TestBareFallbackExpression:
    """The execution-time fallback expands exactly like a bare query."""

    @pytest.mark.parametrize(
        "shape",
        _EXPANDING_SHAPES + _UNCHANGED_SHAPES,
        ids=lambda shape: shape.query,
    )
    def test_fallback_matches_the_bare_query(self, shape: Shape) -> None:
        """For a bare query the fallback and the primary path agree."""
        assert _normalize_fts_query_bare(shape.query) == shape.expression

    def test_fallback_expands_an_expert_looking_query(self) -> None:
        """An expert query that reaches the fallback is read as bare, parts included."""
        assert _normalize_fts_query_bare('"x" REQ-FUNC*') == 'x OR "REQ-FUNC"* OR REQ OR FUNC*'
        assert _normalize_fts_query_bare('"metrics-router"?') == (
            '"metrics-router" OR metrics OR router'
        )


class TestTokenTerms:
    """``_normalize_fts_token`` returns a token's terms with its parts."""

    def test_bare_token_is_followed_by_its_parts(self) -> None:
        """The exact form comes first, then each part."""
        assert _normalize_fts_token("metrics-router", expert=False) == [
            '"metrics-router"',
            "metrics",
            "router",
        ]
        assert _normalize_fts_token("snake_case*", expert=False) == [
            "snake_case*",
            "snake",
            "case*",
        ]

    def test_bare_token_repeating_its_own_part_adds_it_once(self) -> None:
        """A part the token already repeats is emitted once."""
        assert _normalize_fts_token("a-b-a", expert=False) == ['"a-b-a"', "a", "b"]

    def test_expert_token_gets_no_parts(self) -> None:
        """Expert mode keeps the token as one term."""
        assert _normalize_fts_token("metrics-router", expert=True) == ['"metrics-router"']
        assert _normalize_fts_token("snake_case", expert=True) == ["snake_case"]
        assert _normalize_fts_token("(REQ-001)", expert=True) == ['("REQ-001")']


# ---------------------------------------------------------------------------
# Every expression is valid FTS5 on a table with the index's tokenizer
# ---------------------------------------------------------------------------


@pytest.fixture
def match_probe() -> Iterator[Callable[[str], None]]:
    """Return a callable that runs a ``MATCH`` expression on a throwaway table.

    The table uses the index's own tokenizer. The callable raises
    :class:`sqlite3.OperationalError` when FTS5 rejects the expression.

    Yields:
        A function ``run(expression)`` over an in-memory FTS5 table.
    """
    connection = sqlite3.connect(":memory:")
    connection.execute(
        f'CREATE VIRTUAL TABLE probe USING fts5(body, tokenize = "{_INDEX_TOKENIZER}")'
    )

    def run(expression: str) -> None:
        connection.execute("SELECT rowid FROM probe WHERE probe MATCH ?", (expression,)).fetchall()

    yield run
    connection.close()


class TestEveryExpressionIsValid:
    """Adding parts never produces an expression FTS5 rejects."""

    @pytest.mark.parametrize(
        "shape",
        _EXPANDING_SHAPES + _UNCHANGED_SHAPES,
        ids=lambda shape: shape.query,
    )
    def test_listed_shapes_are_accepted(
        self, shape: Shape, match_probe: Callable[[str], None]
    ) -> None:
        """Each listed non-empty expression is accepted, on both paths."""
        if not shape.expression:
            assert _normalize_fts_query_bare(shape.query) == ""
            return
        match_probe(_normalize_fts_query(shape.query))
        match_probe(_normalize_fts_query_bare(shape.query))

    def test_every_short_combination_is_accepted(self, match_probe: Callable[[str], None]) -> None:
        """Every query up to five pieces over separators, wildcards and operators parses.

        The pieces cover the boundary cases a split creates: a leading or
        trailing wildcard on a part, an empty part, a part that is an uppercase
        operator, runs of separators.
        """
        pieces = ("a", "OR", "-", "_", "*")
        checked = 0
        for length in range(1, 6):
            for combination in itertools.product(pieces, repeat=length):
                query = "".join(combination)
                for form in (query, f"x {query} y"):
                    expression = _normalize_fts_query_bare(form)
                    if expression:
                        match_probe(expression)
                        checked += 1
        assert checked > 5000


# ---------------------------------------------------------------------------
# Real search_fts on a store
# ---------------------------------------------------------------------------


def _thought(thought_id: str, content: str) -> ThoughtRecord:
    """Build a stored thought for this suite.

    Args:
        thought_id: Stable identifier used to assert retrieval.
        content: Text indexed by FTS5, in both ``essence`` and ``content``.

    Returns:
        A fully populated :class:`ThoughtRecord` ready for ``create_thought``.
    """
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=content,
        content=content,
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        confidence=0.8,
        source_type=KnowledgeSource.EXPERIENCE,
        visibility=ThoughtVisibility.SELECTIVE,
    )


async def _open_store(rows: Mapping[str, str]) -> AsyncIterator[SqliteEngravaCore]:
    """Yield a store holding ``rows`` (thought id -> text), closed afterwards.

    Args:
        rows: The thoughts to create, in order.

    Yields:
        The populated store.
    """
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA foreign_keys = ON")
    store = SqliteEngravaCore(conn)
    await store.ensure_schema()
    for thought_id, content in rows.items():
        await store.create_thought(_thought(thought_id, content))
    yield store
    await conn.close()


#: A corpus where each id names what its text holds: the joined index token
#: (``metrics-router``), the same words written apart, and single letters.
_ROWS: dict[str, str] = {
    "joined": "metrics-router rollout",
    "apart": "metrics router rollout",
    "cutover": "cutover window",
    "snake-joined": "snake_case helper",
    "snake-apart": "snake case helper",
    "dash-or": "pre-or-post",
    "apart-or": "pre post",
    "plain-or": "tea or coffee",
    "foo": "foo only",
    "bar": "bar only",
    "a-letter": "a single letter",
    "b-letter": "b single letter",
    "sharp-s": "Stra\u00dfe",
    "caps-ss": "STRASSE",
    "dotted-i": "\u0130",
    "plain-i": "i",
    "cherokee-capital": "\u13a0",
    "cherokee-small": "\uab70",
}


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """Return a store holding :data:`_ROWS`.

    Yields:
        The populated store.
    """
    async for opened in _open_store(_ROWS):
        yield opened


class SearchCase(NamedTuple):
    """A query and the thoughts it must return.

    Args:
        query: The raw user-facing query.
        ids: The thought ids ``search_fts`` returns, in any order.
    """

    query: str
    ids: frozenset[str]


_SEARCH_CASES: tuple[SearchCase, ...] = (
    # A hyphenated or underscored word also finds its parts.
    SearchCase("metrics-router", frozenset({"joined", "apart"})),
    SearchCase("metrics-router cutover", frozenset({"joined", "apart", "cutover"})),
    SearchCase("router metrics-router", frozenset({"joined", "apart"})),
    SearchCase("metrics-rout*", frozenset({"joined", "apart"})),
    SearchCase("snake_case", frozenset({"snake-joined", "snake-apart"})),
    SearchCase("pre-OR-post", frozenset({"dash-or", "apart-or", "plain-or"})),
    SearchCase("foo-*bar", frozenset({"foo", "bar"})),
    SearchCase("a-*-b", frozenset({"a-letter", "b-letter"})),
    SearchCase("a*-*", frozenset({"a-letter"})),
    # A part is not dropped for matching a term only under full case folding,
    # nor against an earlier part: each row holding just that word is found.
    SearchCase("Stra\u00dfe-zed STRASSE", frozenset({"sharp-s", "caps-ss"})),
    SearchCase("Stra\u00dfe-zed STRASSE-box", frozenset({"sharp-s", "caps-ss"})),
    SearchCase("\u0130-x i", frozenset({"dotted-i", "plain-i"})),
    SearchCase("\u13a0-x \uab70", frozenset({"cherokee-capital", "cherokee-small"})),
    # Controls: no separator, so nothing changes.
    SearchCase("cutover", frozenset({"cutover"})),
    SearchCase("foo foo bar", frozenset({"foo", "bar"})),
    # The rule is one-directional: the separate words do not find the joined token.
    SearchCase("metrics router", frozenset({"apart"})),
    SearchCase("snake case", frozenset({"snake-apart"})),
    # Expert syntax keeps exact matching.
    SearchCase('"metrics-router"', frozenset({"joined"})),
    SearchCase("metrics-router AND rollout", frozenset({"joined"})),
    SearchCase('"snake_case" OR cutover', frozenset({"snake-joined", "cutover"})),
)

#: A word no row holds. Prefixed as ``"zzzz"?`` it makes the primary MATCH
#: invalid (a balanced quoted phrase followed by a character FTS5 rejects), so
#: the whole query is retried through the bare fallback, which reads it as
#: ``zzzz`` plus the original query.
_FALLBACK_PREFIX = '"zzzz"? '


class TestRealSearch:
    """The shapes as real ``search_fts`` calls, on the primary path and the fallback."""

    @pytest.mark.parametrize("case", _SEARCH_CASES, ids=lambda case: case.query)
    async def test_primary_path(self, case: SearchCase, store: SqliteEngravaCore) -> None:
        """The query returns exactly the expected thoughts and never falls back."""
        results = await store.search_fts(case.query, top_k=20)

        assert store.fts_match_failure_count == 0
        assert {thought_id for thought_id, _ in results} == case.ids

    @pytest.mark.parametrize(
        "case",
        [case for case in _SEARCH_CASES if not _query_is_expert_syntax(case.query)],
        ids=lambda case: case.query,
    )
    async def test_bare_fallback(self, case: SearchCase, store: SqliteEngravaCore) -> None:
        """Forced through the fallback, the query returns the same thoughts.

        Exactly one fallback is counted, and the word the prefix adds matches
        nothing, so the expected set is the original query's. Only bare queries
        qualify: the fallback reads an expert query as bare, which is a
        different question.
        """
        results = await store.search_fts(f"{_FALLBACK_PREFIX}{case.query}", top_k=20)

        assert store.fts_match_failure_count == 1
        assert {thought_id for thought_id, _ in results} == case.ids

    async def test_quoted_phrase_with_a_trailing_mark_falls_back_to_both_rows(
        self, store: SqliteEngravaCore
    ) -> None:
        """``"metrics-router"?`` fails its primary MATCH, then finds both rows."""
        results = await store.search_fts('"metrics-router"?', top_k=20)

        assert store.fts_match_failure_count == 1
        assert {thought_id for thought_id, _ in results} == {"joined", "apart"}

    async def test_a_hyphenated_query_finds_text_written_apart(
        self, store: SqliteEngravaCore
    ) -> None:
        """The headline: ``metrics-router`` finds the row that says ``metrics router``."""
        found = {thought_id for thought_id, _ in await store.search_fts("metrics-router", top_k=20)}
        assert "apart" in found
        assert "joined" in found

    async def test_separate_words_do_not_find_the_joined_token(
        self, store: SqliteEngravaCore
    ) -> None:
        """The reverse direction is not covered: ``metrics router`` misses ``metrics-router``."""
        found = {thought_id for thought_id, _ in await store.search_fts("metrics router", top_k=20)}
        assert "joined" not in found
        assert "snake-joined" not in {
            thought_id for thought_id, _ in await store.search_fts("snake case", top_k=20)
        }


# ---------------------------------------------------------------------------
# Ranking: the exact token leads where its parts are common
# ---------------------------------------------------------------------------

#: Rows that hold the parts separately make ``metrics`` and ``router`` common,
#: so the whole token is the rare, informative one.
_RANKING_ROWS: dict[str, str] = {
    "joined": "metrics-router rollout",
    "apart": "metrics router rollout",
    **{f"metrics-{index}": f"metrics dashboard number {index}" for index in range(8)},
    **{f"router-{index}": f"router config number {index}" for index in range(8)},
    **{f"both-{index}": f"metrics and router on host {index}" for index in range(8)},
}


@pytest.fixture
async def ranked_store() -> AsyncIterator[SqliteEngravaCore]:
    """Return a store where ``metrics`` and ``router`` are common words.

    Yields:
        The populated store.
    """
    async for opened in _open_store(_RANKING_ROWS):
        yield opened


class TestExactTokenRanksFirstWhenPartsAreCommon:
    """On a corpus where the parts are common, the exact token still leads."""

    async def test_joined_row_ranks_first(self, ranked_store: SqliteEngravaCore) -> None:
        """``metrics-router`` ranks the row holding that exact token first."""
        results = await ranked_store.search_fts("metrics-router", top_k=50)
        ranked = [thought_id for thought_id, _ in results]

        assert ranked[0] == "joined"
        assert "apart" in ranked
        assert len(ranked) > 2  # the parts brought more rows in, behind the exact one
