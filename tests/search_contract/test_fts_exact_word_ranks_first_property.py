"""A seeded property test of the grouped keyword statement, and its statement-level pins.

The oracle builds, from the generator, the expected own terms, the expected added parts
and the expected expanded terms of each query. A case that adds a part (a grouped case)
runs three plain ``MATCH`` queries on the store with the statement as it ran before the
grouping: the expanded expression for the candidates and the part-only rows' raw scores,
the exact expression for the rows the query's own terms match and their own scores, and
the parts expression for the parts' scores. It scores each exact row by its own score
plus half its parts' score, orders the exact rows first, cuts to ``top_k``, and scales
the part-only scores of the returned rows by ``(s / M) * (m / 2)`` when ``M > m / 2``. A
case that adds no part (a plain case) runs one query, over the expanded expression. In
every case the complete ordered ids and scores must equal ``search_fts``'s. The statement
captured by wrapping ``execute`` is checked as well, at a fixed expiry instant so that its
complete parameter tuple is known: a grouped one binds the weight as a ``float`` equal to
``0.5``, the generator's three expressions byte for byte (the parts binding being the whole
binding's terms without the exact binding's), the expiry and the limit, and its text equals
the builder's; a plain one binds one expression, the expiry and the limit, and is the plain
statement.

The statement-level pins are the cases a generator cannot reach: the two subqueries read
both columns, are unlimited (they carry ``LIMIT -1 OFFSET 0``, which is no limit) and are
not correlated, and the outer ``LIMIT`` applies after the grouping.

Everything runs against in-memory SQLite.
"""

from __future__ import annotations

import random
import re
from typing import NamedTuple

import pytest

from engrava import SqliteEngravaCore
from engrava.infrastructure.sqlite.core.retrieval import _archived_exclusion_sql, _fts_search_sql
from tests.search_contract.exact_rank_support import (
    PART_WEIGHT,
    Doc,
    StatementTrace,
    bound,
    limits,
    open_store,
    oracle,
    original_search,
    original_statement,
    submitted_statements,
)


class QueryToken(NamedTuple):
    """A query token with its terms as the generator knows them.

    Args:
        raw: The token as typed.
        term: The term its first fragment contributes to the exact expression.
        parts: The parts that fragment may add, in order.
        more: The ``(term, parts)`` of each further fragment, when punctuation inside
            the token splits it (``a-b/x`` is ``"a-b"`` then ``x``).
    """

    raw: str
    term: str
    parts: tuple[str, ...]
    more: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def fragments(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Return every fragment's ``(term, parts)``, in order."""
        return ((self.term, self.parts), *self.more)


#: Query tokens with their terms written out by hand, not read from the normalizer.
_TOKENS: tuple[QueryToken, ...] = (
    QueryToken("a", "a", ()),
    QueryToken("A", "A", ()),
    QueryToken("a*", "a*", ()),
    QueryToken("b", "b", ()),
    QueryToken("c", "c", ()),
    QueryToken("x", "x", ()),
    QueryToken("a-b", '"a-b"', ("a", "b")),
    QueryToken("A-B", '"A-B"', ("A", "B")),
    QueryToken("b-a", '"b-a"', ("b", "a")),
    QueryToken("a_b", "a_b", ("a", "b")),
    QueryToken("a-b-c", '"a-b-c"', ("a", "b", "c")),
    QueryToken("c_a*", "c_a*", ("c", "a*")),
    QueryToken("a-*b", '"a-*b"', ("a", "b")),
    QueryToken("a-*-b", '"a-*-b"', ("a", "b")),
    QueryToken("a*-*", '"a*-"*', ("a*",)),
    QueryToken("x-c", '"x-c"', ("x", "c")),
    QueryToken("a-b/x", '"a-b"', ("a", "b"), (("x", ()),)),
    QueryToken("c,a_b", "c", (), (("a_b", ("a", "b")),)),
    QueryToken("x/a-b*", "x", (), (('"a-b"*', ("a", "b*")),)),
    QueryToken("a.b-c", "a", (), (('"b-c"', ("b", "c")),)),
    # An operator word that is not standalone stays bare and is phrase-quoted.
    QueryToken("(NOT)", '"NOT"', ()),
    QueryToken("b/OR", "b", (), (('"OR"', ()),)),
    # A star inside a token: FTS5 reads it as a prefix marker followed by a term.
    QueryToken("a*x", "a*x", ()),
    # A leading underscore stays on the term; the part is the word after it.
    QueryToken("_a", "_a", ("a",)),
    QueryToken("a-b*x", '"a-b*x"', ("a", "b*x")),
    QueryToken("x*a-b", '"x*a-b"', ("x*a", "b")),
)

#: Words a stored row is built from: the joined tokens the index keeps whole, and parts.
_WORDS = ("a", "b", "c", "x", "a-b", "b-a", "a_b", "a-b-c", "c-a", "x-c", "_a")


def _fold(term: str) -> str:
    """Fold ASCII capitals, the identity under which two terms count as one."""
    return term.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"))


class Expected(NamedTuple):
    """The expressions a generated query must bind.

    Args:
        own: The query's own terms OR-joined.
        parts: The added parts alone, OR-joined.
        expanded: The terms with the added parts, OR-joined.
        adds_a_part: Whether any part was added.
    """

    own: str
    parts: str
    expanded: str
    adds_a_part: bool


def expected_expressions(tokens: list[QueryToken], *, lead: tuple[str, ...] = ()) -> Expected:
    """Build the expected expressions from the generator's tokens.

    Args:
        tokens: The query's tokens, in order.
        lead: Terms that come before the tokens (a word the fallback prefix adds).

    Returns:
        The own-terms expression, the added parts, the expanded expression, and whether a
        part was added.
    """
    fragments = [fragment for token in tokens for fragment in token.fragments()]
    own = [*lead, *(term for term, _ in fragments)]
    seen = {_fold(term) for term in own}
    expanded = list(lead)
    added: list[str] = []
    for term, parts in fragments:
        expanded.append(term)
        for part in parts:
            if _fold(part) not in seen:
                seen.add(_fold(part))
                expanded.append(part)
                added.append(part)
    return Expected(" OR ".join(own), " OR ".join(added), " OR ".join(expanded), bool(added))


def _random_docs(rng: random.Random) -> list[Doc]:
    count = rng.randint(3, 14)
    # Ids in an order unrelated to insertion, so a missing ``thought_id`` tie-break
    # cannot pass on the order the rows were written in, and in mixed case, so a
    # tie-break under another collation (``NOCASE``) orders them differently.
    ids = [f"{rng.choice('aZbY')}{index:02d}" for index in range(count)]
    rng.shuffle(ids)
    return [
        Doc(thought_id, " ".join(rng.choices(_WORDS, k=rng.randint(1, 5)))) for thought_id in ids
    ]


class Seen:
    """Which situations the generated cases covered, so the test cannot go vacuous."""

    def __init__(self) -> None:
        self.both_groups = 0
        self.only_exact = 0
        self.only_part = 0
        self.empty = 0
        self.unequal_exact = 0
        self.tied = 0
        self.scaled = 0
        self.plain = 0
        self.weighted = 0
        self.reordered = 0


#: A word no stored row holds. ``"zzzz"?`` makes the first attempt fail (a balanced
#: phrase followed by a character FTS5 rejects), so the whole query is retried through
#: the bare path, which reads it as the word ``zzzz`` followed by the generated tokens.
_FALLBACK_PREFIX = '"zzzz"? '

#: The expiry instant every case is searched at, so the complete bound parameters of the
#: statement are known. No stored thought expires.
_EXPIRY_NOW = "2026-01-01T00:00:00+00:00"


def _terms_apart(whole: list[str], exact: list[str]) -> list[str]:
    """Return ``whole``'s terms with ``exact``'s taken out, in order.

    The exact terms appear in the whole expression in their own order, each followed by
    the parts it added; walking the whole expression and taking each exact term when it
    comes leaves the parts.

    Args:
        whole: The whole expression's terms.
        exact: The exact expression's terms.

    Returns:
        The terms that are not matched to an exact term, in order.
    """
    parts: list[str] = []
    taken = 0
    for term in whole:
        if taken < len(exact) and term == exact[taken]:
            taken += 1
        else:
            parts.append(term)
    assert taken == len(exact), (whole, exact)
    return parts


async def check_case(
    store: SqliteEngravaCore,
    tokens: list[QueryToken],
    top_k: int,
    seen: Seen,
    *,
    fallback: bool = False,
) -> None:
    """Search once and compare with the oracle and with the statements captured.

    Args:
        store: The populated store.
        tokens: The generated query's tokens.
        top_k: The limit.
        seen: Coverage counters to update.
        fallback: ``True`` to force the retry through the bare fallback.
    """
    query = " ".join(token.raw for token in tokens)
    want = expected_expressions(tokens, lead=("zzzz",) if fallback else ())
    failures_before = store.fts_match_failure_count
    trace = StatementTrace(store)
    with submitted_statements(store) as submitted, trace.recording():
        results = await store.search_fts(
            f"{_FALLBACK_PREFIX}{query}" if fallback else query,
            top_k=top_k,
            _expiry_now=_EXPIRY_NOW,
        )

    assert store.fts_match_failure_count == failures_before + (1 if fallback else 0)
    candidates = await original_search(store, want.expanded)
    own_scores = dict(await original_search(store, want.own)) if want.adds_a_part else {}
    part_scores = dict(await original_search(store, want.parts)) if want.adds_a_part else {}
    exact_ids = set(own_scores)
    expected = (
        oracle(candidates, own_scores, part_scores, top_k)
        if want.adds_a_part
        else candidates[:top_k]
    )

    assert [i for i, _ in results] == [i for i, _ in expected], query
    # The oracle applies the same formula to the same raw BM25 values: equal exactly.
    assert results == expected, query

    assert len(trace.calls) == (2 if fallback else 1)
    # Nothing else reached the connection: only the keyword statements the wrapper saw.
    assert submitted == [sql for sql, _ in trace.calls], query
    sql, params = trace.calls[-1]
    archived_sql = _archived_exclusion_sql(column="t.lifecycle_status", include_archived=False)
    assert sql == _fts_search_sql(
        grouped=want.adds_a_part, archived_sql=archived_sql, filter_sql=""
    ), query
    if want.adds_a_part:
        leading = bound(params)
        # The weight is bound as the float 0.5, with nothing between the module and here.
        assert type(leading.weight) is float, query
        assert leading.weight == PART_WEIGHT, query
        assert leading == (PART_WEIGHT, want.own, want.parts, want.expanded), query
        # The complete tuple: the weight, the three expressions, the expiry, the limit.
        assert params == (
            PART_WEIGHT,
            want.own,
            want.parts,
            want.expanded,
            _EXPIRY_NOW,
            top_k,
        ), query
        assert str(leading.parts).split(" OR ") == _terms_apart(
            str(leading.expanded).split(" OR "), str(leading.exact).split(" OR ")
        ), query
        assert params[-1] == top_k
        assert sql.count("MATCH") == 3
        assert limits(sql) == ["-1", "-1", "?"]
    else:
        # The plain statement's parameters: the expression, the expiry instant, the limit.
        assert params == (want.expanded, _EXPIRY_NOW, top_k), query
        assert sql == original_statement()
        seen.plain += 1

    flags = [i in exact_ids for i, _ in expected]
    scores = [s for _, s in results]
    seen.empty += not results
    seen.both_groups += any(flags) and not all(flags)
    seen.only_exact += bool(flags) and all(flags) and want.adds_a_part
    seen.only_part += bool(flags) and not any(flags) and want.adds_a_part
    exact_scores = [s for (_, s), f in zip(results, flags, strict=True) if f]
    seen.unequal_exact += len(set(exact_scores)) > 1
    seen.tied += len(scores) != len(set(scores))
    raw_scores = dict(candidates)
    seen.scaled += any(
        not f and got != raw_scores[i] for (i, got), f in zip(results, flags, strict=True)
    )
    # A first-group row that a part also matches carries the half weight, not the whole.
    seen.weighted += any(f and i in part_scores for (i, _), f in zip(results, flags, strict=True))
    # The half weight changed the first group against the order of the whole expression.
    returned_exact = [i for (i, _), f in zip(results, flags, strict=True) if f]
    unweighted_exact = [i for i, _ in candidates if i in exact_ids]
    seen.reordered += want.adds_a_part and returned_exact != unweighted_exact[: len(returned_exact)]


async def _run(seed: int, *, fallback: bool) -> Seen:
    """Run the generated cases of one seed, on the primary path or the fallback."""
    rng = random.Random(seed)  # noqa: S311 -- a seeded generator for reproducible test data
    seen = Seen()
    for _ in range(45):
        async with open_store(_random_docs(rng)) as store:
            for _ in range(7):
                tokens = rng.choices(_TOKENS, k=rng.randint(1, 3))
                await check_case(
                    store, tokens, rng.choice((1, 2, 3, 5, 100)), seen, fallback=fallback
                )
    return seen


def _assert_covered(seen: Seen) -> None:
    """Fail when the generated cases left a situation unexercised."""
    assert seen.both_groups > 20
    assert seen.only_exact > 5
    assert seen.only_part > 0
    assert seen.empty > 0
    assert seen.unequal_exact > 5
    assert seen.tied > 5
    assert seen.scaled > 10
    assert seen.plain > 10
    assert seen.weighted > 10
    assert seen.reordered > 0


class TestProperty:
    """Seeded generated stores and queries, on the primary path and on the fallback."""

    async def test_primary_path_results_and_bound_expressions_equal_the_oracles(self) -> None:
        """Ids, scores and the bound parameters equal the oracle's, across generated cases."""
        _assert_covered(await _run(8004, fallback=False))

    async def test_fallback_results_and_bound_expressions_equal_the_oracles(self) -> None:
        """The retry's ids, scores and its own bound parameters equal the oracle's."""
        _assert_covered(await _run(8005, fallback=True))


class TestNamedQueryAgainstTheOracle:
    """A required query shape the generator does not produce, checked like a generated one."""

    @pytest.mark.parametrize("fallback", [False, True], ids=["primary", "retry"])
    @pytest.mark.parametrize("top_k", [1, 2, 10])
    async def test_a_query_that_already_holds_a_part(self, top_k: int, *, fallback: bool) -> None:
        """``router metrics-router``: ids, scores and the three bindings equal the oracle's."""
        tokens = [
            QueryToken("router", "router", ()),
            QueryToken("metrics-router", '"metrics-router"', ("metrics", "router")),
        ]
        docs = [
            Doc("joined", "metrics-router"),
            Doc("apart", "metrics router"),
            Doc("metrics", "metrics x"),
            Doc("router", "router x"),
            Doc("other", "x"),
        ]
        async with open_store(docs) as store:
            await check_case(store, tokens, top_k, Seen(), fallback=fallback)

    @pytest.mark.parametrize("fallback", [False, True], ids=["primary", "retry"])
    @pytest.mark.parametrize("top_k", [1, 2])
    async def test_a_leading_underscore_stays_on_the_own_term(
        self, top_k: int, *, fallback: bool
    ) -> None:
        """``_draft``: the row holding ``_draft`` leads the row holding ``draft``."""
        tokens = [QueryToken("_draft", "_draft", ("draft",))]
        docs = [Doc("underscored", "_draft"), Doc("plain", "draft")]
        query = f"{_FALLBACK_PREFIX}_draft" if fallback else "_draft"
        async with open_store(docs) as store:
            await check_case(store, tokens, top_k, Seen(), fallback=fallback)
            results = await store.search_fts(query, top_k=top_k)

        assert results[0][0] == "underscored"

    @pytest.mark.parametrize("fallback", [False, True], ids=["primary", "retry"])
    @pytest.mark.parametrize("top_k", [1, 2])
    async def test_an_own_term_with_an_inner_star_leads(
        self, top_k: int, *, fallback: bool
    ) -> None:
        """``a-b north*east``: the row matching ``north*east`` leads the row holding the parts."""
        tokens = [
            QueryToken("a-b", '"a-b"', ("a", "b")),
            QueryToken("north*east", "north*east", ()),
        ]
        docs = [Doc("north", "northern x east"), Doc("apart", "a b")]
        query = f"{_FALLBACK_PREFIX}a-b north*east" if fallback else "a-b north*east"
        async with open_store(docs) as store:
            await check_case(store, tokens, top_k, Seen(), fallback=fallback)
            results = await store.search_fts(query, top_k=top_k)

        assert results[0][0] == "north"

    @pytest.mark.parametrize("query", ["a-b", '"a-b"?'], ids=["primary", "retry"])
    async def test_tied_exact_rows_break_by_binary_thought_id(self, query: str) -> None:
        """Tied ``a-b`` rows ``Z`` and ``a``: ``Z`` sorts first in binary order (not ``NOCASE``)."""
        docs = [Doc("a", "a-b"), Doc("Z", "a-b"), Doc("apart", "a b")]
        async with open_store(docs) as store:
            first = await store.search_fts(query, top_k=1)
            both = await store.search_fts(query, top_k=2)

        assert [i for i, _ in first] == ["Z"]
        assert [i for i, _ in both] == ["Z", "a"]

    @pytest.mark.parametrize("fallback", [False, True], ids=["primary", "retry"])
    @pytest.mark.parametrize("top_k", [1, 2])
    async def test_an_own_term_after_punctuation_leads(self, top_k: int, *, fallback: bool) -> None:
        """``a-b/needle``: the row holding only ``needle`` leads the row holding the parts."""
        tokens = [QueryToken("a-b/needle", '"a-b"', ("a", "b"), (("needle", ()),))]
        docs = [Doc("needle", "needle"), Doc("apart", "a b")]
        query = f"{_FALLBACK_PREFIX}a-b/needle" if fallback else "a-b/needle"
        async with open_store(docs) as store:
            await check_case(store, tokens, top_k, Seen(), fallback=fallback)
            results = await store.search_fts(query, top_k=top_k)

        assert results[0][0] == "needle"

    @pytest.mark.parametrize("fallback", [False, True], ids=["primary", "retry"])
    @pytest.mark.parametrize("top_k", [1, 2])
    async def test_a_row_holding_only_an_uninformative_own_term_leads(
        self, top_k: int, *, fallback: bool
    ) -> None:
        """``the a-b``: the row holding only ``the`` leads the row holding only the parts."""
        tokens = [QueryToken("the", "the", ()), QueryToken("a-b", '"a-b"', ("a", "b"))]
        docs = [Doc("the", "the"), Doc("apart", "a b")]
        query = f"{_FALLBACK_PREFIX}the a-b" if fallback else "the a-b"
        async with open_store(docs) as store:
            await check_case(store, tokens, top_k, Seen(), fallback=fallback)
            results = await store.search_fts(query, top_k=top_k)

        assert results[0][0] == "the"


# ---------------------------------------------------------------------------
# Statement-level pins
# ---------------------------------------------------------------------------


async def _traced_search(
    store: SqliteEngravaCore, query: str, top_k: int
) -> tuple[list[tuple[str, float]], StatementTrace]:
    trace = StatementTrace(store)
    with trace.recording():
        results = await store.search_fts(query, top_k=top_k)
    return results, trace


class TestStatement:
    """The grouped statement's shape, read from what the store executed."""

    @pytest.mark.parametrize("query", ["a-b", '"a-b"?'], ids=["primary", "retry"])
    async def test_the_two_subqueries_are_table_wide_unlimited_and_uncorrelated(
        self, query: str
    ) -> None:
        """Two ``MATCH`` subqueries join by rowid, run at most once each, none correlated."""
        async with open_store([Doc("one", "a-b"), Doc("two", "a b"), Doc("three", "x")]) as store:
            _, trace = await _traced_search(store, query, 5)
            sql, params = trace.calls[-1]
            plan = await (await store._db.execute(f"EXPLAIN QUERY PLAN {sql}", params)).fetchall()

        details = [str(row[3]) for row in plan]
        assert not any("CORRELATED" in detail for detail in details), details
        assert sql.count("LEFT JOIN (SELECT rowid AS rid, -bm25(thought_fts) AS score") == 2
        assert (
            sql.count("FROM thought_fts WHERE thought_fts MATCH ? LIMIT -1 OFFSET 0) AS own ON")
            == 1
        )
        assert (
            sql.count("FROM thought_fts WHERE thought_fts MATCH ? LIMIT -1 OFFSET 0) AS parts ON")
            == 1
        )
        assert not re.search(r"\b(?:essence|content)\s+MATCH", sql)
        assert sql.count("MATCH") == 3
        # The subqueries are unlimited (``LIMIT -1`` is no limit: it only keeps them from
        # being flattened into per-row lookups); the one bound ``LIMIT`` is the outer one.
        assert limits(sql) == ["-1", "-1", "?"]
        assert sql.rstrip().endswith("LIMIT ?")
        assert params[-1] == 5
        # Each subquery is materialized, so it runs at most once, not once per row.
        assert sum("MATERIALIZE" in detail for detail in details) == 2, details

    async def test_the_exact_group_reads_both_columns(self) -> None:
        """A token held only in ``essence`` is exact: ``('a-b', 'x')`` leads ``('a b', 'a b')``."""
        docs = [Doc("first", "x", essence="a-b"), Doc("second", "a b")]
        async with open_store(docs) as store:
            raw = await original_search(store, '"a-b" OR a OR b')
            results, _ = await _traced_search(store, "a-b", 1)

        assert raw[0][0] == "second"
        assert [i for i, _ in results] == ["first"]

    @pytest.mark.parametrize("a_holds_it_in", ["content", "essence"])
    @pytest.mark.parametrize("query", ["a-b", '"a-b"?'], ids=["primary", "retry"])
    async def test_mirrored_columns_tie_and_break_by_thought_id(
        self, query: str, a_holds_it_in: str
    ) -> None:
        """``a`` and ``z`` hold ``a-b`` in mirrored columns: equal scores, ``a`` first.

        The group is ordered by the score column, which holds the weighted score. The two
        rows tie because neither holds a part and the two indexed columns weigh the same.
        Weighting the columns in the ordering only would put ``z`` first in one of the
        two layouts, whichever column the weights favour.
        """
        in_content, in_essence = ("a", "z") if a_holds_it_in == "content" else ("z", "a")
        docs = [
            Doc(in_content, "a-b", essence="x"),
            Doc(in_essence, "x", essence="a-b"),
            Doc("apart", "a b"),
        ]
        async with open_store(docs) as store:
            raw = dict(await original_search(store, '"a-b" OR a OR b'))
            results, _ = await _traced_search(store, query, 1)

        assert raw["a"] == raw["z"]
        assert results == [("a", raw["a"])]

    @pytest.mark.parametrize("query", ["a-b c", '"a-b c"?'], ids=["primary", "retry"])
    async def test_the_limit_applies_after_the_grouping_not_inside_the_subquery(
        self, query: str
    ) -> None:
        """``a-b c`` at ``top_k=1`` returns ``c a``, the better exact match, not ``a-b x``."""
        docs = [Doc("one", "a-b x"), Doc("two", "c a"), Doc("three", "a b")]
        async with open_store(docs) as store:
            results, trace = await _traced_search(store, query, 1)
            wide, _ = await _traced_search(store, query, 10)

        assert [i for i, _ in results] == ["two"]
        assert [i for i, _ in wide][:2] == ["two", "one"]
        assert limits(trace.calls[-1][0]) == ["-1", "-1", "?"]
        assert bound(trace.calls[-1][1]) == (
            PART_WEIGHT,
            '"a-b" OR c',
            "a OR b",
            '"a-b" OR a OR b OR c',
        )

    @pytest.mark.parametrize(
        ("query", "own", "parts", "expanded"),
        [
            (
                "router metrics-router",
                'router OR "metrics-router"',
                "metrics",
                'router OR "metrics-router" OR metrics',
            ),
            ("a-*-b", '"a-*-b"', "a OR b", '"a-*-b" OR a OR b'),
            ("\uff21-b", '"\uff21-b"', "\uff21 OR b", '"\uff21-b" OR \uff21 OR b'),
            (
                "\u1100\u1161-b",
                '"\u1100\u1161-b"',
                "\u1100\u1161 OR b",
                '"\u1100\u1161-b" OR \u1100\u1161 OR b',
            ),
            ("\uac00-b", '"\uac00-b"', "\uac00 OR b", '"\uac00-b" OR \uac00 OR b'),
            ("a--b", '"a--b"', "a OR b", '"a--b" OR a OR b'),
        ],
        ids=[
            "part-already-typed",
            "wildcard-between-separators",
            "fullwidth",
            "decomposed",
            "precomposed",
            "repeated-separator",
        ],
    )
    @pytest.mark.parametrize("retry", [False, True], ids=["primary", "retry"])
    async def test_named_shapes_bind_the_three_expressions_byte_for_byte(
        self, query: str, own: str, parts: str, expanded: str, *, retry: bool
    ) -> None:
        """The bound expressions are the hand-written ones, on the primary path and the retry."""
        async with open_store(
            [Doc("one", "metrics-router"), Doc("two", "metrics router")]
        ) as store:
            _, trace = await _traced_search(
                store, f"{_FALLBACK_PREFIX}{query}" if retry else query, 5
            )

        lead = "zzzz OR " if retry else ""
        assert len(trace.calls) == (2 if retry else 1)
        assert bound(trace.calls[-1][1]) == (
            PART_WEIGHT,
            f"{lead}{own}",
            parts,
            f"{lead}{expanded}",
        )

    @pytest.mark.parametrize(
        ("typed", "other"),
        [
            ("\uff21-b", "A-b b"),
            ("\u1100\u1161-b", "\uac00-b b"),
            ("\uac00-b", "\u1100\u1161-b b"),
            ("a--b", "a-b b"),
            ("a_b", "a-b b"),
            ("a-b", "a_b b"),
        ],
        ids=[
            "fullwidth",
            "decomposed",
            "precomposed",
            "repeated-separator",
            "underscore",
            "hyphen",
        ],
    )
    @pytest.mark.parametrize("retry", [False, True], ids=["primary", "retry"])
    async def test_a_non_ascii_token_is_matched_as_typed(
        self, typed: str, other: str, *, retry: bool
    ) -> None:
        """The row holding the token as typed leads at ``top_k=1``.

        Rewriting the exact expression into another Unicode form (compatibility or
        canonical, composed or decomposed), or rewriting its separators, makes it match
        ``other`` instead.
        """
        docs = [Doc("other", other), Doc("typed", typed)]
        async with open_store(docs) as store:
            results, _ = await _traced_search(store, f'"{typed}"?' if retry else typed, 1)

        assert [i for i, _ in results] == ["typed"]
