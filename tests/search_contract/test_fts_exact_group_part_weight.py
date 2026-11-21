"""Inside the exact group the added parts weigh half: ``own + 0.5 * parts``.

When a bare query adds the parts of a hyphenated word, the thoughts its own terms match
come first. Each of them scores ``own + w * parts``: ``own`` is the BM25 over the exact
expression (the query's own terms), ``parts`` the BM25 over the added parts alone (``0``
when no part matches the row), and ``w`` a private constant of ``0.5``. FTS5 sums the BM25
of OR-ed phrases independently, so at ``w = 1`` the score equals the one over the whole
expression, which the grouped statement returned before the parts were weighed, up to
floating-point rounding: the two sums add in a different order, so a near-tie of two rows
can order differently. The thoughts found only through parts keep their BM25 over the
whole expression, which for them is the parts' alone, and are scaled as before, with ``m``
read from the new first-group scores.

This suite locks:

* the ``w = 1`` equivalence with the statement that did not weigh the parts, up to
  rounding (scores to a relative ``1e-12``, ids equal on rows that are not near-tied);
* the first-group score against an oracle built from two plain FTS5 queries;
* the order, which the weight changes: a row holding one own term and a part ranks above a
  row holding two own terms at ``w = 1`` and below it at ``w = 0.5``;
* the part-only rows, which stay behind every exact match and are scaled from the new
  lowest first-group score;
* the bare fallback, which weighs the parts like a bare query.

Everything runs against in-memory SQLite.
"""

from __future__ import annotations

import itertools
import math

import pytest

from engrava.infrastructure.sqlite.core import retrieval
from tests.search_contract.exact_rank_support import (
    PART_WEIGHT,
    Doc,
    StatementTrace,
    bound,
    expected_grouped,
    fillers,
    open_store,
    original_search,
    unweighted_grouped_search,
)

#: The constant the tests patch: where ``search_fts`` reads it.
_WEIGHT_NAME = "_FTS_PART_WEIGHT"

#: Both ways into the grouped statement: a bare query, and the same words as a query FTS5
#: rejects first (a balanced quote followed by ``?``), so the bare fallback retries it.
_BOTH_PATHS = pytest.mark.parametrize("retry", [False, True], ids=["primary", "retry"])


def _query(words: str, *, retry: bool) -> str:
    """Return ``words`` as a bare query, or as the input the bare fallback retries."""
    return f'"{words}"?' if retry else words


def _order_docs() -> list[Doc]:
    """Return the store where the weight decides the order.

    ``p`` holds one own term of ``a-b c`` (``c``) and a part (``a``); ``q`` holds two own
    terms (``a-b`` and ``c``); ``r`` holds only ``a-b``. ``a`` is rarer than ``a-b`` but
    less than twice as informative, and every row holds three tokens, so ``p`` scores
    above ``q`` when the part weighs 1 and below it when the part weighs half.
    """
    return [
        Doc("p", "c a x"),
        Doc("q", "a-b c x"),
        Doc("r", "a-b x x"),
        *[Doc(f"filler-{index}", "y y y") for index in range(17)],
    ]


# ---------------------------------------------------------------------------
# w = 1 gives the score the grouped statement had before the parts were weighed, up to
# floating-point rounding
# ---------------------------------------------------------------------------

#: The rows of the weight-1 corpus: the exact token, its parts and other words in many
#: shapes. Each row is padded to a length of its own (see :func:`_padded`).
_EQUIVALENCE_ROWS = [
    ("exact", "metrics-router"),
    ("exact-part", "metrics-router metrics"),
    ("exact-both", "metrics-router metrics router"),
    ("exact-and-word", "metrics-router cutover plan"),
    ("exact-word-part", "metrics-router cutover router"),
    ("apart", "metrics router"),
    ("apart-word", "metrics router cutover"),
    ("metrics", "metrics dashboards for the team"),
    ("router", "router firmware notes"),
    ("word", "cutover plan for the quarter"),
    ("snake", "snake_case rollout notes"),
    ("snake-apart", "snake case rollout"),
    ("rollout", "rollout window"),
]

#: The smallest relative gap between the scores of two rows of this corpus that the grouped
#: statement without the weight returns for a query below, measured as 0.0155 (a lower
#: bound of 0.01 is asserted). At weight 1 the new statement adds in another order, which moves a
#: score by a few units in the last place, about 1e-16 relative: far below that gap, so the
#: ids are compared. Without the padding several rows with different text tie exactly or to
#: one unit in the last place, and their order would depend on the rounding.
_SMALLEST_GAP = 0.01


def _padded(rows: list[tuple[str, str]]) -> list[Doc]:
    """Give each row a length of its own, so that no two rows of different text score alike.

    Row ``i`` gets ``3 * i`` filler tokens that no query holds.
    """
    return [
        Doc(thought_id, " ".join([text, *["pad"] * (3 * index)]))
        for index, (thought_id, text) in enumerate(rows)
    ]


_EQUIVALENCE_DOCS = [*_padded(_EQUIVALENCE_ROWS), *fillers(6)]


class TestAWeightOfOneIsTheUnweightedStatement:
    """At ``w = 1`` the new statement returns what the statement without the weight did.

    Up to rounding: the two sums add in a different order, so the scores agree to a
    relative ``1e-12`` and the ids agree on fixtures whose rows are not near-tied.
    """

    @_BOTH_PATHS
    @pytest.mark.parametrize(
        ("words", "own", "expanded"),
        [
            ("metrics-router", '"metrics-router"', '"metrics-router" OR metrics OR router'),
            (
                "metrics-router cutover",
                '"metrics-router" OR cutover',
                '"metrics-router" OR metrics OR router OR cutover',
            ),
            (
                "router metrics-router rollout",
                'router OR "metrics-router" OR rollout',
                'router OR "metrics-router" OR metrics OR rollout',
            ),
            (
                "snake_case rollout",
                "snake_case OR rollout",
                "snake_case OR snake OR case OR rollout",
            ),
        ],
    )
    @pytest.mark.parametrize("top_k", [1, 3, 20])
    async def test_ids_and_scores_equal_the_unweighted_statements(
        self,
        monkeypatch: pytest.MonkeyPatch,
        words: str,
        own: str,
        expanded: str,
        top_k: int,
        *,
        retry: bool,
    ) -> None:
        """Same ids in the same order, scores equal to a relative ``1e-12``."""
        monkeypatch.setattr(retrieval, _WEIGHT_NAME, 1.0)
        async with open_store(_EQUIVALENCE_DOCS) as store:
            results = await store.search_fts(_query(words, retry=retry), top_k=top_k)
            expected = await unweighted_grouped_search(store, own, expanded, top_k)

        # The premise of the id comparison: no two returned rows are near-tied, so their
        # order does not depend on the rounding of the two sums.
        for (_, higher), (_, lower) in itertools.pairwise(expected):
            assert (higher - lower) / higher >= _SMALLEST_GAP
        assert [i for i, _ in results] == [i for i, _ in expected]
        for (_, got), (_, want) in zip(results, expected, strict=True):
            assert math.isclose(got, want, rel_tol=1e-12)

    async def test_the_premise_a_part_changes_a_first_group_score(self) -> None:
        """The parts do match first-group rows here, so the equivalence is not vacuous."""
        async with open_store(_EQUIVALENCE_DOCS) as store:
            own = dict(await original_search(store, '"metrics-router" OR cutover'))
            parts = dict(await original_search(store, "metrics OR router"))

        assert set(own) & set(parts)
        assert all(parts[i] > 0 for i in set(own) & set(parts))

    @_BOTH_PATHS
    async def test_the_default_weight_is_half(self, *, retry: bool) -> None:
        """The statement binds ``0.5`` unless the constant is patched."""
        async with open_store(_order_docs()) as store:
            trace = StatementTrace(store)
            with trace.recording():
                await store.search_fts(_query("a-b c", retry=retry), top_k=5)

        assert bound(trace.calls[-1][1]).weight == PART_WEIGHT == 0.5


# ---------------------------------------------------------------------------
# The first-group score is own + 0.5 * parts
# ---------------------------------------------------------------------------


class TestTheFirstGroupScore:
    """Every first-group row scores ``own + 0.5 * parts``, from two plain FTS5 queries."""

    @_BOTH_PATHS
    @pytest.mark.parametrize("top_k", [2, 20])
    async def test_every_first_group_row_scores_own_plus_half_its_parts(
        self, top_k: int, *, retry: bool
    ) -> None:
        """The oracle reads ``own`` and ``parts`` from two separate plain ``MATCH`` runs."""
        async with open_store(_EQUIVALENCE_DOCS) as store:
            own = dict(await original_search(store, '"metrics-router" OR cutover'))
            parts = dict(await original_search(store, "metrics OR router"))
            results = await store.search_fts(
                _query("metrics-router cutover", retry=retry), top_k=top_k
            )

        first_group = [(i, score) for i, score in results if i in own]
        assert first_group  # the cut leaves exact rows
        for thought_id, score in first_group:
            assert score == own[thought_id] + 0.5 * parts.get(thought_id, 0.0)

    async def test_a_first_group_row_without_a_part_keeps_its_exact_score(self) -> None:
        """No part matches ``exact`` or ``word``, so each scores its exact BM25 alone."""
        async with open_store(_EQUIVALENCE_DOCS) as store:
            own = dict(await original_search(store, '"metrics-router" OR cutover'))
            parts = dict(await original_search(store, "metrics OR router"))
            results = dict(await store.search_fts("metrics-router cutover", top_k=20))

        assert "exact" not in parts
        assert "word" not in parts
        assert results["exact"] == own["exact"]
        assert results["word"] == own["word"]

    async def test_a_first_group_row_holding_a_part_scores_less_than_the_whole_expression(
        self,
    ) -> None:
        """The part counts half: below the BM25 over the whole expression, above the exact one."""
        async with open_store(_EQUIVALENCE_DOCS) as store:
            whole = dict(
                await original_search(store, '"metrics-router" OR metrics OR router OR cutover')
            )
            own = dict(await original_search(store, '"metrics-router" OR cutover'))
            results = dict(await store.search_fts("metrics-router cutover", top_k=20))

        for thought_id in ("exact-part", "exact-both", "exact-word-part"):
            assert own[thought_id] < results[thought_id] < whole[thought_id]


# ---------------------------------------------------------------------------
# The order is decided by the weight
# ---------------------------------------------------------------------------


class TestTheOrderInsideTheFirstGroup:
    """One own term plus a part against two own terms: the half weight turns the order."""

    async def test_the_premise_on_the_plain_scores(self) -> None:
        """The raw numbers: ``a`` outweighs ``a-b``, but by less than a factor of two."""
        async with open_store(_order_docs()) as store:
            own = dict(await original_search(store, '"a-b" OR c'))
            parts = dict(await original_search(store, "a OR b"))

        assert own["q"] > own["p"]  # two own terms against one
        assert own["p"] + parts["p"] > own["q"]  # a whole part lifts p over q
        assert own["p"] + 0.5 * parts["p"] < own["q"]  # half a part does not

    @_BOTH_PATHS
    async def test_two_own_terms_rank_above_one_own_term_and_a_part_at_the_default(
        self, *, retry: bool
    ) -> None:
        """At ``w = 0.5``, ``q`` (``a-b`` and ``c``) is ahead of ``p`` (``c`` and ``a``)."""
        async with open_store(_order_docs()) as store:
            expected = await expected_grouped(
                store, '"a-b" OR c', "a OR b", '"a-b" OR a OR b OR c', 10
            )
            results = await store.search_fts(_query("a-b c", retry=retry), top_k=10)

        assert [i for i, _ in results] == ["q", "p", "r"]
        assert results == expected

    @_BOTH_PATHS
    async def test_one_own_term_and_a_part_rank_above_two_own_terms_at_a_weight_of_one(
        self, monkeypatch: pytest.MonkeyPatch, *, retry: bool
    ) -> None:
        """At ``w = 1``, ``p`` leads ``q``: the order the whole expression's BM25 gives."""
        monkeypatch.setattr(retrieval, _WEIGHT_NAME, 1.0)
        async with open_store(_order_docs()) as store:
            expected = await expected_grouped(
                store, '"a-b" OR c', "a OR b", '"a-b" OR a OR b OR c', 10, weight=1.0
            )
            whole = await original_search(store, '"a-b" OR a OR b OR c')
            results = await store.search_fts(_query("a-b c", retry=retry), top_k=10)

        assert [i for i, _ in results] == ["p", "q", "r"]
        assert results == expected
        assert [i for i, _ in results] == [i for i, _ in whole]

    async def test_a_weight_below_one_can_change_which_rows_make_the_cut(self) -> None:
        """At ``top_k=1`` the first group's best row at half weight is ``q``, not ``p``."""
        async with open_store(_order_docs()) as store:
            top_one = await store.search_fts("a-b c", top_k=1)

        assert [i for i, _ in top_one] == ["q"]


# ---------------------------------------------------------------------------
# The part-only rows
# ---------------------------------------------------------------------------


def _part_only_docs(*, with_plain_exact_row: bool) -> list[Doc]:
    """Return the store for the part-only rows of ``a-b``.

    ``x1`` holds the token and a part. ``x2`` (only when asked for) holds the token alone.
    ``both`` holds both parts apart, so its BM25 over the whole expression is higher than
    any exact row's score; ``just-a`` and ``just-b`` hold one part each.
    """
    return [
        Doc("x1", "a-b a x"),
        *([Doc("x2", "a-b x x")] if with_plain_exact_row else []),
        Doc("both", "a b x"),
        Doc("just-a", "a x x"),
        Doc("just-b", "b x x"),
        *[Doc(f"filler-{index}", "y y y") for index in range(10)],
    ]


class TestThePartOnlyRows:
    """A row found only through parts comes after every exact match and is scaled as before."""

    @_BOTH_PATHS
    async def test_every_exact_match_comes_first_though_a_part_only_row_scores_more_raw(
        self, *, retry: bool
    ) -> None:
        """``both`` holds two parts (4.07 raw) and ``x1`` scores 3.19 weighted; ``x1`` leads."""
        async with open_store(_part_only_docs(with_plain_exact_row=True)) as store:
            whole = dict(await original_search(store, '"a-b" OR a OR b'))
            results = await store.search_fts(_query("a-b", retry=retry), top_k=10)

        assert [i for i, _ in results] == ["x1", "x2", "both", "just-b", "just-a"]
        assert whole["both"] > dict(results)["x1"]  # a raw order would put it ahead
        assert whole["both"] > whole["x2"]

    @_BOTH_PATHS
    async def test_a_part_only_row_is_scaled_from_the_lowest_first_group_score(
        self, *, retry: bool
    ) -> None:
        """With ``x1`` the only exact row, ``m`` is its weighted score, not its whole-BM25."""
        async with open_store(_part_only_docs(with_plain_exact_row=False)) as store:
            whole = dict(await original_search(store, '"a-b" OR a OR b'))
            own = dict(await original_search(store, '"a-b"'))
            parts = dict(await original_search(store, "a OR b"))
            results = await store.search_fts(_query("a-b", retry=retry), top_k=10)

        by_id = dict(results)
        m = by_id["x1"]
        assert m == own["x1"] + 0.5 * parts["x1"]
        assert m != whole["x1"]  # the weighted score, so a scale from the whole one differs
        assert [i for i, _ in results] == ["x1", "both", "just-b", "just-a"]
        highest = whole["both"]
        assert highest > m / 2
        assert by_id["both"] == m / 2
        for thought_id in ("just-b", "just-a"):
            assert math.isclose(by_id[thought_id], (whole[thought_id] / highest) * (m / 2))

    async def test_part_only_rows_below_half_of_the_lowest_first_group_score_stay_raw(self) -> None:
        """When the highest part-only score is at most ``m / 2`` nothing is scaled."""
        docs = [
            Doc("x1", "a-b a x"),
            *[Doc(f"common-{index}", "a x x") for index in range(6)],
            *[Doc(f"b-{index}", "b x x") for index in range(6)],
            *fillers(4),
        ]
        async with open_store(docs) as store:
            whole = await original_search(store, '"a-b" OR a OR b')
            own = dict(await original_search(store, '"a-b"'))
            parts = dict(await original_search(store, "a OR b"))
            results = await store.search_fts("a-b", top_k=20)

        part_only = [(i, s) for i, s in whole if i != "x1"]
        m = own["x1"] + 0.5 * parts["x1"]
        assert max(s for _, s in part_only) <= m / 2
        assert results == [("x1", m), *part_only]

    async def test_without_an_exact_match_the_part_only_rows_keep_their_bm25(self) -> None:
        """No row holds ``a-b``: the rows come back in the whole expression's order, unscaled."""
        docs = [Doc("both", "a b x"), Doc("just-a", "a x x"), Doc("just-b", "b x x"), *fillers(6)]
        async with open_store(docs) as store:
            whole = await original_search(store, '"a-b" OR a OR b')
            results = await store.search_fts("a-b", top_k=10)

        assert results == whole
        assert [i for i, _ in results] == ["both", "just-a", "just-b"]


# ---------------------------------------------------------------------------
# The bare fallback
# ---------------------------------------------------------------------------


class TestTheBareFallback:
    """The retry weighs the parts like a bare query, with its own parts expression."""

    async def test_the_retry_returns_what_the_bare_query_returns(self) -> None:
        """``"a-b c"?`` fails once and then matches the bare query ``a-b c`` row for row."""
        async with open_store(_order_docs()) as store:
            bare = await store.search_fts("a-b c", top_k=10)
            failures = store.fts_match_failure_count
            retried = await store.search_fts('"a-b c"?', top_k=10)

        assert failures == 0
        assert store.fts_match_failure_count == 1
        assert retried == bare
        assert [i for i, _ in retried] == ["q", "p", "r"]

    async def test_the_retry_binds_the_weight_and_its_own_parts_expression(self) -> None:
        """The failed first attempt binds one expression; the retry binds the weight and three."""
        async with open_store(_order_docs()) as store:
            trace = StatementTrace(store)
            with trace.recording():
                await store.search_fts('"a-b c"?', top_k=4)

        assert len(trace.calls) == 2
        assert bound(trace.calls[1][1]) == (
            0.5,
            '"a-b" OR c',
            "a OR b",
            '"a-b" OR a OR b OR c',
        )
        assert trace.calls[1][1][-1] == 4

    async def test_the_retry_reads_the_weight_from_the_same_constant(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Patching the constant moves the retry's bound weight and its order together."""
        monkeypatch.setattr(retrieval, _WEIGHT_NAME, 1.0)
        async with open_store(_order_docs()) as store:
            trace = StatementTrace(store)
            with trace.recording():
                results = await store.search_fts('"a-b c"?', top_k=10)

        assert bound(trace.calls[-1][1]).weight == 1.0
        assert [i for i, _ in results] == ["p", "q", "r"]


# ---------------------------------------------------------------------------
# One group returned
# ---------------------------------------------------------------------------


class TestOneGroupReturned:
    """A group returned alone is not scaled: its rows keep the scores the statement gave."""

    @_BOTH_PATHS
    async def test_first_group_rows_alone_keep_their_weighted_scores_unscaled(
        self, *, retry: bool
    ) -> None:
        """No part-only row exists: ``x1`` (token and a part) keeps ``own + 0.5 * parts``."""
        docs = [Doc("x1", "a-b a x"), Doc("x2", "a-b x x"), *fillers(6)]
        async with open_store(docs) as store:
            own = dict(await original_search(store, '"a-b"'))
            parts = dict(await original_search(store, "a OR b"))
            whole = dict(await original_search(store, '"a-b" OR a OR b'))
            results = await store.search_fts(_query("a-b", retry=retry), top_k=10)

        assert results == [
            ("x1", own["x1"] + 0.5 * parts["x1"]),
            ("x2", own["x2"]),
        ]
        assert results[0][1] != whole["x1"]  # the half weight, not the whole expression's

    @_BOTH_PATHS
    async def test_a_limit_that_leaves_only_the_first_group_does_not_scale_it(
        self, *, retry: bool
    ) -> None:
        """At ``top_k=1`` the part-only rows are cut off: ``x1`` keeps its weighted score."""
        async with open_store(_part_only_docs(with_plain_exact_row=False)) as store:
            own = dict(await original_search(store, '"a-b"'))
            parts = dict(await original_search(store, "a OR b"))
            wide = dict(await store.search_fts(_query("a-b", retry=retry), top_k=10))
            narrow = await store.search_fts(_query("a-b", retry=retry), top_k=1)

        weighted = own["x1"] + 0.5 * parts["x1"]
        assert narrow == [("x1", weighted)]
        assert wide["x1"] == weighted  # the same score when a part-only row is returned too

    @_BOTH_PATHS
    async def test_part_only_rows_alone_keep_their_raw_scores(self, *, retry: bool) -> None:
        """No row holds ``a-b``: each part-only row keeps its BM25 over the whole expression."""
        docs = [Doc("both", "a b x"), Doc("just-a", "a x x"), Doc("just-b", "b x x"), *fillers(6)]
        async with open_store(docs) as store:
            whole = await original_search(store, '"a-b" OR a OR b')
            parts = await original_search(store, "a OR b")
            results = await store.search_fts(_query("a-b", retry=retry), top_k=10)

        assert results == whole
        assert results == parts  # for such a row the whole expression's score is the parts'


# ---------------------------------------------------------------------------
# A tie of the score the statement orders by
# ---------------------------------------------------------------------------


def _tie_docs() -> list[Doc]:
    """Return the store whose two first-group rows tie on the half-weight score.

    For the query ``a-b-e c d``, ``a`` holds two own terms (``c`` and ``d``) and ``z`` holds
    one (``c``) and two parts (``a`` and ``b``). Their half-weight scores are equal, and
    ``z`` scores higher over the whole expression, where the parts weigh in full.
    """
    return [
        Doc("a", "c d x"),
        Doc("z", "c a b"),
        Doc("e", "e x x"),
        *[Doc(f"filler-{index}", "x x x") for index in range(8)],
    ]


class TestATieOfTheScoreTheStatementOrdersBy:
    """``thought_id`` breaks a tie of the score the statement orders by, not of another."""

    @_BOTH_PATHS
    @pytest.mark.parametrize("top_k", [1, 10])
    async def test_equal_weighted_scores_order_by_thought_id_whatever_the_whole_bm25_says(
        self, top_k: int, *, retry: bool
    ) -> None:
        """``a`` and ``z`` tie at ``top_k=1`` too: ``a`` wins, though ``z`` has the higher BM25."""
        async with open_store(_tie_docs()) as store:
            own = dict(await original_search(store, '"a-b-e" OR c OR d'))
            parts = dict(await original_search(store, "a OR b OR e"))
            whole = dict(await original_search(store, '"a-b-e" OR a OR b OR e OR c OR d'))
            results = await store.search_fts(_query("a-b-e c d", retry=retry), top_k=top_k)

        weighted = {i: own[i] + 0.5 * parts.get(i, 0.0) for i in own}
        assert weighted["a"] == weighted["z"]  # the score the statement orders by ties
        assert whole["z"] > whole["a"]  # the whole expression's BM25 would put z first
        assert [i for i, _ in results] == ["a", "z", "e"][:top_k]
        assert results[0] == ("a", weighted["a"])
