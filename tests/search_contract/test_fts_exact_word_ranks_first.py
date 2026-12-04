"""A bare keyword query ranks the thoughts its own words match before those found by parts.

``well-architected`` also searches ``well`` and ``architected`` (a hyphenated or
underscored word matches its parts). BM25 sums the parts, so a row that writes the words
apart can outscore the row that holds the exact token. The keyword arm therefore returns,
when a bare query adds a part, every thought that the query's own terms match first
(``exact_hit``), then the thoughts found only through parts, and scales the part-only
scores to at most half the lowest exact score.

This suite locks the bare query path:

* the original single-``MATCH`` statement for a query that adds no part;
* the order, ``LIMIT`` and scores on the eight-filler store and its four companions
  (parts already low, the rounding case, the mixed case, the scaled tie), and the order
  inside the first group;
* ``search_hybrid`` on that store.

The fallback, the filters and the property test are in the sibling files. Everything
runs against in-memory SQLite.
"""

from __future__ import annotations

import math

import pytest

from engrava import SearchConfig
from engrava.infrastructure.sqlite.engrava_core import _normalize_fts_query
from tests.search_contract.exact_rank_support import (
    Doc,
    StatementTrace,
    eight_filler_docs,
    fillers,
    open_store,
    original_search,
    original_statement,
)

_QUERY = "well-architected"
_EXPANDED = '"well-architected" OR well OR architected'


# ---------------------------------------------------------------------------
# A query that adds no part runs the original statement
# ---------------------------------------------------------------------------

#: Rows for the control queries: the joined token, the words apart, one part, fillers.
_AB_DOCS = [
    Doc("joined", "a-b"),
    Doc("apart", "a b"),
    Doc("just-a", "a"),
    Doc("just-b", "b"),
    Doc("plain", "well"),
    Doc("hyphen", "well-architected"),
    *fillers(4),
]


class TestAQueryThatAddsNoPart:
    """``well`` and ``a-b A B`` run the single-``MATCH`` statement and return its rows."""

    @pytest.mark.parametrize("query", ["well", "a-b A B"])
    async def test_bare_query_runs_the_original_statement(self, query: str) -> None:
        """Same statement, same rows, same scores as before the grouping."""
        async with open_store(_AB_DOCS) as store:
            trace = StatementTrace(store)
            with trace.recording():
                results = await store.search_fts(query, top_k=10)
            expected = await original_search(store, _normalize_fts_query(query), top_k=10)

        assert results
        assert results == expected
        assert [sql for sql, _ in trace.calls] == [original_statement()]
        assert trace.calls[0][1][0] == _normalize_fts_query(query)

    async def test_a_valid_expert_query_runs_the_original_statement(self) -> None:
        """An expert query is not grouped: it never adds a part."""
        async with open_store(eight_filler_docs()) as store:
            trace = StatementTrace(store)
            with trace.recording():
                results = await store.search_fts('"well-architected"', top_k=10)

        assert [thought_id for thought_id, _ in results] == ["exact"]
        assert [sql for sql, _ in trace.calls] == [original_statement()]

    async def test_a_successful_retry_that_adds_no_part_runs_the_original_statement(self) -> None:
        """``"a-b A B"?`` fails as expert; its retry adds no part, so it is not grouped."""
        async with open_store(_AB_DOCS) as store:
            trace = StatementTrace(store)
            with trace.recording():
                results = await store.search_fts('"a-b A B"?', top_k=10)
            expected = await original_search(store, '"a-b" OR A OR B', top_k=10)

        assert store.fts_match_failure_count == 1
        assert results == expected
        assert [sql for sql, _ in trace.calls][-1] == original_statement()
        assert trace.calls[-1][1][0] == '"a-b" OR A OR B'


# ---------------------------------------------------------------------------
# The eight-filler store
# ---------------------------------------------------------------------------


class TestEightFillerStore:
    """Eight rows of ``x`` make the parts rare enough that the words apart outscore the token."""

    async def test_the_original_statement_ranks_the_words_apart_above_the_token(self) -> None:
        """The premise: BM25 over the expanded expression puts ``apart`` before ``exact``."""
        async with open_store(eight_filler_docs()) as store:
            raw = dict(await original_search(store, _EXPANDED))

        assert raw["apart"] > raw["exact"]

    async def test_the_exact_row_comes_first_and_keeps_its_score(self) -> None:
        """The exact row is first, at the score the original statement gave it."""
        async with open_store(eight_filler_docs()) as store:
            raw = await original_search(store, _EXPANDED)
            results = await store.search_fts(_QUERY, top_k=10)

        assert results[0][0] == "exact"
        assert results[0][1] == dict(raw)["exact"]

    async def test_the_part_rows_follow_in_their_original_relative_order(self) -> None:
        """After the exact row, the order is the original statement's, ties by ``thought_id``."""
        async with open_store(eight_filler_docs()) as store:
            raw = await original_search(store, _EXPANDED)
            results = await store.search_fts(_QUERY, top_k=10)

        assert [i for i, _ in results[1:]] == [i for i, _ in raw if i != "exact"]
        assert [i for i, _ in results] == ["exact", "apart", "architected", "well"]

    async def test_the_highest_part_score_is_exactly_half_and_all_share_one_ratio(self) -> None:
        """No part score is above half the exact score; each is its raw score times one ratio."""
        async with open_store(eight_filler_docs()) as store:
            raw = dict(await original_search(store, _EXPANDED))
            results = await store.search_fts(_QUERY, top_k=10)

        exact_score = results[0][1]
        part = dict(results[1:])
        half = exact_score / 2
        assert max(part.values()) == half
        assert all(score <= half for score in part.values())
        ratio = half / raw["apart"]
        for thought_id, score in part.items():
            assert math.isclose(score, raw[thought_id] * ratio, rel_tol=1e-12)

    async def test_top_k_of_one_returns_the_exact_row(self) -> None:
        """A part-only row never takes the slot ahead of the exact match."""
        async with open_store(eight_filler_docs()) as store:
            raw = dict(await original_search(store, _EXPANDED))
            results = await store.search_fts(_QUERY, top_k=1)

        assert results == [("exact", raw["exact"])]


# ---------------------------------------------------------------------------
# Four companion stores
# ---------------------------------------------------------------------------


class TestScaling:
    """The part-only scores are scaled by ``(s / M) * (m / 2)``, only when ``M > m / 2``."""

    async def test_part_rows_already_at_most_half_keep_their_raw_scores(self) -> None:
        """When the highest part score is at most half the lowest exact score, nothing moves."""
        docs = [
            Doc("exact", "well-architected"),
            *[Doc(f"well-{index}", "well x") for index in range(6)],
            *[Doc(f"arch-{index}", "architected y") for index in range(6)],
        ]
        async with open_store(docs) as store:
            raw = await original_search(store, _EXPANDED)
            results = await store.search_fts(_QUERY, top_k=20)

        by_id = dict(raw)
        assert max(score for i, score in raw if i != "exact") <= by_id["exact"] / 2
        assert results[0][0] == "exact"
        assert results == raw

    @pytest.mark.parametrize("query", ["a-b a-b", '"a-b a-b"?'], ids=["primary", "retry"])
    async def test_a_part_score_exactly_at_half_keeps_its_raw_score(self, query: str) -> None:
        """At ``M == m / 2`` nothing is scaled: each row keeps the score its SQL gave it.

        No exact row here holds a part, so every returned score also equals its raw score;
        a first-group row that holds a part would keep its half-weight score.
        """
        docs = [
            Doc("ab-1", "a-b"),
            Doc("ab-2", "a-b"),
            Doc("a-1", "a"),
            Doc("a-8", "a " + " ".join(["x"] * 8)),
        ]
        async with open_store(docs) as store:
            raw = await original_search(store, '"a-b" OR a OR b OR "a-b"')
            exact = dict(await original_search(store, '"a-b" OR "a-b"'))
            results = await store.search_fts(query, top_k=10)

        part = [score for i, score in raw if i not in exact]
        assert max(part) == min(exact.values()) / 2  # the threshold itself
        assert results == raw

    async def test_the_scale_is_half_the_lowest_exact_score_not_the_highest(self) -> None:
        """With two exact rows of unequal score, the part row scales to half of the lower one."""
        docs = [
            Doc("ex-high", "a-b"),
            Doc("ex-low", "a-b x x x"),
            Doc("part", "a b"),
            *fillers(3),
        ]
        async with open_store(docs) as store:
            raw = dict(await original_search(store, '"a-b" OR a OR b'))
            results = await store.search_fts("a-b", top_k=10)

        assert raw["ex-high"] > raw["ex-low"]
        assert raw["part"] > raw["ex-low"] / 2  # so the part row is scaled
        assert [i for i, _ in results] == ["ex-high", "ex-low", "part"]
        assert results[2][1] == raw["ex-low"] / 2

    async def test_the_scaled_highest_score_is_exactly_half_even_where_another_order_rounds_up(
        self,
    ) -> None:
        """``M * (m / (2 * M))`` is one unit in the last place above ``m / 2`` on this store."""
        docs = [
            Doc("ab", "a-b " + " ".join(["x"] * 6)),
            Doc("apart", "a b " + " ".join(["x"] * 7)),
            Doc("single", "x"),
        ]
        async with open_store(docs) as store:
            raw = dict(await original_search(store, '"a-b" OR a OR b'))
            results = await store.search_fts("a-b", top_k=10)

        m, big_m = raw["ab"], raw["apart"]
        assert big_m > m / 2
        assert big_m * (m / (2 * big_m)) > m / 2  # the order the formula must not use
        assert [i for i, _ in results] == ["ab", "apart"]
        assert results[1][1] == m / 2

    async def test_a_part_row_below_half_is_scaled_by_the_same_ratio(self) -> None:
        """The row ``a`` is already below ``m / 2`` raw, and is scaled like ``a b``."""
        docs = [Doc("ab", "a-b"), Doc("apart", "a b"), Doc("a", "a")]
        async with open_store(docs) as store:
            raw = dict(await original_search(store, '"a-b" OR a OR b'))
            results = dict(await store.search_fts("a-b", top_k=10))

        m, big_m = raw["ab"], raw["apart"]
        assert raw["a"] < m / 2 < big_m
        assert results["ab"] == m
        for thought_id in ("apart", "a"):
            assert math.isclose(
                results[thought_id], (raw[thought_id] / big_m) * (m / 2), rel_tol=1e-12
            )
        assert results["apart"] == m / 2

    async def test_scaled_scores_that_tie_keep_the_sql_order(self) -> None:
        """Rows ``z`` and ``a`` differ by one unit in the last place raw and tie scaled.

        The rows are not re-sorted by the scaled score and ``thought_id``: ``z`` stays
        before ``a`` as the statement ordered them.
        """
        words = ("a", "b", "c")

        def doc(thought_id: str, counts: tuple[int, int, int]) -> Doc:
            return Doc(
                thought_id,
                " ".join(
                    word for word, count in zip(words, counts, strict=True) for _ in range(count)
                ),
            )

        docs = [
            Doc("main", "a-b-c x"),
            *fillers(3),
            doc("z", (2, 3, 6)),
            doc("a", (2, 6, 3)),
            doc("best", (3, 3, 3)),
        ]
        expression = '"a-b-c" OR a OR b OR c'
        async with open_store(docs) as store:
            raw = await original_search(store, expression)
            results = await store.search_fts("a-b-c", top_k=10)

        raw_by_id = dict(raw)
        assert raw_by_id["z"] > raw_by_id["a"]
        assert [i for i, _ in results] == ["main", "best", "z", "a"]
        scaled = dict(results)
        assert scaled["z"] == scaled["a"]
        assert scaled["best"] == scaled["main"] / 2


class TestInsideTheFirstGroup:
    """The parts still weigh inside the first group, at half: ``own + 0.5 * parts``."""

    @pytest.mark.parametrize("query", ["a-b c", '"a-b c"?'], ids=["primary", "retry"])
    async def test_the_order_is_the_own_score_plus_half_the_parts(self, query: str) -> None:
        """``d0`` (``a-b`` and a part) leads ``d1`` (``c``), though ``c`` beats ``a-b`` alone.

        Half of the part's BM25 is enough to lift ``d0`` over ``d1``, so the order is not
        the exact expression's.
        """
        docs = [Doc("d0", "a-b x b"), Doc("d1", "x c"), Doc("d2", "x a")]
        async with open_store(docs) as store:
            exact = dict(await original_search(store, '"a-b" OR c'))
            parts = dict(await original_search(store, "a OR b"))
            results = await store.search_fts(query, top_k=10)

        assert exact["d1"] > exact["d0"]  # the order the exact expression alone would give
        assert exact["d0"] + 0.5 * parts["d0"] > exact["d1"]
        assert [i for i, _ in results] == ["d0", "d1", "d2"]
        assert results[0] == ("d0", exact["d0"] + 0.5 * parts["d0"])
        assert results[1] == ("d1", exact["d1"])


# ---------------------------------------------------------------------------
# search_hybrid on the eight-filler store
# ---------------------------------------------------------------------------


class TestHybridRanking:
    """The keyword arm's order carries into ``search_hybrid``."""

    async def test_the_exact_row_ranks_first_and_the_fused_scores_follow_the_arm(self) -> None:
        """With no vectors, default weights and one priority, a fused score is arm plus priority."""
        config = SearchConfig()
        fts_w = config.default_fts_weight
        priority_w = config.default_priority_weight
        active = fts_w + priority_w
        async with open_store(eight_filler_docs()) as store:
            arm = await store.search_fts(_QUERY, top_k=50)
            result = await store.search_hybrid(_QUERY, top_k=10)

        scores = [score for _, score in arm]
        low, high = min(scores), max(scores)
        priority_term = (priority_w / active) * config.priority_boost_p2
        expected = {
            thought_id: ((score - low) / (high - low)) * (fts_w / active) + priority_term
            for thought_id, score in arm
        }
        assert result.results[0][0] == "exact"
        assert [i for i, _ in result.results] == ["exact", "apart", "architected", "well"]
        assert len(result.results) == len(expected)
        for thought_id, fused in result.results:
            assert math.isclose(fused, expected[thought_id], rel_tol=1e-12)
        assert math.isclose(
            expected["apart"], 0.2686 * (fts_w / active) + priority_term, abs_tol=1e-3
        )
