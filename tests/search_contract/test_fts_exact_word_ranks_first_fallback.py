"""The bare fallback groups by its own exact expression, like a bare query.

A query FTS5 rejects on its first attempt is retried once through the bare path. When the
retry's bare normalization adds the parts of a hyphenated word, it groups by the fallback's
own terms: the rows its own words match come first, each weighing its parts at half, the
part-only rows follow, their scores scaled when needed.

On the eight-filler store three inputs make the first attempt fail (``"well-architected"?``,
``well-architected AND`` and ``content:well-architected``); each must return the exact row
first, at ``top_k=1`` too, count one failure per call, and bind the retry's three
expressions (the exact one, the parts alone and the whole) byte for byte. ``"?"?`` leaves
no term and runs no second statement, and an unclosed quote succeeds on the first attempt
through the bare path.

Everything runs against in-memory SQLite.
"""

from __future__ import annotations

from typing import NamedTuple

import pytest

from tests.search_contract.exact_rank_support import (
    PART_WEIGHT,
    StatementTrace,
    bound,
    eight_filler_docs,
    limits,
    open_store,
    original_search,
)

_EXPANDED = '"well-architected" OR well OR architected'
_PARTS = "well OR architected"


class Rejected(NamedTuple):
    """An input FTS5 rejects, and the retry's expressions.

    Args:
        query: The raw query.
        own: The retry's exact expression, bound after the weight.
        expanded: The retry's expanded expression, bound after the parts expression.
    """

    query: str
    own: str
    expanded: str


_REJECTED: tuple[Rejected, ...] = (
    Rejected('"well-architected"?', '"well-architected"', _EXPANDED),
    Rejected(
        "well-architected AND",
        '"well-architected" OR "AND"',
        '"well-architected" OR well OR architected OR "AND"',
    ),
    Rejected(
        "content:well-architected",
        'content OR "well-architected"',
        'content OR "well-architected" OR well OR architected',
    ),
)


class TestFallback:
    """The retry's order, ``LIMIT``, scores, counter and bound expressions."""

    @pytest.mark.parametrize("case", _REJECTED, ids=lambda case: case.query)
    async def test_the_exact_row_comes_first_with_the_primary_paths_scores(
        self, case: Rejected
    ) -> None:
        """The retry returns what the bare query ``well-architected`` returns."""
        async with open_store(eight_filler_docs()) as store:
            raw = dict(await original_search(store, _EXPANDED))
            expected = await store.search_fts("well-architected", top_k=10)
            trace = StatementTrace(store)
            with trace.recording():
                results = await store.search_fts(case.query, top_k=10)

        assert store.fts_match_failure_count == 1
        assert results == expected
        assert [i for i, _ in results] == ["exact", "apart", "architected", "well"]
        assert results[0][1] == raw["exact"]
        assert max(score for _, score in results[1:]) == raw["exact"] / 2
        assert [bound(params) for _, params in trace.calls[1:]] == [
            (PART_WEIGHT, case.own, _PARTS, case.expanded)
        ]

    @pytest.mark.parametrize("case", _REJECTED, ids=lambda case: case.query)
    async def test_top_k_of_one_returns_the_exact_row_and_counts_one_failure(
        self, case: Rejected
    ) -> None:
        """A part-only row never takes the single slot; the failure is counted once."""
        async with open_store(eight_filler_docs()) as store:
            raw = dict(await original_search(store, _EXPANDED))
            results = await store.search_fts(case.query, top_k=1)

        assert store.fts_match_failure_count == 1
        assert results == [("exact", raw["exact"])]

    @pytest.mark.parametrize("case", _REJECTED, ids=lambda case: case.query)
    async def test_the_retry_binds_the_three_expressions_and_its_own_limit(
        self, case: Rejected
    ) -> None:
        """Two statements run: the failed first attempt, then the grouped retry."""
        async with open_store(eight_filler_docs()) as store:
            trace = StatementTrace(store)
            with trace.recording():
                await store.search_fts(case.query, top_k=3)

        assert len(trace.calls) == 2
        retry_sql, retry_params = trace.calls[1]
        assert bound(retry_params) == (PART_WEIGHT, case.own, _PARTS, case.expanded)
        assert retry_params[-1] == 3
        assert retry_sql.count("MATCH") == 3
        assert limits(retry_sql) == ["-1", "-1", "?"]

    async def test_a_query_with_no_term_left_returns_nothing_without_a_second_statement(
        self,
    ) -> None:
        """``"?"?`` fails once, leaves no bare term, and returns ``[]``."""
        async with open_store(eight_filler_docs()) as store:
            trace = StatementTrace(store)
            with trace.recording():
                results = await store.search_fts('"?"?', top_k=10)

        assert results == []
        assert store.fts_match_failure_count == 1
        assert len(trace.calls) == 1

    async def test_an_unclosed_quote_succeeds_on_the_first_attempt_through_the_bare_path(
        self,
    ) -> None:
        """``"well-architected`` is bare, so it groups on the first attempt, with no failure."""
        async with open_store(eight_filler_docs()) as store:
            raw = dict(await original_search(store, _EXPANDED))
            trace = StatementTrace(store)
            with trace.recording():
                wide = await store.search_fts('"well-architected', top_k=10)
                narrow = await store.search_fts('"well-architected', top_k=1)

        assert store.fts_match_failure_count == 0
        assert [i for i, _ in wide] == ["exact", "apart", "architected", "well"]
        assert narrow == [("exact", raw["exact"])]
        assert all(bound(params).exact == '"well-architected"' for _, params in trace.calls)
        assert wide[0][1] == raw["exact"]
