"""The expanded, the exact and the parts expression of a bare keyword query.

A bare query whose expression gains parts (``well-architected`` also searches ``well``
and ``architected``) is grouped by an *exact expression*: the query's own terms
OR-joined, in order, with repeats, case and prefix markers, and without any added part.
The rows that expression matches are weighed by a *parts expression*: the added parts
alone, OR-joined as the expanded expression holds them. A private helper gives all
three and gives the last two only when at least one part was added. The public
normalizers keep their own outputs, byte for byte.

Pure string tests: no store, no SQLite.
"""

from __future__ import annotations

from typing import NamedTuple

import pytest

from engrava.infrastructure.sqlite.core.fts_query import (
    _bare_fts_expressions,
    _bare_fts_expressions_with_parts,
    _fts_exact_expression,
    _fts_parts_expression,
)
from engrava.infrastructure.sqlite.engrava_core import (
    _normalize_fts_query,
    _normalize_fts_query_bare,
)

_EXPANDED = '"well-architected" OR well OR architected'


class Shape(NamedTuple):
    """A bare query, the expression it runs, its exact expression and its parts.

    Args:
        query: The raw query.
        expanded: The expression the bare path runs.
        exact: The query's own terms OR-joined, or ``None`` when no part is added.
        parts: The added parts alone, OR-joined, or ``None`` when no part is added.
    """

    query: str
    expanded: str
    exact: str | None
    parts: str | None


#: Queries that add a part. The exact expression is the query's own terms, in order,
#: repeats, case and prefix markers kept; the parts expression is the added parts alone,
#: in the order and format the expanded expression holds them.
_EXPANDING: tuple[Shape, ...] = (
    Shape(
        "metrics-router cutover",
        '"metrics-router" OR metrics OR router OR cutover',
        '"metrics-router" OR cutover',
        "metrics OR router",
    ),
    Shape(
        "metrics-rout*",
        '"metrics-rout"* OR metrics OR rout*',
        '"metrics-rout"*',
        "metrics OR rout*",
    ),
    Shape("snake_case", "snake_case OR snake OR case", "snake_case", "snake OR case"),
    Shape("a-OR-b", '"a-OR-b" OR a OR "OR" OR b', '"a-OR-b"', 'a OR "OR" OR b'),
    Shape(
        "router metrics-router",
        'router OR "metrics-router" OR metrics',
        'router OR "metrics-router"',
        "metrics",
    ),
    Shape("foo-*bar", '"foo-*bar" OR foo OR bar', '"foo-*bar"', "foo OR bar"),
    Shape("a-*-b", '"a-*-b" OR a OR b', '"a-*-b"', "a OR b"),
    Shape("a*-*", '"a*-"* OR a*', '"a*-"*', "a*"),
    Shape("a-b a-b", '"a-b" OR a OR b OR "a-b"', '"a-b" OR "a-b"', "a OR b"),
    Shape(
        "Foo-bar foo-BAR",
        '"Foo-bar" OR Foo OR bar OR "foo-BAR"',
        '"Foo-bar" OR "foo-BAR"',
        "Foo OR bar",
    ),
    Shape("x-y* y", '"x-y"* OR x OR y* OR y', '"x-y"* OR y', "x OR y*"),
    Shape("well-architected", _EXPANDED, '"well-architected"', "well OR architected"),
)

#: Queries that add no part: no separator, only separators, separate words, or every
#: part already a term (``a-b A B``).
_NOT_EXPANDING: tuple[Shape, ...] = (
    Shape("well", "well", None, None),
    Shape("a-b A B", '"a-b" OR A OR B', None, None),
    Shape("foo foo bar", "foo OR foo OR bar", None, None),
    Shape("--", "", None, None),
    Shape("metrics router", "metrics OR router", None, None),
    Shape("neur*", "neur*", None, None),
    Shape("__", "__", None, None),
)


class TestNormalizers:
    """The helper gives the expressions; the public names keep their own outputs."""

    @pytest.mark.parametrize("shape", _EXPANDING + _NOT_EXPANDING, ids=lambda shape: shape.query)
    def test_helper_gives_the_expanded_the_exact_and_the_parts_expression(
        self, shape: Shape
    ) -> None:
        """The exact and the parts expression are given only when at least one part was added."""
        assert _bare_fts_expressions(shape.query) == (shape.expanded, shape.exact)
        assert _bare_fts_expressions_with_parts(shape.query) == (
            shape.expanded,
            shape.exact,
            shape.parts,
        )

    @pytest.mark.parametrize("shape", _EXPANDING + _NOT_EXPANDING, ids=lambda shape: shape.query)
    def test_public_normalizers_keep_their_outputs(self, shape: Shape) -> None:
        """Both public names return the expanded expression, as before the helper."""
        assert _normalize_fts_query(shape.query) == shape.expanded
        assert _normalize_fts_query_bare(shape.query) == shape.expanded

    def test_an_expert_query_keeps_its_own_output_on_each_name(self) -> None:
        """``"x" REQ-FUNC*`` is expert for the first name and bare for the second."""
        assert _normalize_fts_query('"x" REQ-FUNC*') == '"x" "REQ-FUNC"*'
        assert _normalize_fts_query_bare('"x" REQ-FUNC*') == 'x OR "REQ-FUNC"* OR REQ OR FUNC*'
        assert _bare_fts_expressions('"x" REQ-FUNC*') == (
            'x OR "REQ-FUNC"* OR REQ OR FUNC*',
            'x OR "REQ-FUNC"*',
        )

    @pytest.mark.parametrize("shape", _EXPANDING + _NOT_EXPANDING, ids=lambda shape: shape.query)
    def test_the_first_attempts_exact_expression_is_the_helpers(self, shape: Shape) -> None:
        """A bare query is grouped by the helper's exact expression."""
        assert _fts_exact_expression(shape.query) == shape.exact

    @pytest.mark.parametrize("shape", _EXPANDING + _NOT_EXPANDING, ids=lambda shape: shape.query)
    def test_the_first_attempts_parts_expression_is_the_helpers(self, shape: Shape) -> None:
        """A bare query's exact group is weighed by the helper's parts expression."""
        assert _fts_parts_expression(shape.query) == shape.parts

    @pytest.mark.parametrize("shape", _EXPANDING, ids=lambda shape: shape.query)
    def test_the_expanded_terms_are_the_own_terms_and_the_parts(self, shape: Shape) -> None:
        """Nothing is lost or repeated: the two expressions together hold every term once more."""
        expanded, exact, parts = _bare_fts_expressions_with_parts(shape.query)
        assert exact is not None
        assert parts is not None
        own_terms = exact.split(" OR ")
        part_terms = parts.split(" OR ")
        expanded_terms = expanded.split(" OR ")
        assert sorted(own_terms + part_terms) == sorted(expanded_terms)

    @pytest.mark.parametrize(
        "query", ['"metrics-router"', "REQ-FUNC AND well-known", "content:well-known", '"a-b" c_d']
    )
    def test_an_expert_query_has_no_exact_or_parts_expression(self, query: str) -> None:
        """An expert query is never grouped."""
        assert _fts_exact_expression(query) is None
        assert _fts_parts_expression(query) is None
