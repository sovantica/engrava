"""The expanded and the exact expression of a bare keyword query.

A bare query whose expression gains parts (``well-architected`` also searches ``well``
and ``architected``) is grouped by an *exact expression*: the query's own terms
OR-joined, in order, with repeats, case and prefix markers, and without any added part.
A private helper gives both expressions and gives the exact one only when at least one
part was added. The public normalizers keep their own outputs, byte for byte.

Pure string tests: no store, no SQLite.
"""

from __future__ import annotations

from typing import NamedTuple

import pytest

from engrava.infrastructure.sqlite.core.fts_query import (
    _bare_fts_expressions,
    _fts_exact_expression,
)
from engrava.infrastructure.sqlite.engrava_core import (
    _normalize_fts_query,
    _normalize_fts_query_bare,
)

_EXPANDED = '"well-architected" OR well OR architected'


class Shape(NamedTuple):
    """A bare query, the expression it runs, and its exact expression.

    Args:
        query: The raw query.
        expanded: The expression the bare path runs.
        exact: The query's own terms OR-joined, or ``None`` when no part is added.
    """

    query: str
    expanded: str
    exact: str | None


#: Queries that add a part. The exact expression is the query's own terms, in order,
#: repeats, case and prefix markers kept.
_EXPANDING: tuple[Shape, ...] = (
    Shape(
        "metrics-router cutover",
        '"metrics-router" OR metrics OR router OR cutover',
        '"metrics-router" OR cutover',
    ),
    Shape("metrics-rout*", '"metrics-rout"* OR metrics OR rout*', '"metrics-rout"*'),
    Shape("snake_case", "snake_case OR snake OR case", "snake_case"),
    Shape("a-OR-b", '"a-OR-b" OR a OR "OR" OR b', '"a-OR-b"'),
    Shape(
        "router metrics-router",
        'router OR "metrics-router" OR metrics',
        'router OR "metrics-router"',
    ),
    Shape("foo-*bar", '"foo-*bar" OR foo OR bar', '"foo-*bar"'),
    Shape("a-*-b", '"a-*-b" OR a OR b', '"a-*-b"'),
    Shape("a*-*", '"a*-"* OR a*', '"a*-"*'),
    Shape("a-b a-b", '"a-b" OR a OR b OR "a-b"', '"a-b" OR "a-b"'),
    Shape("Foo-bar foo-BAR", '"Foo-bar" OR Foo OR bar OR "foo-BAR"', '"Foo-bar" OR "foo-BAR"'),
    Shape("x-y* y", '"x-y"* OR x OR y* OR y', '"x-y"* OR y'),
    Shape("well-architected", _EXPANDED, '"well-architected"'),
)

#: Queries that add no part: no separator, only separators, separate words, or every
#: part already a term (``a-b A B``).
_NOT_EXPANDING: tuple[Shape, ...] = (
    Shape("well", "well", None),
    Shape("a-b A B", '"a-b" OR A OR B', None),
    Shape("foo foo bar", "foo OR foo OR bar", None),
    Shape("--", "", None),
    Shape("metrics router", "metrics OR router", None),
    Shape("neur*", "neur*", None),
    Shape("__", "__", None),
)


class TestNormalizers:
    """The helper gives both expressions; the public names keep their own outputs."""

    @pytest.mark.parametrize("shape", _EXPANDING + _NOT_EXPANDING, ids=lambda shape: shape.query)
    def test_helper_gives_the_expanded_and_the_exact_expression(self, shape: Shape) -> None:
        """The exact expression is given only when at least one part was added."""
        assert _bare_fts_expressions(shape.query) == (shape.expanded, shape.exact)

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

    @pytest.mark.parametrize(
        "query", ['"metrics-router"', "REQ-FUNC AND well-known", "content:well-known", '"a-b" c_d']
    )
    def test_an_expert_query_has_no_exact_expression(self, query: str) -> None:
        """An expert query is never grouped."""
        assert _fts_exact_expression(query) is None
