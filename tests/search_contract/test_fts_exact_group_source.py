"""Every function on the half weight's path is pinned as fixed text.

A source edit between the caller's query and the statement the store runs can change a
score without touching any single binding the other tests read: a fragment rewritten for one
kind of filter, a part normalized after the identity, a result rounded on its way out. Each
such edit is one more place a narrower source check would have to name. So this file pins the
whole path instead. The texts below are the code of each function on it with its docstring
removed; a test parses the live function and compares the two syntax trees, so any edit that
changes behaviour or only the shape of the code fails, wherever in the function it is.

* ``fts_query.py``: the term identity, the de-duplication, the three expressions, the two
  that the bare query reads and the parts expression;
* ``retrieval.py``: the statement's builder, the request helper, the result reader and the
  scaler;
* ``search_fts`` itself, whole, so no statement around the calls (a guard on an assignment,
  a rebinding, a rewritten argument) can change what they receive; and, named apart for a
  clearer failure, its two calls to the request helper (the bare path and the retry) and
  every assignment to a name that feeds them.

The tests of behaviour stay: they say what the code must do, these say it is still the code
that was checked.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from engrava.infrastructure.sqlite.core import fts_query, retrieval

_TERM_IDENTITY = r"""
def _fts_term_identity(term: str) -> str:
    return term.translate(_ASCII_LOWERCASE_TABLE)
"""


_SPLIT_BARE_FTS_TERMS = r"""
def _split_bare_fts_terms(entries: Sequence[_BareFtsTerm]) -> tuple[list[str], list[str]]:
    emitted = {_fts_term_identity(entry.term) for entry in entries}
    terms: list[str] = []
    added: list[str] = []
    for entry in entries:
        terms.append(entry.term)
        for part in entry.parts:
            identity = _fts_term_identity(part)
            if identity not in emitted:
                emitted.add(identity)
                terms.append(part)
                added.append(part)
    return terms, added
"""


_BARE_FTS_EXPRESSIONS_WITH_PARTS = r"""
def _bare_fts_expressions_with_parts(query: str) -> tuple[str, str | None, str | None]:
    entries = [entry for token in query.split() for entry in _bare_fts_token_terms(token)]
    terms, added = _split_bare_fts_terms(entries)
    expanded = " OR ".join(terms)
    if not added:
        return expanded, None, None
    return expanded, " OR ".join(entry.term for entry in entries), " OR ".join(added)
"""


_BARE_FTS_EXPRESSIONS = r"""
def _bare_fts_expressions(query: str) -> tuple[str, str | None]:
    expanded, exact, _ = _bare_fts_expressions_with_parts(query)
    return expanded, exact
"""


_FTS_EXACT_EXPRESSION = r"""
def _fts_exact_expression(query: str) -> str | None:
    if _query_is_expert_syntax(query):
        return None
    return _bare_fts_expressions(query)[1]
"""


_FTS_PARTS_EXPRESSION = r"""
def _fts_parts_expression(query: str) -> str | None:
    if _query_is_expert_syntax(query):
        return None
    return _bare_fts_expressions_with_parts(query)[2]
"""


_FTS_SEARCH_SQL = r"""
def _fts_search_sql(*, grouped: bool, archived_sql: str, filter_sql: str) -> str:
    # bm25() returns negative values; negate so higher = more relevant.
    score_sql = (
        "CASE WHEN own.rid IS NULL THEN -bm25(thought_fts) "
        "ELSE own.score + ? * COALESCE(parts.score, 0) END AS score, "
        "own.rid IS NOT NULL AS exact_hit"
        if grouped
        else "-bm25(thought_fts) AS score"
    )
    # ``LIMIT -1 OFFSET 0`` is no limit. It keeps SQLite from flattening the two
    # subqueries into the outer join, where each one reopens its FTS5 ``MATCH`` for
    # every candidate row (measured on a store of 6000 thoughts: about 167 ms
    # without the hint and 5 ms with it). With the hint each runs at most once, and
    # the join compares rowids.
    join_sql = (
        "LEFT JOIN (SELECT rowid AS rid, -bm25(thought_fts) AS score FROM thought_fts "
        "WHERE thought_fts MATCH ? LIMIT -1 OFFSET 0) AS own ON own.rid = thought_fts.rowid "
        "LEFT JOIN (SELECT rowid AS rid, -bm25(thought_fts) AS score FROM thought_fts "
        "WHERE thought_fts MATCH ? LIMIT -1 OFFSET 0) AS parts ON parts.rid = thought_fts.rowid "
        if grouped
        else ""
    )
    order_sql = (
        "ORDER BY exact_hit DESC, score DESC, t.thought_id ASC "
        if grouped
        else "ORDER BY score DESC, t.thought_id ASC "
    )
    return (
        f"SELECT t.thought_id, {score_sql} "  # noqa: S608
        "FROM thought_fts "
        "JOIN thought t ON t.rowid = thought_fts.rowid "
        f"{join_sql}"
        "WHERE thought_fts MATCH ? "
        "AND (t.expires_at IS NULL OR t.expires_at > ?) "
        # Freshness floor: retired REFLECTIONs are excluded so a stale
        # synthesis does not out-rank fresh relevant thoughts.
        "AND NOT (t.thought_type = 'REFLECTION' AND t.lifecycle_status != 'ACTIVE')"
        # Archived-exclusion: forgotten (archived) thoughts leave the default
        # candidate set unless the caller opts in via include_archived.
        f"{archived_sql} "
        f"{filter_sql}"
        # Deterministic total order: the exact matches first (grouped only), then
        # the score, then canonical thought_id.
        f"{order_sql}"
        "LIMIT ?"
    )
"""


_FTS_SEARCH_REQUEST = r"""
def _fts_search_request(
    expression: str,
    exact: str | None,
    parts: str | None,
    *,
    archived_sql: str,
    filter_sql: str,
    tail: tuple[object, ...],
) -> tuple[str, tuple[object, ...]]:
    sql = _fts_search_sql(
        grouped=exact is not None, archived_sql=archived_sql, filter_sql=filter_sql
    )
    if exact is None:
        return sql, (expression, *tail)
    return sql, (_FTS_PART_WEIGHT, exact, parts, expression, *tail)
"""


_FTS_SEARCH_RESULTS = r"""
def _fts_search_results(rows: Iterable[sqlite3.Row], *, grouped: bool) -> list[tuple[str, float]]:
    fetched = list(rows)
    results = [(row["thought_id"], float(row["score"])) for row in fetched]
    if not grouped:
        return results
    return _scale_part_only_scores(results, [bool(row["exact_hit"]) for row in fetched])
"""


_SCALE_PART_ONLY_SCORES = r"""
def _scale_part_only_scores(
    results: Sequence[tuple[str, float]], exact_hits: Sequence[bool]
) -> list[tuple[str, float]]:
    exact_scores = [score for (_, score), hit in zip(results, exact_hits, strict=True) if hit]
    part_scores = [score for (_, score), hit in zip(results, exact_hits, strict=True) if not hit]
    if not exact_scores or not part_scores:
        return list(results)
    half_of_lowest_exact = min(exact_scores) / 2
    highest_part = max(part_scores)
    if highest_part <= half_of_lowest_exact:
        return list(results)
    return [
        (thought_id, score if hit else (score / highest_part) * half_of_lowest_exact)
        for (thought_id, score), hit in zip(results, exact_hits, strict=True)
    ]
"""


# ---------------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------------

_SEARCH_FTS = r"""
async def search_fts(
    self,
    query: str,
    top_k: int = 10,
    *,
    include_archived: bool = False,
    _filter_clause: tuple[str, list[object]] | None = None,
    _expiry_now: str | None = None,
) -> list[tuple[str, float]]:
    require_non_negative_bound("top_k", top_k)

    import time as _time
    from sqlite3 import OperationalError

    _t_start = _time.perf_counter()
    if not query or not query.strip():
        await self._core._metrics.record_search_latency(
            (_time.perf_counter() - _t_start) * 1000
        )
        return []

    if not self._core._fts_probed:
        await self._core._probe_fts()

    if not self._core._fts_available:
        await self._core._metrics.record_search_latency(
            (_time.perf_counter() - _t_start) * 1000
        )
        return []

    normalized_query = _normalize_fts_query(query)
    exact_query = _fts_exact_expression(query)
    parts_query = _fts_parts_expression(query)
    if not normalized_query:
        await self._core._metrics.record_search_latency(
            (_time.perf_counter() - _t_start) * 1000
        )
        return []

    filter_sql = ""
    filter_params: list[object] = []
    if _filter_clause is not None:
        filter_fragment, filter_params = _filter_clause
        filter_sql = f"AND {filter_fragment} "

    archived_sql = _archived_exclusion_sql(
        column="t.lifecycle_status",
        include_archived=include_archived,
    )
    now_iso = (
        _expiry_now
        if _expiry_now is not None
        else datetime.datetime.now(datetime.UTC).isoformat()
    )

    request_tail = (now_iso, *filter_params, top_k)

    try:
        cursor = await self._core._db.execute(
            *_fts_search_request(
                normalized_query,
                exact_query,
                parts_query,
                archived_sql=archived_sql,
                filter_sql=filter_sql,
                tail=request_tail,
            )
        )
        rows = await cursor.fetchall()
    except OperationalError as exc:
        self._core._fts_match_failure_count += 1
        logger.warning(
            "FTS MATCH failed for a query of length %d; retrying via "
            "sanitized bare-mode fallback [error type=%s, sqlite error=%s]",
            len(normalized_query),
            type(exc).__name__,
            getattr(exc, "sqlite_errorname", None),
        )
        fallback_query, fallback_exact_query, fallback_parts_query = (
            _bare_fts_expressions_with_parts(query)
        )
        if not fallback_query:
            await self._core._metrics.record_search_latency(
                (_time.perf_counter() - _t_start) * 1000
            )
            return []
        exact_query = fallback_exact_query
        try:
            cursor = await self._core._db.execute(
                *_fts_search_request(
                    fallback_query,
                    exact_query,
                    fallback_parts_query,
                    archived_sql=archived_sql,
                    filter_sql=filter_sql,
                    tail=request_tail,
                )
            )
            rows = await cursor.fetchall()
        except OperationalError as exc:
            logger.warning(
                "FTS bare-mode fallback also failed for a query of length %d; "
                "returning no FTS results [error type=%s, sqlite error=%s]",
                len(fallback_query),
                type(exc).__name__,
                getattr(exc, "sqlite_errorname", None),
            )
            await self._core._metrics.record_search_latency(
                (_time.perf_counter() - _t_start) * 1000
            )
            return []
    results = _fts_search_results(rows, grouped=exact_query is not None)
    await self._core._metrics.record_search_latency((_time.perf_counter() - _t_start) * 1000)
    return results
"""


_FUNCTIONS = (
    ("_fts_term_identity", fts_query, _TERM_IDENTITY),
    ("_split_bare_fts_terms", fts_query, _SPLIT_BARE_FTS_TERMS),
    ("_bare_fts_expressions_with_parts", fts_query, _BARE_FTS_EXPRESSIONS_WITH_PARTS),
    ("_bare_fts_expressions", fts_query, _BARE_FTS_EXPRESSIONS),
    ("_fts_exact_expression", fts_query, _FTS_EXACT_EXPRESSION),
    ("_fts_parts_expression", fts_query, _FTS_PARTS_EXPRESSION),
    ("_fts_search_sql", retrieval, _FTS_SEARCH_SQL),
    ("_fts_search_request", retrieval, _FTS_SEARCH_REQUEST),
    ("_fts_search_results", retrieval, _FTS_SEARCH_RESULTS),
    ("_scale_part_only_scores", retrieval, _SCALE_PART_ONLY_SCORES),
    ("search_fts", retrieval, _SEARCH_FTS),
)


def _module(module: object) -> ast.Module:
    return ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))  # type: ignore[attr-defined]


def _function(tree: ast.AST, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    found = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name
    ]
    assert len(found) == 1, name
    return found[0]


def _without_docstring(function: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
    body = list(function.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    function.body = body
    return function


@pytest.mark.parametrize(("name", "module", "expected"), _FUNCTIONS, ids=[f[0] for f in _FUNCTIONS])
def test_the_function_is_the_fixed_text(name: str, module: object, expected: str) -> None:
    """The live function, docstring removed, has the same syntax tree as the text above."""
    live = _without_docstring(_function(_module(module), name))
    assert ast.dump(live) == ast.dump(ast.parse(expected).body[0]), ast.unparse(live)


#: The ``fts_query`` helpers ``search_fts`` calls, imported into ``retrieval`` by their own names.
_IMPORTED_HELPERS = (
    "_bare_fts_expressions_with_parts",
    "_fts_exact_expression",
    "_fts_parts_expression",
    "_normalize_fts_query",
)


class TestRetrievalCallsThePinnedHelpers:
    """``search_fts`` reaches the pinned ``fts_query`` functions, not a local stand-in."""

    def test_each_helper_is_the_fts_query_function_itself(self) -> None:
        """A replacement object in ``retrieval`` fails here; the next check fails an alias."""
        for name in _IMPORTED_HELPERS:
            assert getattr(retrieval, name) is getattr(fts_query, name), name

    def test_the_import_names_them_and_nothing_else_binds_them(self) -> None:
        """One ``from ... fts_query import`` lists them unaliased; no other statement binds them."""
        tree = _module(retrieval)
        imports = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "engrava.infrastructure.sqlite.core.fts_query"
        ]
        assert len(imports) == 1
        assert [(alias.name, alias.asname) for alias in imports[0].names] == [
            (name, None) for name in _IMPORTED_HELPERS
        ]
        binders = [
            node
            for node in ast.walk(tree)
            if node is not imports[0]
            and (
                (
                    isinstance(node, ast.Import | ast.ImportFrom)
                    and any(
                        (alias.asname or alias.name) in _IMPORTED_HELPERS or alias.name == "*"
                        for alias in node.names
                    )
                )
                or (
                    isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                    and node.name in _IMPORTED_HELPERS
                )
                or (
                    isinstance(node, ast.Name)
                    and isinstance(node.ctx, ast.Store | ast.Del)
                    and node.id in _IMPORTED_HELPERS
                )
            )
        ]
        assert binders == []


def _binders(tree: ast.AST, name: str) -> list[ast.AST]:
    """Every node of ``tree`` that binds ``name``: as a name, an attribute, a def or an import."""
    return [
        node
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, ast.Store | ast.Del)
        )
        or (
            isinstance(node, ast.Attribute)
            and node.attr == name
            and isinstance(node.ctx, ast.Store | ast.Del)
        )
        or (
            isinstance(
                node,
                ast.FunctionDef
                | ast.AsyncFunctionDef
                | ast.ClassDef
                | ast.ExceptHandler
                | ast.MatchAs
                | ast.MatchStar,
            )
            and getattr(node, "name", None) == name
        )
        or (
            isinstance(node, ast.Import | ast.ImportFrom)
            and any((alias.asname or alias.name.split(".")[0]) == name for alias in node.names)
        )
    ]


@pytest.mark.parametrize(("name", "module", "expected"), _FUNCTIONS, ids=[f[0] for f in _FUNCTIONS])
def test_the_definition_is_the_only_binding_of_its_name(
    name: str, module: object, expected: str
) -> None:
    """In its own module, the pinned ``def`` is the one statement that binds the name.

    So the name cannot be rebound to a wrapper after the definition, under another name or
    through an attribute, which the fixed-text check of the ``def`` alone would not see.
    """
    del expected
    tree = _module(module)
    binders = _binders(tree, name)
    assert len(binders) == 1, [ast.unparse(node)[:80] for node in binders]
    assert isinstance(binders[0], ast.FunctionDef | ast.AsyncFunctionDef)
    assert not [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
    ]


#: The two calls to the request helper in ``search_fts``, as text.
_PRIMARY_CALL = (
    "_fts_search_request(normalized_query, exact_query, parts_query, "
    "archived_sql=archived_sql, filter_sql=filter_sql, tail=request_tail)"
)
_RETRY_CALL = (
    "_fts_search_request(fallback_query, exact_query, fallback_parts_query, "
    "archived_sql=archived_sql, filter_sql=filter_sql, tail=request_tail)"
)

#: Every assignment in ``search_fts`` to a name that feeds those calls, in source order. The
#: caller's ``query`` is among the names and has none: it is the parameter, never rebound.
_ASSIGNMENTS = [
    "normalized_query = _normalize_fts_query(query)",
    "exact_query = _fts_exact_expression(query)",
    "parts_query = _fts_parts_expression(query)",
    "filter_sql = ''",
    "filter_sql = f'AND {filter_fragment} '",
    (
        "archived_sql = _archived_exclusion_sql(column='t.lifecycle_status', "
        "include_archived=include_archived)"
    ),
    "request_tail = (now_iso, *filter_params, top_k)",
    (
        "fallback_query, fallback_exact_query, fallback_parts_query = "
        "_bare_fts_expressions_with_parts(query)"
    ),
    "exact_query = fallback_exact_query",
]

_FEEDING_NAMES = {
    "query",
    "normalized_query",
    "exact_query",
    "parts_query",
    "fallback_query",
    "fallback_exact_query",
    "fallback_parts_query",
    "archived_sql",
    "filter_sql",
    "request_tail",
}


def _bound_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Tuple | ast.List):
        return [name for element in target.elts for name in _bound_names(element)]
    return []


class TestSearchFtsFeedsTheRequestHelperWhatItShould:
    """The two calls, and every assignment to a name they read, are fixed text."""

    def test_the_two_calls_to_the_request_helper_are_the_fixed_text(self) -> None:
        """The bare path's call, then the retry's, as text: no argument is wrapped or rewritten."""
        function = _function(_module(retrieval), "search_fts")
        calls = sorted(
            (
                node
                for node in ast.walk(function)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_fts_search_request"
            ),
            key=lambda node: node.lineno,
        )
        assert [ast.unparse(call) for call in calls] == [
            ast.unparse(ast.parse(_PRIMARY_CALL, mode="eval").body),
            ast.unparse(ast.parse(_RETRY_CALL, mode="eval").body),
        ]

    def test_every_assignment_to_a_feeding_name_is_the_fixed_text(self) -> None:
        """Listed by its text, in source order; no other statement binds one of the names."""
        function = _function(_module(retrieval), "search_fts")
        assigned = sorted(
            (
                node
                for node in ast.walk(function)
                if isinstance(node, ast.Assign)
                and any(
                    name in _FEEDING_NAMES
                    for target in node.targets
                    for name in _bound_names(target)
                )
            ),
            key=lambda node: node.lineno,
        )
        assert [ast.unparse(node) for node in assigned] == [
            ast.unparse(ast.parse(text).body[0]) for text in _ASSIGNMENTS
        ]
        # Nothing else binds those names (a loop, a walrus, a ``with``, an augmented assignment).
        bindings = sorted(
            (node.id, node.lineno)
            for node in ast.walk(function)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store | ast.Del)
            and node.id in _FEEDING_NAMES
        )
        through_assignments = sorted(
            (name.id, statement.lineno)
            for statement in assigned
            for target in statement.targets
            for name in ast.walk(target)
            if isinstance(name, ast.Name)
        )
        assert bindings == through_assignments
