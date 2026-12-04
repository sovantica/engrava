"""The grouped keyword statement: its complete text, its plan, and the literal weight.

The grouped statement scores an exact-group row ``own + ? * COALESCE(parts, 0)``. A change
anywhere in its text can alter a score without touching the bindings or the oracle's
inputs: an eligibility predicate in a join's ``ON``, a collation on the ``thought_id``
order, a hint dropped, a weight that depends on the environment. So the tests here pin:

* the complete traced SQL text against a template written out below, whose only slots are
  the outer ``WHERE``'s archived fragment and caller fragment, for the bare path and the
  fallback, archived thoughts excluded and admitted, and no caller filter, a priority
  filter and a compiled metadata filter (``$.team``);
* the rows a filter admits, a ``REFLECTION`` among them: an exact match that also holds a
  part is returned with its weighted score;
* the two hints (``LIMIT -1 OFFSET 0``) in the submitted text, and the plan of this build;
* the source: both paths submit what the request helper returns, unchanged (the builder, the
  request helper and the calls to it are pinned as fixed text in
  ``test_fts_exact_group_source.py``);
* the weight: a literal ``0.5`` at module level, bound by name (the request helper that binds
  it is pinned there too, and nothing in the pinned functions reads the environment).

Everything runs against in-memory SQLite.
"""

from __future__ import annotations

import ast
import pathlib
import re
import sqlite3
from typing import NamedTuple

import pytest

from engrava.domain.enums import Priority, ThoughtType
from engrava.domain.models.filters import FieldOp, FieldPredicate, MetadataFilter
from engrava.infrastructure.sqlite.core import retrieval
from engrava.infrastructure.sqlite.core.retrieval import (
    _archived_exclusion_sql,
    _compile_scoped_search_predicate,
)
from tests.search_contract.exact_rank_support import (
    PART_WEIGHT,
    Doc,
    StatementTrace,
    bound,
    expected_grouped,
    fillers,
    limits,
    mark,
    open_store,
    original_search,
)

#: The grouped statement, written out. ``{archived}`` is the archived-exclusion fragment the
#: outer ``WHERE`` takes and ``{caller}`` the caller's fragment as ``search_fts`` glues it on
#: (``AND <fragment> ``, or nothing). There are no other slots.
_TEMPLATE = (
    "SELECT t.thought_id, "
    "CASE WHEN own.rid IS NULL THEN -bm25(thought_fts) "
    "ELSE own.score + ? * COALESCE(parts.score, 0) END AS score, "
    "own.rid IS NOT NULL AS exact_hit "
    "FROM thought_fts "
    "JOIN thought t ON t.rowid = thought_fts.rowid "
    "LEFT JOIN (SELECT rowid AS rid, -bm25(thought_fts) AS score FROM thought_fts "
    "WHERE thought_fts MATCH ? LIMIT -1 OFFSET 0) AS own ON own.rid = thought_fts.rowid "
    "LEFT JOIN (SELECT rowid AS rid, -bm25(thought_fts) AS score FROM thought_fts "
    "WHERE thought_fts MATCH ? LIMIT -1 OFFSET 0) AS parts ON parts.rid = thought_fts.rowid "
    "WHERE thought_fts MATCH ? "
    "AND (t.expires_at IS NULL OR t.expires_at > ?) "
    "AND NOT (t.thought_type = 'REFLECTION' AND t.lifecycle_status != 'ACTIVE')"
    "{archived} "
    "{caller}"
    "ORDER BY exact_hit DESC, score DESC, t.thought_id ASC "
    "LIMIT ?"
)

#: The score and flag columns, and the ``ORDER BY`` clause, as the statement must hold them.
_SCORE_COLUMNS = (
    "CASE WHEN own.rid IS NULL THEN -bm25(thought_fts) "
    "ELSE own.score + ? * COALESCE(parts.score, 0) END AS score, "
    "own.rid IS NOT NULL AS exact_hit"
)
_ORDER_BY = "ORDER BY exact_hit DESC, score DESC, t.thought_id ASC LIMIT ?"

_OWN = '"a-b" OR c'
_PARTS = "a OR b"
_EXPANDED = '"a-b" OR a OR b OR c'
_TOP_K = 7

_TEAM = {"team": "alpha"}


def _docs() -> list[Doc]:
    """Return the rows: exact matches that hold a part, one a ``REFLECTION``, one archived.

    ``p``, ``refl`` and ``arch`` each hold an own term of ``a-b c`` (``c``) and a part
    (``a``); ``outside`` is the same but belongs to another team and another priority, so
    each filter excludes it.
    """
    return [
        Doc("p", "c a x", metadata=_TEAM),
        Doc("q", "a-b c x", metadata=_TEAM),
        Doc("r", "a-b x x", metadata=_TEAM),
        Doc("refl", "c a y", thought_type=ThoughtType.REFLECTION, metadata=_TEAM),
        Doc("arch", "c a w", metadata=_TEAM),
        Doc("outside", "c a z", priority=Priority.P1, metadata={"team": "beta"}),
        *fillers(8),
    ]


class Caller(NamedTuple):
    """A caller filter as ``search_hybrid`` compiles it, or none.

    Args:
        name: The case's id.
        clause: The compiled ``(fragment, params)``, or ``None`` for no filter.
    """

    name: str
    clause: tuple[str, list[object]] | None


def _compiled(
    *, filters: MetadataFilter | None = None, priority: str | None = None
) -> tuple[str, list[object]]:
    """Compile a caller filter the way the retrieval path does, for the aliased ``thought``."""
    clause = _compile_scoped_search_predicate(
        filters,
        None,
        thought_type=None,
        lifecycle_status=None,
        priority=priority,
        metadata_column="t.metadata_json",
        enum_column_prefix="t.",
    )
    assert clause is not None
    return clause


_CALLERS = (
    Caller("no-filter", None),
    Caller("priority-filter", _compiled(priority="P2")),
    Caller(
        "metadata-filter",
        _compiled(filters=MetadataFilter([FieldPredicate("$.team", FieldOp.EQ, "alpha")])),
    ),
)

_PATHS = pytest.mark.parametrize("retry", [False, True], ids=["primary", "retry"])
_ADMITTED = pytest.mark.parametrize(
    "include_archived", [False, True], ids=["archived-excluded", "archived-admitted"]
)
_CALLER = pytest.mark.parametrize("caller", _CALLERS, ids=lambda caller: caller.name)


def _query(*, retry: bool) -> str:
    """Return ``a-b c`` as a bare query, or as the input the bare fallback retries."""
    return '"a-b c"?' if retry else "a-b c"


def _expected_text(*, include_archived: bool, caller: Caller) -> str:
    """Fill the template's two slots with the compiled fragments."""
    archived = _archived_exclusion_sql(
        column="t.lifecycle_status", include_archived=include_archived
    )
    fragment = "" if caller.clause is None else f"AND {caller.clause[0]} "
    return _TEMPLATE.format(archived=archived, caller=fragment)


class PlanNode(NamedTuple):
    """One row of ``EXPLAIN QUERY PLAN``.

    Args:
        node: The row's id.
        parent: The id of its parent row, ``0`` for the top level.
        detail: The row's text.
    """

    node: int
    parent: int
    detail: str


async def _run(
    *, retry: bool, include_archived: bool, caller: Caller, analyze: bool = False
) -> tuple[list[tuple[str, float]], StatementTrace, list[PlanNode], str]:
    """Search ``a-b c`` once and return the results, the trace, the plan and the SQLite version.

    Args:
        retry: ``True`` to send the query through the bare fallback.
        include_archived: Whether archived thoughts are admitted.
        caller: The caller filter.
        analyze: ``True`` to run ``ANALYZE`` on the fixture before the search, so the planner
            works from statistics.

    Returns:
        The results (already checked against the oracle), the trace, the plan's rows and the
        SQLite version.
    """
    async with open_store(_docs()) as store:
        await mark(store, "arch", lifecycle_status="ARCHIVED")
        if analyze:
            await store._db.execute("ANALYZE")
            await store._db.commit()
        trace = StatementTrace(store)
        with trace.recording():
            results = await store.search_fts(
                _query(retry=retry),
                top_k=_TOP_K,
                include_archived=include_archived,
                _filter_clause=caller.clause,
            )
        sql, params = trace.calls[-1]
        rows = await (await store._db.execute(f"EXPLAIN QUERY PLAN {sql}", params)).fetchall()
        expected = await expected_grouped(
            store,
            _OWN,
            _PARTS,
            _EXPANDED,
            _TOP_K,
            include_archived=include_archived,
            filter_clause=caller.clause,
        )
        assert results == expected
    plan = [PlanNode(int(row[0]), int(row[1]), str(row[3])) for row in rows]
    return results, trace, plan, sqlite3.sqlite_version


class TestTheStatementText:
    """The complete SQL text is the template with the two compiled fragments in its slots."""

    @_PATHS
    @_ADMITTED
    @_CALLER
    async def test_the_traced_text_equals_the_template(
        self, caller: Caller, *, include_archived: bool, retry: bool
    ) -> None:
        """Twelve cases: path, archived thoughts, and no filter, a priority or a metadata filter."""
        _, trace, _, _ = await _run(retry=retry, include_archived=include_archived, caller=caller)

        sql, params = trace.calls[-1]
        assert sql == _expected_text(include_archived=include_archived, caller=caller)
        filter_params = [] if caller.clause is None else caller.clause[1]
        assert len(trace.calls) == (2 if retry else 1)
        assert bound(params) == (PART_WEIGHT, _OWN, _PARTS, _EXPANDED)
        assert isinstance(params[4], str)  # the expiry instant
        assert list(params[5:-1]) == filter_params
        assert params[-1] == _TOP_K

    @_PATHS
    @_ADMITTED
    @_CALLER
    async def test_the_score_columns_and_the_order_by_are_the_fixed_text(
        self, caller: Caller, *, include_archived: bool, retry: bool
    ) -> None:
        """Named apart from the template: the ``CASE`` and the clause that orders the rows."""
        _, trace, _, _ = await _run(retry=retry, include_archived=include_archived, caller=caller)

        sql = trace.calls[-1][0]
        assert _SCORE_COLUMNS in sql
        assert sql.count("ORDER BY") == 1
        assert sql.endswith(_ORDER_BY)

    @_PATHS
    @_ADMITTED
    @_CALLER
    async def test_both_hints_are_in_the_text_and_the_outer_limit_carries_top_k(
        self, caller: Caller, *, include_archived: bool, retry: bool
    ) -> None:
        """``LIMIT -1 OFFSET 0`` in each subquery; the last ``LIMIT`` is the bound ``top_k``."""
        _, trace, _, _ = await _run(retry=retry, include_archived=include_archived, caller=caller)

        sql, params = trace.calls[-1]
        assert sql.count("WHERE thought_fts MATCH ? LIMIT -1 OFFSET 0) AS own ON") == 1
        assert sql.count("WHERE thought_fts MATCH ? LIMIT -1 OFFSET 0) AS parts ON") == 1
        assert sql.count("LIMIT -1 OFFSET 0") == 2
        assert sql.endswith("LIMIT ?")
        assert params[-1] == _TOP_K
        # A compiled metadata filter's key lookup brings a ``LIMIT 1`` of its own.
        extra = ["1"] if caller.name == "metadata-filter" else []
        assert limits(sql) == ["-1", "-1", *extra, "?"]


class TestTheFilteredRows:
    """A row the filter admits keeps its weighted score, a ``REFLECTION`` among them."""

    @_PATHS
    @_ADMITTED
    @_CALLER
    async def test_an_exact_match_that_holds_a_part_is_returned_with_its_weighted_score(
        self, caller: Caller, *, include_archived: bool, retry: bool
    ) -> None:
        """``p`` and the ``REFLECTION`` hold ``c`` and ``a``: each scores ``own + 0.5 * parts``."""
        results, _, _, _ = await _run(retry=retry, include_archived=include_archived, caller=caller)
        async with open_store(_docs()) as store:
            await mark(store, "arch", lifecycle_status="ARCHIVED")
            own = dict(
                await original_search(
                    store, _OWN, include_archived=include_archived, filter_clause=caller.clause
                )
            )
            parts = dict(
                await original_search(
                    store, _PARTS, include_archived=include_archived, filter_clause=caller.clause
                )
            )

        by_id = dict(results)
        weighted = ["p", "refl", *(["arch"] if include_archived else [])]
        for thought_id in weighted:
            assert parts[thought_id] > 0
            assert by_id[thought_id] == own[thought_id] + 0.5 * parts[thought_id], thought_id
            assert by_id[thought_id] > own[thought_id]
        assert ("outside" in by_id) == (caller.clause is None)
        assert ("arch" in by_id) == include_archived


_ANALYZED = pytest.mark.parametrize("analyze", [False, True], ids=["plain", "analyzed"])


def _subtree(plan: list[PlanNode], root: int) -> set[int]:
    """Return the ids of ``root`` and of every row below it."""
    found = {root}
    grew = True
    while grew:
        grew = False
        for node in plan:
            if node.parent in found and node.node not in found:
                found.add(node.node)
                grew = True
    return found


class TestThePlan:
    """The plan of this build: each subquery is materialized, not looked up once per row."""

    @_PATHS
    @_ADMITTED
    @_ANALYZED
    @_CALLER
    async def test_own_and_parts_are_each_materialized_by_name(
        self, caller: Caller, *, include_archived: bool, retry: bool, analyze: bool
    ) -> None:
        """A ``MATERIALIZE`` step for ``own`` and one for ``parts``: each runs at most once.

        What a build plans without the hint can differ, and so can its wording, so the
        failure message names the build and its plan. This does not stand in for the text
        check.
        """
        _, _, plan, version = await _run(
            retry=retry, include_archived=include_archived, caller=caller, analyze=analyze
        )

        message = f"SQLite {version}: {plan}"
        for name in ("own", "parts"):
            steps = [n for n in plan if re.fullmatch(rf"MATERIALIZE {name}", n.detail.strip())]
            assert len(steps) == 1, message

    @_PATHS
    @_ADMITTED
    @_ANALYZED
    @_CALLER
    async def test_no_join_scans_the_fts5_table_once_per_row(
        self, caller: Caller, *, include_archived: bool, retry: bool, analyze: bool
    ) -> None:
        """Only the outer table's own ``MATCH`` reads ``thought_fts`` outside a materialized step.

        The two joined subqueries read ``thought_fts`` below their ``MATERIALIZE`` (or
        ``CO-ROUTINE``) rows, at most once. A subquery that the planner flattened into the join is
        read by ``rowid`` for every candidate row, as a top-level row of its own. The plan's
        node and parent ids scope the check to those two subqueries, so a ``rowid`` lookup of
        the outer table (which ``ANALYZE`` can bring) does not fail it.
        """
        _, _, plan, version = await _run(
            retry=retry, include_archived=include_archived, caller=caller, analyze=analyze
        )

        message = f"SQLite {version}: {plan}"
        inside: set[int] = set()
        for node in plan:
            if node.detail.strip().startswith(("MATERIALIZE", "CO-ROUTINE")):
                inside |= _subtree(plan, node.node)
        outside = [n for n in plan if n.node not in inside and "thought_fts" in n.detail]
        assert len(outside) == 1, message  # one outer FTS plan node


# ---------------------------------------------------------------------------
# The source
# ---------------------------------------------------------------------------

_SOURCE = pathlib.Path(retrieval.__file__)


def _module() -> ast.Module:
    return ast.parse(_SOURCE.read_text(encoding="utf-8"))


def _function(tree: ast.AST, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    found = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name
    ]
    assert len(found) == 1, name
    return found[0]


class TestTheRequestSource:
    """``_fts_search_request`` returns the builder's text unchanged, and both paths submit it."""

    def test_both_paths_submit_what_the_request_helper_returns(self) -> None:
        """Two calls, each the one starred argument of ``execute``: nothing rewrites the text."""
        function = _function(_module(), "search_fts")
        requests = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_fts_search_request"
        ]
        assert len(requests) == 2  # the bare path and the fallback
        starred = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Starred) and node.value in requests
        ]
        assert len(starred) == 2
        executes = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "execute"
            and any(isinstance(arg, ast.Starred) and arg.value in requests for arg in node.args)
        ]
        assert len(executes) == 2
        for call in executes:
            assert ast.unparse(call.func) == "self._core._db.execute"
            assert len(call.args) == 1
            assert not call.keywords


class TestTheWeightIsALiteral:
    """The weight is the module's literal ``0.5``, bound by name; nothing configures it."""

    def test_the_constant_is_assigned_the_literal_once_at_module_level(self) -> None:
        """No other binding of the name anywhere in the module."""
        tree = _module()
        assigned = [
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_FTS_PART_WEIGHT" for t in node.targets)
        ]
        assert len(assigned) == 1
        value = assigned[0].value
        assert isinstance(value, ast.Constant)
        assert type(value.value) is float
        assert value.value == 0.5
        stores = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
            and node.id == "_FTS_PART_WEIGHT"
            and isinstance(node.ctx, ast.Store | ast.Del)
        ]
        assert len(stores) == 1  # the module-level assignment
        assert not [node for node in ast.walk(tree) if isinstance(node, ast.Global)]
        # Nor does any other form of binding: an import alias, a ``def`` or ``class``, an
        # ``except ... as`` or a ``match`` capture, or a dynamic write through the namespace
        # (``globals()``, ``locals()``, ``vars()``, ``setattr``, a module's ``__dict__`` or
        # ``sys.modules``), a wildcard import that could bring the name in, or a store to it
        # through an attribute (the module imported as itself).
        other_binders = [
            node
            for node in ast.walk(tree)
            if (
                isinstance(node, ast.Import | ast.ImportFrom)
                and any(
                    (alias.asname or alias.name.split(".")[0]) == "_FTS_PART_WEIGHT"
                    for alias in node.names
                )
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
                and getattr(node, "name", None) == "_FTS_PART_WEIGHT"
            )
            or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id
                in {"globals", "locals", "vars", "setattr", "exec", "eval", "__import__"}
            )
            or (isinstance(node, ast.Attribute) and node.attr in {"__dict__", "modules"})
            or (
                isinstance(node, ast.Attribute)
                and node.attr == "_FTS_PART_WEIGHT"
                and isinstance(node.ctx, ast.Store | ast.Del)
            )
            or (isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names))
        ]
        assert other_binders == []
        assert retrieval._FTS_PART_WEIGHT == 0.5
