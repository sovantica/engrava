"""Access-tracking suppression must cover every public read path.

``suppress_access_tracking`` exists so a component issuing reads as internal
machinery -- or a read-only view -- does not feed the frequency signal (see
``SqliteEngravaCore.suppress_access_tracking``'s own docstring). The later
collaborator extractions this gate protects (retrieval, lifecycle) must keep
every one of these reads suppressed exactly as the facade does today; this
test pins the full read surface, not just the handful already covered
elsewhere (``tests/test_read_only_store.py`` covers the ``ReadOnlyEngrava``
view's own suppression, a related but distinct guarantee).

Run directly against the store's own ``suppress_access_tracking`` context
manager -- no view in between -- with ``access_tracking_enabled=True``, and
the access buffer inspected through the facade.

Two reads -- ``search_hybrid`` and ``search_reflections_only`` -- each have
more than one ``_buffer_accesses`` call site (a ranked path and a query-less
fallback; a no-vector, a zero-vector and a scored branch, respectively), and
a single per-method invocation only ever reaches one of them. The per-method
checks below cover the full named-read surface; the per-call-site checks that
follow resolve each of those branches individually, so a method-level pass
cannot hide a branch that stopped buffering (or never did).
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite
import pytest

import engrava.infrastructure.sqlite.core as _core_package
import engrava.infrastructure.sqlite.engrava_core as _engrava_core_module
from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    ThoughtVisibility,
    VerificationStatus,
)
from engrava.mindql.parser import parse

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

#: Every public read method this gate covers. Deliberately spelled out as a
#: tuple rather than derived from a protocol, so an edit here that drops a
#: name is a reviewable diff; ``test_every_named_read_has_an_invocation``
#: below keeps this list and the invocation mapping from drifting apart.
_SUPPRESSED_READS: tuple[str, ...] = (
    "get_thought",
    "get_thought_versioned",
    "get_thoughts",
    "search_hybrid",
    "search_fts",
    "search_similar",
    "recall",
    "search_reflections_only",
    "list_thoughts",
    "get_edges",
    "get_edge_versioned",
    "get_action_versioned",
    "list_edges",
    "count_thoughts",
    "execute_mindql",
)


def _thought(
    thought_id: str,
    *,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    visibility: ThoughtVisibility = ThoughtVisibility.PUBLIC,
) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=f"essence for {thought_id}",
        content=f"content body for {thought_id}, searchable text",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        source_type=KnowledgeSource.EXPERIENCE,
        visibility=visibility,
    )


def _edge(edge_id: str, from_id: str, to_id: str) -> EdgeRecord:
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=from_id,
        to_thought_id=to_id,
        edge_type=EdgeType.ASSOCIATED,
        weight=1.0,
        created_cycle=0,
    )


_INVOKERS: dict[str, Callable[[SqliteEngravaCore], Awaitable[object]]] = {
    "get_thought": lambda store: store.get_thought("t-1"),
    "get_thought_versioned": lambda store: store.get_thought_versioned("t-1"),
    "get_thoughts": lambda store: store.get_thoughts(["t-1", "t-2", "t-1"]),
    "search_hybrid": lambda store: store.search_hybrid(
        "searchable", query_vector=[1.0, 0.0, 0.0], top_k=5
    ),
    "search_fts": lambda store: store.search_fts("searchable", 5),
    "search_similar": lambda store: store.search_similar([1.0, 0.0, 0.0], top_k=5),
    "recall": lambda store: store.recall("searchable", top_k=5),
    "search_reflections_only": lambda store: store.search_reflections_only(
        "searchable", [1.0, 0.0, 0.0], top_k=5
    ),
    "list_thoughts": lambda store: store.list_thoughts(limit=10),
    "get_edges": lambda store: store.get_edges("t-1"),
    "get_edge_versioned": lambda store: store.get_edge_versioned("e-1"),
    "get_action_versioned": lambda store: store.get_action_versioned("a-1"),
    "list_edges": lambda store: store.list_edges(),
    "count_thoughts": lambda store: store.count_thoughts(),
    "execute_mindql": lambda store: store.execute_mindql(parse("FIND thoughts WHERE valid_now")),
}


@pytest.fixture
async def tracking_store() -> AsyncIterator[SqliteEngravaCore]:
    """A store with access tracking enabled, seeded with readable rows.

    Includes one ACTIVE REFLECTION with its own embedding. Without it,
    ``search_reflections_only`` finds no eligible row at all and returns
    before reaching any of its three ``_buffer_accesses`` call sites, and a
    suppressed-read case for it would pass without testing anything.

    The connection is closed at teardown, so its worker thread never outlives
    the test's event loop.
    """
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    store = SqliteEngravaCore(conn, access_tracking_enabled=True)
    await store.ensure_schema()
    await store._probe_fts()

    await store.create_thought(_thought("t-1"))
    await store.create_thought(_thought("t-2"))
    await store.store_embedding("t-1", [1.0, 0.0, 0.0])
    await store.create_edge(_edge("e-1", "t-1", "t-2"))
    await store.create_action(
        ActionRecord(
            action_id="a-1",
            source_thought_id="t-1",
            action_type=ActionType.CLI_OUTPUT,
            intent="read through the versioned reads",
            status=ActionStatus.PLANNED,
            verification_status=VerificationStatus.PENDING,
        )
    )
    await store.create_thought(_thought("t-reflection", thought_type=ThoughtType.REFLECTION))
    await store.store_embedding("t-reflection", [1.0, 0.0, 0.0])
    await store.flush_access_buffer()  # start every measurement from an empty buffer
    try:
        yield store
    finally:
        await conn.close()


def test_every_named_read_has_an_invocation() -> None:
    """The invocation mapping covers exactly the suppressed-read list above."""
    assert set(_INVOKERS) == set(_SUPPRESSED_READS)


@pytest.mark.parametrize("name", _SUPPRESSED_READS)
async def test_read_under_suppression_buffers_no_access(
    tracking_store: SqliteEngravaCore, name: str
) -> None:
    """Every named read, called inside ``suppress_access_tracking``, stages nothing.

    A planted mutation this test must catch: drop the
    suppression check in one read path -- that read's buffered-access count
    stops being zero and this assertion goes red for that one ``name``.
    """
    async with tracking_store.suppress_access_tracking():
        await _INVOKERS[name](tracking_store)

    assert await tracking_store.flush_access_buffer() == 0


#: One entry per ``_buffer_accesses`` call site in ``engrava_core.py`` -- eight:
#: the six at the base plus ``get_thought_versioned``'s and ``get_thoughts``'s own (see
#: ``test_buffer_accesses_call_site_count_matches_cases``
#: below, which keeps this count honest against the source itself). A named
#: read with more than one call site needs one entry per branch here, not one
#: entry for the method as a whole -- the method-level invocation in
#: ``_INVOKERS`` above only ever reaches one of them:
#: ``search_hybrid`` has a ranked path and a query-less fallback;
#: ``search_reflections_only`` has a no-vector, a zero-vector and a scored
#: branch.
_CALL_SITE_INVOKERS: dict[str, Callable[[SqliteEngravaCore], Awaitable[object]]] = {
    "get_thought": lambda store: store.get_thought("t-1"),
    "get_thought_versioned": lambda store: store.get_thought_versioned("t-1"),
    "get_thoughts": lambda store: store.get_thoughts(["t-1", "t-2", "t-1"]),
    "search_hybrid/ranked": lambda store: store.search_hybrid(
        "searchable", query_vector=[1.0, 0.0, 0.0], top_k=5
    ),
    "search_hybrid/query_less_fallback": lambda store: store.search_hybrid(
        "", query_vector=None, top_k=5
    ),
    "search_reflections_only/no_vector": lambda store: store.search_reflections_only(
        "", query_vector=None, top_k=5
    ),
    "search_reflections_only/zero_vector": lambda store: store.search_reflections_only(
        "searchable", query_vector=[0.0, 0.0, 0.0], top_k=5
    ),
    "search_reflections_only/scored": lambda store: store.search_reflections_only(
        "searchable", query_vector=[1.0, 0.0, 0.0], top_k=5
    ),
}

#: Named reads with no ``_buffer_accesses`` call site at all -- the other half
#: of the per-case control.
_NON_BUFFERING_READS: tuple[str, ...] = (
    "search_fts",
    "search_similar",
    "list_thoughts",
    "get_edges",
    "get_edge_versioned",
    "get_action_versioned",
    "list_edges",
    "count_thoughts",
    "execute_mindql",
)


@pytest.mark.parametrize("site", _CALL_SITE_INVOKERS)
async def test_call_site_buffers_nothing_under_suppression(
    tracking_store: SqliteEngravaCore, site: str
) -> None:
    """Every ``_buffer_accesses`` call site, reached individually, stages nothing suppressed.

    Finer-grained than ``test_read_under_suppression_buffers_no_access`` above:
    a read with more than one call site is exercised once per branch here,
    so suppression bypassed in just one branch (for example
    ``search_reflections_only``'s scored branch, or ``search_hybrid``'s
    query-less fallback) is caught even though the other branch of the same
    method still suppresses correctly.
    """
    async with tracking_store.suppress_access_tracking():
        await _CALL_SITE_INVOKERS[site](tracking_store)

    assert await tracking_store.flush_access_buffer() == 0


@pytest.mark.parametrize("site", _CALL_SITE_INVOKERS)
async def test_call_site_stages_an_access_without_suppression(
    tracking_store: SqliteEngravaCore, site: str
) -> None:
    """Control, per call site: unsuppressed, each one stages at least one access.

    Replaces a single "at least one read stages" control, which stayed green
    even though ``search_reflections_only`` buffered nothing in the fixture
    (no REFLECTION thought existed to score, so every call returned before
    reaching any of its three call sites) and ``search_hybrid``'s query-less
    fallback branch was never reached by any invoker. A discriminating
    control needs the same per-branch resolution as the suppressed case
    above -- not one shared "something, somewhere, buffered".
    """
    await _CALL_SITE_INVOKERS[site](tracking_store)
    assert await tracking_store.flush_access_buffer() >= 1


@pytest.mark.parametrize("name", _NON_BUFFERING_READS)
async def test_non_buffering_read_stages_nothing_even_unsuppressed(
    tracking_store: SqliteEngravaCore, name: str
) -> None:
    """A read with no ``_buffer_accesses`` call site stages nothing either way.

    The other half of the per-case control: a read never wired to the access
    buffer must show zero here regardless of suppression, or the call-site
    control above could pass only because access tracking broke globally,
    not because suppression does anything.
    """
    await _INVOKERS[name](tracking_store)
    assert await tracking_store.flush_access_buffer() == 0


def _buffer_accesses_call_sites() -> list[tuple[Path, int]]:
    """Every ``<expr>._buffer_accesses(`` call site across the core.

    Parsed with ``ast`` rather than reached by running the suite -- a call
    count is a source fact independent of which branches a given test run
    happens to exercise, and stays correct once a later extraction moves
    buffering behind the facade reference (``self._core._buffer_accesses(``)
    instead of ``self._buffer_accesses(``.
    """
    core_package_dir = Path(_core_package.__file__).parent
    engrava_core_source = inspect.getsourcefile(_engrava_core_module)
    assert engrava_core_source is not None, "engrava_core has no resolvable source file"
    paths = [Path(engrava_core_source), *sorted(core_package_dir.glob("*.py"))]
    return [
        (path, node.lineno)
        for path in paths
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_buffer_accesses"
    ]


def test_buffer_accesses_call_site_count_matches_cases() -> None:
    """A new or moved ``_buffer_accesses`` call site needs its own case.

    A planted mutation this test must catch: add a seventh
    call site -- the count below then exceeds the number of parametrized
    call-site cases declared above, and this assertion goes red before the
    new site could silently go untested.
    """
    sites = _buffer_accesses_call_sites()
    assert len(sites) == len(_CALL_SITE_INVOKERS), (
        f"found {len(sites)} self._buffer_accesses(...) call site(s) ({sites}) but "
        f"{len(_CALL_SITE_INVOKERS)} parametrized call-site cases are declared; "
        "add or remove a case to match"
    )
