"""Every filter that reaches the keyword arm keeps an exact match's part, at the weighted score.

``search_hybrid`` hands the keyword arm a compiled caller filter (``_filter_clause``). The
compiler (``_compile_scoped_search_predicate``) makes it from eight kinds of argument: the
thought's type, lifecycle status and priority columns, its visibility column (equal and not
equal), a valid-time predicate (``at``, ``within`` and ``between``), a metadata filter and a
visibility query filter. A predicate in the join that scores the parts that rejects an eligible
row would drop that row's part, whatever kind of filter it came from, so for each kind alone
and for several together the tests below check one thing, on the bare path and on the
fallback: a row that the filter admits, that matches the exact expression and that holds a
part is returned with ``own + 0.5 * parts``, and the whole result equals the oracle's.

Everything runs against in-memory SQLite.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import pytest

from engrava.domain.enums import Priority, ThoughtType, ThoughtVisibility
from engrava.domain.models.filters import (
    FieldOp,
    FieldPredicate,
    MetadataFilter,
    ValidTime,
    VisibilityQueryFilter,
)
from engrava.infrastructure.sqlite.core.retrieval import _compile_scoped_search_predicate
from tests.search_contract.exact_rank_support import (
    Doc,
    expected_grouped,
    fillers,
    mark,
    open_store,
    original_search,
)

_OWN = '"a-b" OR c'
_PARTS = "a OR b"
_EXPANDED = '"a-b" OR a OR b OR c'

#: The attributes of the admitted rows ``p``, ``q``, ``r`` and ``refl``; ``outside`` carries
#: ``_OUTSIDE``.
_INSIDE: dict[str, Any] = {
    "priority": Priority.P2,
    "visibility": ThoughtVisibility.SELECTIVE,
    "metadata": {"team": "alpha", "visibility": "public", "owner": "alice"},
    "valid_from": "2026-01-01T00:00:00+00:00",
    "valid_until": "2026-12-31T00:00:00+00:00",
}
_OUTSIDE: dict[str, Any] = {
    "priority": Priority.P1,
    "visibility": ThoughtVisibility.PRIVATE,
    "metadata": {"team": "beta", "visibility": "internal", "owner": "bob"},
    "valid_from": "2024-01-01T00:00:00+00:00",
    "valid_until": "2024-12-31T00:00:00+00:00",
}


def _docs() -> list[Doc]:
    """Return the rows: admitted exact matches that hold a part, and one row most filters reject.

    ``p`` and ``refl`` hold ``c`` (an own term of ``a-b c``) and ``a`` (a part). ``outside``
    holds the same words with the values of ``_OUTSIDE``, and is
    marked ``DONE`` for the lifecycle filter. Only the type filter for observations admits it
    (its type is the default).
    """
    return [
        Doc("p", "c a x", **_INSIDE),
        Doc("q", "a-b c x", **_INSIDE),
        Doc("r", "a-b x x", **_INSIDE),
        Doc("refl", "c a y", thought_type=ThoughtType.REFLECTION, **_INSIDE),
        Doc("outside", "c a z", **_OUTSIDE),
        *fillers(8),
    ]


class Kind(NamedTuple):
    """A caller filter built from some compiler arguments, and a row it admits.

    Args:
        name: The case's id.
        arguments: The keyword arguments for the compiler.
        admitted: A row id the filter admits that matches the exact expression and holds a part.
        excludes_outside: Whether the filter excludes the ``outside`` row. Only the filter on
            the thought's type does not: ``outside`` is an observation like ``p``.
    """

    name: str
    arguments: dict[str, Any]
    admitted: str
    excludes_outside: bool = True


_TEAM = MetadataFilter([FieldPredicate("$.team", FieldOp.EQ, "alpha")])
_PUBLIC_OR_ALICE = VisibilityQueryFilter(frozenset({"public"}), owner="alice")

_KINDS = (
    Kind("thought-type", {"thought_type": "OBSERVATION"}, "p", excludes_outside=False),
    Kind("thought-type-reflection", {"thought_type": "REFLECTION"}, "refl"),
    Kind("lifecycle-status", {"lifecycle_status": "ACTIVE"}, "p"),
    Kind("priority", {"priority": "P2"}, "p"),
    Kind("visibility-column", {"thought_visibility": "selective"}, "p"),
    Kind("visibility-column-excluded", {"exclude_thought_visibility": "private"}, "p"),
    Kind("valid-time-at", {"valid_time": ValidTime.at("2026-06-01")}, "p"),
    Kind(
        "valid-time-within",
        {"valid_time": ValidTime.within("2026-03-01", "2026-04-01")},
        "p",
    ),
    Kind(
        "valid-time-between",
        {"valid_time": ValidTime.between("2025-12-01", "2027-01-31")},
        "p",
    ),
    Kind("metadata", {"filters": _TEAM}, "p"),
    Kind("visibility-query", {"visibility": _PUBLIC_OR_ALICE}, "p"),
    # Together: a column filter with a metadata filter, a valid-time predicate with a
    # visibility query filter, and every kind that can hold at once.
    Kind("priority-and-metadata", {"priority": "P2", "filters": _TEAM}, "p"),
    Kind(
        "valid-time-and-visibility-query",
        {"valid_time": ValidTime.at("2026-06-01"), "visibility": _PUBLIC_OR_ALICE},
        "refl",
    ),
    Kind(
        "all-kinds",
        {
            "thought_type": "OBSERVATION",
            "lifecycle_status": "ACTIVE",
            "priority": "P2",
            "thought_visibility": "selective",
            "exclude_thought_visibility": "private",
            "valid_time": ValidTime.at("2026-06-01"),
            "filters": _TEAM,
            "visibility": _PUBLIC_OR_ALICE,
        },
        "p",
    ),
)


def _compiled(arguments: dict[str, Any]) -> tuple[str, list[object]]:
    """Compile a caller filter the way the retrieval path does, for the aliased ``thought``."""
    clause = _compile_scoped_search_predicate(
        arguments.get("filters"),
        arguments.get("visibility"),
        thought_type=arguments.get("thought_type"),
        lifecycle_status=arguments.get("lifecycle_status"),
        priority=arguments.get("priority"),
        metadata_column="t.metadata_json",
        enum_column_prefix="t.",
        thought_visibility=arguments.get("thought_visibility"),
        exclude_thought_visibility=arguments.get("exclude_thought_visibility"),
        valid_time=arguments.get("valid_time"),
    )
    assert clause is not None
    return clause


@pytest.mark.parametrize("retry", [False, True], ids=["primary", "retry"])
@pytest.mark.parametrize("kind", _KINDS, ids=lambda kind: kind.name)
async def test_an_admitted_exact_match_that_holds_a_part_keeps_its_weighted_score(
    kind: Kind, *, retry: bool
) -> None:
    """The admitted row scores ``own + 0.5 * parts`` and the result equals the oracle's."""
    clause = _compiled(kind.arguments)
    query = '"a-b c"?' if retry else "a-b c"
    async with open_store(_docs()) as store:
        await mark(store, "outside", lifecycle_status="DONE")
        results = await store.search_fts(query, top_k=10, _filter_clause=clause)
        expected = await expected_grouped(store, _OWN, _PARTS, _EXPANDED, 10, filter_clause=clause)
        own = dict(await original_search(store, _OWN, filter_clause=clause))
        parts = dict(await original_search(store, _PARTS, filter_clause=clause))

    by_id = dict(results)
    assert results == expected
    assert kind.admitted in by_id  # the filter admits it
    assert parts[kind.admitted] > 0  # and it holds a part
    assert by_id[kind.admitted] == own[kind.admitted] + 0.5 * parts[kind.admitted]
    assert by_id[kind.admitted] > own[kind.admitted]
    assert ("outside" in by_id) == (not kind.excludes_outside)
