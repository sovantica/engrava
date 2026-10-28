"""Negative, boolean and non-integer ``limit``, ``offset`` and ``top_k`` are refused.

SQLite reads a negative ``LIMIT`` as "no limit", and a slice with a negative
bound drops items from the end of a list, so a negative bound used to return
the wrong rows without failing. Every public read method that takes one of
these parameters now raises before it builds or runs any SQL:

* ``ValueError`` for a negative value, or one above SQLite's largest INTEGER
  (9223372036854775807), which could not be bound to a statement at all;
* ``TypeError`` for a ``bool`` or any non-``int`` (``None`` included, except for
  ``get_edges(limit=None)``, which keeps meaning "every edge").

Covered here: the eight store methods (``search_hybrid`` also for ``fts_top_k``
and ``vector_top_k``), ``JournalWriter.get_entries`` and the read-only view for
the parameters it exposes. ``0`` stays valid: ``limit=0`` and ``top_k=0`` return
an empty result and ``offset=0`` is the first page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    JournalWriter,
    LifecycleStatus,
    Priority,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from engrava.domain.models.search import HybridSearchResult

_NOT_AN_INT: tuple[object, ...] = (1.5, True, False, "3", None)
"""Values that are not an ``int`` (a ``bool`` is deliberately in the list)."""

_SQL_ENTRY_POINTS = (
    "execute",
    "executemany",
    "executescript",
    "execute_fetchall",
    "execute_insert",
    "cursor",
)
"""Every aiosqlite connection method that can start a statement."""


def _thought(
    thought_id: str,
    *,
    updated_cycle: int,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
) -> ThoughtRecord:
    """Build a small ACTIVE thought whose text is findable by full-text search."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=f"alpha note {thought_id}",
        content=f"alpha note {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=updated_cycle,
        source="test",
    )


def _edge(edge_id: str, from_id: str, to_id: str) -> EdgeRecord:
    """Build an edge with an explicit id."""
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=from_id,
        to_thought_id=to_id,
        edge_type=EdgeType.ASSOCIATED,
        weight=1.0,
        created_cycle=0,
    )


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store: three observations, one reflection, three edges, vectors."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    for index in range(3):
        await s.create_thought(_thought(f"t{index}", updated_cycle=index))
    await s.create_thought(_thought("r0", updated_cycle=9, thought_type=ThoughtType.REFLECTION))
    for edge_id, source, target in (("e0", "t0", "t1"), ("e1", "t0", "t2"), ("e2", "t1", "t2")):
        await s.create_edge(_edge(edge_id, source, target))
    for thought_id in ("t0", "t1", "t2", "r0"):
        await s.store_embedding(thought_id, [1.0, 0.0], model_name="test")
    try:
        yield s
    finally:
        await conn.close()


@pytest.fixture
async def writer() -> AsyncIterator[JournalWriter]:
    """A journal writer over an in-memory database holding five entries."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await SqliteEngravaCore(conn, journal_enabled=True).ensure_schema()
    journal = JournalWriter(conn)
    for index in range(5):
        await journal.append("INSERT_THOUGHT", f"t-{index}", {"before": None, "after": {}})
    try:
        yield journal
    finally:
        await conn.close()


def _forbid_sql(connection: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make every statement entry point of ``connection`` fail the test.

    Returns the list the failing stubs append to, so a test can also assert
    that nothing reached the connection.
    """
    reached: list[str] = []

    def _make_stub(name: str) -> Callable[..., object]:
        def _stub(*_args: object, **_kwargs: object) -> object:
            reached.append(name)
            msg = f"a refused call reached the connection through {name}()"
            raise AssertionError(msg)

        return _stub

    for name in _SQL_ENTRY_POINTS:
        monkeypatch.setattr(connection, name, _make_stub(name))
    return reached


@dataclass(frozen=True)
class Case:
    """One public read method and the parameter under test."""

    label: str
    param: str
    call: Callable[[Any, object], Awaitable[object]]


STORE_CASES: tuple[Case, ...] = (
    Case("list_thoughts", "limit", lambda s, v: s.list_thoughts(limit=v)),
    Case("list_thoughts", "offset", lambda s, v: s.list_thoughts(offset=v)),
    Case("list_edges", "limit", lambda s, v: s.list_edges(limit=v)),
    Case("list_edges", "offset", lambda s, v: s.list_edges(offset=v)),
    Case("get_edges", "limit", lambda s, v: s.get_edges("t0", limit=v)),
    Case("recall", "top_k", lambda s, v: s.recall("alpha", top_k=v)),
    Case("search_similar", "top_k", lambda s, v: s.search_similar([1.0, 0.0], top_k=v)),
    Case("search_fts", "top_k", lambda s, v: s.search_fts("alpha", top_k=v)),
    Case("search_hybrid", "top_k", lambda s, v: s.search_hybrid("alpha", top_k=v)),
    Case("search_hybrid", "fts_top_k", lambda s, v: s.search_hybrid("alpha", fts_top_k=v)),
    Case("search_hybrid", "vector_top_k", lambda s, v: s.search_hybrid("alpha", vector_top_k=v)),
    Case(
        "search_reflections_only",
        "top_k",
        lambda s, v: s.search_reflections_only("alpha", top_k=v),
    ),
)
"""The eight store methods; ``list_thoughts`` and ``list_edges`` appear twice and
``search_hybrid`` three times (``top_k``, ``fts_top_k``, ``vector_top_k``)."""

# The read-only view exposes the same calls except ``search_reflections_only``,
# and its ``get_edges`` has no ``limit`` to test.
VIEW_CASES: tuple[Case, ...] = tuple(
    case for case in STORE_CASES if case.label not in {"get_edges", "search_reflections_only"}
)


def _case_id(case: Case) -> str:
    return f"{case.label}-{case.param}"


def _refusal(param: str, value: object) -> str:
    """Return the regular expression for the exact refusal message."""
    return rf"^{param} must be a non-negative integer, got {re.escape(repr(value))}$"


def _not_an_int_params() -> list[Any]:
    """Pair every store case with every non-integer value, for ``parametrize``."""
    return [
        pytest.param(case, bad, id=f"{_case_id(case)}-{bad!r}")
        for case in STORE_CASES
        for bad in _NOT_AN_INT
        # ``get_edges(limit=None)`` is the documented "every edge" form.
        if not (case.label == "get_edges" and bad is None)
    ]


class TestStoreRefusesBadBounds:
    """Each store method refuses a bad bound before any SQL runs."""

    @pytest.mark.parametrize("case", STORE_CASES, ids=_case_id)
    @pytest.mark.parametrize("bad", [-1, -1_000_000])
    async def test_negative_is_a_value_error(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        case: Case,
        bad: int,
    ) -> None:
        reached = _forbid_sql(store._db, monkeypatch)

        with pytest.raises(ValueError, match=_refusal(case.param, bad)):
            await case.call(store, bad)

        assert reached == []

    @pytest.mark.parametrize(("case", "bad"), _not_an_int_params())
    async def test_bool_and_non_int_are_a_type_error(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        case: Case,
        bad: object,
    ) -> None:
        reached = _forbid_sql(store._db, monkeypatch)

        with pytest.raises(TypeError, match=_refusal(case.param, bad)):
            await case.call(store, bad)

        assert reached == []


class TestZeroIsStillValid:
    """``0`` is a valid bound: an empty result, or the first page."""

    async def test_limit_zero_returns_nothing(self, store: SqliteEngravaCore) -> None:
        assert await store.list_thoughts(limit=0) == []
        assert await store.list_edges(limit=0) == []
        assert await store.get_edges("t0", limit=0) == []

    async def test_top_k_zero_returns_nothing(self, store: SqliteEngravaCore) -> None:
        assert (await store.recall("alpha", top_k=0)).results == []
        assert await store.search_similar([1.0, 0.0], top_k=0) == []
        assert await store.search_fts("alpha", top_k=0) == []
        assert (await store.search_hybrid("alpha", top_k=0)).results == []
        assert (await store.search_reflections_only("alpha", top_k=0)).results == []

    async def test_top_k_one_still_returns_a_match(self, store: SqliteEngravaCore) -> None:
        """Control: the same populated store does return rows for a positive bound."""
        assert len(await store.search_similar([1.0, 0.0], top_k=1)) == 1
        assert len(await store.search_fts("alpha", top_k=1)) == 1
        assert len((await store.search_hybrid("alpha", top_k=1)).results) == 1
        assert len((await store.recall("alpha", top_k=1)).results) == 1
        assert len((await store.search_reflections_only("alpha", top_k=1)).results) == 1

    async def test_offset_zero_is_the_first_page(self, store: SqliteEngravaCore) -> None:
        everything = [t.thought_id for t in await store.list_thoughts()]
        first_page = [t.thought_id for t in await store.list_thoughts(limit=2, offset=0)]
        second_page = [t.thought_id for t in await store.list_thoughts(limit=2, offset=2)]
        assert first_page == everything[:2]
        assert second_page == everything[2:4]

        all_edges = [e.edge_id for e in await store.list_edges()]
        first_edges = [e.edge_id for e in await store.list_edges(limit=2, offset=0)]
        assert first_edges == all_edges[:2]
        assert len(all_edges) == 3


class TestGetEdgesKeepsNoneAsUnbounded:
    """``get_edges`` without a limit, or with ``limit=None``, returns every edge."""

    async def test_default_and_none_return_every_edge(self, store: SqliteEngravaCore) -> None:
        by_default = await store.get_edges("t0")
        by_none = await store.get_edges("t0", limit=None)
        assert sorted(e.edge_id for e in by_default) == ["e0", "e1"]
        assert sorted(e.edge_id for e in by_none) == ["e0", "e1"]

    async def test_a_positive_limit_still_bounds_the_result(self, store: SqliteEngravaCore) -> None:
        assert len(await store.get_edges("t0", limit=1)) == 1


class TestJournalGetEntries:
    """``JournalWriter.get_entries`` takes the same check for ``limit``."""

    @pytest.mark.parametrize("bad", [-1, -1_000_000])
    async def test_negative_limit_is_a_value_error(
        self,
        writer: JournalWriter,
        monkeypatch: pytest.MonkeyPatch,
        bad: int,
    ) -> None:
        reached = _forbid_sql(writer._db, monkeypatch)

        with pytest.raises(ValueError, match=_refusal("limit", bad)):
            await writer.get_entries(limit=bad)

        assert reached == []

    @pytest.mark.parametrize("bad", _NOT_AN_INT, ids=repr)
    async def test_bool_and_non_int_limit_is_a_type_error(
        self,
        writer: JournalWriter,
        monkeypatch: pytest.MonkeyPatch,
        bad: object,
    ) -> None:
        reached = _forbid_sql(writer._db, monkeypatch)

        with pytest.raises(TypeError, match=_refusal("limit", bad)):
            await writer.get_entries(limit=bad)  # type: ignore[arg-type]

        assert reached == []

    async def test_limit_zero_returns_nothing_and_positive_limits_still_bound(
        self, writer: JournalWriter
    ) -> None:
        assert await writer.get_entries(limit=0) == []
        assert len(await writer.get_entries(limit=2)) == 2
        assert len(await writer.get_entries()) == 5


class TestReadOnlyViewRefusesBadBounds:
    """The read-only view forwards to the store, so it refuses the same values."""

    @pytest.mark.parametrize("case", VIEW_CASES, ids=_case_id)
    async def test_negative_is_a_value_error(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        case: Case,
    ) -> None:
        view = ReadOnlyEngrava(store)
        reached = _forbid_sql(store._db, monkeypatch)

        with pytest.raises(ValueError, match=_refusal(case.param, -1)):
            await case.call(view, -1)

        assert reached == []

    @pytest.mark.parametrize("case", VIEW_CASES, ids=_case_id)
    @pytest.mark.parametrize("bad", [1.5, True])
    async def test_bool_and_non_int_are_a_type_error(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        case: Case,
        bad: object,
    ) -> None:
        view = ReadOnlyEngrava(store)
        reached = _forbid_sql(store._db, monkeypatch)

        with pytest.raises(TypeError, match=_refusal(case.param, bad)):
            await case.call(view, bad)

        assert reached == []

    async def test_zero_and_default_pass_through(self, store: SqliteEngravaCore) -> None:
        view = ReadOnlyEngrava(store)

        assert await view.list_thoughts(limit=0) == []
        assert len(await view.list_thoughts(offset=0)) == 4
        assert await view.list_edges(limit=0) == []
        assert len(await view.get_edges("t0")) == 2
        assert await view.search_fts("alpha", top_k=0) == []
        assert (await view.search_hybrid("alpha", top_k=0)).results == []


def _result_ids(result: HybridSearchResult) -> list[str]:
    """Return the ranked thought ids of a ``HybridSearchResult``."""
    return [thought_id for thought_id, _score in result.results]


class TestSearchHybridPoolSizes:
    """``fts_top_k`` and ``vector_top_k`` are raised to ``top_k``, so ``0`` is harmless."""

    @pytest.mark.parametrize("param", ["fts_top_k", "vector_top_k"])
    async def test_zero_pool_gives_the_default_result(
        self, store: SqliteEngravaCore, param: str
    ) -> None:
        default = _result_ids(await store.search_hybrid("alpha", [1.0, 0.0]))
        assert len(default) == 4  # control: the same call does return rows

        zero_pool = await store.search_hybrid("alpha", [1.0, 0.0], **{param: 0})

        assert _result_ids(zero_pool) == default

    async def test_both_pools_zero_gives_the_default_result(self, store: SqliteEngravaCore) -> None:
        default = _result_ids(await store.search_hybrid("alpha", [1.0, 0.0]))

        both = await store.search_hybrid("alpha", [1.0, 0.0], fts_top_k=0, vector_top_k=0)

        assert _result_ids(both) == default

    @pytest.mark.parametrize("param", ["fts_top_k", "vector_top_k"])
    async def test_none_is_still_not_accepted(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, param: str
    ) -> None:
        """``None`` was never a valid pool size; it stays a ``TypeError``."""
        reached = _forbid_sql(store._db, monkeypatch)

        with pytest.raises(TypeError, match=_refusal(param, None)):
            await store.search_hybrid("alpha", **{param: None})

        assert reached == []

    @pytest.mark.parametrize("param", ["fts_top_k", "vector_top_k"])
    async def test_the_view_forwards_the_pool_sizes_to_the_check(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, param: str
    ) -> None:
        view = ReadOnlyEngrava(store)
        reached = _forbid_sql(store._db, monkeypatch)

        with pytest.raises(ValueError, match=_refusal(param, -1)):
            await view.search_hybrid("alpha", **{param: -1})

        assert reached == []


_SQLITE_MAX = 2**63 - 1
"""SQLite's largest INTEGER; a larger Python int cannot be bound to a statement."""


def _too_large(param: str, value: int) -> str:
    """Return the regular expression for the exact upper-bound refusal message."""
    return rf"^{param} must be at most {_SQLITE_MAX}, got {value}$"


class TestSqliteIntegerMaximum:
    """A bound above SQLite's largest INTEGER is refused, the maximum itself is not."""

    @pytest.mark.parametrize("case", STORE_CASES, ids=_case_id)
    @pytest.mark.parametrize("bad", [_SQLITE_MAX + 1, 2**64, 10**30])
    async def test_above_the_maximum_is_a_value_error(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        case: Case,
        bad: int,
    ) -> None:
        reached = _forbid_sql(store._db, monkeypatch)

        with pytest.raises(ValueError, match=_too_large(case.param, bad)):
            await case.call(store, bad)

        assert reached == []

    @pytest.mark.parametrize("case", VIEW_CASES, ids=_case_id)
    async def test_the_view_refuses_it_too(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        case: Case,
    ) -> None:
        view = ReadOnlyEngrava(store)
        reached = _forbid_sql(store._db, monkeypatch)

        with pytest.raises(ValueError, match=_too_large(case.param, _SQLITE_MAX + 1)):
            await case.call(view, _SQLITE_MAX + 1)

        assert reached == []

    @pytest.mark.parametrize("bad", [_SQLITE_MAX + 1, 10**30])
    async def test_the_journal_refuses_it_too(
        self,
        writer: JournalWriter,
        monkeypatch: pytest.MonkeyPatch,
        bad: int,
    ) -> None:
        reached = _forbid_sql(writer._db, monkeypatch)

        with pytest.raises(ValueError, match=_too_large("limit", bad)):
            await writer.get_entries(limit=bad)

        assert reached == []

    async def test_the_maximum_itself_is_valid_for_the_list_methods(
        self, store: SqliteEngravaCore
    ) -> None:
        assert len(await store.list_thoughts(limit=_SQLITE_MAX)) == 4
        assert await store.list_thoughts(offset=_SQLITE_MAX) == []
        assert len(await store.list_edges(limit=_SQLITE_MAX)) == 3
        assert await store.list_edges(offset=_SQLITE_MAX) == []
        assert len(await store.get_edges("t0", limit=_SQLITE_MAX)) == 2

    async def test_the_maximum_itself_is_valid_for_the_search_methods(
        self, store: SqliteEngravaCore
    ) -> None:
        assert len(await store.search_fts("alpha", top_k=_SQLITE_MAX)) == 4
        assert len(await store.search_similar([1.0, 0.0], top_k=_SQLITE_MAX)) == 4
        assert len((await store.search_hybrid("alpha", top_k=_SQLITE_MAX)).results) == 4
        assert len((await store.recall("alpha", top_k=_SQLITE_MAX)).results) == 4
        assert len((await store.search_reflections_only("alpha", top_k=_SQLITE_MAX)).results) == 1

    async def test_the_maximum_itself_is_valid_for_the_pool_sizes_and_the_journal(
        self, store: SqliteEngravaCore, writer: JournalWriter
    ) -> None:
        pooled = await store.search_hybrid(
            "alpha", [1.0, 0.0], fts_top_k=_SQLITE_MAX, vector_top_k=_SQLITE_MAX
        )
        assert len(pooled.results) == 4
        assert len(await writer.get_entries(limit=_SQLITE_MAX)) == 5


_FALLBACK_FACTOR = 4
"""``collapse_pool_factor`` of a store built without a search config."""

_LARGEST_UNWIDENED_TOP_K = _SQLITE_MAX // _FALLBACK_FACTOR
"""The largest ``top_k`` whose widened query-less window still fits an INTEGER."""


def _fallback_calls() -> list[Any]:
    """Return the ways ``search_hybrid`` reaches its query-less window."""
    return [
        pytest.param(lambda s, k: s.search_hybrid("", top_k=k), id="empty-query"),
        pytest.param(
            lambda s, k: s.search_hybrid("alpha", top_k=k, fts_weight=0.0, vector_weight=0.0),
            id="both-arms-off",
        ),
        pytest.param(
            lambda s, k: s.search_hybrid("", top_k=k, collapse_key="$.unit"),
            id="empty-query-with-collapse",
        ),
    ]


class TestQueryLessWindowIsBoundedToo:
    """The widened window of the query-less fallback is bound to a statement as it is."""

    @pytest.mark.parametrize("call", _fallback_calls())
    @pytest.mark.parametrize("top_k", [_SQLITE_MAX, _LARGEST_UNWIDENED_TOP_K + 1])
    async def test_a_widened_window_above_the_maximum_is_a_value_error(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        call: Callable[[SqliteEngravaCore, int], Awaitable[HybridSearchResult]],
        top_k: int,
    ) -> None:
        await store.search_fts("alpha")  # settle the one-time FTS probe
        reached = _forbid_sql(store._db, monkeypatch)
        widened = top_k * _FALLBACK_FACTOR

        with pytest.raises(ValueError, match=_too_large("top_k", widened)):
            await call(store, top_k)

        assert reached == []

    @pytest.mark.parametrize("call", _fallback_calls())
    async def test_the_largest_window_that_fits_is_served(
        self,
        store: SqliteEngravaCore,
        call: Callable[[SqliteEngravaCore, int], Awaitable[HybridSearchResult]],
    ) -> None:
        result = await call(store, _LARGEST_UNWIDENED_TOP_K)

        assert len(result.results) > 0
