"""Listing order on ``list_thoughts``: ``order_by`` and the ``thought_id`` tiebreak.

``list_thoughts`` could only order by cognitive cycle, and nothing broke ties, so
a store whose rows all carry cycle 0 could not list "most recent first" and
offset paging over tied rows was not guaranteed to partition the set. This
module pins:

* ``order_by`` -- ``"updated_cycle"`` (the default), ``"updated_at"`` or
  ``"created_at"``, always newest first;
* the tiebreak -- every order ends with ``thought_id`` descending, so tied rows
  come back in a fixed order and consecutive pages partition the filtered set;
* the order and the tiebreak together with every existing filter;
* an unknown ``order_by`` raising ``ValueError`` before any SQL runs;
* ``get_edges(limit=)`` breaking weight ties by ``edge_id`` descending;
* the read-only view and the read protocol declaring the same keyword.

Every expected sequence is spelled out as literal ids, so the tests do not
restate the implementation's sort.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Literal

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    EngravaReadProtocol,
    FieldOp,
    FieldPredicate,
    LifecycleStatus,
    MetadataFilter,
    Priority,
    ProvenanceContext,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from engrava.domain.models.thought import MetadataValue

OrderBy = Literal["updated_cycle", "updated_at", "created_at"]
ORDER_VALUES: tuple[OrderBy, ...] = ("updated_cycle", "updated_at", "created_at")


def _thought(
    thought_id: str,
    *,
    updated_cycle: int = 0,
    created_at: str | None = None,
    updated_at: str | None = None,
    metadata: dict[str, MetadataValue] | None = None,
    provenance: ProvenanceContext | None = None,
    expires_at: str | None = None,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
) -> ThoughtRecord:
    """Build a minimal thought with explicit ordering keys."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=f"essence {thought_id}",
        content=f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=updated_cycle,
        source="test",
        created_at=created_at,
        updated_at=updated_at,
        metadata=metadata or {},
        provenance=provenance,
        expires_at=expires_at,
    )


def _ids(thoughts: list[ThoughtRecord]) -> list[str]:
    """Extract the ordered thought ids of a ``list_thoughts`` result."""
    return [t.thought_id for t in thoughts]


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """Plain in-memory store."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await conn.close()


# ---------------------------------------------------------------------------
# An adversarial fixture: five different orders over the same six rows
# ---------------------------------------------------------------------------

# (thought_id, updated_cycle, created minute, updated minute), in INSERTION
# order. Ids are not monotonic with any time key, and the cycle, the creation
# time and the update time each rank the rows differently.
_ADVERSARIAL = (
    ("t-c", 5, 0, 50),
    ("t-a", 1, 40, 10),
    ("t-f", 3, 20, 30),
    ("t-b", 6, 10, 20),
    ("t-e", 2, 50, 40),
    ("t-d", 4, 30, 0),
)

_INSERTION = ["t-c", "t-a", "t-f", "t-b", "t-e", "t-d"]
_ID_DESC = ["t-f", "t-e", "t-d", "t-c", "t-b", "t-a"]
_BY_CYCLE = ["t-b", "t-c", "t-d", "t-f", "t-e", "t-a"]
_BY_CREATED = ["t-e", "t-a", "t-d", "t-f", "t-b", "t-c"]
_BY_UPDATED = ["t-c", "t-e", "t-f", "t-b", "t-a", "t-d"]
_EXPECTED = {
    "updated_cycle": _BY_CYCLE,
    "created_at": _BY_CREATED,
    "updated_at": _BY_UPDATED,
}


async def _seed_adversarial(store: SqliteEngravaCore) -> None:
    """Insert the adversarial rows; one creation time is given with an offset."""
    for thought_id, cycle, created_minute, updated_minute in _ADVERSARIAL:
        created_at = f"2026-01-01T10:{created_minute:02d}:00+00:00"
        if thought_id == "t-e":
            # The same instant as 10:50 UTC, spelled in another zone: the
            # stored form is canonical UTC, so text order is still time order.
            created_at = "2026-01-01T12:50:00+02:00"
        await store.create_thought(
            _thought(
                thought_id,
                updated_cycle=cycle,
                created_at=created_at,
                updated_at=f"2026-01-02T10:{updated_minute:02d}:00+00:00",
            )
        )


class TestOrderBy:
    """Each ``order_by`` value returns exactly its own id sequence."""

    def test_the_fixture_orders_all_differ(self) -> None:
        """Guard the fixture: no two orders agree, and none is insertion or id order."""
        orders = [_BY_CYCLE, _BY_CREATED, _BY_UPDATED, _INSERTION, _ID_DESC]
        for i, first in enumerate(orders):
            for second in orders[i + 1 :]:
                assert first != second
        assert sorted(_INSERTION) == sorted(_ID_DESC)

    @pytest.mark.parametrize("order_by", ORDER_VALUES)
    async def test_each_value_returns_its_sequence(
        self, store: SqliteEngravaCore, order_by: OrderBy
    ) -> None:
        await _seed_adversarial(store)

        listed = await store.list_thoughts(order_by=order_by)

        assert _ids(listed) == _EXPECTED[order_by]

    async def test_the_default_is_the_cycle_order(self, store: SqliteEngravaCore) -> None:
        await _seed_adversarial(store)

        assert _ids(await store.list_thoughts()) == _BY_CYCLE

    async def test_a_page_of_a_wall_time_order_starts_at_the_newest_row(
        self, store: SqliteEngravaCore
    ) -> None:
        """``limit`` and ``offset`` cut the ordered list, not an unordered one."""
        await _seed_adversarial(store)

        by_updated = await store.list_thoughts(order_by="updated_at", limit=2, offset=1)
        by_created = await store.list_thoughts(order_by="created_at", limit=2)

        assert _ids(by_updated) == _BY_UPDATED[1:3]
        assert _ids(by_created) == _BY_CREATED[:2]

    async def test_a_row_without_a_wall_time_sorts_last(self, store: SqliteEngravaCore) -> None:
        """A legacy row with no stamp is older than every stamped row, not first."""
        await _seed_adversarial(store)
        await store._db.execute("UPDATE thought SET updated_at = NULL WHERE thought_id = 't-c'")
        await store._db.commit()

        listed = await store.list_thoughts(order_by="updated_at")

        assert _ids(listed) == [*[i for i in _BY_UPDATED if i != "t-c"], "t-c"]


# ---------------------------------------------------------------------------
# The tiebreak: rows tied on every key but thought_id
# ---------------------------------------------------------------------------

_TIED_COUNT = 40
_TIED_IDS_DESC = [f"t-{i:02d}" for i in reversed(range(_TIED_COUNT))]


async def _seed_tied(store: SqliteEngravaCore) -> None:
    """Insert 40 rows that tie on cycle, creation time and update time.

    The insertion order is a fixed scramble (17 is coprime to 40), so it is
    neither ascending nor descending by id: a listing that falls back to
    insertion order cannot pass for an id order.
    """
    for step in range(_TIED_COUNT):
        i = (step * 17) % _TIED_COUNT
        await store.create_thought(
            _thought(
                f"t-{i:02d}",
                updated_cycle=7,
                created_at="2026-02-01T00:00:00+00:00",
                updated_at="2026-02-02T00:00:00+00:00",
            )
        )


async def _page_through(
    store: SqliteEngravaCore, order_by: OrderBy, *, size: int
) -> list[list[str]]:
    """Walk ``list_thoughts`` by ``size`` until a short page ends the set."""
    pages: list[list[str]] = []
    offset = 0
    while True:
        page = await store.list_thoughts(order_by=order_by, limit=size, offset=offset)
        pages.append(_ids(page))
        if len(page) < size:
            return pages
        offset += size


class TestTiebreak:
    """Tied rows come back by ``thought_id`` descending, page after page."""

    @pytest.mark.parametrize("order_by", ORDER_VALUES)
    async def test_pages_of_seven_partition_the_tied_set_in_id_order(
        self, store: SqliteEngravaCore, order_by: OrderBy
    ) -> None:
        await _seed_tied(store)

        pages = await _page_through(store, order_by, size=7)

        assert [len(p) for p in pages] == [7, 7, 7, 7, 7, 5]
        flat = [thought_id for page in pages for thought_id in page]
        assert len(set(flat)) == _TIED_COUNT
        assert flat == _TIED_IDS_DESC

    async def test_the_default_order_breaks_ties_by_id(self, store: SqliteEngravaCore) -> None:
        """No keyword at all: the cycle order is tie-broken too."""
        await _seed_tied(store)

        listed = await store.list_thoughts(limit=1000)

        assert _ids(listed) == _TIED_IDS_DESC

    async def test_a_tie_inside_a_larger_set_is_ordered_in_place(
        self, store: SqliteEngravaCore
    ) -> None:
        """Rows that do not tie keep their order; only the tied run is fixed."""
        for thought_id, cycle in (("t-m", 2), ("t-z", 1), ("t-a", 1), ("t-q", 1), ("t-k", 3)):
            await store.create_thought(_thought(thought_id, updated_cycle=cycle))

        assert _ids(await store.list_thoughts()) == ["t-k", "t-m", "t-z", "t-q", "t-a"]


# ---------------------------------------------------------------------------
# The order and the tiebreak hold with every existing filter
# ---------------------------------------------------------------------------

_PAST = "2020-01-01T00:00:00+00:00"
_ROW_COUNT = 24

_RED = MetadataFilter([FieldPredicate("$.team", FieldOp.EQ, "red")])
_SESSION_ONE = MetadataFilter([FieldPredicate("$.session_id", FieldOp.EQ, "s1")])


def _filter_rows() -> list[ThoughtRecord]:
    """Twenty-four rows whose tie groups cut across every filter.

    The ids are returned in a scrambled insertion order (5 is coprime to 24).
    Cycle, creation day and update day are not monotonic with the id, and every
    filtered slice used below still holds rows that tie on each of the keys.
    """
    rows: list[ThoughtRecord] = []
    for step in range(_ROW_COUNT):
        i = (step * 5) % _ROW_COUNT
        rows.append(
            _thought(
                f"f-{i:02d}",
                updated_cycle=(i // 4) % 3,
                created_at=f"2026-03-0{1 + (i // 4) % 2}T00:00:00+00:00",
                updated_at=f"2026-04-0{1 + (i // 6) % 2}T00:00:00+00:00",
                metadata={"team": "red" if i % 2 == 0 else "blue"},
                provenance=ProvenanceContext(session_id="s1" if i % 3 == 0 else "s2"),
                expires_at=_PAST if i % 4 == 0 else None,
            )
        )
    return rows


def _expected_ids(
    rows: list[ThoughtRecord], order_by: OrderBy, *, keep: set[int]
) -> tuple[list[str], int]:
    """Model the order on the python side: key descending, then id descending.

    Returns the ids of the rows whose numeric suffix is in ``keep`` and the
    number of distinct order keys among them (fewer than the rows means a tie).
    """

    def key(row: ThoughtRecord) -> tuple[object, str]:
        primary = {
            "updated_cycle": row.updated_cycle,
            "updated_at": row.updated_at,
            "created_at": row.created_at,
        }[order_by]
        return (primary, row.thought_id)

    kept = [r for r in rows if int(r.thought_id[2:]) in keep]
    kept.sort(key=key, reverse=True)
    distinct = len({key(r)[0] for r in kept})
    return [r.thought_id for r in kept], distinct


_ALL = set(range(_ROW_COUNT))
_LIVE = {i for i in _ALL if i % 4 != 0}
# scenario id -> (list_thoughts kwargs, the row numbers it must return)
_SCENARIOS: dict[str, tuple[dict[str, object], set[int]]] = {
    "metadata": ({"filters": _RED}, {i for i in _LIVE if i % 2 == 0}),
    "provenance": ({"provenance_filter": _SESSION_ONE}, {i for i in _LIVE if i % 3 == 0}),
    "include_expired": ({"include_expired": True}, _ALL),
    "everything": (
        {"filters": _RED, "provenance_filter": _SESSION_ONE, "include_expired": True},
        {i for i in _ALL if i % 6 == 0},
    ),
}


class TestOrderWithFilters:
    """The order and the tiebreak apply together with every existing filter."""

    @pytest.mark.parametrize("scenario", sorted(_SCENARIOS))
    @pytest.mark.parametrize("order_by", ORDER_VALUES)
    async def test_filtered_listing_is_ordered_and_pages_partition_it(
        self, store: SqliteEngravaCore, order_by: OrderBy, scenario: str
    ) -> None:
        rows = _filter_rows()
        for row in rows:
            await store.create_thought(row)
        kwargs, keep = _SCENARIOS[scenario]
        expected, distinct_keys = _expected_ids(rows, order_by, keep=keep)
        assert 4 <= len(expected) < _ROW_COUNT or scenario == "include_expired"
        assert distinct_keys < len(expected), "the slice must hold rows tied on the order key"

        whole = await store.list_thoughts(order_by=order_by, limit=1000, **kwargs)  # type: ignore[arg-type]  # kwargs are the keywords under test

        assert _ids(whole) == expected
        paged: list[str] = []
        for offset in range(0, len(expected), 4):
            page = await store.list_thoughts(
                order_by=order_by,
                limit=4,
                offset=offset,
                **kwargs,  # type: ignore[arg-type]  # kwargs are the keywords under test
            )
            paged.extend(_ids(page))
        assert paged == expected

    async def test_expired_rows_stay_out_unless_asked_for(self, store: SqliteEngravaCore) -> None:
        """Control: the expiry filter itself is unchanged by an order."""
        for row in _filter_rows():
            await store.create_thought(row)

        live = await store.list_thoughts(order_by="updated_at", limit=1000)
        everything = await store.list_thoughts(
            order_by="updated_at", include_expired=True, limit=1000
        )

        assert len(live) == len(_LIVE)
        assert len(everything) == _ROW_COUNT


# ---------------------------------------------------------------------------
# A type filter leaves the order and the pages as they are
# ---------------------------------------------------------------------------

_REFLECTION = ThoughtType.REFLECTION
_OBSERVATION = ThoughtType.OBSERVATION
# (thought_id, type, updated_cycle, created minute, updated minute), in
# INSERTION order, which is neither id order nor any time order. Inside each type
# the cycle, the creation time and the update time each tie across several rows
# (at least one tied run crosses a page of three), and the three orders differ.
_TYPED = (
    ("t-o3", _OBSERVATION, 4, 5, 30),
    ("t-r4", _REFLECTION, 2, 5, 10),
    ("t-r1", _REFLECTION, 4, 20, 0),
    ("t-o7", _OBSERVATION, 9, 20, 10),
    ("t-r6", _REFLECTION, 9, 40, 20),
    ("t-o1", _OBSERVATION, 9, 20, 30),
    ("t-r3", _REFLECTION, 4, 5, 30),
    ("t-o5", _OBSERVATION, 4, 40, 0),
    ("t-r2", _REFLECTION, 4, 20, 30),
    ("t-o2", _OBSERVATION, 5, 40, 0),
    ("t-r7", _REFLECTION, 2, 20, 30),
    ("t-o6", _OBSERVATION, 1, 5, 30),
    ("t-r5", _REFLECTION, 2, 40, 10),
    ("t-o4", _OBSERVATION, 3, 20, 10),
)

_TYPED_EXPECTED: dict[tuple[ThoughtType, OrderBy], list[str]] = {
    (_REFLECTION, "updated_cycle"): ["t-r6", "t-r3", "t-r2", "t-r1", "t-r7", "t-r5", "t-r4"],
    (_REFLECTION, "created_at"): ["t-r6", "t-r5", "t-r7", "t-r2", "t-r1", "t-r4", "t-r3"],
    (_REFLECTION, "updated_at"): ["t-r7", "t-r3", "t-r2", "t-r6", "t-r5", "t-r4", "t-r1"],
    (_OBSERVATION, "updated_cycle"): ["t-o7", "t-o1", "t-o2", "t-o5", "t-o3", "t-o4", "t-o6"],
    (_OBSERVATION, "created_at"): ["t-o5", "t-o2", "t-o7", "t-o4", "t-o1", "t-o6", "t-o3"],
    (_OBSERVATION, "updated_at"): ["t-o6", "t-o3", "t-o1", "t-o7", "t-o4", "t-o5", "t-o2"],
}


async def _seed_typed(store: SqliteEngravaCore) -> None:
    """Insert the two-type rows of ``_TYPED``."""
    for thought_id, thought_type, cycle, created_minute, updated_minute in _TYPED:
        await store.create_thought(
            _thought(
                thought_id,
                thought_type=thought_type,
                updated_cycle=cycle,
                created_at=f"2026-05-01T10:{created_minute:02d}:00+00:00",
                updated_at=f"2026-05-02T10:{updated_minute:02d}:00+00:00",
            )
        )


class TestOrderWithTypeFilter:
    """A ``thought_type`` filter changes which rows are listed, never their order."""

    @pytest.mark.parametrize("order_by", ORDER_VALUES)
    @pytest.mark.parametrize("thought_type", [_REFLECTION, _OBSERVATION])
    async def test_the_filtered_set_comes_back_in_order_page_by_page(
        self, store: SqliteEngravaCore, thought_type: ThoughtType, order_by: OrderBy
    ) -> None:
        await _seed_typed(store)
        expected = _TYPED_EXPECTED[(thought_type, order_by)]

        whole = await store.list_thoughts(
            thought_type=thought_type.value, order_by=order_by, limit=1000
        )
        pages = [
            _ids(
                await store.list_thoughts(
                    thought_type=thought_type.value, order_by=order_by, limit=3, offset=offset
                )
            )
            for offset in (0, 3, 6, 9)
        ]

        assert _ids(whole) == expected
        assert pages == [expected[0:3], expected[3:6], expected[6:], []]

    async def test_the_default_order_is_the_cycle_order(self, store: SqliteEngravaCore) -> None:
        await _seed_typed(store)

        listed = await store.list_thoughts(thought_type=_REFLECTION.value)

        assert _ids(listed) == _TYPED_EXPECTED[(_REFLECTION, "updated_cycle")]

    async def test_a_cycle_range_narrows_the_typed_set_in_place(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed_typed(store)

        listed = await store.list_thoughts(
            thought_type=_REFLECTION.value, min_cycle=3, max_cycle=4, limit=1000
        )

        assert _ids(listed) == ["t-r3", "t-r2", "t-r1"]

    @pytest.mark.parametrize(
        ("bounds", "expected"),
        [
            pytest.param({"min_cycle": 3}, ["t-r6", "t-r3", "t-r2", "t-r1"], id="min"),
            pytest.param(
                {"max_cycle": 4}, ["t-r3", "t-r2", "t-r1", "t-r7", "t-r5", "t-r4"], id="max"
            ),
        ],
    )
    async def test_one_cycle_bound_narrows_the_typed_set_in_place(
        self, store: SqliteEngravaCore, bounds: dict[str, int], expected: list[str]
    ) -> None:
        await _seed_typed(store)

        listed = await store.list_thoughts(thought_type=_REFLECTION.value, limit=1000, **bounds)  # type: ignore[arg-type]  # the bounds are the keywords under test

        assert _ids(listed) == expected


# ---------------------------------------------------------------------------
# An unknown order_by is refused before any SQL runs
# ---------------------------------------------------------------------------


class TestUnknownOrderBy:
    """A value outside the three raises ``ValueError`` and reads nothing."""

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "UPDATED_AT",
            "updated_cycle ASC",
            "thought_id",
            "priority",
            "updated_cycle; DROP TABLE thought",
            None,
        ],
    )
    async def test_refused_before_any_statement_runs(
        self, store: SqliteEngravaCore, bad: str | None
    ) -> None:
        await _seed_adversarial(store)
        statements: list[str] = []
        await store._db.set_trace_callback(statements.append)
        try:
            with pytest.raises(ValueError, match="order_by"):
                await store.list_thoughts(order_by=bad)  # type: ignore[arg-type]  # an invalid value, on purpose
        finally:
            await store._db.set_trace_callback(lambda _statement: None)

        assert statements == []
        assert _ids(await store.list_thoughts()) == _BY_CYCLE

    async def test_the_message_names_the_accepted_values(self, store: SqliteEngravaCore) -> None:
        with pytest.raises(ValueError, match=r"updated_cycle.*updated_at.*created_at"):
            await store.list_thoughts(order_by="newest")  # type: ignore[arg-type]  # an invalid value, on purpose


# ---------------------------------------------------------------------------
# get_edges(limit=) breaks weight ties by edge_id descending
# ---------------------------------------------------------------------------

# (edge_id, direction relative to the hub, weight), in INSERTION order.
_HUB_EDGES = (
    ("e-m", "out", 0.5),
    ("e-x", "out", 0.5),
    ("e-b", "out", 0.5),
    ("e-q", "out", 0.9),
    ("e-n", "in", 0.5),
    ("e-k", "out", 0.5),
    ("e-z", "out", 0.1),
    ("e-a", "in", 0.5),
    ("e-d", "out", 0.5),
)


async def _seed_hub(store: SqliteEngravaCore) -> None:
    await store.create_thought(_thought("hub"))
    for edge_id, direction, weight in _HUB_EDGES:
        spoke = f"spoke-{edge_id}"
        await store.create_thought(_thought(spoke))
        from_id, to_id = ("hub", spoke) if direction == "out" else (spoke, "hub")
        await store.create_edge(
            EdgeRecord(
                edge_id=edge_id,
                from_thought_id=from_id,
                to_thought_id=to_id,
                edge_type=EdgeType.ASSOCIATED,
                weight=weight,
                created_cycle=0,
            )
        )


class TestGetEdgesTiebreak:
    """With a limit, equal weights are ordered by ``edge_id`` descending."""

    async def test_both_directions(self, store: SqliteEngravaCore) -> None:
        await _seed_hub(store)

        edges = await store.get_edges("hub", limit=9)

        assert [e.edge_id for e in edges] == [
            "e-q",
            "e-x",
            "e-n",
            "e-m",
            "e-k",
            "e-d",
            "e-b",
            "e-a",
            "e-z",
        ]

    async def test_the_limit_cuts_the_tied_run_by_id(self, store: SqliteEngravaCore) -> None:
        """Which of the tied edges survive the bound is decided by id, not by luck."""
        await _seed_hub(store)

        edges = await store.get_edges("hub", limit=4)

        assert [e.edge_id for e in edges] == ["e-q", "e-x", "e-n", "e-m"]

    async def test_out_and_in(self, store: SqliteEngravaCore) -> None:
        await _seed_hub(store)

        out = await store.get_edges("hub", direction="OUT", limit=3)
        inbound = await store.get_edges("hub", direction="IN", limit=3)

        assert [e.edge_id for e in out] == ["e-q", "e-x", "e-m"]
        assert [e.edge_id for e in inbound] == ["e-n", "e-a"]

    async def test_without_a_limit_every_edge_is_returned(self, store: SqliteEngravaCore) -> None:
        """Control: ``limit=None`` still returns the full adjacency."""
        await _seed_hub(store)

        edges = await store.get_edges("hub")

        assert {e.edge_id for e in edges} == {edge_id for edge_id, _, _ in _HUB_EDGES}


# ---------------------------------------------------------------------------
# The read-only view and the read protocol
# ---------------------------------------------------------------------------


class TestViewAndProtocol:
    """``ReadOnlyEngrava`` and ``EngravaReadProtocol`` carry the keyword too."""

    @pytest.mark.parametrize("order_by", ORDER_VALUES)
    async def test_the_view_lists_in_the_order_asked_for(
        self, store: SqliteEngravaCore, order_by: OrderBy
    ) -> None:
        await _seed_adversarial(store)
        view = ReadOnlyEngrava(store)

        listed = await view.list_thoughts(order_by=order_by)

        assert _ids(listed) == _EXPECTED[order_by]

    async def test_the_view_forwards_the_keyword_by_name(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        async def spy(*_args: object, **kwargs: object) -> list[ThoughtRecord]:
            captured.update(kwargs)
            return []

        monkeypatch.setattr(store, "list_thoughts", spy)

        await ReadOnlyEngrava(store).list_thoughts(order_by="created_at")

        assert captured.get("order_by") == "created_at"

    async def test_the_view_still_satisfies_the_protocol(self, store: SqliteEngravaCore) -> None:
        assert isinstance(ReadOnlyEngrava(store), EngravaReadProtocol)

    def test_the_store_the_view_and_the_protocol_declare_the_same_keyword(self) -> None:
        spelled = "Literal[" + ", ".join(repr(value) for value in ORDER_VALUES) + "]"
        for owner in (SqliteEngravaCore, ReadOnlyEngrava, EngravaReadProtocol):
            parameter = inspect.signature(owner.list_thoughts).parameters["order_by"]

            assert parameter.kind is inspect.Parameter.KEYWORD_ONLY, owner
            assert parameter.default == "updated_cycle", owner
            assert parameter.annotation == spelled, owner
