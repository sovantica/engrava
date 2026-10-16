"""Metadata filters and deterministic paging on ``list_thoughts``, ``count_thoughts``

and ``list_edges``.

``search_hybrid`` could already scope a ranked query to a metadata predicate
(``filters=``); listing could not. This module pins:

* ``list_thoughts(filters=)`` / ``count_thoughts(filters=)`` — the same typed
  metadata-filter machinery as search, applied **before** ``LIMIT``/``OFFSET``,
  so a filtered page and a filtered count agree.
* ``list_edges(endpoint_filters=)`` — an edge is kept only when **both**
  endpoints' thoughts exist and match the predicate.
* ``list_edges(offset=)`` and its new deterministic tie order
  (``created_cycle DESC, edge_id DESC``), so consecutive pages partition the
  filtered set with no gap or overlap.
* ``ReadOnlyEngrava`` forwards every new argument of its four read methods,
  and still satisfies :class:`EngravaReadProtocol`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from engrava.domain.models.thought import MetadataValue


def _thought(
    thought_id: str,
    *,
    essence: str = "essence",
    updated_cycle: int = 0,
    metadata: dict[str, MetadataValue] | None = None,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    priority: Priority = Priority.P3,
    lifecycle_status: LifecycleStatus = LifecycleStatus.ACTIVE,
) -> ThoughtRecord:
    """Build a minimal, otherwise-default thought for listing tests."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=essence,
        content=essence,
        priority=priority,
        lifecycle_status=lifecycle_status,
        created_cycle=0,
        updated_cycle=updated_cycle,
        source="test",
        metadata=metadata or {},
    )


def _edge(
    edge_id: str,
    from_id: str,
    to_id: str,
    *,
    created_cycle: int = 0,
    edge_type: EdgeType = EdgeType.ASSOCIATED,
) -> EdgeRecord:
    """Build a minimal edge with an explicit, stable ``edge_id``."""
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=from_id,
        to_thought_id=to_id,
        edge_type=edge_type,
        weight=1.0,
        created_cycle=created_cycle,
    )


def _ids(thoughts: list[ThoughtRecord]) -> list[str]:
    """Extract ordered thought ids from a ``list_thoughts`` result."""
    return [t.thought_id for t in thoughts]


def _edge_ids(edges: list[EdgeRecord]) -> list[str]:
    """Extract ordered edge ids from a ``list_edges`` result."""
    return [e.edge_id for e in edges]


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """Plain in-memory store, no FK enforcement (one test needs a dangling edge)."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await conn.close()


# ---------------------------------------------------------------------------
# list_thoughts(filters=)
# ---------------------------------------------------------------------------


class TestListThoughtsFilters:
    """``list_thoughts(filters=)`` scopes the metadata-typed read."""

    async def test_in_with_null_returns_scoped_and_default_rows(
        self, store: SqliteEngravaCore
    ) -> None:
        """``IN ("a", None)`` returns the "a"-scoped rows and the no-scope rows."""
        await store.create_thought(_thought("a1", metadata={"scope": "a"}))
        await store.create_thought(_thought("b1", metadata={"scope": "b"}))
        await store.create_thought(_thought("none1", metadata={}))

        result = await store.list_thoughts(
            filters=MetadataFilter([FieldPredicate("$.scope", FieldOp.IN, ("a", None))]),
            limit=1000,
        )

        assert {t.thought_id for t in result} == {"a1", "none1"}

    async def test_paging_after_the_filter(self, store: SqliteEngravaCore) -> None:
        """Five "a" rows interleaved with "b" rows: limit=2, offset=2 is the 3rd/4th "a" row.

        A planted mutation this test must catch: filtering ``list_thoughts``
        results in Python *after* ``LIMIT``/``OFFSET`` instead of in the
        ``WHERE`` clause -- the "b" rows would then consume page slots and the
        3rd/4th "a" rows would never surface at ``offset=2``.
        """
        cycle = 10
        for i in range(1, 6):
            await store.create_thought(
                _thought(f"a{i}", metadata={"scope": "a"}, updated_cycle=cycle)
            )
            cycle -= 1
            await store.create_thought(
                _thought(f"b{i}", metadata={"scope": "b"}, updated_cycle=cycle)
            )
            cycle -= 1

        page = await store.list_thoughts(
            filters=MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")]),
            limit=2,
            offset=2,
        )

        assert _ids(page) == ["a3", "a4"]

    async def test_malformed_metadata_matches_no_non_empty_filter(
        self, store: SqliteEngravaCore
    ) -> None:
        """A row with malformed ``metadata_json`` never matches a non-empty filter."""
        await store.create_thought(_thought("good", metadata={"scope": "a"}))
        await store.create_thought(_thought("bad", metadata={"scope": "a"}))
        await store._db.execute(
            "UPDATE thought SET metadata_json = ? WHERE thought_id = ?",
            ("{not valid json", "bad"),
        )
        await store._db.commit()

        result = await store.list_thoughts(
            filters=MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")]),
            limit=1000,
        )

        assert _ids(result) == ["good"]

    async def test_empty_filter_matches_no_filter(self, store: SqliteEngravaCore) -> None:
        """``filters=MetadataFilter()`` (empty) returns what ``filters=None`` returns."""
        await store.create_thought(_thought("x1", metadata={"scope": "a"}))
        await store.create_thought(_thought("x2", metadata={"scope": "b"}))

        unfiltered = await store.list_thoughts(limit=1000)
        empty_filter = await store.list_thoughts(filters=MetadataFilter(), limit=1000)

        assert _ids(empty_filter) == _ids(unfiltered)


# ---------------------------------------------------------------------------
# count_thoughts(filters=)
# ---------------------------------------------------------------------------


class TestCountThoughtsFilters:
    """``count_thoughts(filters=)`` agrees with ``list_thoughts`` under the same filter."""

    async def test_count_agrees_with_list_and_differs_from_unfiltered(
        self, store: SqliteEngravaCore
    ) -> None:
        """A planted mutation this test must catch: drop the ``filters`` clause from

        ``count_thoughts`` -- it would then equal the unfiltered count instead of
        the filtered ``list_thoughts`` length.
        """
        for i in range(3):
            await store.create_thought(_thought(f"a{i}", metadata={"scope": "a"}))
        for i in range(2):
            await store.create_thought(_thought(f"b{i}", metadata={"scope": "b"}))

        a_filter = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])
        listed = await store.list_thoughts(filters=a_filter, limit=1000)
        counted = await store.count_thoughts(filters=a_filter)
        unfiltered_count = await store.count_thoughts()

        assert counted == len(listed) == 3
        assert counted != unfiltered_count


# ---------------------------------------------------------------------------
# list_edges(endpoint_filters=)
# ---------------------------------------------------------------------------


class TestListEdgesEndpointFilters:
    """``endpoint_filters=`` keeps an edge only when BOTH endpoints match."""

    async def test_both_endpoints_must_match(self, store: SqliteEngravaCore) -> None:
        """a->a passes; a->b, b->a, b->b and a-><missing> are excluded.

        A planted mutation this test must catch: checking only the ``from``
        endpoint (would wrongly admit a->b) or only the ``to`` endpoint (would
        wrongly admit b->a).
        """
        await store.create_thought(_thought("ta1", metadata={"scope": "a"}))
        await store.create_thought(_thought("ta2", metadata={"scope": "a"}))
        await store.create_thought(_thought("tb1", metadata={"scope": "b"}))
        await store.create_thought(_thought("tb2", metadata={"scope": "b"}))

        await store.create_edge(_edge("e-a-a", "ta1", "ta2"))
        await store.create_edge(_edge("e-a-b", "ta1", "tb1"))
        await store.create_edge(_edge("e-b-a", "tb1", "ta2"))
        await store.create_edge(_edge("e-b-b", "tb1", "tb2"))
        # A dangling edge: "from" matches the filter, but "to" resolves no
        # thought at all. FK enforcement is toggled off for this one raw
        # insert (``ensure_schema`` turns it on) so the row can exist; the
        # EXISTS-based endpoint check must not match it.
        await store._db.execute("PRAGMA foreign_keys = OFF")
        await store._db.execute(
            "INSERT INTO edge "
            "(edge_id, from_thought_id, to_thought_id, edge_type, weight, "
            " created_cycle, source, decay_multiplier, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "e-a-missing",
                "ta1",
                "missing-thought",
                str(EdgeType.ASSOCIATED),
                1.0,
                0,
                "EXPERIENCE",
                1.0,
                "{}",
            ),
        )
        await store._db.commit()
        await store._db.execute("PRAGMA foreign_keys = ON")

        result = await store.list_edges(
            endpoint_filters=MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")]),
        )

        assert _edge_ids(result) == ["e-a-a"]

    async def test_endpoint_filter_composes_with_paging(self, store: SqliteEngravaCore) -> None:
        """``endpoint_filters`` narrows the set the ``limit``/``offset`` page cuts from.

        Matching (``a->a``) and excluded (``b->b``) edges are interleaved by
        ``created_cycle`` so the unfiltered and filtered orderings disagree
        from the very first row. A planted mutation this test must catch:
        applying ``endpoint_filters`` in Python to an already-paginated SQL
        page (``LIMIT``/``OFFSET`` cut from the *unfiltered* set first) --
        the second page would then hold a mix of one matching and one
        excluded edge (or fewer rows) instead of the third and fourth
        matching edges.
        """
        await store.create_thought(_thought("ta1", metadata={"scope": "a"}))
        await store.create_thought(_thought("ta2", metadata={"scope": "a"}))
        await store.create_thought(_thought("tb1", metadata={"scope": "b"}))
        await store.create_thought(_thought("tb2", metadata={"scope": "b"}))

        # Five distinct edge_types, so the (from, to, type) UNIQUE constraint
        # allows five edges between the same ta1->ta2 pair (and, separately,
        # five between tb1->tb2).
        edge_types = (
            EdgeType.ASSOCIATED,
            EdgeType.DEPENDS_ON,
            EdgeType.DERIVED_FROM,
            EdgeType.MESSAGE_OF,
            EdgeType.BRIDGE,
        )

        # Interleaved, strictly decreasing created_cycle: m1, x1, m2, x2, m3,
        # x3, m4, x4, m5, x5 -- the unfiltered DESC order and the
        # scope="a"-filtered DESC order disagree from the first row on.
        cycle = 10
        for i, edge_type in zip(range(1, 6), edge_types, strict=True):
            await store.create_edge(
                _edge(f"m{i}", "ta1", "ta2", created_cycle=cycle, edge_type=edge_type)
            )
            cycle -= 1
            await store.create_edge(
                _edge(f"x{i}", "tb1", "tb2", created_cycle=cycle, edge_type=edge_type)
            )
            cycle -= 1

        a_filter = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])
        full_filtered = await store.list_edges(endpoint_filters=a_filter, limit=5000)
        assert _edge_ids(full_filtered) == ["m1", "m2", "m3", "m4", "m5"]

        second_page = await store.list_edges(endpoint_filters=a_filter, limit=2, offset=2)

        assert _edge_ids(second_page) == ["m3", "m4"]


class TestListEdgesPaging:
    """``offset=`` and the ``(created_cycle DESC, edge_id DESC)`` tie order."""

    async def test_deterministic_order_and_paging_partition(self, store: SqliteEngravaCore) -> None:
        """Five tied-cycle edges, inserted out of ``edge_id`` order.

        A planted mutation this test must catch: dropping ``edge_id DESC``
        from the order (the result order would then depend on the query
        plan, not the edge id); and ignoring ``offset`` (pages would
        overlap/repeat instead of partitioning the ordered list).
        """
        for i in range(6):
            await store.create_thought(_thought(f"n{i}"))
        # Insertion order deliberately differs from `edge_id DESC`
        # ("e", "d", "c", "b", "a").
        for edge_id, (src, dst) in zip(
            ("edge-e", "edge-a", "edge-d", "edge-b", "edge-c"),
            (("n0", "n1"), ("n1", "n2"), ("n2", "n3"), ("n3", "n4"), ("n4", "n5")),
            strict=True,
        ):
            await store.create_edge(_edge(edge_id, src, dst, created_cycle=5))

        expected_order = ["edge-e", "edge-d", "edge-c", "edge-b", "edge-a"]

        full = await store.list_edges(limit=5000)
        assert _edge_ids(full) == expected_order

        page_0 = await store.list_edges(limit=2, offset=0)
        page_1 = await store.list_edges(limit=2, offset=2)
        page_2 = await store.list_edges(limit=2, offset=4)
        assert _edge_ids(page_0) + _edge_ids(page_1) + _edge_ids(page_2) == expected_order

    async def test_negative_offset_rejected(self, store: SqliteEngravaCore) -> None:
        """``offset=-1`` raises ``ValueError`` before any query."""
        with pytest.raises(ValueError, match="offset"):
            await store.list_edges(offset=-1)


# ---------------------------------------------------------------------------
# ReadOnlyEngrava forwards the new listing arguments
# ---------------------------------------------------------------------------


class TestReadOnlyEngravaForwardsListingArguments:
    """The view forwards ``filters=`` / ``endpoint_filters=`` / ``offset=`` verbatim."""

    async def test_still_satisfies_the_read_protocol(self, store: SqliteEngravaCore) -> None:
        """Adding keyword-only parameters does not drop protocol membership."""
        ro_store = ReadOnlyEngrava(store)
        assert isinstance(ro_store, EngravaReadProtocol)

    async def test_list_thoughts_filters_forwarded(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_thought("a1", metadata={"scope": "a"}))
        await store.create_thought(_thought("b1", metadata={"scope": "b"}))
        ro_store = ReadOnlyEngrava(store)
        a_filter = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])

        ro_result = await ro_store.list_thoughts(filters=a_filter, limit=1000)
        inner_result = await store.list_thoughts(filters=a_filter, limit=1000)

        assert _ids(ro_result) == _ids(inner_result) == ["a1"]

    async def test_list_edges_endpoint_filters_and_offset_forwarded(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(_thought("ta1", metadata={"scope": "a"}))
        await store.create_thought(_thought("ta2", metadata={"scope": "a"}))
        await store.create_thought(_thought("tb1", metadata={"scope": "b"}))
        await store.create_edge(_edge("e-a-a", "ta1", "ta2", created_cycle=1))
        await store.create_edge(_edge("e-a-b", "ta1", "tb1", created_cycle=2))
        ro_store = ReadOnlyEngrava(store)
        a_filter = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])

        ro_result = await ro_store.list_edges(endpoint_filters=a_filter, offset=0)
        inner_result = await store.list_edges(endpoint_filters=a_filter, offset=0)

        assert _edge_ids(ro_result) == _edge_ids(inner_result) == ["e-a-a"]


# ---------------------------------------------------------------------------
# Per-parameter forwarding spies
# ---------------------------------------------------------------------------
#
# The equivalence test above calls both sides with offset=0 -- the default --
# so it cannot tell a dropped ``offset`` forwarding from a correct one (a
# real regression: a reviewer dropped the offset forwarding from
# ReadOnlyEngrava.list_edges and the suite still passed). Each spy below
# checks exactly one named keyword, with a non-default value, at the
# ReadOnlyEngrava -> wrapped-store boundary (the only forwarding boundary
# list_thoughts and list_edges have; count_thoughts has none -- it builds
# its own SQL directly -- so its spy is at the SQL layer instead).

_SPY_FILTERS = MetadataFilter([FieldPredicate("$.probe", FieldOp.EQ, "spy")])


class TestReadOnlyEngravaForwardingSpies:
    """Each listing keyword is forwarded by name, checked independently."""

    async def test_list_thoughts_filters(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        async def spy(*_args: object, **kwargs: object) -> list[ThoughtRecord]:
            captured.update(kwargs)
            return []

        monkeypatch.setattr(store, "list_thoughts", spy)
        ro_store = ReadOnlyEngrava(store)

        await ro_store.list_thoughts(filters=_SPY_FILTERS)

        assert captured.get("filters") == _SPY_FILTERS

    async def test_list_edges_endpoint_filters(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        async def spy(*_args: object, **kwargs: object) -> list[EdgeRecord]:
            captured.update(kwargs)
            return []

        monkeypatch.setattr(store, "list_edges", spy)
        ro_store = ReadOnlyEngrava(store)

        await ro_store.list_edges(endpoint_filters=_SPY_FILTERS, offset=3)

        assert captured.get("endpoint_filters") == _SPY_FILTERS

    async def test_list_edges_offset(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        async def spy(*_args: object, **kwargs: object) -> list[EdgeRecord]:
            captured.update(kwargs)
            return []

        monkeypatch.setattr(store, "list_edges", spy)
        ro_store = ReadOnlyEngrava(store)

        await ro_store.list_edges(endpoint_filters=_SPY_FILTERS, offset=3)

        assert captured.get("offset") == 3

    async def test_count_thoughts_filters_reaches_the_query(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``count_thoughts`` has no Python delegation boundary -- it builds its

        own SQL directly -- so this spies one layer lower, on the executed
        statement's bound parameters, to check the ``filters`` predicate's
        own value actually reaches the query rather than being silently
        dropped before the ``WHERE`` clause is built.
        """
        captured: dict[str, object] = {}
        real_execute = store._db.execute

        async def spy_execute(sql: str, params: object = ()) -> object:
            captured["sql"] = sql
            captured["params"] = list(params) if params else []
            return await real_execute(sql, params)

        monkeypatch.setattr(store._db, "execute", spy_execute)

        await store.count_thoughts(filters=_SPY_FILTERS)

        assert "spy" in captured["params"]
