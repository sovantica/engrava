"""``thought_type=``, ``lifecycle_status=`` and ``priority=`` on ``search_hybrid`` / ``recall``.

``search_hybrid`` could already scope a ranked query to a metadata predicate
(``filters=``); it had no way to scope it to the thought's own enum columns.
This module pins:

* the three column filters are applied **pre-ranking**, at every candidate-
  producing site (the FTS arm, the vector arm, the query-less fallback and
  the ``CONSOLIDATED_FROM`` expansion) -- a post-rank drop would return fewer
  than ``top_k`` eligible rows, which is the discriminating case each test
  proves via an unfiltered control first;
* the column predicate is combined with the metadata predicate, but sits
  **outside** the ``json_valid`` guard -- a column-only filter still matches a
  row whose ``metadata_json`` is malformed;
* ``lifecycle_status="ARCHIVED"`` needs the ``include_archived=True`` escape
  hatch, exactly like the existing archived-exclusion default;
* ``recall`` forwards all three to ``search_hybrid``;
* ``ReadOnlyEngrava`` forwards all three on both methods.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    FieldOp,
    FieldPredicate,
    HybridSearchResult,
    KnowledgeSource,
    LifecycleStatus,
    MetadataFilter,
    Priority,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    VisibilityQueryFilter,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from engrava.domain.models.thought import MetadataValue

_DIM = 4
#: A row's embedding, identical to the query vector used below -- cosine 1.0.
_NEAR_VECTOR = [1.0, 0.0, 0.0, 0.0]
#: A row's embedding with a small but positive cosine against the query
#: vector above (``0.1 / sqrt(0.1^2 + 0.995^2) ~= 0.0995``), so it is still an
#: eligible candidate (the default ``threshold=0.0``), just a weaker match.
_FAR_VECTOR = [0.1, 0.995, 0.0, 0.0]


def _thought(
    thought_id: str,
    *,
    content: str = "content",
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    priority: Priority = Priority.P3,
    lifecycle_status: LifecycleStatus = LifecycleStatus.ACTIVE,
    metadata: dict[str, MetadataValue] | None = None,
) -> ThoughtRecord:
    """Build a minimal, otherwise-default thought for search column-filter tests."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=content,
        content=content,
        priority=priority,
        lifecycle_status=lifecycle_status,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        metadata=metadata or {},
    )


def _ids(results: list[tuple[str, float]]) -> set[str]:
    """Collect thought ids from scored results."""
    return {thought_id for thought_id, _ in results}


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """Plain in-memory store, no embedding provider (vectors are stored explicitly)."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await conn.close()


async def _populate_prerank_corpus(
    store: SqliteEngravaCore,
    *,
    excluded_kwargs: dict[str, object],
    eligible_kwargs: dict[str, object],
    count: int = 3,
) -> None:
    """Three strong FTS/vector matches carrying ``excluded_kwargs``, three weaker

    matches carrying ``eligible_kwargs``. Both groups match the query
    ``"widget"`` and both carry a stored embedding near the query vector
    ``_NEAR_VECTOR`` (the excluded group) or further from it (the eligible
    group), so an unfiltered call of either arm alone, or both, ranks the
    excluded group strictly above the eligible group.
    """
    for i in range(count):
        tid = f"excluded{i}"
        await store.create_thought(
            _thought(tid, content="widget widget widget widget widget", **excluded_kwargs)
        )
        await store.store_embedding(tid, _NEAR_VECTOR, model_name="column-filter-fixture")
    for i in range(count):
        tid = f"eligible{i}"
        await store.create_thought(
            _thought(
                tid,
                content="widget filler filler filler filler filler filler filler",
                **eligible_kwargs,
            )
        )
        await store.store_embedding(tid, _FAR_VECTOR, model_name="column-filter-fixture")


# ---------------------------------------------------------------------------
# Pre-ranking: FTS-only, vector-only, both arms -- thought_type
# ---------------------------------------------------------------------------


class TestPreRankingThoughtType:
    """``thought_type=`` excludes before the page is cut, on every arm.

    A planted mutation this test must catch: drop the column predicate from
    ``filter_clause_t`` / ``filter_clause_plain`` and instead filter the
    final ranked page in Python -- the unfiltered control proves the
    excluded rows outrank the eligible ones, so a post-rank filter would
    return fewer than ``top_k`` eligible rows (here, zero).
    """

    async def test_fts_only(self, store: SqliteEngravaCore) -> None:
        top_k = 3
        await _populate_prerank_corpus(
            store,
            excluded_kwargs={"thought_type": ThoughtType.OBSERVATION},
            eligible_kwargs={"thought_type": ThoughtType.TASK},
        )

        control = await store.search_hybrid("widget", top_k=top_k, vector_weight=0.0)
        assert _ids(control.results) == {f"excluded{i}" for i in range(top_k)}

        filtered = await store.search_hybrid(
            "widget", top_k=top_k, vector_weight=0.0, thought_type="TASK"
        )
        assert _ids(filtered.results) == {f"eligible{i}" for i in range(top_k)}

    async def test_vector_only(self, store: SqliteEngravaCore) -> None:
        top_k = 3
        await _populate_prerank_corpus(
            store,
            excluded_kwargs={"thought_type": ThoughtType.OBSERVATION},
            eligible_kwargs={"thought_type": ThoughtType.TASK},
        )

        control = await store.search_hybrid(
            "zzz-no-fts-match", query_vector=_NEAR_VECTOR, top_k=top_k, fts_weight=0.0
        )
        assert _ids(control.results) == {f"excluded{i}" for i in range(top_k)}

        filtered = await store.search_hybrid(
            "zzz-no-fts-match",
            query_vector=_NEAR_VECTOR,
            top_k=top_k,
            fts_weight=0.0,
            thought_type="TASK",
        )
        assert _ids(filtered.results) == {f"eligible{i}" for i in range(top_k)}

    async def test_both_arms(self, store: SqliteEngravaCore) -> None:
        top_k = 3
        await _populate_prerank_corpus(
            store,
            excluded_kwargs={"thought_type": ThoughtType.OBSERVATION},
            eligible_kwargs={"thought_type": ThoughtType.TASK},
        )

        control = await store.search_hybrid("widget", query_vector=_NEAR_VECTOR, top_k=top_k)
        assert _ids(control.results) == {f"excluded{i}" for i in range(top_k)}

        filtered = await store.search_hybrid(
            "widget", query_vector=_NEAR_VECTOR, top_k=top_k, thought_type="TASK"
        )
        assert _ids(filtered.results) == {f"eligible{i}" for i in range(top_k)}


class TestPreRankingOtherColumns:
    """``priority=`` and ``lifecycle_status=`` get the same pre-ranking treatment."""

    async def test_priority_fts_path(self, store: SqliteEngravaCore) -> None:
        top_k = 3
        await _populate_prerank_corpus(
            store,
            excluded_kwargs={"priority": Priority.P1},
            eligible_kwargs={"priority": Priority.P4},
        )

        control = await store.search_hybrid("widget", top_k=top_k, vector_weight=0.0)
        assert _ids(control.results) == {f"excluded{i}" for i in range(top_k)}

        filtered = await store.search_hybrid(
            "widget", top_k=top_k, vector_weight=0.0, priority="P4"
        )
        assert _ids(filtered.results) == {f"eligible{i}" for i in range(top_k)}

    async def test_lifecycle_status_vector_path(self, store: SqliteEngravaCore) -> None:
        top_k = 3
        await _populate_prerank_corpus(
            store,
            excluded_kwargs={"lifecycle_status": LifecycleStatus.ACTIVE},
            eligible_kwargs={"lifecycle_status": LifecycleStatus.DONE},
        )

        control = await store.search_hybrid(
            "zzz-no-fts-match", query_vector=_NEAR_VECTOR, top_k=top_k, fts_weight=0.0
        )
        assert _ids(control.results) == {f"excluded{i}" for i in range(top_k)}

        filtered = await store.search_hybrid(
            "zzz-no-fts-match",
            query_vector=_NEAR_VECTOR,
            top_k=top_k,
            fts_weight=0.0,
            lifecycle_status="DONE",
        )
        assert _ids(filtered.results) == {f"eligible{i}" for i in range(top_k)}


# ---------------------------------------------------------------------------
# The column predicate and the metadata/visibility predicate are a real AND
# ---------------------------------------------------------------------------


class TestColumnAndMetadataConjunction:
    """A column filter combined with ``filters=``/``visibility=`` is a true ``AND``.

    Three rows per case: one matches both predicates, one matches only the
    column predicate, one matches only the metadata (or visibility)
    predicate. Only the first may ever return. A planted mutation this test
    must catch: ``_compile_scoped_search_predicate`` returning just the
    column fragment whenever a column filter is present, silently dropping
    the metadata/visibility half of the conjunction -- both the
    column-only-failure row and the metadata-only-failure row would then be
    treated as if they matched, each via a different mechanism (the metadata
    one by combination; the metadata-only-failure row additionally matches
    ``thought_type`` so it, too, would wrongly be admitted).
    """

    async def test_filters_and_column_filter_combine(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _thought(
                "both",
                content="kappa widget",
                thought_type=ThoughtType.TASK,
                metadata={"scope": "a"},
            )
        )
        await store.create_thought(
            _thought(
                "fails_column",
                content="kappa widget",
                thought_type=ThoughtType.OBSERVATION,
                metadata={"scope": "a"},
            )
        )
        await store.create_thought(
            _thought(
                "fails_metadata",
                content="kappa widget",
                thought_type=ThoughtType.TASK,
                metadata={"scope": "b"},
            )
        )
        a_filter = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])

        search_result = await store.search_hybrid(
            "kappa", top_k=10, thought_type="TASK", filters=a_filter
        )
        assert _ids(search_result.results) == {"both"}

        recall_result = await store.recall("kappa", top_k=10, thought_type="TASK", filters=a_filter)
        assert _ids(recall_result.results) == {"both"}

    async def test_visibility_and_column_filter_combine(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _thought(
                "both_vis",
                content="lambda widget",
                thought_type=ThoughtType.TASK,
                metadata={"visibility": "public"},
            )
        )
        await store.create_thought(
            _thought(
                "fails_column_vis",
                content="lambda widget",
                thought_type=ThoughtType.OBSERVATION,
                metadata={"visibility": "public"},
            )
        )
        await store.create_thought(
            _thought(
                "fails_vis",
                content="lambda widget",
                thought_type=ThoughtType.TASK,
                metadata={"visibility": "private", "owner": "someone-else"},
            )
        )
        public_only = VisibilityQueryFilter(allowed={"public"})

        search_result = await store.search_hybrid(
            "lambda", top_k=10, thought_type="TASK", visibility=public_only
        )
        assert _ids(search_result.results) == {"both_vis"}

        recall_result = await store.recall(
            "lambda", top_k=10, thought_type="TASK", visibility=public_only
        )
        assert _ids(recall_result.results) == {"both_vis"}


class TestColumnFiltersAreAnded:
    """``thought_type=``/``lifecycle_status=``/``priority=`` combine with ``AND``, not ``OR``.

    Four rows: one matches all three column filters, and three each fail
    exactly one. A planted mutation this test must catch:
    ``_compile_scoped_search_predicate`` joining the column terms with
    ``OR`` instead of ``AND`` -- every row satisfies at least one of the
    three terms (that is how each was built), so all four would match
    instead of only the one that satisfies all three.
    """

    async def test_search_hybrid_and_recall_require_all_three(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(
            _thought(
                "all_match",
                content="omicron widget",
                thought_type=ThoughtType.TASK,
                lifecycle_status=LifecycleStatus.DONE,
                priority=Priority.P4,
            )
        )
        await store.create_thought(
            _thought(
                "fails_type",
                content="omicron widget",
                thought_type=ThoughtType.OBSERVATION,
                lifecycle_status=LifecycleStatus.DONE,
                priority=Priority.P4,
            )
        )
        await store.create_thought(
            _thought(
                "fails_lifecycle",
                content="omicron widget",
                thought_type=ThoughtType.TASK,
                lifecycle_status=LifecycleStatus.ACTIVE,
                priority=Priority.P4,
            )
        )
        await store.create_thought(
            _thought(
                "fails_priority",
                content="omicron widget",
                thought_type=ThoughtType.TASK,
                lifecycle_status=LifecycleStatus.DONE,
                priority=Priority.P1,
            )
        )

        search_result = await store.search_hybrid(
            "omicron",
            top_k=10,
            thought_type="TASK",
            lifecycle_status="DONE",
            priority="P4",
        )
        assert _ids(search_result.results) == {"all_match"}

        recall_result = await store.recall(
            "omicron",
            top_k=10,
            thought_type="TASK",
            lifecycle_status="DONE",
            priority="P4",
        )
        assert _ids(recall_result.results) == {"all_match"}


# ---------------------------------------------------------------------------
# Pre-ranking: the query-less window
# ---------------------------------------------------------------------------


class TestQuerylessWindowColumnFilter:
    """Both arms off: the fallback window's own eligibility predicate, not the query.

    The window orders its row fetch by recency, not by the (absent) query --
    excluded rows are made *newer* so the unfiltered control proves they, not
    the eligible rows, occupy the page.
    """

    async def test_excluded_rows_occupy_the_unfiltered_window_then_filter_pins_eligible(
        self, store: SqliteEngravaCore
    ) -> None:
        top_k = 2
        for i, cycle in enumerate((100, 99)):
            await store.create_thought(
                _thought(f"excluded{i}", thought_type=ThoughtType.OBSERVATION)
            )
            await store._db.execute(
                "UPDATE thought SET updated_cycle = ? WHERE thought_id = ?",
                (cycle, f"excluded{i}"),
            )
        for i, cycle in enumerate((10, 9, 8)):
            await store.create_thought(_thought(f"eligible{i}", thought_type=ThoughtType.TASK))
            await store._db.execute(
                "UPDATE thought SET updated_cycle = ? WHERE thought_id = ?",
                (cycle, f"eligible{i}"),
            )
        await store._db.commit()

        control = await store.search_hybrid("", top_k=top_k, fts_weight=0.0, vector_weight=0.0)
        assert _ids(control.results) == {"excluded0", "excluded1"}

        filtered = await store.search_hybrid(
            "", top_k=top_k, fts_weight=0.0, vector_weight=0.0, thought_type="TASK"
        )
        result_ids = _ids(filtered.results)
        assert result_ids, "the query-less window returned no eligible row"
        assert result_ids <= {"eligible0", "eligible1", "eligible2"}
        assert "excluded0" not in result_ids
        assert "excluded1" not in result_ids
        assert len(result_ids) == top_k


# ---------------------------------------------------------------------------
# Pre-ranking: CONSOLIDATED_FROM expansion
# ---------------------------------------------------------------------------


class TestExpansionColumnFilter:
    """A ``thought_type`` filter applies to expansion-pulled OBSERVATIONs too."""

    async def test_reflection_filter_excludes_the_expanded_observation(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(
            _thought(
                "refl",
                content="epsilon summary cluster",
                thought_type=ThoughtType.REFLECTION,
            )
        )
        # The source does not match the query text -- it can only enter via
        # expansion.
        await store.create_thought(
            _thought(
                "src",
                content="unrelated factual text",
                thought_type=ThoughtType.OBSERVATION,
            )
        )
        await store.create_edge(
            EdgeRecord(
                edge_id="refl-to-src",
                from_thought_id="refl",
                to_thought_id="src",
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=0.9,
                created_cycle=0,
                source=KnowledgeSource.DREAMING,
            )
        )

        # Control: unfiltered, the OBSERVATION source is expanded in.
        control = await store.search_hybrid("epsilon", top_k=10)
        assert "src" in _ids(control.results)
        assert "graph_expansion" in control.backends_used

        # Filtered to REFLECTION: the source's own thought_type ('OBSERVATION')
        # can never satisfy a 'REFLECTION' column predicate, so expansion adds
        # nothing.
        filtered = await store.search_hybrid("epsilon", top_k=10, thought_type="REFLECTION")
        assert "src" not in _ids(filtered.results)
        assert "graph_expansion" not in filtered.backends_used
        assert "refl" in _ids(filtered.results)


# ---------------------------------------------------------------------------
# Guard independence: the column predicate is outside the json_valid guard
# ---------------------------------------------------------------------------


class TestColumnPredicateOutsideJsonGuard:
    """A row with malformed ``metadata_json`` still matches a column-only filter.

    A planted mutation this test must catch: moving the column predicate
    inside the ``CASE WHEN json_valid(...)`` guard -- the malformed row would
    then stop matching even with no ``filters=`` argument at all.
    """

    async def test_malformed_metadata_row_matches_column_filter(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(
            _thought("t1", content="gamma widget", thought_type=ThoughtType.TASK)
        )
        await store._db.execute(
            "UPDATE thought SET metadata_json = ? WHERE thought_id = ?",
            ("{not valid json", "t1"),
        )
        await store._db.commit()

        result = await store.search_hybrid("gamma", top_k=10, thought_type="TASK")

        assert _ids(result.results) == {"t1"}


# ---------------------------------------------------------------------------
# Archived escape hatch
# ---------------------------------------------------------------------------


class TestArchivedLifecycleStatusFilter:
    """``lifecycle_status="ARCHIVED"`` needs ``include_archived=True``."""

    async def test_archived_without_escape_hatch_raises(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _thought("t1", content="delta widget", lifecycle_status=LifecycleStatus.ARCHIVED)
        )

        with pytest.raises(ValueError, match="include_archived"):
            await store.search_hybrid("delta", top_k=10, lifecycle_status="ARCHIVED")

    async def test_archived_with_escape_hatch_returns_only_archived(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(
            _thought("archived1", content="delta widget", lifecycle_status=LifecycleStatus.ARCHIVED)
        )
        await store.create_thought(
            _thought("active1", content="delta widget", lifecycle_status=LifecycleStatus.ACTIVE)
        )

        result = await store.search_hybrid(
            "delta", top_k=10, lifecycle_status="ARCHIVED", include_archived=True
        )

        assert _ids(result.results) == {"archived1"}

    async def test_neither_entry_point_executes_sql_before_raising(
        self, store: SqliteEngravaCore
    ) -> None:
        """The rejection is the very first thing either entry point does.

        A planted mutation this test must catch: validating the ARCHIVED
        combination only inside ``search_hybrid``'s own body, not also at the
        top of ``recall`` -- ``recall``'s recency-nudge ``SELECT COUNT(*)
        FROM thought`` probe (gated on no explicit ``current_cycle``, no
        provider, no prior nudge) runs before it delegates into
        ``search_hybrid``, so that probe would execute before the
        ``ValueError`` is raised.
        """
        await store.create_thought(_thought("t1", content="delta widget"))

        trace: list[str] = []
        await store._db.set_trace_callback(trace.append)
        try:
            with pytest.raises(ValueError, match="include_archived"):
                await store.search_hybrid("delta", top_k=10, lifecycle_status="ARCHIVED")
            assert trace == [], "search_hybrid executed SQL before raising"

            trace.clear()
            with pytest.raises(ValueError, match="include_archived"):
                await store.recall("delta", top_k=10, lifecycle_status="ARCHIVED")
            assert trace == [], "recall executed SQL before raising"
        finally:
            await store._db.set_trace_callback(None)


# ---------------------------------------------------------------------------
# recall forwards the three new arguments
# ---------------------------------------------------------------------------


class TestRecallForwardsColumnFilters:
    """``recall`` forwards ``thought_type=``/``lifecycle_status=``/``priority=``."""

    async def test_recall_forwards_thought_type(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _thought("excluded0", content="omega widget", thought_type=ThoughtType.OBSERVATION)
        )
        await store.create_thought(
            _thought("eligible0", content="omega widget", thought_type=ThoughtType.TASK)
        )

        result = await store.recall("omega", top_k=10, thought_type="TASK")

        assert _ids(result.results) == {"eligible0"}


# ---------------------------------------------------------------------------
# ReadOnlyEngrava forwards the three new arguments
# ---------------------------------------------------------------------------


class TestReadOnlyEngravaForwardsColumnFilters:
    """The view forwards ``thought_type=``/``lifecycle_status=``/``priority=`` verbatim."""

    async def test_search_hybrid_forwards_all_three(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _thought(
                "excluded0",
                content="sigma widget",
                thought_type=ThoughtType.OBSERVATION,
                lifecycle_status=LifecycleStatus.ACTIVE,
                priority=Priority.P1,
            )
        )
        await store.create_thought(
            _thought(
                "eligible0",
                content="sigma widget",
                thought_type=ThoughtType.TASK,
                lifecycle_status=LifecycleStatus.ACTIVE,
                priority=Priority.P4,
            )
        )
        ro_store = ReadOnlyEngrava(store)

        ro_result = await ro_store.search_hybrid(
            "sigma", top_k=10, thought_type="TASK", priority="P4"
        )
        inner_result = await store.search_hybrid(
            "sigma", top_k=10, thought_type="TASK", priority="P4"
        )

        assert _ids(ro_result.results) == _ids(inner_result.results) == {"eligible0"}

    async def test_recall_forwards_all_three(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _thought("excluded0", content="tau widget", thought_type=ThoughtType.OBSERVATION)
        )
        await store.create_thought(
            _thought("eligible0", content="tau widget", thought_type=ThoughtType.TASK)
        )
        ro_store = ReadOnlyEngrava(store)

        ro_result = await ro_store.recall("tau", top_k=10, thought_type="TASK")
        inner_result = await store.recall("tau", top_k=10, thought_type="TASK")

        assert _ids(ro_result.results) == _ids(inner_result.results) == {"eligible0"}


# ---------------------------------------------------------------------------
# Per-parameter forwarding spies
# ---------------------------------------------------------------------------
#
# The equivalence tests above (TestReadOnlyEngravaForwardsColumnFilters,
# TestRecallForwardsColumnFilters) call both sides of a boundary with the
# SAME arguments and compare results -- which cannot tell a dropped
# forwarding from a correct one whenever the omitted argument is left at its
# default on both sides (a real regression: a reviewer dropped
# lifecycle_status/priority forwarding from RetrievalEngine.recall,
# ReadOnlyEngrava.recall and ReadOnlyEngrava.search_hybrid, and the suite
# still passed). Each spy below checks exactly one named keyword, with a
# non-default value distinct per parameter, at exactly one forwarding
# boundary.

_SPY_FILTERS = MetadataFilter([FieldPredicate("$.probe", FieldOp.EQ, "spy")])


def _make_hybrid_spy() -> tuple[dict[str, object], object]:
    """A captor + an async replacement for ``search_hybrid``/``recall``.

    The replacement is assigned as a plain instance attribute (via
    ``monkeypatch.setattr``), which bypasses the descriptor protocol, so it
    is called with no implicit ``self`` -- every argument it receives is one
    the caller passed, all of them by keyword (the delegation layer forwards
    with no positional arguments).
    """
    captured: dict[str, object] = {}

    async def spy(*_args: object, **kwargs: object) -> HybridSearchResult:
        captured.update(kwargs)
        return HybridSearchResult()

    return captured, spy


def _assert_all_four_captured(captured: dict[str, object]) -> None:
    """Each of the four spied keywords arrived with its own distinct value."""
    assert captured.get("thought_type") == "TASK"
    assert captured.get("lifecycle_status") == "DONE"
    assert captured.get("priority") == "P4"
    assert captured.get("filters") == _SPY_FILTERS


class TestSearchHybridForwardingSpies:
    """``thought_type=``/``lifecycle_status=``/``priority=``/``filters=`` cross the

    facade -> ``RetrievalEngine`` boundary, and the ``ReadOnlyEngrava`` ->
    wrapped-store boundary, each forwarded by name.
    """

    async def test_facade_into_retrieval_engine(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured, spy = _make_hybrid_spy()
        monkeypatch.setattr(store._retrieval, "search_hybrid", spy)

        await store.search_hybrid(
            "q", thought_type="TASK", lifecycle_status="DONE", priority="P4", filters=_SPY_FILTERS
        )

        _assert_all_four_captured(captured)

    async def test_read_only_engrava_into_wrapped_store(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured, spy = _make_hybrid_spy()
        monkeypatch.setattr(store, "search_hybrid", spy)
        ro_store = ReadOnlyEngrava(store)

        await ro_store.search_hybrid(
            "q", thought_type="TASK", lifecycle_status="DONE", priority="P4", filters=_SPY_FILTERS
        )

        _assert_all_four_captured(captured)


class TestRecallForwardingSpies:
    """``thought_type=``/``lifecycle_status=``/``priority=``/``filters=`` cross three

    boundaries: the facade -> ``RetrievalEngine``, ``RetrievalEngine.recall``
    -> the ``search_hybrid`` facade method it delegates to, and
    ``ReadOnlyEngrava`` -> the wrapped store.
    """

    async def test_facade_into_retrieval_engine(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured, spy = _make_hybrid_spy()
        monkeypatch.setattr(store._retrieval, "recall", spy)

        await store.recall(
            "q", thought_type="TASK", lifecycle_status="DONE", priority="P4", filters=_SPY_FILTERS
        )

        _assert_all_four_captured(captured)

    async def test_retrieval_engine_recall_into_search_hybrid(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured, spy = _make_hybrid_spy()
        # Patches the facade's search_hybrid, NOT the RetrievalEngine's --
        # recall's own RetrievalEngine body is real here, so this isolates
        # the hop from RetrievalEngine.recall into self._core.search_hybrid.
        monkeypatch.setattr(store, "search_hybrid", spy)

        await store.recall(
            "q", thought_type="TASK", lifecycle_status="DONE", priority="P4", filters=_SPY_FILTERS
        )

        _assert_all_four_captured(captured)

    async def test_read_only_engrava_into_wrapped_store(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured, spy = _make_hybrid_spy()
        monkeypatch.setattr(store, "recall", spy)
        ro_store = ReadOnlyEngrava(store)

        await ro_store.recall(
            "q", thought_type="TASK", lifecycle_status="DONE", priority="P4", filters=_SPY_FILTERS
        )

        _assert_all_four_captured(captured)
