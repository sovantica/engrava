"""Rows a call excludes must not fill the query-less candidate window.

``search_hybrid`` serves a query-less window (a bounded ``LIMIT`` over the
``thought`` table) when neither the FTS nor the vector arm is active. Rows the
same call excludes -- non-ACTIVE REFLECTIONs always, every REFLECTION under
``include_reflections=False`` -- are removed *after* that window is cut, so a
window full of them leaves an eligible, older row outside the window and the
call returns nothing for it. This module pins eligibility *before* the window:
the excluded rows are removed in the query itself, so they cannot consume a
slot.

Every fixture here has more excluded rows than the realized window (the
``top_k`` widened once by the default ``collapse_pool_factor``, because the
default reflection cap is below ``1.0``), with one eligible ACTIVE OBSERVATION
immediately below it. Row order inside the window comes from distinct primary
recency keys (a distinct ``updated_cycle`` on the cycle axis, a distinct
``updated_at`` on the transaction axis), never from an incidental tie.

Cap, collapse and ordering are pinned by controls: the repair adds two row
predicates and nothing else.
"""

from __future__ import annotations

import datetime
import types
from dataclasses import dataclass
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    FieldOp,
    FieldPredicate,
    HybridSearchResult,
    LifecycleStatus,
    MetadataFilter,
    Priority,
    SearchConfig,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    VisibilityQueryFilter,
)
from engrava.infrastructure.sqlite.core import retrieval as _retrieval

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from engrava.domain.models.thought import MetadataValue

_TOP_K = 4
_POOL_FACTOR = 4
#: The realized fetch size: ``top_k`` widened once by the pool factor (the
#: default reflection cap is below 1.0, so the query-less window is widened).
_POOL = _TOP_K * _POOL_FACTOR
#: One more excluded row than the window can hold.
_EXCLUDED = _POOL + 1

_OBS = "eligible-obs"
_REFLECTION_PREFIX = "refl-"

#: The transaction-time reference is the instant the frozen clock below reads: a search given
#: ``recency_now`` judges expiry at that instant, so every mode judges it at the same one. The
#: transaction-axis keys sit up to nine days before it.
_BASE = datetime.datetime(2026, 5, 23, 12, 0, 0, 500_000, tzinfo=datetime.UTC)
_NOW = "2026-06-01T12:00:00.500000+00:00"
_RANK_SPAN = 100


@dataclass(frozen=True)
class _Mode:
    """One recency configuration of the query-less path.

    Args:
        name: Test id.
        current_cycle: Cognitive-cycle reference, or ``None``.
        recency_now: Transaction-time reference, or ``None``.
        recency_weight: Explicit recency weight, or ``None`` for the default.
        recency_active: Whether recency is active (the label ``"recency"``
            appears in ``backends_used``).
        inverted_transaction_axis: When set, a higher rank is *older* on the
            transaction axis, so only the cycle axis can saturate the window.
    """

    name: str
    current_cycle: int | None = None
    recency_now: str | None = None
    recency_weight: float | None = None
    recency_active: bool = False
    inverted_transaction_axis: bool = False


_MODES = [
    _Mode("cycle", current_cycle=1000, recency_weight=1.0, recency_active=True),
    _Mode("transaction", recency_now=_NOW, recency_weight=1.0, recency_active=True),
    _Mode("no-reference"),
    # A reference at weight zero is accepted but inert: the window is the
    # neutral one, ordered by ``updated_cycle`` even when the reference is a
    # transaction-time instant. The transaction axis is inverted here so a
    # window cut by transaction time would keep the observation: the fixture
    # saturates by cycle alone.
    _Mode("zero-weight-cycle", current_cycle=1000, recency_weight=0.0),
    _Mode(
        "zero-weight-transaction",
        recency_now=_NOW,
        recency_weight=0.0,
        inverted_transaction_axis=True,
    ),
]
_MODE_PARAMS = [pytest.param(mode, id=mode.name) for mode in _MODES]


def _updated_at(rank: int, mode: _Mode) -> str:
    """Return the transaction-axis key for ``rank`` (higher rank = newer)."""
    hours = _RANK_SPAN - rank if mode.inverted_transaction_axis else rank
    return (_BASE + datetime.timedelta(hours=hours)).isoformat()


#: The instant the query-less window reads as "now" for its TTL clause. It has
#: a non-zero microsecond part so every expiry below, one microsecond either
#: side included, has the same textual shape as the value the query binds.
_FROZEN_NOW = datetime.datetime(2026, 6, 1, 12, 0, 0, 500_000, tzinfo=datetime.UTC)
_MICROSECOND = datetime.timedelta(microseconds=1)


class _FrozenDatetime(datetime.datetime):
    """``datetime.datetime`` whose ``now`` is the frozen instant."""

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
        return _FROZEN_NOW if tz is None else _FROZEN_NOW.astimezone(tz)


@pytest.fixture(autouse=True)
def _frozen_ttl_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Freeze the clock the retrieval module reads, and nothing else.

    The module-level ``datetime`` name in the retrieval module is replaced by a
    copy of the ``datetime`` module whose ``datetime.now`` returns the frozen
    instant, so the TTL clause binds ``_FROZEN_NOW.isoformat()``.
    """
    shim = types.SimpleNamespace(
        **{name: getattr(datetime, name) for name in dir(datetime) if not name.startswith("__")}
    )
    shim.datetime = _FrozenDatetime
    monkeypatch.setattr(_retrieval, "datetime", shim)


def _past() -> str:
    return (_FROZEN_NOW - datetime.timedelta(days=1)).isoformat()


def _future() -> str:
    return (_FROZEN_NOW + datetime.timedelta(days=1)).isoformat()


def _thought(
    thought_id: str,
    mode: _Mode,
    *,
    rank: int,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    status: LifecycleStatus = LifecycleStatus.ACTIVE,
    expires_at: str | None = None,
    metadata: dict[str, MetadataValue] | None = None,
) -> ThoughtRecord:
    """Build a thought whose recency keys on both axes derive from ``rank``."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=thought_id,
        content=thought_id,
        priority=Priority.P3,
        lifecycle_status=status,
        created_cycle=rank,
        updated_cycle=rank,
        updated_at=_updated_at(rank, mode),
        source="test",
        expires_at=expires_at,
        metadata=metadata or {},
    )


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store with the default cap and an explicit pool factor."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    cfg = SearchConfig(
        graph_expansion_enabled=False,
        default_graph_weight=0.0,
        reflection_topk_cap=0.3,
        collapse_pool_factor=_POOL_FACTOR,
    )
    s = SqliteEngravaCore(conn, search_config=cfg, access_tracking_enabled=True)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await conn.close()


async def _seed_reflections(
    store: SqliteEngravaCore,
    mode: _Mode,
    *,
    status: LifecycleStatus,
    count: int = _EXCLUDED,
    first_rank: int = 10,
    metadata: dict[str, MetadataValue] | None = None,
) -> None:
    """Create ``count`` REFLECTIONs, each with its own distinct recency rank."""
    for i in range(count):
        await store.create_thought(
            _thought(
                f"{_REFLECTION_PREFIX}{i:02d}",
                mode,
                rank=first_rank + i,
                thought_type=ThoughtType.REFLECTION,
                status=status,
                metadata=metadata,
            )
        )


async def _seed_observation(store: SqliteEngravaCore, mode: _Mode) -> None:
    """Create the one eligible ACTIVE OBSERVATION, older than every reflection."""
    await store.create_thought(_thought(_OBS, mode, rank=1))


async def _search(
    store: SqliteEngravaCore,
    mode: _Mode,
    *,
    top_k: int = _TOP_K,
    include_archived: bool = False,
    include_reflections: bool = True,
    filters: MetadataFilter | None = None,
    visibility: VisibilityQueryFilter | None = None,
    thought_type: str | None = None,
    collapse_key: str | None = None,
) -> HybridSearchResult:
    """Run the query-less ``search_hybrid`` through the public entry point."""
    return await store.search_hybrid(
        "",
        top_k=top_k,
        priority_weight=0.0,
        current_cycle=mode.current_cycle,
        recency_now=mode.recency_now,
        recency_weight=mode.recency_weight,
        include_archived=include_archived,
        include_reflections=include_reflections,
        filters=filters,
        visibility=visibility,
        thought_type=thought_type,
        collapse_key=collapse_key,
    )


async def _access_count(store: SqliteEngravaCore, thought_id: str) -> int:
    """Read a stored access count without recording an access of its own."""
    async with store.suppress_access_tracking():
        thought = await store.get_thought(thought_id)
    assert thought is not None
    return thought.access_count


def _ids(result: HybridSearchResult) -> list[str]:
    return [thought_id for thought_id, _ in result.results]


def _reflection_ids(result: HybridSearchResult) -> list[str]:
    return [i for i in _ids(result) if i.startswith(_REFLECTION_PREFIX)]


def _assert_backends(result: HybridSearchResult, mode: _Mode) -> None:
    """The query-less path labels only the recency axis it actually used."""
    assert "fts5" not in result.backends_used
    assert "vector" not in result.backends_used
    assert ("recency" in result.backends_used) is mode.recency_active


# ---------------------------------------------------------------------------
# Lifecycle floor before the window
# ---------------------------------------------------------------------------


class TestLifecycleFloorBeforeWindow:
    """Non-ACTIVE REFLECTIONs never take a slot of the query-less window."""

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    async def test_archived_reflections_do_not_fill_the_window_under_include_archived(
        self, store: SqliteEngravaCore, mode: _Mode
    ) -> None:
        """``include_archived=True`` admits archived non-reflections, not reflections."""
        await _seed_observation(store, mode)
        await _seed_reflections(store, mode, status=LifecycleStatus.ARCHIVED)

        result = await _search(store, mode, include_archived=True)

        assert _ids(result) == [_OBS]
        _assert_backends(result, mode)

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    async def test_include_archived_still_admits_an_archived_non_reflection(
        self, store: SqliteEngravaCore, mode: _Mode
    ) -> None:
        """The archive opt-in is honored for an OBSERVATION and refused by default."""
        await _seed_observation(store, mode)
        await store.create_thought(
            _thought(
                "archived-obs",
                mode,
                rank=2,
                status=LifecycleStatus.ARCHIVED,
            )
        )
        await _seed_reflections(store, mode, status=LifecycleStatus.ARCHIVED)

        opted_in = await _search(store, mode, include_archived=True)
        default = await _search(store, mode)

        assert sorted(_ids(opted_in)) == sorted([_OBS, "archived-obs"])
        assert _ids(default) == [_OBS]

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    @pytest.mark.parametrize("status", [LifecycleStatus.CREATED, LifecycleStatus.DONE])
    async def test_non_active_reflections_do_not_fill_the_window_by_default(
        self, store: SqliteEngravaCore, mode: _Mode, status: LifecycleStatus
    ) -> None:
        """Non-ACTIVE, non-ARCHIVED reflections pass the archive clause; they must not fill it."""
        await _seed_observation(store, mode)
        await _seed_reflections(store, mode, status=status)

        result = await _search(store, mode)

        assert _ids(result) == [_OBS]
        _assert_backends(result, mode)


# ---------------------------------------------------------------------------
# include_reflections=False before the window
# ---------------------------------------------------------------------------


class TestExcludedActiveReflectionsBeforeWindow:
    """``include_reflections=False`` removes ACTIVE reflections before the window is cut."""

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    async def test_active_reflections_do_not_fill_the_window_when_excluded(
        self, store: SqliteEngravaCore, mode: _Mode
    ) -> None:
        await _seed_observation(store, mode)
        await _seed_reflections(store, mode, status=LifecycleStatus.ACTIVE)

        result = await _search(store, mode, include_reflections=False)

        assert _ids(result) == [_OBS]
        _assert_backends(result, mode)

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    async def test_included_reflections_still_pass_through_the_cap(
        self, store: SqliteEngravaCore, mode: _Mode
    ) -> None:
        """Control: with reflections included, the same fixture admits them under the cap.

        ``int(top_k * 0.3) == 1`` reflection slot at ``top_k=4``. The window is
        full of eligible reflections, so it is neither widened nor refilled:
        the observation stays outside it.
        """
        await _seed_observation(store, mode)
        await _seed_reflections(store, mode, status=LifecycleStatus.ACTIVE)

        result = await _search(store, mode, include_reflections=True)

        assert len(_reflection_ids(result)) == int(_TOP_K * 0.3)
        assert _OBS not in _ids(result)
        assert len(_ids(result)) == int(_TOP_K * 0.3)
        assert result.reflections_evicted == _TOP_K - int(_TOP_K * 0.3)
        _assert_backends(result, mode)


# ---------------------------------------------------------------------------
# Every other predicate still applies, and eligible rows still survive
# ---------------------------------------------------------------------------

_SCOPE_A = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])
_PUBLIC_ONLY = VisibilityQueryFilter(allowed={"public"})


async def _seed_mixed(store: SqliteEngravaCore, mode: _Mode) -> None:
    """Saturating CREATED reflections plus observations that differ in one way each.

    The reflections carry the metadata that satisfies every predicate below,
    so only the lifecycle floor keeps them out: any other predicate losing
    its place in the query would show as a missing or an extra observation.
    """
    await _seed_reflections(
        store,
        mode,
        status=LifecycleStatus.CREATED,
        metadata={"scope": "a", "visibility": "public"},
    )
    both: dict[str, MetadataValue] = {"scope": "a", "visibility": "public"}
    await store.create_thought(
        _thought("keep-future-ttl", mode, rank=2, expires_at=_future(), metadata=both)
    )
    await store.create_thought(_thought("keep-no-ttl", mode, rank=3, metadata=both))
    await store.create_thought(_thought("expired", mode, rank=4, expires_at=_past(), metadata=both))
    await store.create_thought(
        _thought("archived", mode, rank=5, status=LifecycleStatus.ARCHIVED, metadata=both)
    )
    await store.create_thought(
        _thought("other-scope", mode, rank=6, metadata={"scope": "b", "visibility": "public"})
    )
    await store.create_thought(
        _thought(
            "private",
            mode,
            rank=7,
            metadata={"scope": "a", "visibility": "private", "owner": "someone-else"},
        )
    )


class TestOtherPredicatesStillApply:
    """TTL, archive, metadata and visibility keep excluding; eligible rows survive."""

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    async def test_ttl_and_archive_exclusion_with_eligible_rows_surviving(
        self, store: SqliteEngravaCore, mode: _Mode
    ) -> None:
        await _seed_mixed(store, mode)

        result = await _search(store, mode)

        assert sorted(_ids(result)) == sorted(
            ["keep-future-ttl", "keep-no-ttl", "other-scope", "private"]
        )
        assert _reflection_ids(result) == []

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    async def test_metadata_filter(self, store: SqliteEngravaCore, mode: _Mode) -> None:
        await _seed_mixed(store, mode)

        result = await _search(store, mode, filters=_SCOPE_A)

        assert sorted(_ids(result)) == sorted(["keep-future-ttl", "keep-no-ttl", "private"])

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    async def test_visibility_filter(self, store: SqliteEngravaCore, mode: _Mode) -> None:
        await _seed_mixed(store, mode)

        result = await _search(store, mode, visibility=_PUBLIC_ONLY)

        assert sorted(_ids(result)) == sorted(["keep-future-ttl", "keep-no-ttl", "other-scope"])

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    async def test_include_archived_with_both_filters(
        self, store: SqliteEngravaCore, mode: _Mode
    ) -> None:
        await _seed_mixed(store, mode)

        result = await _search(
            store, mode, include_archived=True, filters=_SCOPE_A, visibility=_PUBLIC_ONLY
        )

        assert sorted(_ids(result)) == sorted(["keep-future-ttl", "keep-no-ttl", "archived"])

    async def test_non_reflections_keep_their_lifecycle_eligibility(
        self, store: SqliteEngravaCore
    ) -> None:
        """The floor is a REFLECTION rule: other types stay eligible in any non-archived state."""
        mode = _MODES[0]
        await _seed_observation(store, mode)
        await store.create_thought(_thought("done-obs", mode, rank=2, status=LifecycleStatus.DONE))
        await store.create_thought(
            _thought("created-obs", mode, rank=3, status=LifecycleStatus.CREATED)
        )
        await store.create_thought(
            _thought(
                "done-task",
                mode,
                rank=4,
                thought_type=ThoughtType.TASK,
                status=LifecycleStatus.DONE,
            )
        )
        await _seed_reflections(store, mode, status=LifecycleStatus.CREATED)

        result = await _search(store, mode)

        assert sorted(_ids(result)) == sorted([_OBS, "done-obs", "created-obs", "done-task"])

    async def test_column_filter_thought_type_reflection_with_reflections_excluded(
        self, store: SqliteEngravaCore
    ) -> None:
        """``thought_type="REFLECTION"`` with reflections excluded is an empty intersection."""
        mode = _MODES[0]
        await _seed_observation(store, mode)
        await _seed_reflections(store, mode, status=LifecycleStatus.ACTIVE)

        result = await _search(store, mode, thought_type="REFLECTION", include_reflections=False)

        assert _ids(result) == []

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    async def test_column_filter_thought_type_keeps_excluding_with_the_window_saturated(
        self, store: SqliteEngravaCore, mode: _Mode
    ) -> None:
        """``thought_type=`` still removes an eligible row of another type.

        The saturating CREATED reflections are already gone by the lifecycle
        floor, so they cannot show the column filter at work. The eligible
        ACTIVE TASK ranked ahead of the observation can: only the column
        predicate keeps it out.
        """
        await _seed_observation(store, mode)
        await store.create_thought(_thought("task", mode, rank=3, thought_type=ThoughtType.TASK))
        await _seed_reflections(store, mode, status=LifecycleStatus.CREATED)

        unfiltered = await _search(store, mode)
        filtered = await _search(store, mode, thought_type="OBSERVATION")

        assert _ids(unfiltered) == ["task", _OBS]
        assert _ids(filtered) == [_OBS]


class TestTtlBoundary:
    """A row is eligible only while ``expires_at`` is strictly after the window's "now".

    The clock is frozen (see ``_frozen_ttl_clock``). Rows expire one
    microsecond before, exactly at and one microsecond after that instant,
    next to a row that never expires, all below saturating CREATED
    reflections. An expiry equal to "now" has expired.
    """

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    async def test_expiry_at_or_before_now_is_excluded_and_after_it_survives(
        self, store: SqliteEngravaCore, mode: _Mode
    ) -> None:
        expiries = {
            "ttl-before": _FROZEN_NOW - _MICROSECOND,
            "ttl-equal": _FROZEN_NOW,
            "ttl-after": _FROZEN_NOW + _MICROSECOND,
        }
        for rank, (thought_id, instant) in enumerate(expiries.items(), start=2):
            await store.create_thought(
                _thought(thought_id, mode, rank=rank, expires_at=instant.isoformat())
            )
        await store.create_thought(_thought("ttl-never", mode, rank=5))
        await _seed_reflections(store, mode, status=LifecycleStatus.CREATED)

        result = await _search(store, mode)

        assert sorted(_ids(result)) == sorted(["ttl-after", "ttl-never"])

    async def test_stored_expiry_has_the_text_shape_the_query_binds(
        self, store: SqliteEngravaCore
    ) -> None:
        """The stored text of the equal row is byte-identical to the bound "now".

        The comparison in the query is on text, so the boundary row only tests
        the boundary if both sides carry the same format and offset.
        """
        mode = _MODES[0]
        await store.create_thought(
            _thought("ttl-equal", mode, rank=2, expires_at=_FROZEN_NOW.isoformat())
        )
        async with store.suppress_access_tracking():
            stored = await store.get_thought("ttl-equal")

        assert stored is not None
        assert stored.expires_at == _retrieval.datetime.datetime.now(datetime.UTC).isoformat()
        assert stored.expires_at == "2026-06-01T12:00:00.500000+00:00"


# ---------------------------------------------------------------------------
# Cap, collapse and ordering are unchanged
# ---------------------------------------------------------------------------


class TestCapCollapseAndOrder:
    """Cap and collapse act together on the surviving rows, in the fallback's own order."""

    @pytest.mark.parametrize("saturated", [False, True], ids=["unsaturated", "saturated"])
    async def test_cap_and_collapse_both_acting(
        self, store: SqliteEngravaCore, saturated: bool
    ) -> None:
        """Two eligible reflections, one fragmented unit, five other observations.

        With ``top_k=4`` and one reflection slot, collapse drops the two lower
        members of ``dup``, the cap evicts the lower reflection, and the freed
        slots backfill from the deeper observations in the fallback's own
        order. The unsaturated run is the control: it needs no repair, and the
        saturated run (excluded CREATED reflections newer than everything
        else) must return the same rows in the same order.
        """
        mode = _MODES[0]
        if saturated:
            await _seed_reflections(store, mode, status=LifecycleStatus.CREATED, first_rank=100)
        dup: dict[str, MetadataValue] = {"unit": "dup"}
        await store.create_thought(
            _thought("refl-act-hi", mode, rank=60, thought_type=ThoughtType.REFLECTION)
        )
        await store.create_thought(
            _thought("refl-act-lo", mode, rank=59, thought_type=ThoughtType.REFLECTION)
        )
        await store.create_thought(_thought("dup-hi", mode, rank=50, metadata=dup))
        await store.create_thought(_thought("dup-mid", mode, rank=49, metadata=dup))
        await store.create_thought(_thought("dup-lo", mode, rank=48, metadata=dup))
        for i, thought_id in enumerate(["obs-c", "obs-b", "obs-a"]):
            await store.create_thought(_thought(thought_id, mode, rank=40 - i))

        result = await _search(store, mode, collapse_key="$.unit")

        assert _ids(result) == ["refl-act-hi", "dup-hi", "obs-c", "obs-b"]
        assert result.reflections_evicted == 1

    @pytest.mark.parametrize("mode", _MODE_PARAMS)
    @pytest.mark.parametrize("saturated", [False, True], ids=["unsaturated", "saturated"])
    async def test_survivors_keep_the_fallback_order(
        self, store: SqliteEngravaCore, mode: _Mode, saturated: bool
    ) -> None:
        """Survivors come back newest first; their ids sort the other way.

        Without a recency reference every score is a flat ``0.0``, so only the
        window's own order separates the rows, and an ``(score, id)`` re-sort
        would put ``a-oldest`` first.
        """
        if saturated:
            await _seed_reflections(store, mode, status=LifecycleStatus.CREATED, first_rank=100)
        for thought_id, rank in [("a-oldest", 5), ("m-middle", 6), ("z-newest", 7)]:
            await store.create_thought(_thought(thought_id, mode, rank=rank))

        result = await _search(store, mode, top_k=3)

        assert _ids(result) == ["z-newest", "m-middle", "a-oldest"]


# ---------------------------------------------------------------------------
# Accounting follows the rows actually returned
# ---------------------------------------------------------------------------


class TestAccountingFollowsReturnedRows:
    """Accesses and latency describe the returned rows and the one call."""

    async def test_only_returned_rows_are_recorded_as_accesses(
        self, store: SqliteEngravaCore
    ) -> None:
        mode = _MODES[0]
        await _seed_observation(store, mode)
        await _seed_reflections(store, mode, status=LifecycleStatus.ACTIVE)
        assert await store.flush_access_buffer() == 0

        result = await _search(store, mode, include_reflections=False)

        assert _ids(result) == [_OBS]
        assert await store.flush_access_buffer() == 1
        assert await _access_count(store, _OBS) == 1
        assert await _access_count(store, f"{_REFLECTION_PREFIX}00") == 0
        assert await _access_count(store, f"{_REFLECTION_PREFIX}16") == 0

    async def test_latency_is_recorded_once_per_call(self, store: SqliteEngravaCore) -> None:
        mode = _MODES[0]
        await _seed_observation(store, mode)
        await _seed_reflections(store, mode, status=LifecycleStatus.ACTIVE)
        before = (await store.metrics()).search_latency.sample_count

        await _search(store, mode, include_reflections=False)

        assert (await store.metrics()).search_latency.sample_count == before + 1
