"""Hygiene's candidate scan and the orphan sweep, when another writer changes rows meanwhile.

Both scans page through ``list_thoughts`` with ``OFFSET``, so a write between two pages
can move a row onto a page already read. Two defects followed, and are closed here:

* ``_hygiene_candidates`` could hand the same thought over twice, counting it twice in
  ``candidates_evaluated`` and in the pool-relative signal weights. It now keeps the
  first occurrence of each id, in order. A row a write moves out of the unread pages is
  still missed by that pass, as the docs say; a later pass over a stable store sees it.
* ``retire_orphan_reflections`` collects the ids of ACTIVE reflections first and retires
  the orphans after. A reflection another writer archived (or moved off ACTIVE) in
  between made the sweep raise ``InvalidTransitionError``. It now skips a reflection whose
  re-read row is no longer ACTIVE, in both branches of the orphan decision (with sources
  and without), on both calling paths (called directly, where each retirement commits on
  its own, and inside ``run_hygiene``, where the pass is one unit).

A quiet store is unchanged throughout.
"""

from __future__ import annotations

import contextlib
import datetime
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    HygienePolicyConfig,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.infrastructure.sqlite.core import lifecycle as lifecycle_module

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence

_LONG_AGO = "2000-01-01T00:00:00+00:00"
_NOW = datetime.datetime(2026, 1, 1, 12, 0, 0, tzinfo=datetime.UTC)


def _thought(
    thought_id: str,
    cycle: int = 0,
    *,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    lifecycle_status: LifecycleStatus = LifecycleStatus.ACTIVE,
    source_type: KnowledgeSource = KnowledgeSource.EXPERIENCE,
    archived_at_cycle: int | None = None,
) -> ThoughtRecord:
    """A thought old enough for any policy below; ``cycle`` orders listings (newest first)."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=f"essence {thought_id}",
        content=f"content of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=lifecycle_status,
        created_cycle=cycle,
        updated_cycle=cycle,
        source="test",
        source_type=source_type,
        confidence=0.5,
        action_outcome_score=0.0,
        created_at=_LONG_AGO,
        updated_at=_LONG_AGO,
        archived_at_cycle=archived_at_cycle,
    )


def _archive_policy(**overrides: object) -> HygienePolicyConfig:
    """Enabled, archives anything cold, no GC, a dry run unless told otherwise."""
    params: dict[str, object] = {
        "enabled": True,
        "min_inactivity_age_seconds": 0,
        "eviction_threshold": 1.0,
        "auto_gc_enabled": False,
    }
    params.update(overrides)
    return HygienePolicyConfig(**params)  # type: ignore[arg-type]


def _gc_policy() -> HygienePolicyConfig:
    """Enabled, archives nothing new, GCs a hygiene-archived row at once."""
    return HygienePolicyConfig(
        enabled=True,
        min_inactivity_age_seconds=0,
        eviction_threshold=0.0,
        auto_gc_enabled=True,
        gc_min_archive_age_cycles=0,
        gc_restore_window_seconds=0,
    )


@contextlib.asynccontextmanager
async def _open(
    policy: HygienePolicyConfig | None = None, *, journal: bool = False
) -> AsyncIterator[SqliteEngravaCore]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    store = SqliteEngravaCore(conn, hygiene_policy=policy, journal_enabled=journal)
    await store.ensure_schema()
    try:
        yield store
    finally:
        await conn.close()


async def _lifecycle(store: SqliteEngravaCore, thought_id: str) -> str:
    cursor = await store._db.execute(
        "SELECT lifecycle_status FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return str(row[0])


async def _journal_count(store: SqliteEngravaCore) -> int:
    cursor = await store._db.execute("SELECT COUNT(*) FROM journal_entry")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


def _before_list(
    store: SqliteEngravaCore,
    sql: str,
    *,
    when: Callable[[dict[str, object]], bool],
) -> None:
    """Run ``sql`` once, just before the first ``list_thoughts`` call ``when`` accepts.

    Stands for another task committing between two reads of the scan: the scan holds
    neither a lock nor a snapshot while it pages.
    """
    original = store.list_thoughts
    state = {"done": False}

    async def wrapper(**kwargs: object) -> list[ThoughtRecord]:
        if not state["done"] and when(kwargs):
            state["done"] = True
            await store._db.execute(sql)
            await store._db.commit()
        return await original(**kwargs)  # type: ignore[arg-type]

    store.list_thoughts = wrapper  # type: ignore[method-assign,assignment]


class TestHygieneCandidatesAreDeduplicated:
    @pytest.fixture(autouse=True)
    def _small_pages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(lifecycle_module, "_ORPHAN_SWEEP_PAGE_SIZE", 2)

    @staticmethod
    async def _seed_six(store: SqliteEngravaCore) -> None:
        for index in range(1, 7):
            await store.create_thought(_thought(f"a{index}", index))

    async def test_a_row_moved_onto_a_page_already_read_arrives_once(self) -> None:
        async with _open(_archive_policy()) as store:
            await self._seed_six(store)
            # After page one ([a6, a5]) an unread row jumps to the top of the ordering,
            # pushing a5 onto page two as well.
            _before_list(
                store,
                "UPDATE thought SET updated_cycle = 100 WHERE thought_id = 'a1'",
                when=lambda kwargs: kwargs["offset"] == 2,
            )

            candidates = await store._lifecycle._hygiene_candidates()

            ids = [thought.thought_id for thought in candidates]
            assert ids == ["a6", "a5", "a4", "a3", "a2"]

    async def test_the_pass_counts_and_scores_each_candidate_once(self) -> None:
        async with _open(_archive_policy(dry_run=True)) as store:
            await self._seed_six(store)
            _before_list(
                store,
                "UPDATE thought SET updated_cycle = 100 WHERE thought_id = 'a1'",
                when=lambda kwargs: kwargs["offset"] == 2,
            )

            result = await store.run_hygiene(current_cycle=1000, now=_NOW)

            scored = [reason.thought_id for reason in result.would_evict]
            assert result.candidates_evaluated == 5
            assert sorted(scored) == ["a2", "a3", "a4", "a5", "a6"]

    async def test_a_row_that_leaves_one_pool_for_the_next_is_kept_where_it_was_first_seen(
        self,
    ) -> None:
        async with _open(_archive_policy()) as store:
            await self._seed_six(store)
            await store.create_thought(_thought("c1", 50, lifecycle_status=LifecycleStatus.CREATED))
            # a1 was read with the ACTIVE pool; it becomes CREATED before that pool is read.
            _before_list(
                store,
                "UPDATE thought SET lifecycle_status = 'CREATED' WHERE thought_id = 'a1'",
                when=lambda kwargs: kwargs["lifecycle_status"] == "CREATED",
            )

            candidates = await store._lifecycle._hygiene_candidates()

            ids = [thought.thought_id for thought in candidates]
            assert ids == ["a6", "a5", "a4", "a3", "a2", "a1", "c1"]

    async def test_a_quiet_store_gives_the_pools_as_listed(self) -> None:
        async with _open(_archive_policy()) as store:
            await self._seed_six(store)
            for index in range(3):
                await store.create_thought(
                    _thought(f"c{index}", 20 + index, lifecycle_status=LifecycleStatus.CREATED)
                )
            expected = [
                thought.thought_id
                for status in ("ACTIVE", "CREATED")
                for thought in await store.list_thoughts(lifecycle_status=status, limit=100)
            ]

            candidates = await store._lifecycle._hygiene_candidates()

            assert [thought.thought_id for thought in candidates] == expected
            assert len(expected) == 9


# ---------------------------------------------------------------------------
# The orphan sweep
# ---------------------------------------------------------------------------

_PATHS = ["direct", "inside_run_hygiene"]
_BRANCHES = ["with_sources", "without_sources"]


async def _seed_orphans(
    store: SqliteEngravaCore, branch: str, ids: Sequence[str], *, first_cycle: int = 10
) -> None:
    """ACTIVE reflections the sweep retires: none of their sources is live (or they have none).

    ``with_sources`` consolidates each from one ARCHIVED thought; ``without_sources`` leaves
    a dreaming-made reflection with no ``CONSOLIDATED_FROM`` edge at all. The first id
    lists first (the listing is newest first).
    """
    if branch == "with_sources":
        await store.create_thought(_thought("src", 0, lifecycle_status=LifecycleStatus.ARCHIVED))
    for position, thought_id in enumerate(ids):
        await store.create_thought(
            _thought(
                thought_id,
                first_cycle - position,
                thought_type=ThoughtType.REFLECTION,
                source_type=KnowledgeSource.DREAMING,
            )
        )
        if branch == "with_sources":
            await store.create_edge(
                EdgeRecord(
                    edge_id=f"e-{thought_id}",
                    from_thought_id=thought_id,
                    to_thought_id="src",
                    edge_type=EdgeType.CONSOLIDATED_FROM,
                    weight=0.5,
                    created_cycle=0,
                    source=KnowledgeSource.EXPERIENCE,
                )
            )


async def _seed_gc_fodder(store: SqliteEngravaCore) -> None:
    """A hygiene-archived thought: it makes the GC stage, and so the sweep, run."""
    await store.create_thought(
        _thought("g", 0, lifecycle_status=LifecycleStatus.ARCHIVED, archived_at_cycle=0)
    )


def _between_the_phases(store: SqliteEngravaCore, statements: Sequence[str]) -> None:
    """Run ``statements`` after the sweep has collected its candidates, before it retires any."""
    original = store._refuse_damaged_scope_documents

    async def wrapper(thought_ids: Sequence[str]) -> None:
        for statement in statements:
            await store._db.execute(statement)
        await original(thought_ids)

    store._refuse_damaged_scope_documents = wrapper  # type: ignore[method-assign,assignment]


async def _sweep(store: SqliteEngravaCore, path: str) -> int | None:
    """Run the sweep on the given path; the direct path returns its count."""
    if path == "direct":
        return await store.retire_orphan_reflections()
    result = await store.run_hygiene(current_cycle=1000, now=_NOW)
    assert result.gc_count == 1
    return None


def _move(thought_id: str, status: str) -> str:
    return f"UPDATE thought SET lifecycle_status = '{status}' WHERE thought_id = '{thought_id}'"  # noqa: S608 -- test literals


@pytest.mark.parametrize("branch", _BRANCHES)
@pytest.mark.parametrize("path", _PATHS)
class TestTheSweepSkipsWhatAnotherWriterChanged:
    async def test_a_reflection_moved_off_active_is_skipped_and_the_rest_retired(
        self, path: str, branch: str
    ) -> None:
        async with _open(_gc_policy()) as store:
            await _seed_orphans(store, branch, ["r1", "r2", "r3", "r4", "r5"])
            await _seed_gc_fodder(store)
            _between_the_phases(
                store,
                [_move("r2", "ARCHIVED"), _move("r3", "DONE"), _move("r4", "CREATED")],
            )

            retired = await _sweep(store, path)

            assert [await _lifecycle(store, rid) for rid in ("r1", "r2", "r3", "r4", "r5")] == [
                "ARCHIVED",
                "ARCHIVED",
                "DONE",
                "CREATED",
                "ARCHIVED",
            ]
            assert retired in (2, None)
            assert store._db.in_transaction is False

    async def test_a_quiet_store_retires_every_orphan_and_only_orphans(
        self, path: str, branch: str
    ) -> None:
        async with _open(_gc_policy()) as store:
            await _seed_orphans(store, branch, ["r1", "r2", "r3"])
            await _seed_gc_fodder(store)
            if branch == "with_sources":
                await store.create_thought(_thought("live", 1))
                await store.create_thought(_thought("kept", 9, thought_type=ThoughtType.REFLECTION))
                await store.create_edge(
                    EdgeRecord(
                        edge_id="e-kept",
                        from_thought_id="kept",
                        to_thought_id="live",
                        edge_type=EdgeType.CONSOLIDATED_FROM,
                        weight=0.5,
                        created_cycle=0,
                        source=KnowledgeSource.EXPERIENCE,
                    )
                )
            else:
                await store.create_thought(_thought("kept", 9, thought_type=ThoughtType.REFLECTION))

            retired = await _sweep(store, path)

            assert [await _lifecycle(store, rid) for rid in ("r1", "r2", "r3", "kept")] == [
                "ARCHIVED",
                "ARCHIVED",
                "ARCHIVED",
                "ACTIVE",
            ]
            assert retired in (3, None)


def _fail_nth_journal_append(store: SqliteEngravaCore, exc: BaseException, *, n: int) -> None:
    """Make the journal's chain-tail read raise on its ``n``-th call from now."""
    journal = store._journal
    assert journal is not None
    original = journal._get_latest_entry_state
    calls = {"count": 0}

    async def wrapper(*args: object, **kwargs: object) -> object:
        calls["count"] += 1
        if calls["count"] == n:
            raise exc
        return await original(*args, **kwargs)

    journal._get_latest_entry_state = wrapper  # type: ignore[method-assign,assignment]


@pytest.mark.parametrize("branch", _BRANCHES)
class TestTheSweepsAtomicityBoundariesAreUnchanged:
    async def test_a_failure_at_the_second_retirement_keeps_the_first_on_the_direct_path(
        self, branch: str
    ) -> None:
        async with _open(_gc_policy(), journal=True) as store:
            await _seed_orphans(store, branch, ["r1", "r2", "r3"])
            exc = RuntimeError("forced journal append failure")
            _fail_nth_journal_append(store, exc, n=2)

            with pytest.raises(RuntimeError) as excinfo:
                await store.retire_orphan_reflections()

            assert excinfo.value is exc
            assert store._db.in_transaction is False
            assert [await _lifecycle(store, rid) for rid in ("r1", "r2", "r3")] == [
                "ARCHIVED",
                "ACTIVE",
                "ACTIVE",
            ]

    async def test_a_failure_at_the_second_retirement_undoes_the_whole_pass_in_hygiene(
        self, branch: str
    ) -> None:
        async with _open(_gc_policy(), journal=True) as store:
            await _seed_orphans(store, branch, ["r1", "r2", "r3"])
            await _seed_gc_fodder(store)
            journal_before = await _journal_count(store)
            exc = RuntimeError("forced journal append failure")
            _fail_nth_journal_append(store, exc, n=2)

            with pytest.raises(RuntimeError) as excinfo:
                await store.run_hygiene(current_cycle=1000, now=_NOW)

            assert excinfo.value is exc
            assert store._db.in_transaction is False
            assert [await _lifecycle(store, rid) for rid in ("r1", "r2", "r3", "g")] == [
                "ACTIVE",
                "ACTIVE",
                "ACTIVE",
                "ARCHIVED",
            ]
            assert await _journal_count(store) == journal_before
