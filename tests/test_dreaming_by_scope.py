"""Dreaming works one scope partition at a time.

A consolidation run partitions its candidates by ``metadata["scope"]`` and runs
every stage inside one partition: the candidate window, the redistributed signal
weights, the P1 budget and the promotion cap, the dream edges, the clusters, the
reflections and the early-stop guard. A thought of one scope then takes no slot
in, and adds no statistic to, another scope's pass.

This file covers the partition discovery (``scope_partitions``), the run's
partitioning and promotion, and the result a multi-partition run reports. The
later stages have their own sections below.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.dreaming import DreamingContext
from engrava.domain.enums import (
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
)
from engrava.domain.models.filters import FieldOp, FieldPredicate, MetadataFilter
from engrava.domain.models.thought import MetadataValue, ThoughtRecord
from engrava.domain.protocols.dreaming import DreamingStoreProtocol
from engrava.domain.protocols.engrava_read import EngravaReadProtocol
from engrava.domain.scope import (
    DEFAULT_SCOPE_KEY,
    MALFORMED_SCOPE_KEY,
    ScopeJsonType,
    scope_key_of_json,
    scope_key_of_value,
)
from engrava.extensions.dreaming import DreamingExtension
from engrava.infrastructure.read_only_store import ReadOnlyEngrava

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store with the core schema."""
    db = await aiosqlite.connect(":memory:")
    db.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(db=db)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await db.close()


def _observation(
    thought_id: str,
    scope: str | None = None,
    *,
    updated_cycle: int = 3,
    confirmation_count: int = 5,
    confidence: float | None = 0.9,
    priority: Priority = Priority.P2,
) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="test",
        content=f"content {thought_id}",
        priority=priority,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=updated_cycle,
        source="test",
        confirmation_count=confirmation_count,
        confidence=confidence,
        metadata=metadata,
    )


async def _seed(
    store: SqliteEngravaCore, scope: str | None, count: int, **kwargs: object
) -> list[str]:
    ids = [f"{scope or 'default'}-{i}" for i in range(count)]
    for thought_id in ids:
        await store.create_thought(_observation(thought_id, scope, **kwargs))  # type: ignore[arg-type]
    return ids


def _promoting(
    *,
    max_p1_fraction: float = 1.0,
    max_promoted_per_run: int = 100,
    candidates_limit: int = 200,
) -> DreamingExtension:
    """Every candidate qualifies; only the budgets decide who is promoted."""
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=0.0,
            max_p1_fraction=max_p1_fraction,
            candidates_limit=candidates_limit,
            gates=DreamingGates(
                min_age_cycles=0,
                allow_zero_confirmation=True,
                max_promoted_per_run=max_promoted_per_run,
                enable_reflections=False,
            ),
            edges=EdgeCreationConfig(enabled=False),
        )
    )


async def _raw_metadata(store: SqliteEngravaCore, thought_id: str, document: str) -> None:
    """Store a metadata document the API would refuse: raw SQL is the only way."""
    await store._db.execute(
        "UPDATE thought SET metadata_json = ? WHERE thought_id = ?", (document, thought_id)
    )
    await store._db.commit()


class TestScopePartitions:
    async def test_an_empty_store_has_no_partition(self, store: SqliteEngravaCore) -> None:
        assert await store.scope_partitions() == []

    async def test_a_default_only_store_is_one_default_partition(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed(store, None, 3)

        assert await store.scope_partitions() == [DEFAULT_SCOPE_KEY]

    async def test_the_keys_are_the_default_then_the_names_in_order(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed(store, "b", 1)
        await _seed(store, None, 1)
        await _seed(store, "a", 2)

        keys = await store.scope_partitions()

        assert keys == [DEFAULT_SCOPE_KEY, scope_key_of_value("a"), scope_key_of_value("b")]
        assert [key.name for key in keys] == [None, "a", "b"]
        assert all(key.selector() is not None for key in keys)

    async def test_an_explicit_null_scope_is_the_default_partition(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed(store, None, 1)
        await store.create_thought(_observation("explicit-null"))
        await _raw_metadata(store, "explicit-null", '{"scope": null}')

        assert await store.scope_partitions() == [DEFAULT_SCOPE_KEY]

    async def test_the_lifecycle_status_picks_the_thoughts_that_are_grouped(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed(store, "a", 1)
        await _seed(store, "b", 1)
        await store.update_thought("b-0", lifecycle_status=LifecycleStatus.ARCHIVED)

        assert await store.scope_partitions() == [scope_key_of_value("a")]
        assert await store.scope_partitions(lifecycle_status="ARCHIVED") == [
            scope_key_of_value("b")
        ]
        assert await store.scope_partitions(lifecycle_status="DONE") == []

    async def test_legacy_shapes_are_keys_without_a_selector_and_never_an_error(
        self, store: SqliteEngravaCore
    ) -> None:
        """An object, ``true``, numbers and an off-grammar string stay apart.

        An empty document hydrates as empty metadata and has no scope SQLite reads, so it keeps
        the malformed key. A document that cannot become metadata raises instead (see
        ``test_corrupt_record_scope_partitions.py``).
        """
        legacy = {
            "obj": '{"scope": {"x": 1}}',
            "yes": '{"scope": true}',
            "one": '{"scope": 1}',
            "float": '{"scope": 2.5}',
            "bad": '{"scope": "Not A Scope"}',
            "empty": "",
        }
        for thought_id, document in legacy.items():
            await store.create_thought(_observation(thought_id))
            await _raw_metadata(store, thought_id, document)
        await _seed(store, "a", 1)
        await _seed(store, None, 1)

        keys = await store.scope_partitions()

        assert set(keys) == {
            DEFAULT_SCOPE_KEY,
            scope_key_of_value("a"),
            scope_key_of_value({"x": 1}),
            scope_key_of_value(True),
            scope_key_of_value(1),
            scope_key_of_value(2.5),
            scope_key_of_value("Not A Scope"),
            MALFORMED_SCOPE_KEY,
        }
        by_type = {key.json_type for key in keys}
        assert ScopeJsonType.BOOLEAN in by_type
        assert ScopeJsonType.INTEGER in by_type
        assert [key.selector() is not None for key in keys] == [True, True] + [False] * 6
        assert keys[0] == DEFAULT_SCOPE_KEY
        assert keys[-1] == MALFORMED_SCOPE_KEY

    async def test_a_scope_key_with_an_escaped_nul_is_not_the_scope_key(
        self, store: SqliteEngravaCore
    ) -> None:
        """SQLite's path lookup reads ``scope\\u0000x`` as ``scope``; the partition does not."""
        await store.create_thought(_observation("nul"))
        await _raw_metadata(store, "nul", '{"scope\\u0000x": "a"}')

        assert await store.scope_partitions() == [DEFAULT_SCOPE_KEY]

    async def test_a_repeated_scope_key_is_read_as_sqlite_reads_it_the_first_one_counts(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(_observation("twice"))
        await _raw_metadata(store, "twice", '{"scope": "a", "scope": "b"}')

        assert await store.scope_partitions() == [scope_key_of_value("a")]

    async def test_the_keys_are_the_ones_the_decoded_documents_have(
        self, store: SqliteEngravaCore
    ) -> None:
        """The one query and the whole-document key agree on every shape a row can hold."""
        documents = [
            "{}",
            '{"scope": null}',
            '{"scope": "a"}',
            '{"scope": "a", "scope": "b"}',
            '{"scope\\u0000x": "a"}',
            '{"scope": {"x": 1, "y": null}}',
            '{"scope": true}',
            '{"scope": false}',
            '{"scope": 1}',
            '{"scope": 1.0}',
            '{"scope": -3}',
            '{"scope": "caf\\u00e9"}',
            '{"scope": ""}',
            "[1, 2]",
            "7",
            '"text"',
            "",
        ]
        for index, document in enumerate(documents):
            await store.create_thought(_observation(f"t-{index}"))
            await _raw_metadata(store, f"t-{index}", document)
        cursor = await store._db.execute("SELECT metadata_json FROM thought")
        expected = {scope_key_of_json(row["metadata_json"]) for row in await cursor.fetchall()}

        assert set(await store.scope_partitions()) == expected

    async def test_a_row_is_selected_by_exactly_its_own_partition(
        self, store: SqliteEngravaCore
    ) -> None:
        """The key a row gets and the filter that selects it always agree.

        Over a corpus of every shape, the rows each valid key's selector returns
        are disjoint, and what no selector returns is what the off-grammar and
        malformed keys cover.
        """
        documents = {
            "plain": "{}",
            "null": '{"scope": null}',
            "a": '{"scope": "a"}',
            "a-too": '{"other": 1, "scope": "a"}',
            "twice": '{"scope": "b", "scope": "a"}',
            "nul": '{"scope\\u0000x": "a"}',
            "one": '{"scope": 1}',
            "yes": '{"scope": true}',
            "bad": '{"scope": "Not A Scope"}',
            "empty": "",
        }
        for thought_id, document in documents.items():
            await store.create_thought(_observation(thought_id))
            await _raw_metadata(store, thought_id, document)

        selected: dict[str, list[str]] = {}
        for key in await store.scope_partitions():
            selector = key.selector()
            if selector is None:
                continue
            rows = await store.list_thoughts(filters=selector, limit=100)
            selected[str(key.name)] = sorted(t.thought_id for t in rows)

        assert selected == {
            "None": ["nul", "null", "plain"],
            "a": ["a", "a-too"],
            "b": ["twice"],
        }

    async def test_a_utf16_database_groups_its_scopes_too(self, tmp_path: Path) -> None:
        """Values travel as bytes in the database encoding and decode back to the same keys."""
        conn = await aiosqlite.connect(str(tmp_path / "utf16.db"))
        await conn.execute("PRAGMA encoding = 'UTF-16le'")
        conn.row_factory = aiosqlite.Row
        wide = SqliteEngravaCore(conn)
        await wide.ensure_schema()
        try:
            await _seed(wide, "team", 1)
            await wide.create_thought(_observation("odd"))
            await _raw_metadata(wide, "odd", '{"scope": "caf\\u00e9"}')
            await wide.create_thought(_observation("obj"))
            await _raw_metadata(wide, "obj", '{"scope": {"caf\\u00e9": 1}}')

            keys = await wide.scope_partitions()

            assert set(keys) == {
                scope_key_of_value("team"),
                scope_key_of_value("caf\u00e9"),
                scope_key_of_value({"caf\u00e9": 1}),
            }
        finally:
            await conn.close()

    def test_the_view_carries_the_stores_signature(self) -> None:
        view = inspect.signature(ReadOnlyEngrava.scope_partitions)
        core = inspect.signature(SqliteEngravaCore.scope_partitions)

        assert list(view.parameters) == list(core.parameters) == ["self", "lifecycle_status"]
        assert view.parameters["lifecycle_status"].default == "ACTIVE"
        assert view.parameters["lifecycle_status"].kind is inspect.Parameter.KEYWORD_ONLY
        assert view.return_annotation == core.return_annotation

    async def test_the_read_only_view_forwards_it_with_the_stores_signature(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed(store, "a", 1)
        await _seed(store, "b", 1)
        await store.update_thought("b-0", lifecycle_status=LifecycleStatus.ARCHIVED)
        view = ReadOnlyEngrava(store)

        assert await view.scope_partitions() == await store.scope_partitions()
        assert await view.scope_partitions(lifecycle_status="ARCHIVED") == [scope_key_of_value("b")]


class TestPromotionBudgetsArePerPartition:
    """A scope's P1 fraction and per-run cap are its own."""

    async def _two_scopes(self, store: SqliteEngravaCore) -> tuple[list[str], list[str]]:
        """Ten newer scope-``a`` rows and five older scope-``b`` rows."""
        a_ids = await _seed(store, "a", 10, updated_cycle=5)
        b_ids = await _seed(store, "b", 5, updated_cycle=3)
        return a_ids, b_ids

    async def test_each_scope_spends_its_own_p1_fraction(self, store: SqliteEngravaCore) -> None:
        """Fifteen rows at 20 percent give three slots store-wide, all taken by ``a`` (newer).

        Per partition ``a`` has int(10 * 0.2) = 2 slots and ``b`` has int(5 * 0.2) = 1.
        """
        a_ids, b_ids = await self._two_scopes(store)

        result = await _promoting(max_p1_fraction=0.2).run_consolidation(store, current_cycle=10)

        promoted_a = [t for t in result.promoted_ids if t in a_ids]
        promoted_b = [t for t in result.promoted_ids if t in b_ids]
        assert len(promoted_a) == 2
        assert len(promoted_b) == 1
        assert result.promoted_count == 3

    async def test_a_scopes_existing_p1_rows_do_not_use_another_scopes_budget(
        self, store: SqliteEngravaCore
    ) -> None:
        """``a`` already holds its two P1 slots; ``b`` still promotes its own."""
        a_ids, b_ids = await self._two_scopes(store)
        for thought_id in a_ids[:2]:
            await store.update_thought(thought_id, priority=Priority.P1)

        result = await _promoting(max_p1_fraction=0.2).run_consolidation(store, current_cycle=10)

        assert [t for t in result.promoted_ids if t in a_ids] == []
        assert len([t for t in result.promoted_ids if t in b_ids]) == 1
        fractions = {outcome.scope: outcome.p1_fraction_after for outcome in result.partitions}
        assert fractions == {"a": pytest.approx(0.2), "b": pytest.approx(0.2)}
        assert result.promotion_capped is True

    async def test_the_run_is_capped_when_any_partition_is(self, store: SqliteEngravaCore) -> None:
        """``a`` is out of slots with candidates left; ``b`` has one row and one slot to spend."""
        a_ids = await _seed(store, "a", 10, updated_cycle=5)
        await _seed(store, "b", 1, updated_cycle=3)
        for thought_id in a_ids[:2]:
            await store.update_thought(thought_id, priority=Priority.P1)

        result = await _promoting(max_p1_fraction=0.2).run_consolidation(store, current_cycle=10)

        capped = {outcome.scope: outcome.promotion_capped for outcome in result.partitions}
        assert capped == {"a": True, "b": False}
        assert result.promotion_capped is True
        assert result.promoted_ids == ["b-0"]

    async def test_the_per_run_cap_applies_to_each_partition(
        self, store: SqliteEngravaCore
    ) -> None:
        a_ids, b_ids = await self._two_scopes(store)

        result = await _promoting(max_promoted_per_run=1).run_consolidation(store, current_cycle=10)

        assert len([t for t in result.promoted_ids if t in a_ids]) == 1
        assert len([t for t in result.promoted_ids if t in b_ids]) == 1
        assert result.promoted_count == 2

    async def test_the_default_scope_is_a_partition_like_any_other(
        self, store: SqliteEngravaCore
    ) -> None:
        default_ids = await _seed(store, None, 5, updated_cycle=5)
        b_ids = await _seed(store, "b", 5, updated_cycle=3)

        result = await _promoting(max_promoted_per_run=2).run_consolidation(store, current_cycle=10)

        assert result.promoted_ids[:2] == [t for t in result.promoted_ids if t in default_ids]
        assert len([t for t in result.promoted_ids if t in b_ids]) == 2


class _ContextProbe:
    """A custom signal that records the ``total_thoughts`` each candidate is scored with."""

    def __init__(self) -> None:
        self.seen: dict[str, int] = {}

    def __call__(self, thought: ThoughtRecord, ctx: DreamingContext) -> float:
        self.seen[thought.thought_id] = ctx.total_thoughts
        return 0.5


def _probing(probe: _ContextProbe, *, candidates_limit: int = 200) -> DreamingExtension:
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=1.0,
            candidates_limit=candidates_limit,
            signals={"probe": 1.0},
            gates=DreamingGates(
                min_age_cycles=0, allow_zero_confirmation=True, enable_reflections=False
            ),
            edges=EdgeCreationConfig(enabled=False),
        ),
        custom_signals={"probe": probe},
    )


class TestTheScoringContextIsRelativeToThePartition:
    """``DreamingContext.total_thoughts`` is the candidate count of the partition being scored."""

    async def test_each_partition_scores_with_its_own_candidate_count(
        self, store: SqliteEngravaCore
    ) -> None:
        a_ids = await _seed(store, "a", 3)
        b_ids = await _seed(store, "b", 5)
        default_ids = await _seed(store, None, 2)
        probe = _ContextProbe()

        await _probing(probe).run_consolidation(store, current_cycle=10)

        assert {probe.seen[t] for t in a_ids} == {3}
        assert {probe.seen[t] for t in b_ids} == {5}
        assert {probe.seen[t] for t in default_ids} == {2}
        assert len(probe.seen) == 10

    async def test_a_windowed_partition_counts_the_candidates_it_has_not_its_whole_scope(
        self, store: SqliteEngravaCore
    ) -> None:
        a_ids = await _seed(store, "a", 3)
        b_ids = await _seed(store, "b", 6)
        probe = _ContextProbe()

        result = await _probing(probe, candidates_limit=4).run_consolidation(
            store, current_cycle=10
        )

        assert {probe.seen[t] for t in a_ids} == {3}
        assert {probe.seen[t] for t in b_ids if t in probe.seen} == {4}
        assert len([t for t in b_ids if t in probe.seen]) == 4
        assert result.candidates_evaluated == 3 + 4

    async def test_a_default_scope_store_scores_with_its_one_pool(
        self, store: SqliteEngravaCore
    ) -> None:
        ids = await _seed(store, None, 4)
        probe = _ContextProbe()

        await _probing(probe).run_consolidation(store, current_cycle=10)

        assert {probe.seen[t] for t in ids} == {4}


class TestCandidateWindowIsPerPartition:
    async def test_a_large_scope_does_not_push_another_out_of_the_window(
        self, store: SqliteEngravaCore
    ) -> None:
        """Store-wide the window of three holds only the newer scope ``a``."""
        await _seed(store, "a", 6, updated_cycle=5)
        b_ids = await _seed(store, "b", 2, updated_cycle=3)

        result = await _promoting(candidates_limit=3).run_consolidation(store, current_cycle=10)

        assert result.candidates_evaluated == 3 + 2
        assert set(b_ids) <= set(result.scores)
        evaluated = {outcome.scope: outcome.candidates_evaluated for outcome in result.partitions}
        assert evaluated == {"a": 3, "b": 2}


class TestResultOfAMultiPartitionRun:
    async def _differing_partitions(self, store: SqliteEngravaCore) -> None:
        """Scope ``a`` carries confirmations and confidence; scope ``b`` carries neither."""
        await _seed(store, "a", 3, confirmation_count=4, confidence=0.9)
        await _seed(store, "b", 2, confirmation_count=0, confidence=None)

    async def test_each_partition_reports_its_own_weights_and_flat_signals(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._differing_partitions(store)

        result = await _promoting().run_consolidation(store, current_cycle=10)

        by_scope = {outcome.scope: outcome for outcome in result.partitions}
        assert set(by_scope) == {"a", "b"}
        assert "confirmation" not in by_scope["a"].flat_signals
        assert "confirmation" in by_scope["b"].flat_signals
        assert "confidence" in by_scope["b"].flat_signals
        assert by_scope["a"].active_signal_weights["confirmation"] > 0.0
        assert by_scope["b"].active_signal_weights["confirmation"] == 0.0
        assert by_scope["a"].active_signal_weights != by_scope["b"].active_signal_weights

    async def test_the_top_level_weights_are_empty_when_several_partitions_ran(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._differing_partitions(store)

        result = await _promoting().run_consolidation(store, current_cycle=10)

        assert result.active_signal_weights == {}
        assert result.flat_signals == []

    async def test_counts_sum_and_the_fraction_is_the_stores(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._differing_partitions(store)

        result = await _promoting().run_consolidation(store, current_cycle=10)

        assert result.candidates_evaluated == 5
        assert result.promoted_count == len(result.promoted_ids) == 5
        assert result.skipped_gate_count == 0
        assert set(result.scores) == {f"a-{i}" for i in range(3)} | {f"b-{i}" for i in range(2)}
        assert set(result.promoted_ids[:3]) == {f"a-{i}" for i in range(3)}
        assert set(result.promoted_ids[3:]) == {"b-0", "b-1"}
        assert result.p1_fraction_after == pytest.approx(5 / 5)
        by_scope = {outcome.scope: outcome for outcome in result.partitions}
        assert by_scope["a"].p1_fraction_after == pytest.approx(1.0)
        assert [o.scope for o in result.partitions] == ["a", "b"]

    async def test_the_run_fraction_is_the_stores_and_each_partitions_is_its_own(
        self, store: SqliteEngravaCore
    ) -> None:
        """Four rows of ``a`` and six of ``b``, one promotion each: 1/4, 1/6 and 2/10."""
        await _seed(store, "a", 4)
        await _seed(store, "b", 6)

        result = await _promoting(max_promoted_per_run=1).run_consolidation(store, current_cycle=10)

        by_scope = {outcome.scope: outcome.p1_fraction_after for outcome in result.partitions}
        assert by_scope == {"a": pytest.approx(1 / 4), "b": pytest.approx(1 / 6)}
        assert result.p1_fraction_after == pytest.approx(2 / 10)

    async def test_a_scope_with_no_candidate_does_not_count_as_a_partition_that_ran(
        self, store: SqliteEngravaCore
    ) -> None:
        """An expired thought is not a candidate, so its scope is no partition of the run."""
        await _seed(store, None, 3)
        await store.create_thought(
            _observation("old", "b").model_copy(update={"expires_at": "2001-01-01T00:00:00+00:00"})
        )
        assert scope_key_of_value("b") in await store.scope_partitions()

        result = await _promoting().run_consolidation(store, current_cycle=10)

        assert [outcome.scope for outcome in result.partitions] == [None]
        assert result.active_signal_weights
        assert result.candidates_evaluated == 3

    async def test_one_log_line_per_partition_beside_the_totals_line(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        await self._differing_partitions(store)

        with caplog.at_level(logging.INFO, logger="engrava.extensions.dreaming"):
            await _promoting().run_consolidation(store, current_cycle=10)

        messages = [record.getMessage() for record in caplog.records]
        totals = [m for m in messages if m.startswith("Dreaming consolidation:")]
        partitions = [m for m in messages if m.startswith("Dreaming partition")]
        assert len(totals) == 1
        assert "5 candidates, 5 promoted" in totals[0]
        assert len(partitions) == 2
        assert "scope 'a'" in partitions[0]
        assert "3 candidates" in partitions[0]
        assert "scope 'b'" in partitions[1]
        assert "2 candidates" in partitions[1]

    async def test_a_single_partition_run_has_no_partition_lines_and_keeps_its_weights(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        await _seed(store, None, 3, confirmation_count=0, confidence=None)

        with caplog.at_level(logging.INFO, logger="engrava.extensions.dreaming"):
            result = await _promoting().run_consolidation(store, current_cycle=10)

        assert not [r for r in caplog.records if r.getMessage().startswith("Dreaming partition")]
        from engrava.domain.dreaming import PartitionOutcome

        assert len(result.partitions) == 1
        outcome = result.partitions[0]
        assert outcome == PartitionOutcome(
            scope=None,
            candidates_evaluated=3,
            promoted_ids=result.promoted_ids,
            promotion_capped=result.promotion_capped,
            p1_fraction_after=result.p1_fraction_after,
            active_signal_weights=result.active_signal_weights,
            flat_signals=result.flat_signals,
        )
        assert result.active_signal_weights
        assert "confirmation" in result.flat_signals

    async def test_a_run_with_no_candidate_is_what_it_always_returned(
        self, store: SqliteEngravaCore
    ) -> None:
        """Control, green before and after: the empty pool's weights, no counts."""
        result = await _promoting().run_consolidation(store, current_cycle=10)

        assert result.candidates_evaluated == 0
        assert result.promoted_count == 0
        assert result.promoted_ids == []
        assert result.scores == {}
        assert result.edges_created == 0
        assert result.reflections_created == 0
        assert result.orphans_retired == 0
        assert result.promotion_capped is False
        assert result.p1_fraction_after == 0.0
        assert result.flat_signals == ["action_outcome", "confidence", "confirmation", "frequency"]
        assert result.active_signal_weights["recency"] > 0.0
        assert result.active_signal_weights["confirmation"] == 0.0

    async def test_a_run_with_no_candidate_reports_no_partition(
        self, store: SqliteEngravaCore
    ) -> None:
        result = await _promoting().run_consolidation(store, current_cycle=10)

        assert result.partitions == []


class TestOffGrammarPartitionsAreSkipped:
    async def _legacy_store(self, store: SqliteEngravaCore) -> None:
        legacy = {
            "obj": '{"scope": {"x": 1}}',
            "float": '{"scope": 2.5}',
            "yes": '{"scope": true}',
            "one": '{"scope": 1}',
            "bad": '{"scope": "Not A Scope"}',
            "empty": "",
        }
        for thought_id, document in legacy.items():
            await store.create_thought(_observation(thought_id))
            await _raw_metadata(store, thought_id, document)
        await _seed(store, None, 2)
        await _seed(store, "a", 2)

    async def test_discovery_lists_the_legacy_keys_and_the_run_consolidates_the_rest(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        await self._legacy_store(store)

        with caplog.at_level(logging.INFO, logger="engrava.extensions.dreaming"):
            result = await _promoting().run_consolidation(store, current_cycle=10)

        assert [o.scope for o in result.partitions] == [None, "a"]
        assert result.candidates_evaluated == 4
        skipped = [
            r.getMessage() for r in caplog.records if "partition(s) skipped" in r.getMessage()
        ]
        assert len(skipped) == 1
        assert skipped[0].startswith("Dreaming: 6 scope partition(s) skipped")

    async def test_no_filtered_read_is_issued_for_a_skipped_key(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every read of a partition carries a real selector; the legacy keys have none."""
        await self._legacy_store(store)
        filters_seen: list[MetadataFilter | None] = []
        original = store.list_thoughts

        async def spy(**kwargs: object) -> list[ThoughtRecord]:
            # The orphan sweep lists reflections; the candidate window lists ACTIVE thoughts.
            if "thought_type" not in kwargs:
                filters_seen.append(kwargs.get("filters"))  # type: ignore[arg-type]
            return await original(**kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(store, "list_thoughts", spy)

        await _promoting().run_consolidation(store, current_cycle=10)

        assert filters_seen == [_only(None), _only("a")]

    async def test_the_skipped_thoughts_are_not_promoted(self, store: SqliteEngravaCore) -> None:
        await self._legacy_store(store)

        result = await _promoting().run_consolidation(store, current_cycle=10)

        legacy_ids = {"obj", "float", "yes", "one", "bad", "empty"}
        assert legacy_ids.isdisjoint(result.promoted_ids)
        assert legacy_ids.isdisjoint(result.scores)
        for thought_id in legacy_ids:
            raw = await (
                await store._db.execute(
                    "SELECT priority FROM thought WHERE thought_id = ?", (thought_id,)
                )
            ).fetchone()
            assert raw is not None
            assert raw["priority"] == "P2"

    async def test_a_store_of_only_legacy_keys_runs_like_one_without_candidates(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(_observation("bad"))
        await _raw_metadata(store, "bad", '{"scope": "Not A Scope"}')

        result = await _promoting().run_consolidation(store, current_cycle=10)

        assert result.candidates_evaluated == 0
        assert result.partitions == []


# ---------------------------------------------------------------------------
# search_similar(filters=): the neighbour query dream edges use
# ---------------------------------------------------------------------------


def _only(scope: str | None) -> MetadataFilter:
    return MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, scope)])


def _unit(angle_degrees: float) -> list[float]:
    """A unit vector in the first two dimensions, at an angle from the first axis."""
    radians = math.radians(angle_degrees)
    return [math.cos(radians), math.sin(radians), 0.0, 0.0]


async def _embed(store: SqliteEngravaCore, thought_id: str, angle_degrees: float) -> None:
    await store.store_embedding(thought_id, _unit(angle_degrees), model_name="test")


class TestSearchSimilarFilterRunsBeforeTopK:
    async def _crowded(self, store: SqliteEngravaCore) -> None:
        """Scope ``a``'s only similar row sits behind eighty-one closer ``b`` rows."""
        await store.create_thought(_observation("probe", "a"))
        await _embed(store, "probe", 0.0)
        await store.create_thought(_observation("far-a", "a"))
        await _embed(store, "far-a", 50.0)
        for index in range(81):
            await store.create_thought(_observation(f"b-{index}", "b"))
            await _embed(store, f"b-{index}", 1.0 + index * 0.1)

    async def test_the_only_similar_row_of_the_scope_is_found(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._crowded(store)

        unfiltered = await store.search_similar(_unit(0.0), top_k=4, threshold=0.5)
        filtered = await store.search_similar(
            _unit(0.0), top_k=4, threshold=0.5, filters=_only("a")
        )

        assert {thought_id for thought_id, _ in unfiltered} == {
            "probe",
            "b-0",
            "b-1",
            "b-2",
        }
        assert [thought_id for thought_id, _ in filtered] == ["probe", "far-a"]

    async def test_an_empty_filter_changes_nothing(self, store: SqliteEngravaCore) -> None:
        await self._crowded(store)

        plain = await store.search_similar(_unit(0.0), top_k=10, threshold=0.5)
        empty = await store.search_similar(
            _unit(0.0), top_k=10, threshold=0.5, filters=MetadataFilter([])
        )
        none = await store.search_similar(_unit(0.0), top_k=10, threshold=0.5, filters=None)

        assert plain == empty == none

    async def test_the_default_scope_filter_selects_rows_without_a_scope(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._crowded(store)
        await store.create_thought(_observation("plain"))
        await _embed(store, "plain", 5.0)

        found = await store.search_similar(_unit(0.0), top_k=10, threshold=0.5, filters=_only(None))

        assert [thought_id for thought_id, _ in found] == ["plain"]

    async def test_the_read_only_view_forwards_the_filter(self, store: SqliteEngravaCore) -> None:
        await self._crowded(store)
        view = ReadOnlyEngrava(store)

        found = await view.search_similar(_unit(0.0), top_k=4, threshold=0.5, filters=_only("a"))

        assert [thought_id for thought_id, _ in found] == ["probe", "far-a"]

    async def test_the_view_and_the_protocol_carry_the_same_keyword(self) -> None:
        for owner in (SqliteEngravaCore, ReadOnlyEngrava, EngravaReadProtocol):
            parameter = inspect.signature(owner.search_similar).parameters["filters"]
            assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
            assert parameter.default is None
            assert str(parameter.annotation) == "MetadataFilter | None"


# ---------------------------------------------------------------------------
# Dream edges
# ---------------------------------------------------------------------------


def _edging(*, top_k: int = 3) -> DreamingExtension:
    """Promote the thoughts that are not already P1 and link each to its neighbours."""
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=0.0,
            max_p1_fraction=1.0,
            gates=DreamingGates(
                min_age_cycles=0,
                allow_zero_confirmation=True,
                enable_reflections=False,
            ),
            edges=EdgeCreationConfig(enabled=True, top_k=top_k, min_similarity=0.5),
        )
    )


async def _dream_edges(store: SqliteEngravaCore) -> set[frozenset[str]]:
    edges = await store.list_edges(edge_type=EdgeType.ASSOCIATED, limit=10_000)
    return {frozenset({edge.from_thought_id, edge.to_thought_id}) for edge in edges}


class TestDreamEdgesStayInScope:
    async def test_a_promoted_thought_gets_its_edge_to_a_row_behind_closer_foreign_ones(
        self, store: SqliteEngravaCore
    ) -> None:
        """Only ``probe`` is promoted; the eighty-one closer rows are another scope's."""
        await store.create_thought(_observation("probe", "a", priority=Priority.P2))
        await _embed(store, "probe", 0.0)
        await store.create_thought(_observation("far-a", "a", priority=Priority.P1))
        await _embed(store, "far-a", 50.0)
        for index in range(81):
            await store.create_thought(_observation(f"b-{index}", "b", priority=Priority.P1))
            await _embed(store, f"b-{index}", 1.0 + index * 0.1)

        result = await _edging().run_consolidation(store, current_cycle=10)

        assert result.promoted_ids == ["probe"]
        assert result.edges_created == 1
        assert await _dream_edges(store) == {frozenset({"probe", "far-a"})}

    async def test_no_dream_edge_joins_two_scopes(self, store: SqliteEngravaCore) -> None:
        """Two scopes whose vectors coincide still link only within themselves."""
        for scope in ("a", "b"):
            for index in range(3):
                thought_id = f"{scope}-{index}"
                await store.create_thought(_observation(thought_id, scope))
                await _embed(store, thought_id, 2.0 * index)

        result = await _edging().run_consolidation(store, current_cycle=10)

        assert result.edges_created > 0
        edges = await _dream_edges(store)
        assert edges
        assert all(len({thought_id[0] for thought_id in edge}) == 1 for edge in edges)

    async def test_the_default_scope_links_only_default_rows(
        self, store: SqliteEngravaCore
    ) -> None:
        for index in range(3):
            await store.create_thought(_observation(f"d-{index}"))
            await _embed(store, f"d-{index}", 2.0 * index)
            await store.create_thought(_observation(f"a-{index}", "a"))
            await _embed(store, f"a-{index}", 2.0 * index)

        await _edging().run_consolidation(store, current_cycle=10)

        edges = await _dream_edges(store)
        assert edges
        assert all(len({thought_id[0] for thought_id in edge}) == 1 for edge in edges)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

_A = scope_key_of_value("a")
_B = scope_key_of_value("b")


def _clustering(
    algorithm: str = "agglomerative",
    *,
    min_size: int = 2,
    min_new: int = 0,
    cold_start: bool = False,
) -> DreamingExtension:
    """Cluster only: nothing is promoted, no edge is created, the quality gates are off."""
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=1.0,
            gates=DreamingGates(
                min_age_cycles=0,
                allow_zero_confirmation=True,
                min_cluster_size=min_size,
                cluster_algorithm=algorithm,  # type: ignore[arg-type]
                cluster_similarity_threshold=0.5,
                clustering_min_new_candidates=min_new,
                cold_start_clustering=cold_start,
                cluster_quality_gating_enabled=False,
            ),
            edges=EdgeCreationConfig(enabled=False),
        )
    )


async def _link(store: SqliteEngravaCore, pairs: list[tuple[str, str]], *, cycle: int = 1) -> None:
    """Store dream ``ASSOCIATED`` edges as a consolidation run would leave them."""
    await store._db.executemany(
        "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type, weight, "
        "created_cycle, source, decay_multiplier, valid_from, valid_until, metadata_json) "
        "VALUES (?, ?, ?, 'ASSOCIATED', 1.0, ?, 'DREAMING', 1.0, NULL, NULL, '{}')",
        [(f"e-{left}-{right}", left, right, cycle) for left, right in pairs],
    )
    await store._db.commit()


async def _reflections(store: SqliteEngravaCore) -> list[ThoughtRecord]:
    return await store.list_thoughts(thought_type="REFLECTION", limit=100)


class TestAForeignRowBridgesNoClusters:
    """A vector at 40 degrees links two of scope ``a`` that are 80 degrees apart."""

    async def _bridge(self, store: SqliteEngravaCore) -> None:
        for thought_id, scope, angle in (
            ("a-0", "a", 0.0),
            ("b-40", "b", 40.0),
            ("a-80", "a", 80.0),
        ):
            await store.create_thought(_observation(thought_id, scope))
            await _embed(store, thought_id, angle)

    @pytest.mark.parametrize("algorithm", ["agglomerative", "lpa"])
    async def test_the_two_rows_of_a_never_form_one_cluster(
        self, store: SqliteEngravaCore, algorithm: str
    ) -> None:
        await self._bridge(store)
        await _link(store, [("a-0", "b-40"), ("b-40", "a-80")])

        result = await _clustering(algorithm).run_consolidation(store, current_cycle=10)

        assert result.reflections_created == 0
        assert await _reflections(store) == []

    async def test_a_cluster_inside_one_scope_still_forms(self, store: SqliteEngravaCore) -> None:
        """Control: the same bridge with the middle row in scope ``a`` is one cluster."""
        for thought_id, angle in (("a-0", 0.0), ("a-40", 40.0), ("a-80", 80.0)):
            await store.create_thought(_observation(thought_id, "a"))
            await _embed(store, thought_id, angle)

        result = await _clustering().run_consolidation(store, current_cycle=10)

        assert result.reflections_created == 1
        assert len(await _reflections(store)) == 1

    @pytest.mark.parametrize("algorithm", ["agglomerative", "lpa"])
    async def test_build_clusters_reads_only_the_partitions_thoughts_and_edges(
        self, store: SqliteEngravaCore, algorithm: str
    ) -> None:
        for scope in ("a", "b"):
            for index in range(3):
                await store.create_thought(_observation(f"{scope}-{index}", scope))
                await _embed(store, f"{scope}-{index}", 2.0 * index)
        within = [(f"{s}-{i}", f"{s}-{j}") for s in "ab" for i in range(3) for j in range(i + 1, 3)]
        await _link(store, [*within, ("a-0", "b-0"), ("a-1", "b-1")])
        extension = _clustering(algorithm, min_size=3)

        clusters_a = await extension._build_clusters(store, 10, partition=_A)
        clusters_b = await extension._build_clusters(store, 10, partition=_B)

        assert clusters_a == [frozenset({"a-0", "a-1", "a-2"})]
        assert clusters_b == [frozenset({"b-0", "b-1", "b-2"})]

    async def test_the_cold_start_path_clusters_one_partition_at_a_time(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._bridge(store)
        extension = _clustering("lpa", cold_start=True)

        clusters_a = await extension._build_clusters(store, 10, partition=_A)
        clusters_b = await extension._build_clusters(store, 10, partition=_B)

        assert clusters_a == []
        assert clusters_b == []


class TestTheEdgeReadWindowIsAppliedToThePartition:
    """More than the default 5,000 edges of scope ``b`` do not crowd out scope ``a``'s."""

    async def test_scope_a_still_clusters_behind_more_than_5000_edges_of_scope_b(
        self, store: SqliteEngravaCore
    ) -> None:
        for index in range(3):
            await store.create_thought(_observation(f"a-{index}", "a"))
        b_ids = [f"b-{index}" for index in range(110)]
        for thought_id in b_ids:
            await store.create_thought(_observation(thought_id, "b"))
        await _link(store, [("a-0", "a-1"), ("a-1", "a-2"), ("a-0", "a-2")], cycle=1)
        b_pairs = [(b_ids[i], b_ids[j]) for i in range(110) for j in range(i + 1, 110)]
        assert len(b_pairs) > 5000
        await _link(store, b_pairs, cycle=9)

        clusters = await _clustering("lpa", min_size=3)._build_clusters(store, 10, partition=_A)

        assert clusters == [frozenset({"a-0", "a-1", "a-2"})]

    async def test_a_run_reflects_over_scope_a_behind_more_than_5000_edges_of_scope_b(
        self, store: SqliteEngravaCore
    ) -> None:
        """The same corpus through ``run_consolidation``; scope ``b``'s rows have no vectors."""
        for index in range(3):
            await store.create_thought(_observation(f"a-{index}", "a"))
            await _embed(store, f"a-{index}", 5.0 * index)
        b_ids = [f"b-{index}" for index in range(110)]
        for thought_id in b_ids:
            await store.create_thought(_observation(thought_id, "b"))
        await _link(store, [("a-0", "a-1"), ("a-1", "a-2"), ("a-0", "a-2")], cycle=1)
        await _link(
            store,
            [(b_ids[i], b_ids[j]) for i in range(110) for j in range(i + 1, 110)],
            cycle=9,
        )

        result = await _clustering("lpa", min_size=3).run_consolidation(store, current_cycle=10)

        assert result.reflections_created == 1
        [reflection] = await _reflections(store)
        assert sorted(await store.consolidated_member_ids(reflection.thought_id)) == [
            "a-0",
            "a-1",
            "a-2",
        ]


class TestTheEarlyStopGuardIsPerPartition:
    """Another scope's growth neither triggers nor suppresses a scope's clustering."""

    @staticmethod
    def _spy(extension: DreamingExtension) -> list[object]:
        called: list[object] = []
        original = extension._build_clusters

        async def spy(*args: object, **kwargs: object) -> list[frozenset[str]]:
            called.append(kwargs.get("partition"))
            return await original(*args, **kwargs)  # type: ignore[arg-type]

        extension._build_clusters = spy  # type: ignore[method-assign]
        return called

    async def test_each_scope_clusters_on_the_first_run(self, store: SqliteEngravaCore) -> None:
        await _seed(store, "a", 4)
        await _seed(store, "b", 4)
        extension = _clustering(min_size=10, min_new=3)
        called = self._spy(extension)

        await extension.run_consolidation(store, current_cycle=1)

        assert called == [_A, _B]

    async def test_growth_of_b_does_not_trigger_a(self, store: SqliteEngravaCore) -> None:
        await _seed(store, "a", 4)
        b_ids = await _seed(store, "b", 4)
        extension = _clustering(min_size=10, min_new=3)
        await extension.run_consolidation(store, current_cycle=1)
        called = self._spy(extension)
        for index in range(5):
            await store.create_thought(_observation(f"b-more-{index}", "b"))
        assert b_ids

        await extension.run_consolidation(store, current_cycle=2)

        assert called == [_B]

    async def test_growth_of_a_is_not_suppressed_by_the_shrinking_of_b(
        self, store: SqliteEngravaCore
    ) -> None:
        """Store-wide the count is unchanged (three more of ``a``, three fewer of ``b``)."""
        await _seed(store, "a", 4)
        b_ids = await _seed(store, "b", 4)
        extension = _clustering(min_size=10, min_new=3)
        await extension.run_consolidation(store, current_cycle=1)
        called = self._spy(extension)
        for index in range(3):
            await store.create_thought(_observation(f"a-more-{index}", "a"))
        for thought_id in b_ids[:3]:
            await store.update_thought(thought_id, lifecycle_status=LifecycleStatus.ARCHIVED)

        await extension.run_consolidation(store, current_cycle=2)

        assert called == [_A]

    async def test_the_remembered_counts_are_the_partitions_own(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed(store, None, 2)
        await _seed(store, "a", 4)
        extension = _clustering(min_size=10, min_new=3)

        await extension.run_consolidation(store, current_cycle=1)

        assert extension._last_clustering_candidate_counts == {DEFAULT_SCOPE_KEY: 2, _A: 4}


# ---------------------------------------------------------------------------
# Reflections: content, scope, hash and idempotence lookup
# ---------------------------------------------------------------------------


def _hash_of(hashed: object) -> str:
    return hashlib.sha256(json.dumps(hashed).encode()).hexdigest()[:16]


async def _cluster_of(
    store: SqliteEngravaCore, scope: str | None, prefix: str, *, base_angle: float = 0.0
) -> list[str]:
    """Three members of one scope whose vectors are within a few degrees of each other."""
    ids = [f"{prefix}-{index}" for index in range(3)]
    for index, thought_id in enumerate(ids):
        await store.create_thought(_observation(thought_id, scope))
        await _embed(store, thought_id, base_angle + 2.0 * index)
    return ids


def _hand_made_reflection(thought_id: str, source: str, scope: str | None) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.REFLECTION,
        essence="REFLECTION [by hand]",
        content="{}",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source=source,
        source_type=KnowledgeSource.DREAMING,
        metadata=metadata,
    )


class TestReflectionsBelongToTheirPartition:
    async def test_a_scope_cluster_makes_a_reflection_that_carries_the_scope(
        self, store: SqliteEngravaCore
    ) -> None:
        members = await _cluster_of(store, "a", "a")

        result = await _clustering(min_size=3).run_consolidation(store, current_cycle=10)

        assert result.reflections_created == 1
        [reflection] = await _reflections(store)
        assert reflection.metadata == {"scope": "a"}
        assert sorted(await store.consolidated_member_ids(reflection.thought_id)) == members

    async def test_a_default_scope_cluster_keeps_its_hash_and_carries_no_scope(
        self, store: SqliteEngravaCore
    ) -> None:
        members = await _cluster_of(store, None, "d")

        await _clustering(min_size=3).run_consolidation(store, current_cycle=10)

        [reflection] = await _reflections(store)
        assert reflection.metadata == {}
        assert reflection.source == f"dreaming:{_hash_of(members)}"

    async def test_a_scoped_hash_covers_the_scope_and_the_members(
        self, store: SqliteEngravaCore
    ) -> None:
        members = await _cluster_of(store, "a", "a")

        await _clustering(min_size=3).run_consolidation(store, current_cycle=10)

        [reflection] = await _reflections(store)
        assert reflection.source == f"dreaming:{_hash_of({'scope': 'a', 'members': members})}"
        assert reflection.source != f"dreaming:{_hash_of(members)}"

    async def test_two_scopes_with_the_same_member_ids_do_not_share_a_hash(
        self, store: SqliteEngravaCore
    ) -> None:
        """Ids are unique in a store, so the hash is checked on the helper's own formula."""
        members = ["x-0", "x-1", "x-2"]

        assert _hash_of({"scope": "a", "members": members}) != _hash_of(
            {"scope": "b", "members": members}
        )
        assert _hash_of({"scope": "a", "members": members}) != _hash_of(members)

    async def test_a_legacy_default_reflection_over_the_same_members_does_not_suppress_it(
        self, store: SqliteEngravaCore
    ) -> None:
        """Before, the store-wide lookup found the default reflection and created nothing."""
        members = await _cluster_of(store, "a", "a")
        await store.create_thought(
            _hand_made_reflection("legacy", f"dreaming:{_hash_of(members)}", None)
        )

        result = await _clustering(min_size=3).run_consolidation(store, current_cycle=10)

        assert result.reflections_created == 1
        scoped = [r for r in await _reflections(store) if r.metadata.get("scope") == "a"]
        assert len(scoped) == 1

    async def test_a_reflection_moved_to_another_scope_does_not_suppress_it_either(
        self, store: SqliteEngravaCore
    ) -> None:
        members = await _cluster_of(store, "a", "a")
        source = f"dreaming:{_hash_of({'scope': 'a', 'members': members})}"
        await store.create_thought(_hand_made_reflection("moved", source, "b"))

        result = await _clustering(min_size=3).run_consolidation(store, current_cycle=10)

        assert result.reflections_created == 1

    async def test_a_retired_reflection_of_the_same_scope_still_suppresses_it(
        self, store: SqliteEngravaCore
    ) -> None:
        await _cluster_of(store, "a", "a")
        extension = _clustering(min_size=3)
        await extension.run_consolidation(store, current_cycle=10)
        [reflection] = await _reflections(store)
        await store.update_thought(reflection.thought_id, lifecycle_status=LifecycleStatus.ARCHIVED)

        result = await extension.run_consolidation(store, current_cycle=11)

        assert result.reflections_created == 0

    async def test_a_second_run_creates_nothing_new_in_any_scope(
        self, store: SqliteEngravaCore
    ) -> None:
        await _cluster_of(store, None, "d")
        await _cluster_of(store, "a", "a")
        extension = _clustering(min_size=3)

        first = await extension.run_consolidation(store, current_cycle=10)
        second = await extension.run_consolidation(store, current_cycle=11)

        assert first.reflections_created == 2
        assert second.reflections_created == 0
        assert len(await _reflections(store)) == 2


class TestReflectionContentIsBuiltPerPartition:
    async def test_each_partitions_corpus_and_cluster_count_are_its_own(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from engrava.extensions import (
            dreaming_reflection_content as content_module,
        )

        await _cluster_of(store, "a", "a")
        await _cluster_of(store, "b", "b")
        await _cluster_of(store, "b", "c", base_angle=80.0)
        seen: list[tuple[str, int | None, list[str]]] = []
        original = content_module.build_reflection_content_v2

        def spy(cluster: list[ThoughtRecord], **kwargs: object) -> object:
            corpus = kwargs["corpus"]
            assert isinstance(corpus, list)
            seen.append((cluster[0].thought_id[0], kwargs["total_clusters"], sorted(corpus)))  # type: ignore[arg-type]
            return original(cluster, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(content_module, "build_reflection_content_v2", spy)

        await _clustering(min_size=3).run_consolidation(store, current_cycle=10)

        a_corpus = sorted(f"content a-{i}" for i in range(3))
        b_corpus = sorted(f"content {p}-{i}" for p in "bc" for i in range(3))
        assert sorted(seen) == [
            ("a", 1, a_corpus),
            ("b", 2, b_corpus),
            ("c", 2, b_corpus),
        ]


# ---------------------------------------------------------------------------
# thought_exists_by_source(filters=)
# ---------------------------------------------------------------------------


class TestThoughtExistsBySourceFilter:
    async def _two_reflections(self, store: SqliteEngravaCore) -> None:
        for thought_id, scope in (("r-a", "a"), ("r-b", "b"), ("r-default", None)):
            metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
            await store.create_thought(
                ThoughtRecord(
                    thought_id=thought_id,
                    thought_type=ThoughtType.REFLECTION,
                    essence=thought_id,
                    content="{}",
                    priority=Priority.P2,
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    created_cycle=0,
                    updated_cycle=0,
                    source="dreaming:same",
                    metadata=metadata,
                )
            )

    async def test_only_a_thought_that_passes_the_filter_counts(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(
            ThoughtRecord(
                thought_id="only-a",
                thought_type=ThoughtType.REFLECTION,
                essence="x",
                content="{}",
                priority=Priority.P2,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=0,
                updated_cycle=0,
                source="dreaming:only-a",
                metadata={"scope": "a"},
            )
        )

        def exists(scope: str | None, source: str = "dreaming:only-a") -> object:
            return store.thought_exists_by_source(
                source=source, thought_type_value="REFLECTION", filters=_only(scope)
            )

        assert await exists("a") is True
        assert await exists("b") is False
        assert await exists(None) is False
        assert (
            await store.thought_exists_by_source(
                source="dreaming:only-a", thought_type_value="REFLECTION"
            )
            is True
        )

    async def test_the_same_source_in_each_scope_is_found_in_each(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._two_reflections(store)

        for scope in ("a", "b", None):
            assert await store.thought_exists_by_source(
                source="dreaming:same", thought_type_value="REFLECTION", filters=_only(scope)
            )
        assert not await store.thought_exists_by_source(
            source="dreaming:same", thought_type_value="REFLECTION", filters=_only("c")
        )

    async def test_an_empty_filter_changes_nothing(self, store: SqliteEngravaCore) -> None:
        await self._two_reflections(store)

        assert await store.thought_exists_by_source(
            source="dreaming:same", thought_type_value="REFLECTION", filters=MetadataFilter([])
        )

    async def test_a_row_with_malformed_metadata_never_matches_a_filter(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._two_reflections(store)
        await _raw_metadata(store, "r-default", "{not json")
        await store.update_thought("r-a", lifecycle_status=LifecycleStatus.ARCHIVED)

        assert await store.thought_exists_by_source(
            source="dreaming:same", thought_type_value="REFLECTION", filters=_only("a")
        )
        assert not await store.thought_exists_by_source(
            source="dreaming:same", thought_type_value="REFLECTION", filters=_only(None)
        )

    async def test_the_read_only_view_forwards_the_filter(self, store: SqliteEngravaCore) -> None:
        await self._two_reflections(store)
        view = ReadOnlyEngrava(store)

        assert await view.thought_exists_by_source(
            source="dreaming:same", thought_type_value="REFLECTION", filters=_only("b")
        )
        assert not await view.thought_exists_by_source(
            source="dreaming:same", thought_type_value="REFLECTION", filters=_only("c")
        )

    def test_the_store_the_view_and_the_protocol_carry_the_same_keyword(self) -> None:
        for owner in (SqliteEngravaCore, ReadOnlyEngrava, DreamingStoreProtocol):
            parameter = inspect.signature(owner.thought_exists_by_source).parameters["filters"]
            assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
            assert parameter.default is None
            assert str(parameter.annotation) == "MetadataFilter | None"
