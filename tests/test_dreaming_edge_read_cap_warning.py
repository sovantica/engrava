"""The clustering edge read says so when it returns its limit.

The label-propagation path reads at most 5,000 dream edges per scope partition,
newest first. A partition above that loses its oldest edges to the read, and a
read that returns exactly 5,000 cannot tell that many matching edges from more.
The read is therefore reported: one WARNING per partition and run, naming the
partition and the limit and saying older edges may have been left out. Which
clusters form does not depend on the warning.

Every store here holds one dense group of thoughts (newest edges) and one
isolated pair, ``x`` and ``y``, joined by the single oldest edge, so the edge a
capped read drops is exactly the edge that makes the pair a cluster.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import MetadataValue, ThoughtRecord
from engrava.domain.scope import DEFAULT_SCOPE_KEY, scope_key_of_value
from engrava.extensions.dreaming import DreamingExtension, _lpa_clusters

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

LOGGER = "engrava.extensions.dreaming"
LIMIT = 5000
_GROUP_SIZE = 101  # 5,050 pairs: enough for the largest store below
_A = scope_key_of_value("a")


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


def _thought(thought_id: str, scope: str | None) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="test",
        content=f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        metadata=metadata,
    )


async def _link(
    store: SqliteEngravaCore, pairs: list[tuple[str, str]], *, cycle: int, tag: str
) -> None:
    """Store dream ``ASSOCIATED`` edges as a consolidation run would leave them."""
    await store._db.executemany(
        "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type, weight, "
        "created_cycle, source, decay_multiplier, valid_from, valid_until, metadata_json) "
        "VALUES (?, ?, ?, 'ASSOCIATED', 1.0, ?, 'DREAMING', 1.0, NULL, NULL, '{}')",
        [(f"e-{tag}-{left}-{right}", left, right, cycle) for left, right in pairs],
    )
    await store._db.commit()


async def _fill_partition(
    store: SqliteEngravaCore, scope: str | None, edges: int, *, prefix: str = ""
) -> tuple[str, str]:
    """Give one partition ``edges`` dream edges: one oldest ``x``-``y`` edge, the rest dense.

    Returns the ids of ``x`` and ``y``.
    """
    group = [f"{prefix}g{index}" for index in range(_GROUP_SIZE)]
    x, y = f"{prefix}x", f"{prefix}y"
    for thought_id in (*group, x, y):
        await store.create_thought(_thought(thought_id, scope))
    pairs = [
        (group[left], group[right])
        for left in range(_GROUP_SIZE)
        for right in range(left + 1, _GROUP_SIZE)
    ][: edges - 1]
    await _link(store, [(x, y)], cycle=1, tag=f"{prefix}old")
    await _link(store, pairs, cycle=5, tag=f"{prefix}new")
    return x, y


def _clustering() -> DreamingExtension:
    """Cluster only: nothing is promoted, no edge is created, the quality gates are off."""
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=1.0,
            gates=DreamingGates(
                min_age_cycles=0,
                allow_zero_confirmation=True,
                min_cluster_size=2,
                cluster_algorithm="lpa",
                clustering_min_new_candidates=0,
                cluster_quality_gating_enabled=False,
            ),
            edges=EdgeCreationConfig(enabled=False),
        )
    )


def _cap_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == LOGGER and record.levelno == logging.WARNING
    ]


async def _read_clusters(store: SqliteEngravaCore) -> list[frozenset[str]]:
    """What label propagation makes of the edges a default read returns, with no change."""
    adjacency: dict[str, set[str]] = {}
    for edge in await store.list_edges(limit=LIMIT):
        adjacency.setdefault(edge.from_thought_id, set()).add(edge.to_thought_id)
        adjacency.setdefault(edge.to_thought_id, set()).add(edge.from_thought_id)
    return [c for c in _lpa_clusters(adjacency) if len(c) >= 2]


class TestTheCapIsReported:
    @pytest.mark.parametrize(("edges", "warns"), [(4999, False), (5000, True), (5001, True)])
    async def test_one_warning_names_the_partition_and_the_limit_when_the_read_is_full(
        self,
        store: SqliteEngravaCore,
        caplog: pytest.LogCaptureFixture,
        edges: int,
        warns: bool,
    ) -> None:
        await _fill_partition(store, None, edges)

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            await _clustering()._build_clusters(store, 10, partition=DEFAULT_SCOPE_KEY)

        found = _cap_warnings(caplog)
        assert len(found) == (1 if warns else 0)
        if warns:
            text = found[0].getMessage()
            assert "the default scope" in text
            assert str(LIMIT) in text
            assert "older edges may have been left out" in text

    @pytest.mark.parametrize("edges", [4999, 5000, 5001])
    async def test_the_clusters_are_what_the_unreported_read_gives(
        self, store: SqliteEngravaCore, edges: int
    ) -> None:
        x, y = await _fill_partition(store, None, edges)
        expected = await _read_clusters(store)

        clusters = await _clustering()._build_clusters(store, 10, partition=DEFAULT_SCOPE_KEY)

        assert clusters == expected
        # The oldest edge, the pair's only link, is the one a read past the limit drops.
        assert (frozenset({x, y}) in clusters) is (edges <= LIMIT)

    async def test_a_named_scope_is_named_in_its_warning(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        await _fill_partition(store, "a", LIMIT, prefix="a-")

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            await _clustering()._build_clusters(store, 10, partition=_A)

        found = _cap_warnings(caplog)
        assert len(found) == 1
        assert "scope 'a'" in found[0].getMessage()


class TestOneWarningPerPartitionAndRun:
    async def test_only_the_partition_that_fills_the_read_is_reported(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        await _fill_partition(store, "a", LIMIT + 1, prefix="a-")
        await _fill_partition(store, "b", 40, prefix="b-")

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            result = await _clustering().run_consolidation(store, current_cycle=10)

        found = _cap_warnings(caplog)
        assert len(found) == 1
        assert "scope 'a'" in found[0].getMessage()
        assert [outcome.scope for outcome in result.partitions] == ["a", "b"]

    async def test_a_quiet_store_logs_no_warning(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        await _fill_partition(store, "a", 40, prefix="a-")
        await _fill_partition(store, "b", 40, prefix="b-")

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            await _clustering().run_consolidation(store, current_cycle=10)

        assert _cap_warnings(caplog) == []
