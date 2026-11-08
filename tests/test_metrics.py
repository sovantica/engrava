"""Tests for the metrics snapshot API."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    MetricsConfig,
    Priority,
    SearchConfig,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.config import _parse_config
from engrava.domain.models.metrics import EngravaMetrics
from engrava.infrastructure.sqlite.engrava_core import _LatencyRingBuffer
from tests._async_support import gather_structured

if TYPE_CHECKING:
    from pathlib import Path


def _thought(
    thought_id: str,
    *,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    essence: str = "alpha",
    content: str = "alpha content",
    status: LifecycleStatus = LifecycleStatus.ACTIVE,
) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=essence,
        content=content,
        priority=Priority.P2,
        lifecycle_status=status,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


@pytest.fixture
async def metrics_store(tmp_path: Path) -> SqliteEngravaCore:
    db_path = tmp_path / "metrics.db"
    conn = await aiosqlite.connect(str(db_path))
    try:
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(
            conn,
            search_config=SearchConfig(default_graph_weight=0.1),
            metrics_config=MetricsConfig(window_size=100),
        )
        await store.ensure_schema()
        yield store
    finally:
        await conn.close()


class TestLatencyRingBuffer:
    async def test_percentiles_sane_for_uniform_range(self) -> None:
        buf = _LatencyRingBuffer(window_size=1000)
        for sample in range(1, 101):
            await buf.record(float(sample))

        snapshot = await buf.snapshot()
        assert snapshot.sample_count == 100
        assert 45.0 <= snapshot.p50_ms <= 55.0
        assert 92.0 <= snapshot.p95_ms <= 98.0
        assert 96.0 <= snapshot.p99_ms <= 100.0
        assert snapshot.min_ms == 1.0
        assert snapshot.max_ms == 100.0


class TestMetricsSnapshot:
    async def test_defaults_schema(self) -> None:
        snapshot = EngravaMetrics()
        assert snapshot.schema_version == 3
        assert snapshot.measured is False
        assert snapshot.thoughts.total == 0
        assert snapshot.edges.total == 0
        assert snapshot.search_latency.sample_count == 0

    async def test_parse_metrics_config(self) -> None:
        config = _parse_config(
            {
                "database": {"path": "./test.db"},
                "metrics": {"window_size": 321, "enabled": False},
            }
        )
        assert config.metrics.window_size == 321
        assert not config.metrics.enabled

    async def test_metrics_counts_and_storage(self, metrics_store: SqliteEngravaCore) -> None:
        await metrics_store.create_thought(_thought("t-1", essence="alpha one"))
        await metrics_store.create_thought(_thought("t-2", essence="alpha two"))
        await metrics_store.create_thought(
            _thought(
                "r-1",
                thought_type=ThoughtType.REFLECTION,
                essence="alpha reflection",
                content="cluster summary",
            )
        )
        await metrics_store.create_edge(
            EdgeRecord(
                edge_id="e-1",
                from_thought_id="r-1",
                to_thought_id="t-1",
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=1.0,
                created_cycle=0,
                source=KnowledgeSource.DREAMING,
            )
        )

        snapshot = await metrics_store.metrics()
        assert snapshot.thoughts.total == 3
        assert snapshot.thoughts.by_type["OBSERVATION"] == 2
        assert snapshot.thoughts.by_type["REFLECTION"] == 1
        assert snapshot.edges.total == 1
        assert snapshot.edges.by_type["CONSOLIDATED_FROM"] == 1
        assert snapshot.storage.db_bytes > 0
        assert snapshot.storage.total_bytes >= snapshot.storage.db_bytes

    async def test_public_search_methods_record_latency(
        self,
        metrics_store: SqliteEngravaCore,
    ) -> None:
        await metrics_store.create_thought(_thought("t-search", essence="alpha term"))
        await metrics_store.create_thought(
            _thought(
                "r-search",
                thought_type=ThoughtType.REFLECTION,
                essence="alpha summary",
                content="alpha cluster",
            )
        )
        await metrics_store.create_edge(
            EdgeRecord(
                edge_id="e-search",
                from_thought_id="r-search",
                to_thought_id="t-search",
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=1.0,
                created_cycle=0,
                source=KnowledgeSource.DREAMING,
            )
        )
        await metrics_store.store_embedding("t-search", [1.0, 0.0, 0.0, 0.0], model_name="test")
        await metrics_store.store_embedding("r-search", [1.0, 0.0, 0.0, 0.0], model_name="test")

        await metrics_store.search_fts("alpha")
        await metrics_store.search_similar([1.0, 0.0, 0.0, 0.0])
        await metrics_store.search_hybrid("alpha", [1.0, 0.0, 0.0, 0.0])
        await metrics_store.search_reflections_only("alpha", [1.0, 0.0, 0.0, 0.0])

        snapshot = await metrics_store.metrics()
        assert snapshot.search_latency.sample_count == 4
        assert snapshot.search_latency.p50_ms >= 0.0
        assert snapshot.search_latency.p99_ms >= snapshot.search_latency.p50_ms

    async def test_metrics_opt_out_returns_zero_without_queries(self) -> None:
        mock_conn = AsyncMock()
        store = SqliteEngravaCore(mock_conn, metrics_config=MetricsConfig(enabled=False))

        snapshot = await store.metrics()
        assert snapshot.thoughts.total == 0
        assert snapshot.edges.total == 0
        assert snapshot.search_latency.sample_count == 0
        mock_conn.execute.assert_not_called()

    async def test_disabled_metrics_snapshot_reports_unmeasured(self) -> None:
        """The zero-filled early return must never be mistaken for a real zero.

        Nothing else in the snapshot states whether a measurement happened.
        Every field a caller might read instead is a proxy that fails in at
        least one direction: ``storage.db_bytes`` reads ``0`` for a disabled
        store and for a measured in-memory one (a freshly created, empty
        file-backed store instead measures a real, nonzero
        ``storage.db_bytes``, but that same field reads ``0`` again on a
        measured store whose file later goes missing under an open
        connection); ``search_latency.sample_count`` reads ``0`` for a
        disabled store and for a measured store that has served no searches.
        ``measured`` states it directly, so this is the one assertion a
        Prometheus-style scraper actually needs.
        """
        mock_conn = AsyncMock()
        store = SqliteEngravaCore(mock_conn, metrics_config=MetricsConfig(enabled=False))

        snapshot = await store.metrics()

        assert snapshot.measured is False
        mock_conn.execute.assert_not_called()

    async def test_enabled_metrics_snapshot_reports_measured(
        self, metrics_store: SqliteEngravaCore
    ) -> None:
        """The converse: the one measuring path must set ``measured=True``.

        Without this, the default of ``False`` could be silently left in
        place on the real path and the guard above would still pass.
        """
        snapshot = await metrics_store.metrics()

        assert snapshot.measured is True

    async def test_metrics_concurrent_safe(self, metrics_store: SqliteEngravaCore) -> None:
        await metrics_store.create_thought(_thought("t-conc", essence="alpha concurrent"))
        await metrics_store.store_embedding("t-conc", [1.0, 0.0, 0.0, 0.0], model_name="test")

        tasks = [metrics_store.search_hybrid("alpha", [1.0, 0.0, 0.0, 0.0]) for _ in range(10)]
        tasks.append(metrics_store.metrics())
        results = await gather_structured(*tasks)

        concurrent_snapshot = results[-1]
        assert isinstance(concurrent_snapshot, EngravaMetrics)

        final_snapshot = await metrics_store.metrics()
        assert final_snapshot.search_latency.sample_count == 10
        assert final_snapshot.search_latency.p95_ms >= 0.0


class TestEverySnapshotFieldIsPinnedByValue:
    async def test_by_status_counts_each_lifecycle_status(
        self, metrics_store: SqliteEngravaCore
    ) -> None:
        await metrics_store.create_thought(_thought("a-1", status=LifecycleStatus.ACTIVE))
        await metrics_store.create_thought(_thought("a-2", status=LifecycleStatus.ACTIVE))
        await metrics_store.create_thought(_thought("r-1", status=LifecycleStatus.ARCHIVED))

        snapshot = await metrics_store.metrics()

        assert snapshot.thoughts.by_status == {"ACTIVE": 2, "ARCHIVED": 1}

    async def test_storage_reports_the_file_sizes_and_their_sum(self, tmp_path: Path) -> None:
        db_path = tmp_path / "wal.db"
        conn = await aiosqlite.connect(str(db_path))
        try:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA wal_autocheckpoint=0")  # keep the write in the -wal file
            store = SqliteEngravaCore(conn)
            await store.ensure_schema()
            await store.create_thought(_thought("w-1"))
            wal_path = tmp_path / "wal.db-wal"
            assert wal_path.stat().st_size > 0  # control: there is a WAL to report

            storage = (await store.metrics()).storage

            assert storage.db_bytes == db_path.stat().st_size
            assert storage.wal_bytes == wal_path.stat().st_size
            assert (
                storage.total_bytes
                == storage.db_bytes + storage.wal_bytes + storage.vec_index_bytes
            )
        finally:
            await conn.close()

    async def test_a_store_without_a_wal_file_reports_zero_wal_bytes(
        self, metrics_store: SqliteEngravaCore
    ) -> None:
        storage = (await metrics_store.metrics()).storage

        assert storage.wal_bytes == 0
        assert storage.vec_index_bytes == 0  # no vector file is measured; the field reads 0
        assert storage.total_bytes == storage.db_bytes

    async def test_snapshot_timestamp_is_the_instant_the_snapshot_was_taken(
        self, metrics_store: SqliteEngravaCore
    ) -> None:
        import time

        before = time.time()
        snapshot = await metrics_store.metrics()
        after = time.time()

        assert before <= snapshot.snapshot_timestamp <= after

    async def test_snapshot_timestamp_is_set_on_a_disabled_snapshot_too(self) -> None:
        import time

        store = SqliteEngravaCore(AsyncMock(), metrics_config=MetricsConfig(enabled=False))

        before = time.time()
        snapshot = await store.metrics()
        after = time.time()

        assert before <= snapshot.snapshot_timestamp <= after

    async def test_latency_statistics_are_the_interpolated_ones_by_value(self) -> None:
        buf = _LatencyRingBuffer(window_size=100)
        for sample in (1.0, 2.0, 3.0, 10.0):
            await buf.record(sample)

        snapshot = await buf.snapshot()

        assert snapshot.sample_count == 4
        assert snapshot.mean_ms == pytest.approx(4.0)  # the median is 2.5, the maximum 10
        assert snapshot.p50_ms == pytest.approx(2.5)
        assert snapshot.p95_ms == pytest.approx(8.95)
        assert snapshot.p99_ms == pytest.approx(9.79)
        assert snapshot.min_ms == 1.0
        assert snapshot.max_ms == 10.0

    async def test_the_window_drops_the_oldest_samples(self) -> None:
        buf = _LatencyRingBuffer(window_size=3)
        for sample in (1.0, 2.0, 3.0, 4.0, 5.0):
            await buf.record(sample)

        snapshot = await buf.snapshot()

        assert snapshot.sample_count == 3
        assert (snapshot.min_ms, snapshot.max_ms, snapshot.mean_ms) == (3.0, 5.0, 4.0)


async def test_snapshot_perf(metrics_store: SqliteEngravaCore) -> None:
    import time

    await metrics_store.create_thought(_thought("t-perf"))

    start = time.perf_counter()
    await metrics_store.metrics()
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms < 10.0
