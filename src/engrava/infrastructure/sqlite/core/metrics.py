"""MetricsCollector — the store's metrics-aggregation collaborator.

Moved out of ``SqliteEngravaCore`` as the first of its collaborators: search
latency recording, storage footprint measurement and the point-in-time
metrics snapshot. Read-only by contract — nothing here writes to the thought
graph, so it carries no transaction rule of its own beyond "never write".
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from engrava.infrastructure.sqlite.core._task_flags import _SUPPRESS_SEARCH_METRICS
from engrava.infrastructure.sqlite.core.embedding_coverage import (
    count_eligible_and_embedded,
    holds_embedding_rows,
    read_stored_identity,
)

if TYPE_CHECKING:
    from engrava.domain.models.metrics import EmbeddingCoverage, EngravaMetrics, LatencyHistogram
    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore


class _LatencyRingBuffer:
    """Fixed-size async-safe ring buffer of recent search latencies."""

    def __init__(self, window_size: int = 1000) -> None:
        self._window_size = window_size
        self._buf: list[float] = []
        self._lock = asyncio.Lock()

    async def record(self, latency_ms: float) -> None:
        """Append a latency sample, evicting the oldest entry if needed."""
        async with self._lock:
            if len(self._buf) >= self._window_size:
                self._buf.pop(0)
            self._buf.append(latency_ms)

    async def snapshot(self) -> LatencyHistogram:
        """Return percentile statistics for the current window."""
        from engrava.domain.models.metrics import LatencyHistogram  # noqa: PLC0415

        async with self._lock:
            samples = list(self._buf)

        if not samples:
            return LatencyHistogram()

        arr = np.asarray(samples, dtype=np.float64)
        return LatencyHistogram(
            sample_count=len(samples),
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
            min_ms=float(np.min(arr)),
            max_ms=float(np.max(arr)),
            mean_ms=float(np.mean(arr)),
        )


class MetricsCollector:
    """Aggregates store health and workload metrics for ``SqliteEngravaCore``.

    Holds the facade reference (read live, never copied -- the facade's
    connection can be replaced at runtime, so a copied reference would keep
    writing to a stale one) plus one attribute it owns outright: the rolling
    search-latency buffer. Nothing else reads or writes that buffer, so it is
    not facade state and needs no live lookup.
    """

    def __init__(self, core: SqliteEngravaCore) -> None:
        self._core = core
        self._latency_buffer = _LatencyRingBuffer(core._metrics_config.window_size)

    async def record_search_latency(self, latency_ms: float) -> None:
        """Record a completed public-search latency when metrics are enabled."""
        if self._core._metrics_config.enabled and not _SUPPRESS_SEARCH_METRICS.get():
            await self._latency_buffer.record(latency_ms)

    async def _main_db_path(self) -> Path | None:
        """Resolve the main SQLite file path from the active connection."""
        cursor = await self._core._db.execute("PRAGMA database_list")
        rows = await cursor.fetchall()
        for row in rows:
            if str(row[1]) == "main" and row[2]:
                return Path(str(row[2]))
        return None

    async def _storage_footprint(self) -> tuple[int, int, int, int]:
        """Return ``(db_bytes, wal_bytes, vec_index_bytes, total_bytes)``."""
        db_path = await self._main_db_path()
        if db_path is None:
            return (0, 0, 0, 0)

        db_bytes = db_path.stat().st_size if db_path.exists() else 0
        wal_path = Path(f"{db_path}-wal")
        wal_bytes = wal_path.stat().st_size if wal_path.exists() else 0  # noqa: ASYNC240
        vec_index_bytes = 0
        total_bytes = db_bytes + wal_bytes + vec_index_bytes
        return (db_bytes, wal_bytes, vec_index_bytes, total_bytes)

    async def _embedding_coverage(self) -> EmbeddingCoverage | None:
        """Count the thoughts that own a vector and read the recorded model identity.

        Returns:
            The coverage section, or ``None`` when the store has no embedding
            provider and holds no embedding row (nothing to cover).

        """
        from engrava.domain.models.metrics import EmbeddingCoverage  # noqa: PLC0415

        db = self._core._db
        if self._core._embedding_provider is None and not await holds_embedding_rows(db):
            return None
        eligible, embedded = await count_eligible_and_embedded(db)
        model_name, dimension = await read_stored_identity(db)
        return EmbeddingCoverage(
            eligible=eligible,
            embedded=embedded,
            missing=eligible - embedded,
            model_name=model_name,
            dimension=dimension,
        )

    async def snapshot(self) -> EngravaMetrics:
        """Return a point-in-time snapshot of store health and workload metrics."""
        import time  # noqa: PLC0415

        from engrava.domain.models.metrics import (  # noqa: PLC0415
            EdgeCounts,
            EngravaMetrics,
            StorageFootprint,
            ThoughtCounts,
        )

        snapshot_ts = time.time()
        if not self._core._metrics_config.enabled:
            return EngravaMetrics(snapshot_timestamp=snapshot_ts)

        thought_by_type_cursor = await self._core._db.execute(
            "SELECT thought_type, COUNT(*) FROM thought GROUP BY thought_type"
        )
        thought_by_type_rows = await thought_by_type_cursor.fetchall()
        thought_by_type = {str(row[0]): int(row[1]) for row in thought_by_type_rows}

        thought_by_status_cursor = await self._core._db.execute(
            "SELECT lifecycle_status, COUNT(*) FROM thought GROUP BY lifecycle_status"
        )
        thought_by_status_rows = await thought_by_status_cursor.fetchall()
        thought_by_status = {str(row[0]): int(row[1]) for row in thought_by_status_rows}

        thought_total_cursor = await self._core._db.execute("SELECT COUNT(*) FROM thought")
        thought_total_row = await thought_total_cursor.fetchone()
        thought_total = int(thought_total_row[0]) if thought_total_row is not None else 0

        edge_by_type_cursor = await self._core._db.execute(
            "SELECT edge_type, COUNT(*) FROM edge GROUP BY edge_type"
        )
        edge_by_type_rows = await edge_by_type_cursor.fetchall()
        edge_by_type = {str(row[0]): int(row[1]) for row in edge_by_type_rows}

        edge_total_cursor = await self._core._db.execute("SELECT COUNT(*) FROM edge")
        edge_total_row = await edge_total_cursor.fetchone()
        edge_total = int(edge_total_row[0]) if edge_total_row is not None else 0

        db_bytes, wal_bytes, vec_index_bytes, total_bytes = await self._storage_footprint()
        latency_snapshot = await self._latency_buffer.snapshot()
        embeddings = await self._embedding_coverage()

        return EngravaMetrics(
            snapshot_timestamp=snapshot_ts,
            measured=True,
            thoughts=ThoughtCounts(
                by_type=thought_by_type,
                by_status=thought_by_status,
                total=thought_total,
            ),
            edges=EdgeCounts(by_type=edge_by_type, total=edge_total),
            storage=StorageFootprint(
                db_bytes=db_bytes,
                wal_bytes=wal_bytes,
                vec_index_bytes=vec_index_bytes,
                total_bytes=total_bytes,
            ),
            search_latency=latency_snapshot,
            embeddings=embeddings,
        )
