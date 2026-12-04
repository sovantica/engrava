"""Helpers shared by the tests of the sqlite-vec fetch size and its exact fallback.

The sqlite-vec arm fetches one window of nearest rows, keeps the live ones and, when the
window was full and fewer than ``top_k`` live rows remain, hands the query to the exact
NumPy arm. These helpers build small stores on files, seed expired and live rows at known
angles from the query, and watch the two reads a query makes: the sqlite-vec statement (its
``k``) and the NumPy scan (its arguments).
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from engrava.domain.enums import LifecycleStatus
from engrava.infrastructure.sqlite.core.retrieval import RetrievalEngine
from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend
from tests._vector_index_support import open_core, thought

if TYPE_CHECKING:
    from pathlib import Path

    import aiosqlite
    import pytest

    from engrava.domain.models.thought import MetadataValue
    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

DIM = 2
MODEL = "window-test-model"
#: Every query of these tests looks along the x axis, so a row's angle is its distance.
QUERY = [1.0, 0.0]


def unit(angle: float) -> list[float]:
    """Return the unit vector *angle* radians from the x axis."""
    return [math.cos(angle), math.sin(angle)]


def past() -> str:
    """Return a timestamp that has already expired."""
    return (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)).isoformat()


async def open_store(
    tmp_path: Path, name: str, *, backend: str = "sqlite-vec", **store_kwargs: object
) -> SqliteEngravaCore:
    """Open a two-dimensional store on a file; the caller closes it.

    The connection skips the fsync of each commit, which only makes seeding hundreds of
    rows quick; nothing here reads the file from another process.
    """
    store = await open_core(tmp_path / f"{name}.db", backend=backend, dimension=DIM, **store_kwargs)
    await store._db.execute("PRAGMA synchronous=OFF")
    return store


async def add_vector(
    store: SqliteEngravaCore,
    thought_id: str,
    vector: list[float],
    *,
    expired: bool = False,
    status: LifecycleStatus = LifecycleStatus.CREATED,
    metadata: dict[str, MetadataValue] | None = None,
) -> None:
    """Store a thought and the given vector."""
    await store.create_thought(
        thought(
            thought_id,
            expires_at=past() if expired else None,
            lifecycle_status=status,
            metadata=metadata or {},
        )
    )
    await store.store_embedding(thought_id, vector, model_name=MODEL)


async def add(
    store: SqliteEngravaCore,
    thought_id: str,
    angle: float,
    *,
    expired: bool = False,
    status: LifecycleStatus = LifecycleStatus.CREATED,
    metadata: dict[str, MetadataValue] | None = None,
) -> None:
    """Store a thought and its vector, *angle* radians from the query."""
    await add_vector(
        store, thought_id, unit(angle), expired=expired, status=status, metadata=metadata
    )


async def seed(
    store: SqliteEngravaCore,
    *,
    expired: int,
    live: int,
    unit_key: str | None = None,
    live_start: float = 0.2,
    live_step: float = 0.0005,
) -> None:
    """Seed *expired* expired rows nearest the query and *live* live rows behind them.

    Ids sort in the order of the angles (``x0000`` before ``x0001``, ``l0000`` before
    ``l0001``). With ``unit_key`` each thought carries its own value under that metadata
    key, so a collapse on it keeps every row.
    """

    def meta(thought_id: str) -> dict[str, MetadataValue] | None:
        return None if unit_key is None else {unit_key: f"u-{thought_id}"}

    for index in range(expired):
        thought_id = f"x{index:04d}"
        await add(store, thought_id, 0.0001 * (index + 1), expired=True, metadata=meta(thought_id))
    for index in range(live):
        thought_id = f"l{index:04d}"
        await add(store, thought_id, live_start + live_step * index, metadata=meta(thought_id))


@dataclass
class Watch:
    """The reads one store made: each sqlite-vec statement's ``k`` and each NumPy scan."""

    fetches: list[int] = field(default_factory=list)
    numpy_reads: list[tuple[int, float, bool]] = field(default_factory=list)


def watch(monkeypatch: pytest.MonkeyPatch, store: SqliteEngravaCore) -> Watch:
    """Record, for *store* only, the ``k`` of each sqlite-vec statement and each NumPy scan.

    Both reads run as they would without the watch. A scan is noted as
    ``(top_k, threshold, include_archived)``.
    """
    seen = Watch()
    real_search = SqliteVecSearchBackend.search
    real_numpy = RetrievalEngine._search_similar_numpy

    async def spy_search(
        self: SqliteVecSearchBackend,
        db: aiosqlite.Connection,
        query_vector: list[float],
        top_k: int = 10,
        threshold: float = 0.0,
    ) -> list[tuple[str, float]] | None:
        if self is store._vector_backend:
            seen.fetches.append(top_k)
        return await real_search(self, db, query_vector, top_k, threshold)

    async def spy_numpy(
        self: RetrievalEngine,
        query_vector: list[float],
        top_k: int = 10,
        threshold: float = 0.0,
        *,
        include_archived: bool = False,
        _filter_clause: tuple[str, list[object]] | None = None,
        _expiry_now: str | None = None,
    ) -> list[tuple[str, float]]:
        if self._core is store:
            seen.numpy_reads.append((top_k, threshold, include_archived))
        return await real_numpy(
            self,
            query_vector,
            top_k,
            threshold,
            include_archived=include_archived,
            _filter_clause=_filter_clause,
            _expiry_now=_expiry_now,
        )

    monkeypatch.setattr(SqliteVecSearchBackend, "search", spy_search)
    monkeypatch.setattr(RetrievalEngine, "_search_similar_numpy", spy_numpy)
    return seen


def ids(rows: list[tuple[str, float]]) -> list[str]:
    """Return the ids of ``(thought_id, score)`` pairs, in order."""
    return [thought_id for thought_id, _ in rows]
