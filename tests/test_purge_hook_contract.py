"""The hook a thought delete calls to purge the vector is reached where it always was.

``_purge_orphan_vector`` is overridden outside this package (a crash harness intercepts it to
stop a run at the point a delete has executed and its vector is purged, before anything
commits). It must be called once per deleted thought, right after the delete, with the one
rowid ``_embedding_rowid_for_thought`` returned or ``None``, on the three paths that delete a
thought. These tests record the hook's calls on a subclass and also arm it to raise, the way
such a harness does; the same file passes on the release tip.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava.config import HygienePolicyConfig
from engrava.domain.enums import LifecycleStatus
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from tests._vector_index_support import (
    AXIS_X,
    AXIS_Y,
    MODEL,
    needs_sqlite_vec,
    open_core,
    thought,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

_PAST = "2020-01-01T00:00:00+00:00"


class _CrashError(Exception):
    """Raised by the armed seam."""


class SeamStore(SqliteEngravaCore):
    """Records every call of the purge hook, and raises after the purge once armed."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.purge_calls: list[int | None] = []
        self.armed = False

    async def _purge_orphan_vector(self, rowid: int | None) -> None:
        await super()._purge_orphan_vector(rowid)
        self.purge_calls.append(rowid)
        if self.armed:
            raise _CrashError


_BACKENDS = [
    pytest.param("sqlite-vec", marks=needs_sqlite_vec, id="sqlite-vec"),
    pytest.param("numpy", id="numpy"),
]


async def _seam_store(path: Path, backend: str, **kwargs: object) -> SeamStore:
    store = await open_core(path, backend=backend, store_class=SeamStore, **kwargs)
    assert isinstance(store, SeamStore)
    return store


async def _with_embedding(store: SeamStore, thought_id: str, **overrides: object) -> None:
    await store.create_thought(thought(thought_id, **overrides))
    await store.store_embedding(thought_id, AXIS_X, model_name=MODEL)
    await store._db.commit()


def _expected(backend: str, rowid: int) -> list[int | None]:
    """The rowid the hook gets: the one carrier's with an index to purge, else ``None``."""
    return [rowid] if backend == "sqlite-vec" else [None]


@pytest.mark.parametrize("backend", _BACKENDS)
class TestTheHookIsReachedOnEveryDeletePath:
    async def test_delete_thought(self, tmp_path: Path, backend: str) -> None:
        store = await _seam_store(tmp_path / "delete.db", backend)
        try:
            await _with_embedding(store, "t1")
            await store.create_thought(thought("bare"))

            assert await store.delete_thought("t1") is True
            assert store.purge_calls == _expected(backend, 1)

            # A thought with no embedding still reaches the hook, with nothing to purge.
            assert await store.delete_thought("bare") is True
            assert store.purge_calls == [*_expected(backend, 1), None]

            # A delete that removes nothing does not reach it.
            assert await store.delete_thought("absent") is False
            assert len(store.purge_calls) == 2
        finally:
            await store.close()

    async def test_ttl_cleanup(self, tmp_path: Path, backend: str) -> None:
        store = await _seam_store(tmp_path / "ttl.db", backend, ttl_strategy="delete")
        try:
            await _with_embedding(store, "t1", expires_at=_PAST)
            await store.create_thought(thought("bare", expires_at=_PAST))

            await store.cleanup_expired()

            assert sorted(store.purge_calls, key=lambda rowid: -1 if rowid is None else rowid) == (
                [None, 1] if backend == "sqlite-vec" else [None, None]
            )
        finally:
            await store.close()

    async def test_hygiene_gc(self, tmp_path: Path, backend: str) -> None:
        policy = HygienePolicyConfig(
            enabled=True,
            eviction_threshold=0.0,
            auto_gc_enabled=True,
            gc_min_archive_age_cycles=0,
            gc_restore_window_seconds=0,
        )
        store = await _seam_store(tmp_path / "gc.db", backend, hygiene_policy=policy)
        try:
            await _with_embedding(store, "t1", lifecycle_status=LifecycleStatus.ACTIVE)
            await store.update_thought(
                "t1", lifecycle_status=LifecycleStatus.ARCHIVED, archived_at_cycle=0
            )

            result = await store.run_hygiene(current_cycle=1000)

            assert result.gc_count == 1
            assert store.purge_calls == _expected(backend, 1)
        finally:
            await store.close()


class TestAnArmedSeamStopsTheUnit:
    """The seam raises right after the purge, so the delete is undone with the unit."""

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_delete_thought(self, tmp_path: Path, backend: str) -> None:
        store = await _seam_store(tmp_path / "armed.db", backend)
        try:
            await _with_embedding(store, "t1")
            store.armed = True

            with pytest.raises(_CrashError):
                await store.delete_thought("t1")

            assert store.purge_calls == _expected(backend, 1)
            assert await store.get_thought("t1") is not None
            assert await store.get_embedding("t1") is not None
        finally:
            await store.close()

    @needs_sqlite_vec
    async def test_a_second_carrier_does_not_change_what_the_hook_sees(
        self, tmp_path: Path
    ) -> None:
        """The hook gets the first carrier's rowid; the others are purged alongside it."""
        store = await _seam_store(tmp_path / "two.db", "sqlite-vec")
        try:
            await _with_embedding(store, "t1")
            await store.store_embedding("t1", AXIS_Y, model_name=MODEL, embedding_id="second")
            await store._db.commit()

            await store.delete_thought("t1")

            assert store.purge_calls == [1]
            cursor = await store._db.execute("SELECT COUNT(*) FROM embedding_vec")
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == 0
        finally:
            await store.close()
