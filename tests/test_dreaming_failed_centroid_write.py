"""A reflection whose centroid could not be written does not outlive the failure.

``_create_reflections`` runs inside the store's ``suspend_auto_commit()``
window. A failed ``create_thought`` for the reflection is undone with
``delete_thought`` and the cluster is skipped. A failed centroid write used to
be logged and ignored: the reflection stayed without the centroid its ranking
and staleness checks expect, got its lineage edges, was counted, and its source
hash made every later pass skip the cluster. It is now undone the same way: the
one thought is deleted (never the enclosing transaction, which would undo
earlier clusters and the caller's own writes), no edge is written, nothing is
counted, and the next pass tries the cluster again.
"""

from __future__ import annotations

import logging
import sqlite3
import struct
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates
from engrava.domain.dreaming import CENTROID_MODEL_NAME
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models import MetadataValue, ThoughtRecord
from engrava.extensions.dreaming import DreamingExtension

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from engrava.domain.models.embedding import EmbeddingRecord

_DREAMING_LOGGER = "engrava.extensions.dreaming"

# Two groups of three lines with enough non-generic vocabulary to clear the
# keyphrase gate, distinct enough to clear the duplicate gate.
_FIRST_CLUSTER = (
    "[USER] I practised violin pieces in the morning",
    "[USER] Played violin scales after breakfast yesterday",
    "[USER] Recorded violin etudes for my teacher",
)
_SECOND_CLUSTER = (
    "[USER] I baked sourdough bread over the weekend",
    "[USER] I kneaded the sourdough dough before sunset",
    "[USER] I shared sourdough loaves with the neighbours",
)


def _member(thought_id: str, content: str) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {"source": {"is_self": False, "confidence": "high"}}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=content[:60],
        content=content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        metadata=metadata,
    )


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    db = await aiosqlite.connect(str(tmp_path / "centroid.db"))
    db.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(db)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await db.close()


def _extension() -> DreamingExtension:
    gates = DreamingGates(
        min_confirmations=0,
        min_age_cycles=0,
        min_cluster_size=2,
        cluster_algorithm="agglomerative",
        clustering_min_new_candidates=0,
        cluster_similarity_threshold=0.5,
    )
    return DreamingExtension(
        config=DreamingConfig(enabled=True, gates=gates, clustering_backend="numpy")
    )


async def _cluster(
    store: SqliteEngravaCore, prefix: str, contents: tuple[str, ...], axis: int
) -> frozenset[str]:
    """Persist three members on one axis, so they form one tight cluster."""
    vector = [0.0] * 8
    vector[axis] = 1.0
    ids = []
    for index, content in enumerate(contents):
        thought_id = f"{prefix}-{index}"
        await store.create_thought(_member(thought_id, content))
        await store.store_embedding(thought_id, vector, model_name="test")
        ids.append(thought_id)
    return frozenset(ids)


def _fail_nth_centroid_write(
    store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, *, failing: set[int]
) -> list[str]:
    """Make the n-th centroid write (1-based, in order) raise; return the thought ids seen."""
    real = store.store_embedding
    seen: list[str] = []

    async def wrapper(
        thought_id: str, vector: list[float], *, model_name: str = "default"
    ) -> EmbeddingRecord:
        if model_name == CENTROID_MODEL_NAME:
            seen.append(thought_id)
            if len(seen) in failing:
                msg = "the centroid write failed"
                raise RuntimeError(msg)
        return await real(thought_id, vector, model_name=model_name)

    monkeypatch.setattr(store, "store_embedding", wrapper)
    return seen


def _committed_rows(path: str) -> dict[str, list[tuple[str, ...]]]:
    """Read what is durable: a second connection sees committed rows only."""
    connection = sqlite3.connect(path)
    try:
        tables = {
            "thoughts": "SELECT thought_id, thought_type FROM thought ORDER BY thought_id",
            "centroids": "SELECT owner_id FROM embedding WHERE model_name = ? ORDER BY owner_id",
            "edges": "SELECT from_thought_id, to_thought_id FROM edge ORDER BY edge_id",
        }
        rows: dict[str, list[tuple[str, ...]]] = {}
        for name, sql in tables.items():
            params = (CENTROID_MODEL_NAME,) if name == "centroids" else ()
            rows[name] = [tuple(r) for r in connection.execute(sql, params).fetchall()]
        return rows
    finally:
        connection.close()


class TestAFailedCentroidWriteRollsTheReflectionBack:
    async def test_the_second_cluster_leaves_nothing_and_the_window_commits_the_rest(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        first = await _cluster(store, "a", _FIRST_CLUSTER, axis=0)
        second = await _cluster(store, "b", _SECOND_CLUSTER, axis=1)
        seen = _fail_nth_centroid_write(store, monkeypatch, failing={2})
        extension = _extension()

        async with store.suspend_auto_commit():
            await store.create_thought(_member("sentinel", "[USER] a caller write in the window"))
            created = await extension._create_reflections(store, [first, second], current_cycle=10)
        assert created == 1
        assert len(seen) == 2

        rows = _committed_rows(str(tmp_path / "centroid.db"))
        reflection_ids = [tid for tid, ttype in rows["thoughts"] if ttype == "REFLECTION"]
        assert len(reflection_ids) == 1
        assert ("sentinel", "OBSERVATION") in rows["thoughts"]
        # The surviving reflection is the first cluster's: its centroid and its
        # three lineage edges are durable; nothing of the second cluster is.
        assert rows["centroids"] == [(reflection_ids[0],)]
        assert sorted(rows["edges"]) == sorted((reflection_ids[0], member) for member in first)
        assert not [row for row in rows["edges"] if row[1] in second]

    async def test_a_later_pass_with_a_working_store_creates_the_cluster(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        first = await _cluster(store, "a", _FIRST_CLUSTER, axis=0)
        second = await _cluster(store, "b", _SECOND_CLUSTER, axis=1)
        _fail_nth_centroid_write(store, monkeypatch, failing={2})
        extension = _extension()
        assert await extension._create_reflections(store, [first, second], current_cycle=10) == 1

        monkeypatch.undo()

        # The first cluster's hash is found; the second was left clean, so it is built.
        assert await extension._create_reflections(store, [first, second], current_cycle=11) == 1
        reflections = await store.list_thoughts(thought_type="REFLECTION", limit=10)
        assert len(reflections) == 2
        for reflection in reflections:
            assert await store.get_embedding(reflection.thought_id) is not None
            assert len(await store.get_edges(reflection.thought_id, direction="OUT")) == 3

    async def test_a_failed_first_cluster_does_not_stop_the_next_one(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        first = await _cluster(store, "a", _FIRST_CLUSTER, axis=0)
        second = await _cluster(store, "b", _SECOND_CLUSTER, axis=1)
        _fail_nth_centroid_write(store, monkeypatch, failing={1})

        created = await _extension()._create_reflections(store, [first, second], current_cycle=10)

        assert created == 1
        reflections = await store.list_thoughts(thought_type="REFLECTION", limit=10)
        assert len(reflections) == 1
        assert await store.get_embedding(reflections[0].thought_id) is not None
        members = {e.to_thought_id for e in await store.get_edges(reflections[0].thought_id)}
        assert members == set(second)

    async def test_no_edge_is_written_for_the_failed_reflection(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        first = await _cluster(store, "a", _FIRST_CLUSTER, axis=0)
        _fail_nth_centroid_write(store, monkeypatch, failing={1})

        created = await _extension()._create_reflections(store, [first], current_cycle=10)

        assert created == 0
        assert await store.list_thoughts(thought_type="REFLECTION", limit=10) == []
        cursor = await store._db.execute(
            "SELECT COUNT(*) FROM edge WHERE edge_type = 'CONSOLIDATED_FROM'"
        )
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 0

    async def test_control_a_working_store_creates_both_clusters(
        self, store: SqliteEngravaCore
    ) -> None:
        first = await _cluster(store, "a", _FIRST_CLUSTER, axis=0)
        second = await _cluster(store, "b", _SECOND_CLUSTER, axis=1)

        created = await _extension()._create_reflections(store, [first, second], current_cycle=10)

        assert created == 2


class TestAFailingDeleteIsLoggedNotRaised:
    async def test_a_failed_delete_after_a_failed_centroid_write_warns_and_moves_on(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        first = await _cluster(store, "a", _FIRST_CLUSTER, axis=0)
        second = await _cluster(store, "b", _SECOND_CLUSTER, axis=1)
        _fail_nth_centroid_write(store, monkeypatch, failing={1})

        async def failing_delete(thought_id: str) -> bool:
            msg = "the delete failed"
            raise RuntimeError(msg)

        monkeypatch.setattr(store, "delete_thought", failing_delete)

        with caplog.at_level(logging.WARNING, logger=_DREAMING_LOGGER):
            created = await _extension()._create_reflections(
                store, [first, second], current_cycle=10
            )

        assert created == 1
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "after a failed store_embedding of the centroid" in warnings[0]
        assert "may be left incomplete" in warnings[0]

    async def test_a_failed_create_thought_is_still_undone_with_the_same_warning(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Control: the existing create_thought path, now sharing the helper."""
        first = await _cluster(store, "a", _FIRST_CLUSTER, axis=0)
        real_create = store.create_thought

        async def create_then_fail(thought: ThoughtRecord) -> ThoughtRecord:
            await real_create(thought)
            msg = "the create failed after the insert"
            raise RuntimeError(msg)

        monkeypatch.setattr(store, "create_thought", create_then_fail)

        created = await _extension()._create_reflections(store, [first], current_cycle=10)

        assert created == 0
        assert await store.list_thoughts(thought_type="REFLECTION", limit=10) == []

        async def failing_delete(thought_id: str) -> bool:
            msg = "the delete failed"
            raise RuntimeError(msg)

        monkeypatch.setattr(store, "delete_thought", failing_delete)
        with caplog.at_level(logging.WARNING, logger=_DREAMING_LOGGER):
            await _extension()._create_reflections(store, [first], current_cycle=11)

        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "after a failed create_thought; it may be left incomplete" in warnings[0]


def _debug_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == _DREAMING_LOGGER]


class TestWhatARolledBackFailureLogs:
    """Both rollbacks log at ``DEBUG``: the reflection id and the error type, not its message."""

    async def test_a_failed_centroid_write_logs_the_id_and_the_error_type(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        first = await _cluster(store, "a", _FIRST_CLUSTER, axis=0)
        seen = _fail_nth_centroid_write(store, monkeypatch, failing={1})

        with caplog.at_level(logging.DEBUG, logger=_DREAMING_LOGGER):
            await _extension()._create_reflections(store, [first], current_cycle=10)

        [reflection_id] = seen
        rolled_back = [r for r in _debug_records(caplog) if "rolling back" in r.getMessage()]
        assert len(rolled_back) == 1
        assert rolled_back[0].levelno == logging.DEBUG
        assert reflection_id in rolled_back[0].getMessage()
        assert "RuntimeError" in rolled_back[0].getMessage()
        assert "the centroid write failed" not in caplog.text
        assert not [r for r in _debug_records(caplog) if r.levelno >= logging.WARNING]

    async def test_a_failed_create_thought_logs_the_same_shape(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        first = await _cluster(store, "a", _FIRST_CLUSTER, axis=0)
        real_create = store.create_thought
        created_ids: list[str] = []

        async def create_then_fail(thought: ThoughtRecord) -> ThoughtRecord:
            created_ids.append(thought.thought_id)
            await real_create(thought)
            msg = "the create failed after the insert"
            raise RuntimeError(msg)

        monkeypatch.setattr(store, "create_thought", create_then_fail)

        with caplog.at_level(logging.DEBUG, logger=_DREAMING_LOGGER):
            await _extension()._create_reflections(store, [first], current_cycle=10)

        [reflection_id] = created_ids
        rolled_back = [r for r in _debug_records(caplog) if "rolling back" in r.getMessage()]
        assert len(rolled_back) == 1
        assert rolled_back[0].levelno == logging.DEBUG
        assert reflection_id in rolled_back[0].getMessage()
        assert "RuntimeError" in rolled_back[0].getMessage()
        assert "the create failed after the insert" not in caplog.text

    async def test_a_refused_centroid_width_is_logged_the_same_way(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A store with no declared dimension holds a width-3 lock; the members are width 4."""
        await store.create_thought(_member("other", "[USER] an unrelated line"))
        await store.store_embedding("other", [1.0, 0.0, 0.0], model_name="test")
        ids = []
        for index, content in enumerate(_FIRST_CLUSTER):
            thought_id = f"wide-{index}"
            await store.create_thought(_member(thought_id, content))
            await store._db.execute(
                "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, "
                "dimension, vector_blob, created_at) VALUES (?, 'THOUGHT', ?, 'test', 4, ?, ?)",
                (
                    f"emb-{thought_id}",
                    thought_id,
                    struct.pack("4f", 1.0, 0.0, 0.0, 0.0),
                    "2026-01-01T00:00:00+00:00",
                ),
            )
            ids.append(thought_id)
        await store._db.commit()

        with caplog.at_level(logging.DEBUG, logger=_DREAMING_LOGGER):
            created = await _extension()._create_reflections(
                store, [frozenset(ids)], current_cycle=10
            )

        assert created == 0
        assert await store.list_thoughts(thought_type="REFLECTION", limit=10) == []
        rolled_back = [r for r in _debug_records(caplog) if "rolling back" in r.getMessage()]
        assert len(rolled_back) == 1
        assert rolled_back[0].levelno == logging.DEBUG
        assert "VectorDimensionMismatchError" in rolled_back[0].getMessage()
        assert "store expects" not in caplog.text
        assert not [r for r in _debug_records(caplog) if r.levelno >= logging.WARNING]
