"""A dreaming rollback record names the failing exception's type through the guarded reader.

A failed ``create_thought`` or a failed centroid write is undone and logged at ``DEBUG`` with
the reflection id and the error's type name. Both run the store's hooks (caller code), so the
class of the error can be hostile: a metaclass that makes ``__name__`` raise must give the
placeholder and let the pass skip the cluster as it does for any failure, and a ``__name__`` that
is a ``str`` subclass must be logged as an exact ``str``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates
from engrava.domain.dreaming import CENTROID_MODEL_NAME
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models import MetadataValue, ThoughtRecord
from engrava.extensions.dreaming import DreamingExtension
from tests._hostile_exception_names import NAMES, armed

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from engrava.domain.models.embedding import EmbeddingRecord

_DREAMING_LOGGER = "engrava.extensions.dreaming"

_CLUSTER = (
    "[USER] I practised violin pieces in the morning",
    "[USER] Played violin scales after breakfast yesterday",
    "[USER] Recorded violin etudes for my teacher",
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
    db = await aiosqlite.connect(str(tmp_path / "rollback.db"))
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


async def _cluster(store: SqliteEngravaCore) -> frozenset[str]:
    """Persist three members on one axis, so they form one tight cluster."""
    vector = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ids = []
    for index, content in enumerate(_CLUSTER):
        thought_id = f"a-{index}"
        await store.create_thought(_member(thought_id, content))
        await store.store_embedding(thought_id, vector, model_name="test")
        ids.append(thought_id)
    return frozenset(ids)


def _assert_exact_str(value: object, expected: str) -> None:
    assert type(value) is str
    assert value == expected


class TestARolledBackReflectionNamesTheErrorType:
    @NAMES
    async def test_a_failed_create_thought(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        error_type: type[Exception],
        expected: str,
    ) -> None:
        members = await _cluster(store)

        async def failing(thought: ThoughtRecord) -> ThoughtRecord:
            msg = "the create failed"
            raise error_type(msg)

        monkeypatch.setattr(store, "create_thought", failing)

        with caplog.at_level(logging.DEBUG, logger=_DREAMING_LOGGER), armed():
            created = await _extension()._create_reflections(store, [members], current_cycle=10)

        assert created == 0
        [record] = [r for r in caplog.records if "Could not create reflection" in r.getMessage()]
        assert record.args is not None
        _assert_exact_str(record.args[1], expected)  # type: ignore[index]
        assert record.getMessage().endswith(f"({expected}); rolling back")

    @NAMES
    async def test_a_failed_centroid_write(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        error_type: type[Exception],
        expected: str,
    ) -> None:
        members = await _cluster(store)
        real = store.store_embedding

        async def failing_centroid(
            thought_id: str, vector: list[float], *, model_name: str = "default"
        ) -> EmbeddingRecord:
            if model_name == CENTROID_MODEL_NAME:
                msg = "the centroid write failed"
                raise error_type(msg)
            return await real(thought_id, vector, model_name=model_name)

        monkeypatch.setattr(store, "store_embedding", failing_centroid)

        with caplog.at_level(logging.DEBUG, logger=_DREAMING_LOGGER), armed():
            created = await _extension()._create_reflections(store, [members], current_cycle=10)

        assert created == 0
        assert await store.list_thoughts(thought_type="REFLECTION", limit=10) == []
        [record] = [r for r in caplog.records if "Could not store centroid" in r.getMessage()]
        assert record.args is not None
        _assert_exact_str(record.args[1], expected)  # type: ignore[index]
        assert record.getMessage().endswith(f"({expected}); rolling back")
