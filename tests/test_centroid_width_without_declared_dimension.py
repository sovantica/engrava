"""A dreaming centroid keeps the width the store already holds, even with no declared dimension.

A store with no vector backend and no provider that knows its dimension declares
no width, so ``store_embedding`` has nothing to compare a vector with. An
ordinary embedding is held to the identity lock, but the centroid tag is exempt
from that lock, so without a width check a width-4 centroid would land beside
width-3 embeddings (a corpus ``restore`` then refuses). On such a store the
centroid is compared with the width the store holds: the ``embedding_dimension``
lock, else one stored embedding row of any kind, and refused with
``VectorDimensionMismatchError`` when it differs. A store with neither takes any
width.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore, VectorDimensionMismatchError
from engrava.domain.dreaming import CENTROID_MODEL_NAME
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_WIDTH = 3
_WRONG = 4


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    """A store with no provider and no vector backend: it declares no dimension."""
    db = await aiosqlite.connect(str(tmp_path / "undeclared.db"))
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA foreign_keys=ON")
    s = SqliteEngravaCore(db)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await db.close()


async def _thought(store: SqliteEngravaCore, thought_id: str) -> None:
    await store.create_thought(
        ThoughtRecord(
            thought_id=thought_id,
            thought_type=ThoughtType.OBSERVATION,
            essence=f"essence {thought_id}",
            content=f"content {thought_id}",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            created_cycle=0,
            updated_cycle=0,
            source="test",
        )
    )


async def _state(
    store: SqliteEngravaCore,
) -> tuple[list[tuple[object, ...]], list[tuple[str, str]]]:
    """The embedding rows and the identity lock, to show a refused write changed neither."""
    cursor = await store._db.execute("SELECT * FROM embedding ORDER BY rowid")
    rows = [tuple(row) for row in await cursor.fetchall()]
    cursor = await store._db.execute(
        "SELECT key, value FROM _metadata "
        "WHERE key NOT IN "
        "('embedding_generation', 'vector_index_generation', 'revision_floor') ORDER BY key"
    )
    return rows, [(row["key"], row["value"]) for row in await cursor.fetchall()]


class _Statements:
    """Record the SQL a block runs, to count its reads of ``_metadata`` and ``embedding``."""

    def __init__(self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sql: list[str] = []
        real = store._db.execute

        def spy(sql: str, *args: object) -> object:
            self.sql.append(sql)
            return real(sql, *args)  # type: ignore[arg-type]

        monkeypatch.setattr(store._db, "execute", spy)

    def reads(self, table: str) -> int:
        pattern = re.compile(rf"\bFROM\s+{re.escape(table)}\b", re.IGNORECASE)
        return sum(1 for sql in self.sql if pattern.search(sql))


async def _ordinary_width_three(store: SqliteEngravaCore) -> None:
    await _thought(store, "t-1")
    await store.store_embedding("t-1", [1.0, 0.0, 0.0], model_name="m")


class TestAWrongWidthCentroidIsRefused:
    async def test_beside_ordinary_embeddings(self, store: SqliteEngravaCore) -> None:
        await _ordinary_width_three(store)
        await _thought(store, "r-1")
        before = await _state(store)

        with pytest.raises(VectorDimensionMismatchError) as caught:
            await store.store_embedding("r-1", [0.5] * _WRONG, model_name=CENTROID_MODEL_NAME)

        assert (caught.value.expected, caught.value.actual) == (_WIDTH, _WRONG)
        assert caught.value.thought_id == "r-1"
        assert await _state(store) == before

    async def test_when_only_the_lock_is_left(self, store: SqliteEngravaCore) -> None:
        """The only embedded thought is deleted: the lock outlives its embedding."""
        await _ordinary_width_three(store)
        await _thought(store, "r-1")
        assert await store.delete_thought("t-1")
        rows, lock = await _state(store)
        assert rows == []
        assert ("embedding_dimension", str(_WIDTH)) in lock

        with pytest.raises(VectorDimensionMismatchError) as caught:
            await store.store_embedding("r-1", [0.5] * _WRONG, model_name=CENTROID_MODEL_NAME)

        assert (caught.value.expected, caught.value.actual) == (_WIDTH, _WRONG)
        assert await _state(store) == (rows, lock)

    async def test_beside_only_a_centroid_and_no_lock(self, store: SqliteEngravaCore) -> None:
        await _thought(store, "r-1")
        await _thought(store, "r-2")
        await store.store_embedding("r-1", [0.5] * _WIDTH, model_name=CENTROID_MODEL_NAME)
        before = await _state(store)
        assert before[1] == []

        with pytest.raises(VectorDimensionMismatchError) as caught:
            await store.store_embedding("r-2", [0.5] * _WRONG, model_name=CENTROID_MODEL_NAME)

        assert (caught.value.expected, caught.value.actual) == (_WIDTH, _WRONG)
        assert await _state(store) == before


class TestWhatStaysAccepted:
    async def test_a_centroid_of_the_held_width_beside_ordinary_embeddings(
        self, store: SqliteEngravaCore
    ) -> None:
        await _ordinary_width_three(store)
        await _thought(store, "r-1")

        record = await store.store_embedding("r-1", [0.5] * _WIDTH, model_name=CENTROID_MODEL_NAME)

        assert record.dimension == _WIDTH
        assert record.model_name == CENTROID_MODEL_NAME

    async def test_a_centroid_of_the_locked_width_when_only_the_lock_is_left(
        self, store: SqliteEngravaCore
    ) -> None:
        await _ordinary_width_three(store)
        await _thought(store, "r-1")
        await store.delete_thought("t-1")

        record = await store.store_embedding("r-1", [0.5] * _WIDTH, model_name=CENTROID_MODEL_NAME)

        assert record.dimension == _WIDTH

    async def test_a_centroid_of_the_stored_width_beside_only_a_centroid(
        self, store: SqliteEngravaCore
    ) -> None:
        await _thought(store, "r-1")
        await _thought(store, "r-2")
        await store.store_embedding("r-1", [0.5] * _WIDTH, model_name=CENTROID_MODEL_NAME)

        record = await store.store_embedding("r-2", [0.5] * _WIDTH, model_name=CENTROID_MODEL_NAME)

        assert record.dimension == _WIDTH

    async def test_any_width_with_no_lock_and_no_embedding_row(
        self, store: SqliteEngravaCore
    ) -> None:
        await _thought(store, "r-1")

        record = await store.store_embedding("r-1", [0.5] * _WRONG, model_name=CENTROID_MODEL_NAME)

        assert record.dimension == _WRONG
        assert (await _state(store))[1] == []

    async def test_the_first_centroid_then_fixes_the_width_for_the_next(
        self, store: SqliteEngravaCore
    ) -> None:
        await _thought(store, "r-1")
        await _thought(store, "r-2")
        await store.store_embedding("r-1", [0.5] * _WRONG, model_name=CENTROID_MODEL_NAME)

        with pytest.raises(VectorDimensionMismatchError) as caught:
            await store.store_embedding("r-2", [0.5] * _WIDTH, model_name=CENTROID_MODEL_NAME)

        assert (caught.value.expected, caught.value.actual) == (_WRONG, _WIDTH)

    async def test_an_ordinary_embedding_is_still_held_to_the_identity_lock(
        self, store: SqliteEngravaCore
    ) -> None:
        """Control: the ordinary path refuses through the lock, not the width."""
        from engrava import EmbeddingModelMismatchError

        await _ordinary_width_three(store)
        await _thought(store, "t-2")

        with pytest.raises(EmbeddingModelMismatchError):
            await store.store_embedding("t-2", [1.0] * _WRONG, model_name="m")


class TestWhatTheRefusalReads:
    async def test_the_lock_answers_in_one_keyed_read(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _ordinary_width_three(store)
        await _thought(store, "r-1")
        statements = _Statements(store, monkeypatch)

        with pytest.raises(VectorDimensionMismatchError):
            await store.store_embedding("r-1", [0.5] * _WRONG, model_name=CENTROID_MODEL_NAME)

        assert statements.reads("_metadata") == 1
        assert statements.reads("embedding") == 0

    async def test_the_lock_alone_answers_after_the_embedding_is_deleted(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _ordinary_width_three(store)
        await _thought(store, "r-1")
        await store.delete_thought("t-1")
        statements = _Statements(store, monkeypatch)

        with pytest.raises(VectorDimensionMismatchError):
            await store.store_embedding("r-1", [0.5] * _WRONG, model_name=CENTROID_MODEL_NAME)

        assert statements.reads("_metadata") == 1
        assert statements.reads("embedding") == 0

    async def test_without_a_lock_one_embedding_row_answers(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _thought(store, "r-1")
        await _thought(store, "r-2")
        await store.store_embedding("r-1", [0.5] * _WIDTH, model_name=CENTROID_MODEL_NAME)
        statements = _Statements(store, monkeypatch)

        with pytest.raises(VectorDimensionMismatchError):
            await store.store_embedding("r-2", [0.5] * _WRONG, model_name=CENTROID_MODEL_NAME)

        assert statements.reads("_metadata") == 1
        assert statements.reads("embedding") == 1

    async def test_an_ordinary_embedding_reads_neither_for_the_width(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Control: the width lookup is the centroid's alone."""
        await _thought(store, "t-1")
        statements = _Statements(store, monkeypatch)

        await store.store_embedding("t-1", [1.0, 0.0, 0.0], model_name="m")

        assert not [sql for sql in statements.sql if "LIMIT 1" in sql and "dimension" in sql]
