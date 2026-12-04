"""A damaged record met by user code inside an embedding call is raised, never recovered from.

A provider and a ``store_embedding`` override are user code and may read the store. A
``CorruptRecordError`` they meet is a store-integrity error: ``backfill_embeddings`` does not
count it as a failed thought, and auto-embedding does not turn it into an
``EmbeddingGenerationError`` under ``require_embedding=True``, for the single call and for the
batch one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import CorruptRecordError, EmbeddingGenerationError, SqliteEngravaCore
from tests._corrupt_record_support import (
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    damage_thought,
    new_store,
    open_connection,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

_DAMAGES = [
    next(d for d in THOUGHT_DAMAGES if d.name == "top-level-array"),
    next(d for d in THOUGHT_DAMAGES if d.name == "invalid-utf8-metadata-text"),
]


@pytest.fixture(params=[False, True], ids=["journal-off", "journal-on"])
def journaling(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


class _ReadingProvider:
    """An embedding provider that reads a stored record of the store before it embeds."""

    dimension = 2
    model_name = "reading"

    def __init__(self) -> None:
        self.store: SqliteEngravaCore | None = None
        self.template: str | None = None
        self.calls = 0

    async def _read(self) -> None:
        self.calls += 1
        if self.store is not None and self.template is not None:
            await self.store.get_thought(self.template)

    async def embed(self, text: str) -> list[float]:
        await self._read()
        return [1.0, 0.0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        await self._read()
        return [[1.0, 0.0] for _ in texts]


class _OverridingStore(SqliteEngravaCore):
    """A store whose ``store_embedding`` reads a stored record first."""

    template: str | None = None

    async def store_embedding(self, *args: object, **kwargs: object) -> object:
        if self.template is not None:
            await self.get_thought(self.template)
        return await super().store_embedding(*args, **kwargs)  # type: ignore[arg-type]


async def _embedding_rows(conn: aiosqlite.Connection) -> int:
    cursor = await conn.execute("SELECT COUNT(*) FROM embedding")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


class TestBackfill:
    async def _setup(
        self, conn: aiosqlite.Connection, journaling: bool, damage: Damage
    ) -> tuple[SqliteEngravaCore, _ReadingProvider]:
        provider = _ReadingProvider()
        store = await new_store(
            conn, journaling=journaling, embedding_provider=provider, auto_embed=False
        )
        provider.store = store
        await store.create_thought(thought("template"))
        await store.create_thought(thought("target"))
        await damage_thought(conn, "template", damage)
        return store, provider

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_provider_that_reads_a_damaged_record_raises_instead_of_filling_failed(
        self, conn: aiosqlite.Connection, journaling: bool, damage: Damage
    ) -> None:
        store, provider = await self._setup(conn, journaling, damage)
        provider.template = "template"

        with pytest.raises(CorruptRecordError) as caught:
            await store.backfill_embeddings()

        assert (caught.value.record_kind, caught.value.record_id) == ("thought", "template")
        assert SENTINEL not in str(caught.value)
        assert provider.calls == 1
        assert await _embedding_rows(conn) == 0

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_store_embedding_override_that_reads_a_damaged_record_raises(
        self, conn: aiosqlite.Connection, journaling: bool, damage: Damage
    ) -> None:
        store = await new_store(conn, journaling=journaling)
        provider = _ReadingProvider()
        overriding = _OverridingStore(
            conn, journal_enabled=journaling, embedding_provider=provider, auto_embed=False
        )
        await overriding._probe_fts()
        await store.create_thought(thought("template"))
        await store.create_thought(thought("target"))
        await damage_thought(conn, "template", damage)
        overriding.template = "template"

        with pytest.raises(CorruptRecordError) as caught:
            await overriding.backfill_embeddings()

        assert caught.value.record_id == "template"
        assert await _embedding_rows(conn) == 0

    async def test_control_a_healthy_backfill_embeds_both(
        self, conn: aiosqlite.Connection, journaling: bool
    ) -> None:
        store, provider = await self._setup(conn, journaling, _DAMAGES[0])
        await conn.execute("UPDATE thought SET metadata_json = '{}' WHERE thought_id = 'template'")
        await conn.commit()
        provider.template = "template"

        result = await store.backfill_embeddings()

        assert result.failed == {}
        assert await _embedding_rows(conn) == 2


class TestAutoEmbedUnderRequireEmbedding:
    async def _setup(
        self, conn: aiosqlite.Connection, journaling: bool, damage: Damage
    ) -> tuple[SqliteEngravaCore, _ReadingProvider]:
        provider = _ReadingProvider()
        store = await new_store(
            conn,
            journaling=journaling,
            embedding_provider=provider,
            auto_embed=True,
            require_embedding=True,
        )
        provider.store = store
        await store.create_thought(thought("template"))
        await damage_thought(conn, "template", damage)
        provider.template = "template"
        return store, provider

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_single_embed_raises_the_typed_error_not_embedding_generation_error(
        self, conn: aiosqlite.Connection, journaling: bool, damage: Damage
    ) -> None:
        store, _ = await self._setup(conn, journaling, damage)

        with pytest.raises(CorruptRecordError) as caught:
            await store.create_thought(thought("new"))

        assert not isinstance(caught.value, EmbeddingGenerationError)
        assert caught.value.record_id == "template"
        assert SENTINEL not in str(caught.value)

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_batch_embed_raises_the_typed_error_not_embedding_generation_error(
        self, conn: aiosqlite.Connection, journaling: bool, damage: Damage
    ) -> None:
        store, _ = await self._setup(conn, journaling, damage)

        with pytest.raises(CorruptRecordError) as caught:
            await store.bulk_store([thought("new-1"), thought("new-2")])

        assert caught.value.record_id == "template"
        assert await store.get_thought("new-1") is None  # the batch window rolled back

    async def test_control_a_provider_failure_is_still_wrapped(
        self, conn: aiosqlite.Connection, journaling: bool
    ) -> None:
        provider = _ReadingProvider()

        async def failing(text: str) -> list[float]:
            raise RuntimeError(text)

        provider.embed = failing  # type: ignore[method-assign]
        store = await new_store(
            conn,
            journaling=journaling,
            embedding_provider=provider,
            auto_embed=True,
            require_embedding=True,
        )

        with pytest.raises(EmbeddingGenerationError):
            await store.create_thought(thought("new"))
