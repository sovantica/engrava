"""A vector of the wrong width is refused with a typed error, on every backend.

A misconfigured provider can hand the store vectors of the wrong width. These
tests pin the refusals:

* ``store_embedding`` compares a vector's length with the dimension the store
  declares (its vector backend's, else its provider's) before any write, for
  every model name including the dreaming centroid tag, and raises
  ``VectorDimensionMismatchError``;
* auto-embed routes that refusal like any provider failure (a ``WARNING``, and
  ``EmbeddingGenerationError`` under ``require_embedding``);
* a configuration whose sqlite-vec dimension differs from its provider's fails
  at open with ``ConfigError``, before anything is written;
* a provider batch of the wrong length is an ``EmbeddingProviderContractError``,
  not a bare ``ValueError`` from ``zip()``.

The declared dimension is 8 throughout; the wrong widths are 7 and 9.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import aiosqlite
import httpx
import pytest
import yaml

from engrava import (
    EmbeddingConfig,
    EmbeddingDimensionUnknownError,
    EmbeddingGenerationError,
    EmbeddingModelMismatchError,
    EmbeddingProviderContractError,
    EngravaConfig,
    EngravaError,
    EngravaManager,
    VectorDimensionMismatchError,
    open_read_only,
    open_store,
)
from engrava.config import ConfigError
from engrava.domain.dreaming import CENTROID_MODEL_NAME
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.engrava_core import (
    SqliteEngravaCore,
    _embed_documents_batch,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

sqlite_vec_required = pytest.mark.skipif(
    importlib.util.find_spec("sqlite_vec") is None,
    reason="sqlite-vec package not installed",
)

_DECLARED = 8
_SHORT = 7
_LONG = 9
_MODEL = "width-test-model"

_BACKENDS = [
    pytest.param("numpy", id="numpy"),
    pytest.param("sqlite-vec", id="sqlite-vec", marks=sqlite_vec_required),
]


class _Provider:
    """A provider that declares ``dimension`` and returns vectors of a chosen width.

    ``width`` is the length of every vector it returns; ``batch_delta`` is added
    to the number of vectors a batch call returns (``-1`` returns one too few,
    ``1`` one too many).
    """

    def __init__(
        self,
        *,
        dimension: int = _DECLARED,
        width: int = _DECLARED,
        batch_delta: int = 0,
        model_name: str = _MODEL,
    ) -> None:
        self.dimension = dimension
        self.width = width
        self.batch_delta = batch_delta
        self.model_name = model_name

    async def embed(self, text: str) -> list[float]:
        return [0.5] * self.width

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.5] * self.width for _ in range(len(texts) + self.batch_delta)]


class _RoleAwareProvider(_Provider):
    """The same provider with the document-role methods, so the role-aware path is taken."""

    query_prefix = ""
    document_prefix = ""

    async def embed_query(self, text: str) -> list[float]:
        return await self.embed(text)

    async def embed_document(self, text: str) -> list[float]:
        return await self.embed(text)

    async def embed_query_batch(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_batch(texts)

    async def embed_document_batch(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_batch(texts)


class _NoPublicDimensionProvider:
    """A provider that breaks the protocol: it keeps its dimension private.

    It returns three-float vectors, which no declared dimension could be compared with.
    """

    model_name = _MODEL

    def __init__(self) -> None:
        self._dimension = 3

    async def embed(self, text: str) -> list[float]:
        return [0.5] * 3

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.5] * 3 for _ in texts]


def _thought(thought_id: str, *, content: str | None = None) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=content if content is not None else f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.CREATED,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


async def _open(
    tmp_path: Path,
    *,
    backend: str,
    provider: _Provider | None = None,
    auto_embed: bool = False,
    require_embedding: bool = False,
    name: str = "store.db",
) -> SqliteEngravaCore:
    """Open a head-schema store on an on-disk file with the given backend and provider."""
    db = await aiosqlite.connect(str(tmp_path / name))
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA foreign_keys=ON")
    store = SqliteEngravaCore(
        db,
        embedding_provider=provider,  # type: ignore[arg-type]  # a structural fake
        auto_embed=auto_embed,
        require_embedding=require_embedding,
    )
    store._owns_connection = True
    await store.ensure_schema()
    await store._configure_vector_backend(backend_name=backend, embedding_dimension=_DECLARED)
    return store


@dataclass(frozen=True)
class _Snapshot:
    """Everything a refused vector must leave untouched."""

    embedding_rows: list[tuple[object, ...]]
    vec_rows: list[tuple[object, ...]]
    identity: list[tuple[object, ...]]


async def _snapshot(store: SqliteEngravaCore) -> _Snapshot:
    """Read the embedding table, the vec0 index (when there is one) and the stored identity."""
    db = store._db
    cursor = await db.execute("SELECT * FROM embedding ORDER BY rowid")
    embedding_rows = [tuple(row) for row in await cursor.fetchall()]
    vec_rows: list[tuple[object, ...]] = []
    if store._vector_backend is not None:
        cursor = await db.execute("SELECT rowid, embedding FROM embedding_vec ORDER BY rowid")
        vec_rows = [tuple(row) for row in await cursor.fetchall()]
    # The identity lock only: the two index counters move with every embedding write.
    cursor = await db.execute(
        "SELECT key, value FROM _metadata "
        "WHERE key NOT IN ('embedding_generation', 'vector_index_generation') ORDER BY key"
    )
    identity = [tuple(row) for row in await cursor.fetchall()]
    return _Snapshot(embedding_rows=embedding_rows, vec_rows=vec_rows, identity=identity)


async def _embedding_count(store: SqliteEngravaCore) -> int:
    cursor = await store._db.execute("SELECT COUNT(*) AS c FROM embedding")
    row = await cursor.fetchone()
    assert row is not None
    return int(row["c"])


def _auto_embed_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and record.getMessage().startswith("Auto-embed failed")
    ]


@pytest.fixture
async def opened() -> AsyncIterator[list[SqliteEngravaCore]]:
    """Collect the stores a test opens and close them all afterwards."""
    stores: list[SqliteEngravaCore] = []
    yield stores
    for store in stores:
        await store.close()


# ---------------------------------------------------------------------------
# store_embedding: the write-time width check
# ---------------------------------------------------------------------------


class TestStoreEmbeddingRefusesAWrongWidth:
    """``store_embedding`` refuses a vector whose length is not the declared dimension."""

    @pytest.mark.parametrize("backend", _BACKENDS)
    @pytest.mark.parametrize("width", [_SHORT, _LONG])
    async def test_a_wrong_width_vector_is_refused_and_writes_nothing(
        self, tmp_path: Path, opened: list[SqliteEngravaCore], backend: str, width: int
    ) -> None:
        store = await _open(tmp_path, backend=backend, provider=_Provider())
        opened.append(store)
        await store.create_thought(_thought("t-1"))
        before = await _snapshot(store)

        with pytest.raises(VectorDimensionMismatchError) as excinfo:
            await store.store_embedding("t-1", [0.5] * width, model_name=_MODEL)

        assert await _snapshot(store) == before
        assert before.embedding_rows == []
        assert "embedding_model_name" not in {key for key, _ in before.identity}
        assert store._db.in_transaction is False
        assert excinfo.value.expected == _DECLARED
        assert excinfo.value.actual == width
        assert excinfo.value.thought_id == "t-1"
        message = str(excinfo.value)
        assert "t-1" in message
        assert str(_DECLARED) in message
        assert str(width) in message

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_a_full_width_vector_is_stored(
        self, tmp_path: Path, opened: list[SqliteEngravaCore], backend: str
    ) -> None:
        """Control: the same call with the declared width succeeds and locks the identity."""
        store = await _open(tmp_path, backend=backend, provider=_Provider())
        opened.append(store)
        await store.create_thought(_thought("t-1"))

        record = await store.store_embedding("t-1", [0.5] * _DECLARED, model_name=_MODEL)

        assert record.dimension == _DECLARED
        assert await _embedding_count(store) == 1
        cursor = await store._db.execute(
            "SELECT value FROM _metadata WHERE key = 'embedding_dimension'"
        )
        row = await cursor.fetchone()
        assert row is not None
        assert row["value"] == str(_DECLARED)

    @sqlite_vec_required
    async def test_the_vector_backend_declares_the_dimension_without_a_provider(
        self, tmp_path: Path, opened: list[SqliteEngravaCore]
    ) -> None:
        """A sqlite-vec store with no provider still refuses a wrong width, as its own type."""
        store = await _open(tmp_path, backend="sqlite-vec", provider=None)
        opened.append(store)
        await store.create_thought(_thought("t-1"))
        before = await _snapshot(store)

        with pytest.raises(VectorDimensionMismatchError) as excinfo:
            await store.store_embedding("t-1", [0.5] * _SHORT, model_name=_MODEL)

        assert await _snapshot(store) == before
        assert (excinfo.value.expected, excinfo.value.actual) == (_DECLARED, _SHORT)

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_the_width_is_refused_before_the_identity_lock_is_called(
        self,
        tmp_path: Path,
        opened: list[SqliteEngravaCore],
        monkeypatch: pytest.MonkeyPatch,
        backend: str,
    ) -> None:
        """The savepoint would roll a late identity write back, so a spy shows the order."""
        store = await _open(tmp_path, backend=backend, provider=_Provider())
        opened.append(store)
        await store.create_thought(_thought("t-1"))
        calls: list[tuple[str, int]] = []
        original = store._ensure_embedding_model_lock

        async def spy(model_name: str, dimension: int, *, commit: bool = True) -> None:
            calls.append((model_name, dimension))
            await original(model_name, dimension, commit=commit)

        monkeypatch.setattr(store, "_ensure_embedding_model_lock", spy)

        with pytest.raises(VectorDimensionMismatchError):
            await store.store_embedding("t-1", [0.5] * _SHORT, model_name=_MODEL)
        assert calls == []

        await store.store_embedding("t-1", [0.5] * _DECLARED, model_name=_MODEL)
        assert calls == [(_MODEL, _DECLARED)]

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_a_stored_identity_does_not_turn_the_refusal_into_a_model_mismatch(
        self, tmp_path: Path, opened: list[SqliteEngravaCore], backend: str
    ) -> None:
        """With an 8-wide identity stored, a 7-wide vector is a width error, rows untouched."""
        store = await _open(tmp_path, backend=backend, provider=_Provider())
        opened.append(store)
        await store.create_thought(_thought("t-1"))
        await store.create_thought(_thought("t-2"))
        await store.store_embedding("t-1", [0.5] * _DECLARED, model_name=_MODEL)
        before = await _snapshot(store)
        assert before.identity != []

        with pytest.raises(VectorDimensionMismatchError) as excinfo:
            await store.store_embedding("t-2", [0.5] * _SHORT, model_name=_MODEL)
        assert not isinstance(excinfo.value, EmbeddingModelMismatchError)
        assert await _snapshot(store) == before

        # The same refusal for the thought that already has a vector: it keeps it.
        with pytest.raises(VectorDimensionMismatchError):
            await store.store_embedding("t-1", [0.5] * _SHORT, model_name=_MODEL)
        assert await _snapshot(store) == before

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_a_centroid_of_the_wrong_width_is_refused_like_any_other_vector(
        self, tmp_path: Path, opened: list[SqliteEngravaCore], backend: str
    ) -> None:
        """The centroid tag skips the identity lock, not the width check."""
        store = await _open(tmp_path, backend=backend, provider=_Provider())
        opened.append(store)
        await store.create_thought(_thought("reflection-1"))
        before = await _snapshot(store)

        with pytest.raises(VectorDimensionMismatchError) as excinfo:
            await store.store_embedding(
                "reflection-1", [0.5] * _SHORT, model_name=CENTROID_MODEL_NAME
            )

        assert await _snapshot(store) == before
        assert before.embedding_rows == []
        assert (excinfo.value.expected, excinfo.value.actual) == (_DECLARED, _SHORT)

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_a_centroid_of_the_declared_width_is_stored_without_an_identity(
        self, tmp_path: Path, opened: list[SqliteEngravaCore], backend: str
    ) -> None:
        """Control: a full-width centroid is stored and, as before, locks nothing."""
        store = await _open(tmp_path, backend=backend, provider=_Provider())
        opened.append(store)
        await store.create_thought(_thought("reflection-1"))
        before = await _snapshot(store)

        record = await store.store_embedding(
            "reflection-1", [0.5] * _DECLARED, model_name=CENTROID_MODEL_NAME
        )

        after = await _snapshot(store)
        assert record.model_name == CENTROID_MODEL_NAME
        assert len(after.embedding_rows) == 1
        assert after.identity == before.identity

    async def test_a_store_that_declares_no_dimension_leaves_the_width_to_the_identity_lock(
        self, tmp_path: Path, opened: list[SqliteEngravaCore]
    ) -> None:
        """No provider and no backend: any first width is accepted, a later one is a mismatch."""
        store = await _open(tmp_path, backend="numpy", provider=None)
        opened.append(store)
        assert store._declared_embedding_dimension() is None
        await store.create_thought(_thought("t-1"))
        await store.create_thought(_thought("t-2"))

        record = await store.store_embedding("t-1", [0.5] * 5, model_name=_MODEL)
        assert record.dimension == 5
        before = await _snapshot(store)

        with pytest.raises(EmbeddingModelMismatchError):
            await store.store_embedding("t-2", [0.5] * _SHORT, model_name=_MODEL)
        assert await _snapshot(store) == before
        await store.store_embedding("t-2", [0.5] * 5, model_name=_MODEL)
        assert await _embedding_count(store) == 2

    async def test_a_provider_without_a_public_dimension_declares_none(
        self, tmp_path: Path, opened: list[SqliteEngravaCore]
    ) -> None:
        """On NumPy such a provider is not asked for a width: the identity lock decides."""
        store = await _open(
            tmp_path,
            backend="numpy",
            provider=_NoPublicDimensionProvider(),  # type: ignore[arg-type]  # the non-conformant shape is the subject
        )
        opened.append(store)
        await store.create_thought(_thought("t-1"))
        await store.create_thought(_thought("t-2"))

        record = await store.store_embedding("t-1", [0.5] * 3, model_name=_MODEL)

        assert record.dimension == 3
        assert await _embedding_count(store) == 1
        before = await _snapshot(store)
        with pytest.raises(EmbeddingModelMismatchError):
            await store.store_embedding("t-2", [0.5] * _SHORT, model_name=_MODEL)
        assert await _snapshot(store) == before

    async def test_auto_embed_with_a_provider_without_a_public_dimension_still_stores(
        self, tmp_path: Path, opened: list[SqliteEngravaCore]
    ) -> None:
        store = await _open(
            tmp_path,
            backend="numpy",
            provider=_NoPublicDimensionProvider(),  # type: ignore[arg-type]  # the non-conformant shape is the subject
            auto_embed=True,
        )
        opened.append(store)

        await store.create_thought(_thought("t-1"))

        assert await _embedding_count(store) == 1


# ---------------------------------------------------------------------------
# Auto-embed: a refused vector follows the provider-failure route
# ---------------------------------------------------------------------------


class TestAutoEmbedRoutesTheRefusal:
    """A vector the store refuses is reported like a provider failure."""

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_default_mode_warns_and_raises_the_width_error(
        self,
        tmp_path: Path,
        opened: list[SqliteEngravaCore],
        caplog: pytest.LogCaptureFixture,
        backend: str,
    ) -> None:
        store = await _open(
            tmp_path, backend=backend, provider=_Provider(width=_SHORT), auto_embed=True
        )
        opened.append(store)
        caplog.set_level(logging.WARNING, logger="engrava")

        with pytest.raises(VectorDimensionMismatchError):
            await store.create_thought(_thought("t-1"))

        # The thought stays committed, no embedding or identity was written.
        assert await store.get_thought("t-1") is not None
        assert await _embedding_count(store) == 0
        warnings = _auto_embed_warnings(caplog)
        assert len(warnings) == 1
        assert warnings[0].args == ("t-1", "VectorDimensionMismatchError")

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_strict_mode_wraps_the_width_error(
        self,
        tmp_path: Path,
        opened: list[SqliteEngravaCore],
        caplog: pytest.LogCaptureFixture,
        backend: str,
    ) -> None:
        store = await _open(
            tmp_path,
            backend=backend,
            provider=_Provider(width=_SHORT),
            auto_embed=True,
            require_embedding=True,
        )
        opened.append(store)
        caplog.set_level(logging.WARNING, logger="engrava")

        with pytest.raises(EmbeddingGenerationError) as excinfo:
            await store.create_thought(_thought("t-1"))

        assert await store.get_thought("t-1") is not None
        assert await _embedding_count(store) == 0
        assert isinstance(excinfo.value.__cause__, VectorDimensionMismatchError)
        assert len(_auto_embed_warnings(caplog)) == 1

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_a_full_width_provider_embeds_normally(
        self, tmp_path: Path, opened: list[SqliteEngravaCore], backend: str
    ) -> None:
        """Control: the same store with a well-behaved provider stores an embedding."""
        store = await _open(tmp_path, backend=backend, provider=_Provider(), auto_embed=True)
        opened.append(store)

        await store.create_thought(_thought("t-1"))

        assert await _embedding_count(store) == 1

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_an_update_that_re_embeds_to_the_wrong_width_keeps_the_old_vector(
        self,
        tmp_path: Path,
        opened: list[SqliteEngravaCore],
        caplog: pytest.LogCaptureFixture,
        backend: str,
    ) -> None:
        provider = _Provider()
        store = await _open(tmp_path, backend=backend, provider=provider, auto_embed=True)
        opened.append(store)
        await store.create_thought(_thought("t-1"))
        before = await _snapshot(store)
        provider.width = _SHORT
        caplog.set_level(logging.WARNING, logger="engrava")

        with pytest.raises(VectorDimensionMismatchError):
            await store.update_thought("t-1", content="new content")

        assert await _snapshot(store) == before
        updated = await store.get_thought("t-1")
        assert updated is not None
        assert updated.content == "new content"
        assert len(_auto_embed_warnings(caplog)) == 1

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_inside_a_callers_window_the_outcome_is_the_one_a_provider_failure_has(
        self,
        tmp_path: Path,
        opened: list[SqliteEngravaCore],
        backend: str,
    ) -> None:
        """Caught inside the caller's own window, the thought commits with the window."""
        store = await _open(
            tmp_path, backend=backend, provider=_Provider(width=_SHORT), auto_embed=True
        )
        opened.append(store)

        async with store.suspend_auto_commit():
            with pytest.raises(VectorDimensionMismatchError):
                await store.create_thought(_thought("t-1"))

        assert await store.get_thought("t-1") is not None
        assert await _embedding_count(store) == 0
        assert store._db.in_transaction is False


# ---------------------------------------------------------------------------
# Open time: a sqlite-vec dimension that differs from the provider's
# ---------------------------------------------------------------------------

_CONFIGURED = 384


def _file_is_untouched(path: Path) -> bool:
    """Return whether *path* holds no table and was never switched to WAL."""
    if not path.exists():
        return True
    connection = sqlite3.connect(path)
    try:
        tables = connection.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0]
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        connection.close()
    return tables == 0 and str(journal_mode).lower() != "wal"


def _write_yaml(tmp_path: Path, *, backend: str, dimension: int) -> tuple[Path, Path]:
    """Write a configuration naming a built-in provider; return (yaml path, database path)."""
    db_path = tmp_path / "configured.db"
    yaml_path = tmp_path / "engrava.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "database": {"path": str(db_path)},
                "extensions": {"vector": {"backend": backend, "dimension": dimension}},
                "embeddings": {"provider": "ollama"},
            }
        ),
        encoding="utf-8",
    )
    return yaml_path, db_path


def _resolve_to(monkeypatch: pytest.MonkeyPatch, provider: object) -> None:
    """Make the configuration's provider resolve to *provider*, a fake of chosen dimension."""
    monkeypatch.setattr("engrava.config.resolve_embedding_provider", lambda _config: provider)


def _config(db_path: Path, *, backend: str, dimension: int = _CONFIGURED) -> EngravaConfig:
    return EngravaConfig(
        database_path=db_path, vector_backend=backend, embedding_dimension=dimension
    )


class TestAMismatchedConfigurationFailsAtOpen:
    """A sqlite-vec dimension that disagrees with the provider fails before any write."""

    async def test_from_config_refuses_and_leaves_the_file_untouched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        yaml_path, db_path = _write_yaml(tmp_path, backend="sqlite-vec", dimension=_CONFIGURED)
        _resolve_to(monkeypatch, _Provider(dimension=_DECLARED))

        with pytest.raises(ConfigError) as excinfo:
            await SqliteEngravaCore.from_config(yaml_path)

        assert _file_is_untouched(db_path)
        message = str(excinfo.value)
        assert str(_CONFIGURED) in message
        assert str(_DECLARED) in message

    async def test_from_config_opens_on_the_numpy_backend(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The configured dimension is unused there, so a mismatch is not a fault."""
        yaml_path, _ = _write_yaml(tmp_path, backend="numpy", dimension=_CONFIGURED)
        _resolve_to(monkeypatch, _Provider(dimension=_DECLARED))

        async with await SqliteEngravaCore.from_config(yaml_path) as store:
            assert store._vector_backend is None
            assert store._declared_embedding_dimension() == _DECLARED

    @sqlite_vec_required
    async def test_from_config_opens_when_the_dimensions_agree(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        yaml_path, _ = _write_yaml(tmp_path, backend="sqlite-vec", dimension=_DECLARED)
        _resolve_to(monkeypatch, _Provider(dimension=_DECLARED))

        async with await SqliteEngravaCore.from_config(yaml_path) as store:
            assert store._vector_backend is not None
            assert store._declared_embedding_dimension() == _DECLARED

    @pytest.mark.parametrize("provider_dimension", [_DECLARED, 1536])
    async def test_open_store_refuses_and_leaves_the_file_untouched(
        self, tmp_path: Path, provider_dimension: int
    ) -> None:
        """A narrower and a wider provider than the configured 384 are both refused."""
        db_path = tmp_path / "opened.db"

        with pytest.raises(ConfigError) as excinfo:
            async with open_store(
                db_path,
                config=_config(db_path, backend="sqlite-vec"),
                embedding_provider=_Provider(dimension=provider_dimension),  # type: ignore[arg-type]  # a structural fake
            ):
                pytest.fail("the store must not open")

        assert _file_is_untouched(db_path)
        assert str(_CONFIGURED) in str(excinfo.value)
        assert str(provider_dimension) in str(excinfo.value)

    async def test_open_store_opens_on_the_numpy_backend(self, tmp_path: Path) -> None:
        db_path = tmp_path / "opened.db"

        async with open_store(
            db_path,
            config=_config(db_path, backend="numpy"),
            embedding_provider=_Provider(dimension=_DECLARED),  # type: ignore[arg-type]  # a structural fake
        ) as store:
            assert store._vector_backend is None

    async def test_a_manager_with_a_base_config_refuses_the_service_store(
        self, tmp_path: Path
    ) -> None:
        manager = EngravaManager(
            tmp_path / "services",
            base_config=_config(tmp_path / "unused.db", backend="sqlite-vec"),
            embedding_provider_factory=lambda _name: _Provider(dimension=_DECLARED),  # type: ignore[arg-type,return-value]  # a structural fake
        )
        try:
            with pytest.raises(ConfigError) as excinfo:
                await manager.get_store("alpha")

            assert _file_is_untouched(manager._service_db_path("alpha"))
            assert str(_CONFIGURED) in str(excinfo.value)
            assert str(_DECLARED) in str(excinfo.value)
        finally:
            await manager.close_all()

    async def test_a_manager_without_a_base_config_refuses_the_service_store(
        self, tmp_path: Path
    ) -> None:
        manager = EngravaManager(
            tmp_path / "services",
            vector_backend="sqlite-vec",
            embedding_dimension=_CONFIGURED,
            embedding_provider_factory=lambda _name: _Provider(dimension=_DECLARED),  # type: ignore[arg-type,return-value]  # a structural fake
        )
        try:
            with pytest.raises(ConfigError) as excinfo:
                await manager.get_store("alpha")

            assert _file_is_untouched(manager._service_db_path("alpha"))
            assert str(_CONFIGURED) in str(excinfo.value)
            assert str(_DECLARED) in str(excinfo.value)
        finally:
            await manager.close_all()

    async def test_a_manager_opens_a_service_whose_dimensions_agree(self, tmp_path: Path) -> None:
        manager = EngravaManager(
            tmp_path / "services",
            vector_backend="numpy",
            embedding_dimension=_CONFIGURED,
            embedding_provider_factory=lambda _name: _Provider(dimension=_DECLARED),  # type: ignore[arg-type,return-value]  # a structural fake
        )
        try:
            store = await manager.get_store("alpha")
            assert store._declared_embedding_dimension() == _DECLARED
        finally:
            await manager.close_all()

    @sqlite_vec_required
    async def test_a_provider_without_a_public_dimension_is_not_checked(
        self, tmp_path: Path
    ) -> None:
        """It declares nothing to compare, and a sqlite-vec store never asks it on a write."""

        class _PrivateDimension:
            model_name = _MODEL

            def __init__(self) -> None:
                self._dimension = _DECLARED

        db_path = tmp_path / "private.db"

        async with open_store(
            db_path,
            config=_config(db_path, backend="sqlite-vec", dimension=_DECLARED),
            embedding_provider=_PrivateDimension(),  # type: ignore[arg-type]  # the non-conformant shape is the subject
        ) as store:
            assert store._vector_backend is not None

    @sqlite_vec_required
    async def test_a_store_without_a_provider_is_not_checked(self, tmp_path: Path) -> None:
        db_path = tmp_path / "bare.db"

        async with open_store(db_path, config=_config(db_path, backend="sqlite-vec")) as store:
            assert store._vector_backend is not None

    async def test_a_read_only_open_ignores_the_mismatch(self, tmp_path: Path) -> None:
        """A read-only open uses the NumPy backend whatever is configured."""
        db_path = tmp_path / "existing.db"
        async with open_store(db_path):
            pass

        async with open_read_only(
            db_path,
            config=_config(db_path, backend="sqlite-vec"),
            embedding_provider=_Provider(dimension=_DECLARED),  # type: ignore[arg-type]  # a structural fake
        ) as view:
            assert view is not None


# ---------------------------------------------------------------------------
# Batch embedding: a provider that returns the wrong number of vectors
# ---------------------------------------------------------------------------


class TestAWrongSizedBatchIsAProviderContractFailure:
    """``bulk_store`` reports a short or long provider batch instead of crashing in ``zip()``."""

    @pytest.mark.parametrize(("delta", "returned"), [(-1, 2), (1, 4)])
    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_default_mode_raises_the_contract_error_and_rolls_the_batch_back(
        self,
        tmp_path: Path,
        opened: list[SqliteEngravaCore],
        caplog: pytest.LogCaptureFixture,
        *,
        backend: str,
        delta: int,
        returned: int,
    ) -> None:
        store = await _open(
            tmp_path,
            backend=backend,
            provider=_Provider(batch_delta=delta),
            auto_embed=True,
        )
        opened.append(store)
        caplog.set_level(logging.WARNING, logger="engrava")
        batch = [_thought(f"t-{i}") for i in range(3)]

        with pytest.raises(EmbeddingProviderContractError) as excinfo:
            await store.bulk_store(batch)

        # A standalone batch owns its transaction: nothing of it survives.
        assert await store.count_thoughts() == 0
        assert await _embedding_count(store) == 0
        assert (excinfo.value.expected_count, excinfo.value.returned_count) == (3, returned)
        assert excinfo.value.member == "embed_batch"
        assert excinfo.value.provider_class == "_Provider"
        message = str(excinfo.value)
        assert "3" in message
        assert str(returned) in message
        assert len(_auto_embed_warnings(caplog)) == 1

    @pytest.mark.parametrize("delta", [-1, 1])
    async def test_strict_mode_wraps_the_contract_error(
        self, tmp_path: Path, opened: list[SqliteEngravaCore], delta: int
    ) -> None:
        store = await _open(
            tmp_path,
            backend="numpy",
            provider=_Provider(batch_delta=delta),
            auto_embed=True,
            require_embedding=True,
        )
        opened.append(store)

        with pytest.raises(EmbeddingGenerationError) as excinfo:
            await store.bulk_store([_thought(f"t-{i}") for i in range(3)])

        assert isinstance(excinfo.value.__cause__, EmbeddingProviderContractError)
        assert await store.count_thoughts() == 0

    async def test_inside_a_callers_window_the_rows_follow_the_documented_boundary(
        self, tmp_path: Path, opened: list[SqliteEngravaCore]
    ) -> None:
        """Caught in the caller's own window, every inserted row commits, with no embedding."""
        store = await _open(
            tmp_path, backend="numpy", provider=_Provider(batch_delta=-1), auto_embed=True
        )
        opened.append(store)

        async with store.suspend_auto_commit():
            with pytest.raises(EmbeddingProviderContractError):
                await store.bulk_store([_thought(f"t-{i}") for i in range(3)])

        assert await store.count_thoughts() == 3
        assert await _embedding_count(store) == 0

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_a_batch_whose_vectors_are_the_wrong_width_is_reported_and_persists_nothing(
        self,
        tmp_path: Path,
        opened: list[SqliteEngravaCore],
        caplog: pytest.LogCaptureFixture,
        backend: str,
    ) -> None:
        """Three vectors for three texts, each one too narrow: the first refusal is reported."""
        store = await _open(
            tmp_path, backend=backend, provider=_Provider(width=_SHORT), auto_embed=True
        )
        opened.append(store)
        caplog.set_level(logging.WARNING, logger="engrava")

        with pytest.raises(VectorDimensionMismatchError) as excinfo:
            await store.bulk_store([_thought(f"t-{i}") for i in range(3)])

        assert await store.count_thoughts() == 0
        assert await _embedding_count(store) == 0
        assert (excinfo.value.expected, excinfo.value.actual) == (_DECLARED, _SHORT)
        warnings = _auto_embed_warnings(caplog)
        assert [record.args for record in warnings] == [("t-0", "VectorDimensionMismatchError")]

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_strict_mode_wraps_a_batch_vector_of_the_wrong_width(
        self,
        tmp_path: Path,
        opened: list[SqliteEngravaCore],
        caplog: pytest.LogCaptureFixture,
        backend: str,
    ) -> None:
        store = await _open(
            tmp_path,
            backend=backend,
            provider=_Provider(width=_SHORT),
            auto_embed=True,
            require_embedding=True,
        )
        opened.append(store)
        caplog.set_level(logging.WARNING, logger="engrava")

        with pytest.raises(EmbeddingGenerationError) as excinfo:
            await store.bulk_store([_thought(f"t-{i}") for i in range(3)])

        assert await store.count_thoughts() == 0
        assert await _embedding_count(store) == 0
        assert isinstance(excinfo.value.__cause__, VectorDimensionMismatchError)
        assert [record.args for record in _auto_embed_warnings(caplog)] == [
            ("t-0", "VectorDimensionMismatchError")
        ]

    @pytest.mark.parametrize("backend", _BACKENDS)
    async def test_a_batch_of_the_right_length_stores_every_embedding(
        self, tmp_path: Path, opened: list[SqliteEngravaCore], backend: str
    ) -> None:
        """Control: three vectors for three texts."""
        store = await _open(tmp_path, backend=backend, provider=_Provider(), auto_embed=True)
        opened.append(store)

        await store.bulk_store([_thought(f"t-{i}") for i in range(3)])

        assert await store.count_thoughts() == 3
        assert await _embedding_count(store) == 3

    async def test_a_role_aware_provider_names_its_document_batch_method(
        self, tmp_path: Path, opened: list[SqliteEngravaCore]
    ) -> None:
        store = await _open(
            tmp_path,
            backend="numpy",
            provider=_RoleAwareProvider(batch_delta=-1),
            auto_embed=True,
        )
        opened.append(store)

        with pytest.raises(EmbeddingProviderContractError) as excinfo:
            await store.bulk_store([_thought(f"t-{i}") for i in range(3)])

        assert excinfo.value.member == "embed_document_batch"
        assert (excinfo.value.expected_count, excinfo.value.returned_count) == (3, 2)

    @pytest.mark.parametrize("provider_type", [_Provider, _RoleAwareProvider])
    @pytest.mark.parametrize(("delta", "returned"), [(-1, 2), (1, 4)])
    async def test_the_batch_helper_checks_the_length_before_pairing_anything(
        self, provider_type: type[_Provider], delta: int, returned: int
    ) -> None:
        provider = provider_type(batch_delta=delta)

        with pytest.raises(EmbeddingProviderContractError) as excinfo:
            await _embed_documents_batch(provider, ["a", "b", "c"])

        assert (excinfo.value.expected_count, excinfo.value.returned_count) == (3, returned)

    async def test_the_batch_helper_returns_the_vectors_of_an_exact_batch(self) -> None:
        vectors = await _embed_documents_batch(_Provider(), ["a", "b", "c"])

        assert vectors == [[0.5] * _DECLARED] * 3

    def test_the_absent_member_form_of_the_error_is_unchanged(self) -> None:
        error = EmbeddingProviderContractError(provider_class="MyProvider", member="dimension")

        assert (error.expected_count, error.returned_count) == (None, None)
        assert "does not expose the required EmbeddingProviderProtocol member 'dimension'" in str(
            error
        )

    def test_the_query_form_of_the_dimension_error_is_unchanged(self) -> None:
        error = VectorDimensionMismatchError(expected=384, actual=383)

        assert error.thought_id is None
        assert str(error) == "query vector dimension mismatch: store expects 384, got 383"


# ---------------------------------------------------------------------------
# Providers that learn their dimension from their first embedding
# ---------------------------------------------------------------------------

_LAZY_KINDS = ["ollama", "openai-compatible", "huggingface"]
_UNKNOWN_MESSAGE = (
    "Dimension not yet known. Either set dimension in the constructor or call embed() first."
)


def _lazy_provider(kind: str, *, width: int = _DECLARED, dimension: int | None = None) -> object:
    """Build a real built-in provider, with only its HTTP layer replaced.

    ``dimension=None`` is the shape the YAML path always produces: the provider does not
    know its dimension until it has embedded something.
    """
    if kind == "ollama":
        from engrava.embeddings.ollama import OllamaProvider

        def ollama_handler(request: httpx.Request) -> httpx.Response:
            texts = json.loads(request.content)["input"]
            return httpx.Response(200, json={"embeddings": [[0.5] * width for _ in texts]})

        ollama = OllamaProvider(model_name="lazy-model", dimension=dimension)
        ollama._client = httpx.AsyncClient(
            transport=httpx.MockTransport(ollama_handler), base_url="http://localhost:11434"
        )
        return ollama
    if kind == "openai-compatible":
        from engrava.embeddings.openai_compatible import OpenAICompatibleProvider

        def openai_handler(request: httpx.Request) -> httpx.Response:
            texts = json.loads(request.content)["input"]
            data = [{"index": i, "embedding": [0.5] * width} for i, _ in enumerate(texts)]
            return httpx.Response(200, json={"data": data})

        compatible = OpenAICompatibleProvider(
            model_name="lazy-model", api_key="sk-test", dimension=dimension
        )
        compatible._client = httpx.AsyncClient(
            transport=httpx.MockTransport(openai_handler), base_url="https://api.test.com/v1"
        )
        return compatible
    from engrava.embeddings.huggingface import HuggingFaceProvider

    hosted = HuggingFaceProvider(model_name="lazy-model", api_key="hf-test", dimension=dimension)
    client = MagicMock()
    client.feature_extraction.return_value = [0.5] * width
    hosted._client = client
    return hosted


class TestAProviderThatLearnsItsDimensionLate:
    """A built-in provider built without a ``dimension`` declares none until it has embedded."""

    @pytest.mark.parametrize("kind", _LAZY_KINDS)
    def test_the_unknown_dimension_is_a_typed_runtime_error(self, kind: str) -> None:
        provider = _lazy_provider(kind)

        with pytest.raises(EmbeddingDimensionUnknownError) as excinfo:
            _ = provider.dimension  # type: ignore[attr-defined]  # a structural fake

        assert isinstance(excinfo.value, RuntimeError)
        assert isinstance(excinfo.value, EngravaError)
        assert str(excinfo.value) == _UNKNOWN_MESSAGE

    @sqlite_vec_required
    @pytest.mark.parametrize("kind", _LAZY_KINDS)
    async def test_open_store_with_sqlite_vec_succeeds(self, tmp_path: Path, kind: str) -> None:
        db_path = tmp_path / "lazy.db"
        provider = _lazy_provider(kind)

        async with open_store(
            db_path,
            config=_config(db_path, backend="sqlite-vec", dimension=_DECLARED),
            embedding_provider=provider,  # type: ignore[arg-type]  # a structural fake
        ) as store:
            assert store._vector_backend is not None
            assert store._declared_embedding_dimension() == _DECLARED

    @sqlite_vec_required
    @pytest.mark.parametrize("kind", _LAZY_KINDS)
    async def test_from_config_with_sqlite_vec_succeeds(self, tmp_path: Path, kind: str) -> None:
        """The provider is resolved from the YAML, exactly as a deployment does."""
        db_path = tmp_path / "configured.db"
        yaml_path = tmp_path / "engrava.yaml"
        yaml_path.write_text(
            yaml.safe_dump(
                {
                    "database": {"path": str(db_path)},
                    "extensions": {"vector": {"backend": "sqlite-vec", "dimension": _CONFIGURED}},
                    "embeddings": {"provider": kind, "api_key": "key"},
                }
            ),
            encoding="utf-8",
        )

        async with await SqliteEngravaCore.from_config(yaml_path) as store:
            assert store._vector_backend is not None
            assert store._declared_embedding_dimension() == _CONFIGURED

    @pytest.mark.parametrize("kind", _LAZY_KINDS)
    async def test_a_constructor_dimension_that_differs_is_still_refused_at_open(
        self, tmp_path: Path, kind: str
    ) -> None:
        db_path = tmp_path / "known.db"

        with pytest.raises(ConfigError) as excinfo:
            async with open_store(
                db_path,
                config=_config(db_path, backend="sqlite-vec"),
                embedding_provider=_lazy_provider(kind, dimension=_DECLARED),  # type: ignore[arg-type]  # a structural fake
            ):
                pytest.fail("the store must not open")

        assert _file_is_untouched(db_path)
        assert str(_CONFIGURED) in str(excinfo.value)
        assert str(_DECLARED) in str(excinfo.value)

    @sqlite_vec_required
    @pytest.mark.parametrize("kind", _LAZY_KINDS)
    async def test_a_wrong_width_learned_from_the_first_embedding_is_refused_at_the_write(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        kind: str,
    ) -> None:
        db_path = tmp_path / "learned.db"
        config = EngravaConfig(
            database_path=db_path,
            vector_backend="sqlite-vec",
            embedding_dimension=_DECLARED,
            embeddings=EmbeddingConfig(auto_embed=True),
        )
        caplog.set_level(logging.WARNING, logger="engrava")

        async with open_store(
            db_path,
            config=config,
            embedding_provider=_lazy_provider(kind, width=_SHORT),  # type: ignore[arg-type]  # a structural fake
        ) as store:
            with pytest.raises(VectorDimensionMismatchError) as excinfo:
                await store.create_thought(_thought("t-1"))

            assert (excinfo.value.expected, excinfo.value.actual) == (_DECLARED, _SHORT)
            assert await store.get_thought("t-1") is not None
            assert await _embedding_count(store) == 0
            assert len(_auto_embed_warnings(caplog)) == 1

    @sqlite_vec_required
    @pytest.mark.parametrize("kind", _LAZY_KINDS)
    async def test_a_right_width_learned_from_the_first_embedding_is_stored(
        self, tmp_path: Path, kind: str
    ) -> None:
        """Control: the same open with a provider whose first embedding is 8 wide."""
        db_path = tmp_path / "learned-ok.db"
        config = EngravaConfig(
            database_path=db_path,
            vector_backend="sqlite-vec",
            embedding_dimension=_DECLARED,
            embeddings=EmbeddingConfig(auto_embed=True),
        )

        async with open_store(
            db_path,
            config=config,
            embedding_provider=_lazy_provider(kind, width=_DECLARED),  # type: ignore[arg-type]  # a structural fake
        ) as store:
            await store.create_thought(_thought("t-1"))

            assert await _embedding_count(store) == 1

    @pytest.mark.parametrize("kind", _LAZY_KINDS)
    async def test_on_numpy_a_fresh_provider_declares_nothing_so_the_identity_lock_decides(
        self, tmp_path: Path, opened: list[SqliteEngravaCore], kind: str
    ) -> None:
        store = await _open(
            tmp_path,
            backend="numpy",
            provider=_lazy_provider(kind),  # type: ignore[arg-type]  # a structural fake
        )
        opened.append(store)
        await store.create_thought(_thought("t-1"))
        await store.create_thought(_thought("t-2"))

        record = await store.store_embedding("t-1", [0.5] * 3, model_name=_MODEL)

        assert record.dimension == 3
        before = await _snapshot(store)
        with pytest.raises(EmbeddingModelMismatchError):
            await store.store_embedding("t-2", [0.5] * 4, model_name=_MODEL)
        assert await _snapshot(store) == before

    @pytest.mark.parametrize("kind", _LAZY_KINDS)
    async def test_search_still_raises_while_the_dimension_is_unknown(
        self, tmp_path: Path, opened: list[SqliteEngravaCore], kind: str
    ) -> None:
        store = await _open(
            tmp_path,
            backend="numpy",
            provider=_lazy_provider(kind),  # type: ignore[arg-type]  # a structural fake
        )
        opened.append(store)

        with pytest.raises(EmbeddingDimensionUnknownError):
            await store.search_similar([0.5] * 3)

        with pytest.raises(RuntimeError, match="Dimension not yet known"):
            await store.search_similar([0.5] * 3)

    @pytest.mark.parametrize("failure", [RuntimeError, ValueError, KeyError])
    async def test_any_other_failure_reading_the_dimension_propagates(
        self,
        tmp_path: Path,
        opened: list[SqliteEngravaCore],
        failure: type[Exception],
    ) -> None:
        """Only the typed signal means "not declared yet"; nothing else is swallowed."""

        class _Broken:
            model_name = _MODEL

            @property
            def dimension(self) -> int:
                msg = "boom"
                raise failure(msg)

            async def embed(self, text: str) -> list[float]:
                return [0.5] * 3

            async def embed_batch(self, texts: list[str]) -> list[list[float]]:
                return [[0.5] * 3 for _ in texts]

        db_path = tmp_path / "broken.db"
        with pytest.raises(failure, match="boom"):
            async with open_store(
                db_path,
                config=_config(db_path, backend="sqlite-vec"),
                embedding_provider=_Broken(),  # type: ignore[arg-type]  # a structural fake
            ):
                pytest.fail("the store must not open")

        store = await _open(
            tmp_path,
            backend="numpy",
            provider=_Broken(),  # type: ignore[arg-type]  # a structural fake
        )
        opened.append(store)
        await store.create_thought(_thought("t-1"))
        with pytest.raises(failure, match="boom"):
            await store.store_embedding("t-1", [0.5] * 3, model_name=_MODEL)
        assert await _embedding_count(store) == 0


class _ContractErrorInsideDimension:
    """A provider whose own ``dimension`` property raises the contract error.

    It has the member, so this is a failure inside the provider (an inner dependency, say)
    and not the core's report that the member is missing.
    """

    model_name = _MODEL

    @property
    def dimension(self) -> int:
        raise EmbeddingProviderContractError(provider_class="InnerProvider", member="dimension")

    async def embed(self, text: str) -> list[float]:
        return [0.5] * 3

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.5] * 3 for _ in texts]


class TestAContractErrorRaisedInsideDimensionPropagates:
    """Only an absent ``dimension`` member means "declares none"; a failure inside it is not."""

    @sqlite_vec_required
    async def test_open_store_propagates_it_and_leaves_the_file_untouched(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "inner.db"

        with pytest.raises(EmbeddingProviderContractError) as excinfo:
            async with open_store(
                db_path,
                config=_config(db_path, backend="sqlite-vec", dimension=_DECLARED),
                embedding_provider=_ContractErrorInsideDimension(),  # type: ignore[arg-type]  # a structural fake
            ):
                pytest.fail("the store must not open")

        assert _file_is_untouched(db_path)
        assert excinfo.value.provider_class == "InnerProvider"

    async def test_store_embedding_propagates_it_and_writes_nothing(
        self, tmp_path: Path, opened: list[SqliteEngravaCore]
    ) -> None:
        store = await _open(
            tmp_path,
            backend="numpy",
            provider=_ContractErrorInsideDimension(),  # type: ignore[arg-type]  # a structural fake
        )
        opened.append(store)
        await store.create_thought(_thought("t-1"))
        before = await _snapshot(store)

        with pytest.raises(EmbeddingProviderContractError) as excinfo:
            await store.store_embedding("t-1", [0.5] * 3, model_name=_MODEL)

        assert await _snapshot(store) == before
        assert excinfo.value.provider_class == "InnerProvider"

    async def test_a_provider_with_no_dimension_member_is_still_skipped(
        self, tmp_path: Path, opened: list[SqliteEngravaCore]
    ) -> None:
        """Control: the missing member is the case the skip is for."""
        store = await _open(
            tmp_path,
            backend="numpy",
            provider=_NoPublicDimensionProvider(),  # type: ignore[arg-type]  # the non-conformant shape is the subject
        )
        opened.append(store)
        await store.create_thought(_thought("t-1"))

        record = await store.store_embedding("t-1", [0.5] * 3, model_name=_MODEL)

        assert record.dimension == 3
