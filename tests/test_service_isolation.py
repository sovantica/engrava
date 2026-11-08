"""Tests for service isolation and export/import.

Covers:
- ServicesConfig / ServiceConfig value objects
- _parse_services YAML parser
- EngravaManager (multi-service isolation, lazy init, close_all)
- Export/import JSONL with --re-embed, --skip-embeddings, --service
- Backward compatibility with single-service mode
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava import (
    ConfigError,
    DreamingConfig,
    EdgeRecord,
    EdgeType,
    EmbeddingConfig,
    EmbeddingGenerationError,
    EngravaConfig,
    HygienePolicyConfig,
    JournalConfig,
    JournalIntegrityError,
    LifecycleStatus,
    MetricsConfig,
    Priority,
    SearchConfig,
    ServiceConfig,
    ServicesConfig,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    TTLConfig,
)
from engrava.cli.main import cli
from engrava.config import (
    _parse_services,
    _validate_service_name,
    load_config,
)
from engrava.domain.protocols.derived_records import DeriveGates
from engrava.domain.protocols.hooks import DefaultEngravaHooks
from engrava.infrastructure import service_manager as service_manager_module
from engrava.infrastructure.service_manager import EngravaManager
from engrava.infrastructure.sqlite.contention import ContentionBudget
from engrava.infrastructure.sqlite.engrava_core import (
    CORE_SCHEMA_HEAD_VERSION,
    _close_quietly,
    _run_cleanup_step_quietly,
)
from tests._aiosqlite_worker import stop_worker, wait_for_worker_exit, worker_is_alive
from tests._async_support import gather_structured


def _entry_names(directory: Path) -> list[str]:
    """Sorted names directly under *directory* (kept out of the async test body)."""
    return sorted(entry.name for entry in directory.iterdir())


class _LyingName(str):
    """A service name whose text and whose rendering disagree.

    Every character-level check — the name pattern above all — reads the real
    text ``"prod"`` and passes. ``__format__`` then answers with a relative path
    that climbs out of the data directory, so any ``f"{name}.db"`` built from
    this object addresses a file the store was never given.
    """

    __slots__ = ()

    def __format__(self, format_spec: str) -> str:
        del format_spec
        return "../escaped"


class _LyingCacheKey(str):
    """A service name that refuses to equal itself.

    ``__eq__`` and ``__hash__`` decide which entry of the store cache a name
    resolves to. A name that answers them for itself resolves to no entry, so
    the same service opens twice over one database file.
    """

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        del other
        return False

    def __ne__(self, other: object) -> bool:
        del other
        return True

    def __hash__(self) -> int:
        return 0


class _HostileRepr:
    """A rejected value whose ``repr`` raises."""

    def __repr__(self) -> str:
        msg = "repr ran caller-controlled code"
        raise RuntimeError(msg)


class _HostileNameMeta(type):
    """Metaclass whose ``__name__`` raises, like a hostile third-party type."""

    @property
    def __name__(cls) -> str:
        msg = "type name lookup ran caller-controlled code"
        raise RuntimeError(msg)


class _HostileTypeName(metaclass=_HostileNameMeta):
    """A rejected value whose *type name* raises.

    ``repr`` is deliberately well-behaved: naming the type is the other half of
    the "describe what you rejected" reflex, and it is a caller-controlled
    lookup just as much as ``repr`` is.
    """

    def __repr__(self) -> str:
        return "<a value whose type name raises>"


class _RestoreEmbeddingProvider:
    """Deterministic provider used by CLI restore configuration tests."""

    dimension = 3

    def __init__(
        self,
        model_name: str,
        *,
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix

    async def embed(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0, 0.0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return await self.embed(self.query_prefix + text)

    async def embed_document(self, text: str) -> list[float]:
        return await self.embed(self.document_prefix + text)

    async def embed_query_batch(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_batch([self.query_prefix + text for text in texts])

    async def embed_document_batch(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_batch([self.document_prefix + text for text in texts])


# ------------------------------------------------------------------
# Value objects: ServiceConfig, ServicesConfig
# ------------------------------------------------------------------


class TestServiceConfig:
    def test_defaults(self) -> None:
        cfg = ServiceConfig()
        assert cfg.embeddings is None

    def test_with_embeddings(self) -> None:
        emb = EmbeddingConfig(provider="ollama", model="nomic-embed-text")
        cfg = ServiceConfig(embeddings=emb)
        assert cfg.embeddings is not None
        assert cfg.embeddings.provider == "ollama"

    def test_frozen(self) -> None:
        cfg = ServiceConfig()
        with pytest.raises(AttributeError):
            cfg.embeddings = None  # type: ignore[misc]


class TestServicesConfig:
    def test_defaults(self) -> None:
        cfg = ServicesConfig(data_dir=Path("./data"))
        assert cfg.default_service == "main"
        assert cfg.configs == {}

    def test_with_configs(self) -> None:
        cfg = ServicesConfig(
            data_dir=Path("./data"),
            default_service="alpha",
            configs={"alpha": ServiceConfig()},
        )
        assert cfg.default_service == "alpha"
        assert "alpha" in cfg.configs

    def test_frozen(self) -> None:
        cfg = ServicesConfig(data_dir=Path("./data"))
        with pytest.raises(AttributeError):
            cfg.data_dir = Path("./other")  # type: ignore[misc]


# ------------------------------------------------------------------
# Service name validation
# ------------------------------------------------------------------


class TestServiceNameValidation:
    def test_valid_names(self) -> None:
        for name in ("main", "alpha", "home-assistant", "coding_helper", "a1b2"):
            assert _validate_service_name(name) == name

    def test_returns_an_exact_str_for_a_subclass(self) -> None:
        """The name handed back is one the module owns, not the caller's object.

        A ``str`` subclass passes the pattern check (the pattern reads the real
        text) and then answers ``__format__`` however it likes. The validator
        exists to hand callers a value with no such freedom.
        """
        validated = _validate_service_name(_LyingName("prod"))
        assert type(validated) is str
        assert validated == "prod"
        assert f"{validated}.db" == "prod.db"

    def test_rejects_a_non_string_with_a_config_error(self) -> None:
        """A non-string is a domain rejection, not a leaked ``TypeError``."""
        with pytest.raises(ConfigError, match="must be a string"):
            _validate_service_name(object())

    def test_rejection_message_never_calls_the_caller_repr(self) -> None:
        """Building the refusal must not call back into caller-controlled code.

        ``repr`` is a lookup on something the caller supplies and can raise from
        inside the rejection path, turning a clean refusal into an unrelated
        error. (The adversaries here are built in the test body rather than
        parametrised so that a failure stays reportable — an object that fights
        ``repr`` also fights the test runner printing it.)
        """
        with pytest.raises(ConfigError, match="must be a string"):
            _validate_service_name(_HostileRepr())

    def test_rejection_message_never_reads_the_caller_type_name(self) -> None:
        """The other half of the same reflex: naming the rejected value's type."""
        with pytest.raises(ConfigError, match="must be a string"):
            _validate_service_name(_HostileTypeName())

    def test_invalid_uppercase(self) -> None:
        with pytest.raises(ConfigError, match="Invalid service name"):
            _validate_service_name("MyService")

    def test_invalid_start_digit(self) -> None:
        with pytest.raises(ConfigError, match="Invalid service name"):
            _validate_service_name("1service")

    def test_invalid_spaces(self) -> None:
        with pytest.raises(ConfigError, match="Invalid service name"):
            _validate_service_name("my service")

    def test_invalid_empty(self) -> None:
        with pytest.raises(ConfigError, match="Invalid service name"):
            _validate_service_name("")

    def test_invalid_too_long(self) -> None:
        with pytest.raises(ConfigError, match="Invalid service name"):
            _validate_service_name("a" * 64)

    def test_max_length_ok(self) -> None:
        _validate_service_name("a" * 63)  # should not raise


# ------------------------------------------------------------------
# _parse_services YAML parser
# ------------------------------------------------------------------


class TestParseServices:
    def test_none_returns_none(self) -> None:
        assert _parse_services(None) is None

    def test_minimal(self) -> None:
        raw = {"data_dir": "./data/engrava"}
        cfg = _parse_services(raw)
        assert cfg is not None
        assert cfg.data_dir == Path("./data/engrava")
        assert cfg.default_service == "main"
        assert cfg.configs == {}

    def test_full(self) -> None:
        raw = {
            "data_dir": "./data/engrava",
            "default_service": "alpha",
            "configs": {
                "alpha": {
                    "embeddings": {
                        "provider": "sentence-transformer",
                        "model": "all-MiniLM-L12-v2",
                    },
                },
                "helper": None,
            },
        }
        cfg = _parse_services(raw)
        assert cfg is not None
        assert cfg.default_service == "alpha"
        assert "alpha" in cfg.configs
        assert cfg.configs["alpha"].embeddings is not None
        assert cfg.configs["alpha"].embeddings.provider == "sentence-transformer"
        assert "helper" in cfg.configs
        assert cfg.configs["helper"].embeddings is None

    def test_missing_data_dir(self) -> None:
        with pytest.raises(ConfigError, match="data_dir"):
            _parse_services({"default_service": "main"})

    def test_invalid_type(self) -> None:
        with pytest.raises(ConfigError, match="must be a mapping"):
            _parse_services("invalid")

    def test_invalid_service_name_in_configs(self) -> None:
        with pytest.raises(ConfigError, match="Invalid service name"):
            _parse_services(
                {
                    "data_dir": "./data",
                    "configs": {"INVALID": {}},
                }
            )

    def test_invalid_default_service(self) -> None:
        with pytest.raises(ConfigError, match="Invalid service name"):
            _parse_services(
                {
                    "data_dir": "./data",
                    "default_service": "WRONG",
                }
            )


class TestLoadConfigWithServices:
    def test_single_service_mode(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            "database:\n  path: ./test.db\n",
            encoding="utf-8",
        )
        config = load_config(cfg_file)
        assert config.services is None

    def test_multi_service_mode(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            "database:\n  path: ./test.db\n"
            "services:\n"
            "  data_dir: ./data/engrava\n"
            "  default_service: alpha\n"
            "  configs:\n"
            "    alpha:\n"
            "      embeddings:\n"
            "        provider: ollama\n"
            "        model: nomic-embed-text\n",
            encoding="utf-8",
        )
        config = load_config(cfg_file)
        assert config.services is not None
        assert config.services.default_service == "alpha"
        assert "alpha" in config.services.configs


# ------------------------------------------------------------------
# EngravaManager
# ------------------------------------------------------------------


class TestEngravaManager:
    async def test_get_store_creates_db(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            store = await mgr.get_store("alpha")
            assert store is not None
            db_file = data_dir / "alpha.db"
            assert db_file.exists()

    async def test_get_store_caches(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            store1 = await mgr.get_store("alpha")
            store2 = await mgr.get_store("alpha")
            assert store1 is store2

    async def test_multiple_services_isolated(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            store_a = await mgr.get_store("svc-a")
            store_b = await mgr.get_store("svc-b")

            thought = ThoughtRecord(
                thought_id="t-001",
                essence="Alpha thought",
                content="Belongs to svc-a only",
                thought_type=ThoughtType.OBSERVATION,
                source="test",
                lifecycle_status=LifecycleStatus.ACTIVE,
                priority=Priority.P2,
                created_cycle=1,
                updated_cycle=1,
            )
            await store_a.create_thought(thought)

            # svc-b should not see svc-a's thought.
            result = await store_b.get_thought("t-001")
            assert result is None

    async def test_list_services(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            assert await mgr.list_services() == []
            await mgr.get_store("beta")
            await mgr.get_store("alpha")
            services = await mgr.list_services()
            assert services == ["alpha", "beta"]

    async def test_delete_service(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            await mgr.get_store("doomed")
            assert (data_dir / "doomed.db").exists()
            await mgr.delete_service("doomed")
            assert not (data_dir / "doomed.db").exists()
            assert await mgr.list_services() == []

    async def test_delete_nonexistent_raises(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        data_dir.mkdir()
        async with EngravaManager(data_dir=data_dir) as mgr:
            with pytest.raises(FileNotFoundError):
                await mgr.delete_service("ghost")

    async def test_a_file_prefixed_data_dir_is_a_directory_never_a_uri(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The bare-path create connects by an absolute name, never by a ``file:`` URI."""
        monkeypatch.chdir(tmp_path)
        async with EngravaManager(data_dir=Path("file:services")) as mgr:
            await mgr.get_store("alpha")
        assert (tmp_path / "file:services" / "alpha.db").is_file()
        assert not (tmp_path / "services").exists()

    async def test_peeking_a_file_prefixed_data_dir_reads_that_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The peek connects by an absolute name: a same-named database elsewhere is not read."""
        monkeypatch.chdir(tmp_path)
        for directory, version in (("file:services", 5), ("services", 9)):
            (tmp_path / directory).mkdir()
            conn = sqlite3.connect(tmp_path / directory / "alpha.db")
            try:
                conn.execute(f"PRAGMA user_version = {version}")
                conn.commit()
            finally:
                conn.close()

        async with EngravaManager(data_dir=Path("file:services")) as mgr:
            assert await mgr.peek_schema_version("alpha") == 5

    async def test_close_all(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        mgr = EngravaManager(data_dir=data_dir)
        await mgr.get_store("one")
        await mgr.get_store("two")
        await mgr.close_all()
        # Stores cleared after close_all.
        assert len(mgr._stores) == 0

    async def test_context_manager(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            await mgr.get_store("ctx-svc")
        # After __aexit__, stores should be cleared.
        assert len(mgr._stores) == 0

    async def test_invalid_service_name(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            with pytest.raises(ConfigError, match="Invalid service name"):
                await mgr.get_store("INVALID")

    async def test_per_service_schema_independent(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            store_a = await mgr.get_store("svc-a")
            store_b = await mgr.get_store("svc-b")

            # Both have independent schema versions.
            cursor_a = await store_a._db.execute("PRAGMA user_version")
            row_a = await cursor_a.fetchone()
            cursor_b = await store_b._db.execute("PRAGMA user_version")
            row_b = await cursor_b.fetchone()
            assert row_a[0] == row_b[0] == 22

    async def test_per_service_fts_independent(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            store_a = await mgr.get_store("svc-a")
            store_b = await mgr.get_store("svc-b")

            # Insert into svc-a's FTS.
            thought = ThoughtRecord(
                thought_id="t-fts",
                essence="FTS isolation test",
                content="Unique content for FTS",
                thought_type=ThoughtType.OBSERVATION,
                source="test",
                lifecycle_status=LifecycleStatus.ACTIVE,
                priority=Priority.P2,
                created_cycle=1,
                updated_cycle=1,
            )
            await store_a.create_thought(thought)

            # svc-b FTS should be empty.
            cursor = await store_b._db.execute(
                "SELECT COUNT(*) FROM thought_fts WHERE thought_fts MATCH 'isolation'"
            )
            row = await cursor.fetchone()
            assert row[0] == 0

    async def test_per_service_embedding_isolated(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            store_a = await mgr.get_store("svc-a")
            store_b = await mgr.get_store("svc-b")

            thought = ThoughtRecord(
                thought_id="t-emb",
                essence="Embedding isolation",
                content="Test content",
                thought_type=ThoughtType.OBSERVATION,
                source="test",
                lifecycle_status=LifecycleStatus.ACTIVE,
                priority=Priority.P2,
                created_cycle=1,
                updated_cycle=1,
            )
            await store_a.create_thought(thought)
            await store_a.store_embedding("t-emb", [1.0] * 16)

            # svc-b embedding table should be empty.
            cursor = await store_b._db.execute("SELECT COUNT(*) FROM embedding")
            row = await cursor.fetchone()
            assert row[0] == 0

    async def test_from_config(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        svc_cfg = ServicesConfig(
            data_dir=data_dir,
            default_service="main",
        )
        mgr = await EngravaManager.from_config(svc_cfg)
        try:
            store = await mgr.get_store("main")
            assert store is not None
        finally:
            await mgr.close_all()

    async def test_per_service_embedding_config(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        svc_cfg = ServicesConfig(
            data_dir=data_dir,
            configs={
                "custom": ServiceConfig(
                    embeddings=EmbeddingConfig(provider=None),
                ),
            },
        )
        mgr = EngravaManager(
            data_dir=data_dir,
            default_embeddings=EmbeddingConfig(provider=None),
            services_config=svc_cfg,
        )
        try:
            store = await mgr.get_store("custom")
            assert store is not None
        finally:
            await mgr.close_all()

    async def test_cancellation_during_init_closes_the_connection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancelling ``get_store`` mid-init must not leak the aiosqlite worker.

        ``_create_store``'s cleanup handler catches ``BaseException``, so it
        also runs for ``asyncio.CancelledError`` (which derives from
        ``BaseException``, not ``Exception``) arriving while an ``await``
        inside the guarded block is suspended -- ``ensure_schema()`` here,
        driven by an ``asyncio.Event`` so the cancellation lands
        deterministically while the connection is still open. The handler
        must close the connection: aiosqlite's connection worker thread is
        not a daemon, so a stranded one blocks interpreter shutdown. This
        asserts the actual invariant -- no surviving worker thread -- rather
        than a proxy for it.
        """
        data_dir = tmp_path / "services"

        opened: list[aiosqlite.Connection] = []
        real_connect = service_manager_module.aiosqlite.connect

        async def _spy_connect(*args: object, **kwargs: object) -> aiosqlite.Connection:
            conn = await real_connect(*args, **kwargs)
            opened.append(conn)
            return conn

        monkeypatch.setattr(service_manager_module.aiosqlite, "connect", _spy_connect)

        started = asyncio.Event()

        async def _stalls_forever(self: SqliteEngravaCore, *args: object, **kwargs: object) -> None:
            started.set()
            await asyncio.sleep(10)  # cancelled long before this would return

        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _stalls_forever)

        mgr = EngravaManager(data_dir=data_dir)
        task = asyncio.create_task(mgr.get_store("cancel-me"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert opened, "the connect() spy never observed a connection being opened"
        conn = opened[0]

        try:
            # close() awaits the worker's own stop future, so by the time it
            # returns the thread should already be done; poll briefly for
            # the rare case where the OS thread's actual exit lags a hair
            # behind. A plain ``threading.Thread`` has no awaitable "done"
            # signal to bridge into asyncio, so a short busy-wait is the
            # correct tool here, not an ``asyncio.Event``.
            deadline = time.monotonic() + 2.0
            while worker_is_alive(conn) and time.monotonic() < deadline:  # noqa: ASYNC110
                await asyncio.sleep(0.01)

            assert not worker_is_alive(conn), (
                "aiosqlite's non-daemon connection worker thread survived the "
                "cancellation -- it will block interpreter shutdown exactly "
                "like the corrupt-file hang this fix addresses"
            )
        finally:
            # However the assertion above turns out, never leave a leaked
            # worker thread running past this test. It is not a daemon, so
            # if it survived, it would otherwise block interpreter shutdown,
            # turning "this one test fails" into "the process hangs at exit".
            await stop_worker(conn)

    async def test_close_all_continues_past_a_cancelled_store_and_reraises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cancellation while closing one store must not abandon the rest.

        ``store.close()`` re-raises a ``CancelledError`` from an in-flight
        cancellation (see its own docstring). A loop that exited early on
        that cancellation would leave every store *after* it open. This
        creates two stores, makes the first one's close perform its real
        close and then raise
        ``CancelledError``, and asserts BOTH workers are gone -- not just the
        one that raised -- and that the cancellation still reaches the caller
        rather than being silently absorbed.
        """
        data_dir = tmp_path / "services"
        mgr = EngravaManager(data_dir=data_dir)
        store_a = await mgr.get_store("svc-a")
        store_b = await mgr.get_store("svc-b")

        conn_a = store_a._db
        conn_b = store_b._db

        real_close_a = store_a.close

        async def _close_a_then_cancel() -> None:
            await real_close_a()
            raise asyncio.CancelledError

        monkeypatch.setattr(store_a, "close", _close_a_then_cancel)

        try:
            with pytest.raises(asyncio.CancelledError):
                await mgr.close_all()

            assert await wait_for_worker_exit(conn_a), "store A's own worker survived its own close"
            assert await wait_for_worker_exit(conn_b), (
                "store B's worker survived -- close_all() abandoned it after "
                "store A's close raised a cancellation"
            )
        finally:
            for conn in (conn_a, conn_b):
                await stop_worker(conn)

    async def test_create_store_failure_survives_a_failing_cleanup_close(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A close failure during cleanup must not replace the original error.

        ``_create_store``'s cleanup handler closes the connection through
        ``_close_quietly``, which logs a close failure instead of letting
        it propagate in place of the original error -- here, a deliberate
        ``ensure_schema()`` failure, but in production a ``ConfigError``
        or a cancellation. This makes both fail at once and asserts the
        caller still sees the original.

        The original error escaping is necessary but not sufficient: a
        regression that stops attempting the cleanup close entirely would
        also make the original error the only thing that propagates, so
        this also asserts the close was actually attempted and that no
        worker thread survives -- the same invariant
        ``test_cancellation_during_init_closes_the_connection`` checks,
        here for an ordinary (non-cancellation) close failure instead.
        """
        data_dir = tmp_path / "services"

        opened: list[aiosqlite.Connection] = []
        close_calls = {"n": 0}
        real_connect = service_manager_module.aiosqlite.connect

        async def _spy_connect(*args: object, **kwargs: object) -> aiosqlite.Connection:
            conn = await real_connect(*args, **kwargs)
            opened.append(conn)
            real_close = conn.close

            async def _close_blows_up() -> None:
                # Still performs the real close -- only its own failure
                # report afterward is what this test is about.
                close_calls["n"] += 1
                await real_close()
                msg = "close blew up during cleanup"
                raise RuntimeError(msg)

            conn.close = _close_blows_up
            return conn

        monkeypatch.setattr(service_manager_module.aiosqlite, "connect", _spy_connect)

        async def _boom(self: SqliteEngravaCore, *args: object, **kwargs: object) -> None:
            msg = "original ensure_schema failure"
            raise ValueError(msg)

        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _boom)

        mgr = EngravaManager(data_dir=data_dir)
        try:
            with pytest.raises(ValueError, match="original ensure_schema failure"):
                await mgr.get_store("doomed")

            assert close_calls["n"] == 1, (
                "the cleanup close was never attempted -- a regression that "
                "drops the close call entirely would also let the original "
                "ValueError escape untouched, so that alone is not enough"
            )
            assert opened, "the connect() spy never observed a connection being opened"
            conn = opened[0]

            deadline = time.monotonic() + 2.0
            while worker_is_alive(conn) and time.monotonic() < deadline:  # noqa: ASYNC110
                await asyncio.sleep(0.01)

            assert not worker_is_alive(conn), (
                "the connection's non-daemon worker thread survived a "
                "failing cleanup close -- a leaked-worker regression here "
                "would otherwise be left to interpreter shutdown instead "
                "of failing this test cleanly"
            )
        finally:
            for conn in opened:
                await stop_worker(conn)

    async def test_create_store_failure_survives_a_close_that_never_releases_anything(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cleanup close that fails before releasing anything must not win either.

        The spy in ``test_create_store_failure_survives_a_failing_cleanup_close``
        above performs the real close and only then raises, so the connection is
        already released when the failure is reported. This spy raises first and
        never touches the real close: the original error still propagates, and
        the connection and its non-daemon worker are still alive afterwards. A
        failed cleanup close is reported, not papered over by a forced release.
        """
        opened: list[aiosqlite.Connection] = []
        real_connect = service_manager_module.aiosqlite.connect

        async def _spy_connect(*args: object, **kwargs: object) -> aiosqlite.Connection:
            conn = await real_connect(*args, **kwargs)
            opened.append(conn)

            async def _close_raises_before_releasing_anything() -> None:
                msg = "close blew up before releasing anything"
                raise RuntimeError(msg)

            conn.close = _close_raises_before_releasing_anything
            return conn

        monkeypatch.setattr(service_manager_module.aiosqlite, "connect", _spy_connect)

        async def _boom(self: SqliteEngravaCore, *args: object, **kwargs: object) -> None:
            msg = "original ensure_schema failure"
            raise ValueError(msg)

        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _boom)

        mgr = EngravaManager(data_dir=tmp_path / "services")
        try:
            with pytest.raises(ValueError, match="original ensure_schema failure"):
                await mgr.get_store("doomed")

            assert opened, "the connect() spy never observed a connection being opened"
            for conn in opened:
                assert conn._connection is not None, (
                    "the connection was released although the close spy never "
                    "touched the real close -- a failed close was papered over"
                )
                assert worker_is_alive(conn), (
                    "the worker thread stopped although the close spy raised "
                    "before releasing anything"
                )
        finally:
            # The spy never lets the real close run, so the worker would
            # otherwise outlive the test and block interpreter shutdown.
            for conn in opened:
                await stop_worker(conn)

    async def test_peek_schema_version_failure_survives_a_failing_cleanup_close(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A close failure while peeking must not replace the read failure that caused it.

        On the failure path ``peek_schema_version`` closes its connection
        through ``_close_quietly``, so if the ``PRAGMA`` read failed and the
        close also fails, the close failure is logged and the read's
        exception is the one that propagates. Mirrors
        ``test_create_store_failure_survives_a_failing_cleanup_close`` above.
        """
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            await mgr.get_store("peeked")  # creates the db file on disk

        close_calls = {"n": 0}
        real_connect = service_manager_module.aiosqlite.connect

        async def _spy_connect(*args: object, **kwargs: object) -> aiosqlite.Connection:
            conn = await real_connect(*args, **kwargs)
            real_close = conn.close

            async def _close_blows_up() -> None:
                # Still performs the real close -- only its own failure
                # report afterward is what this test is about.
                close_calls["n"] += 1
                await real_close()
                msg = "close blew up during cleanup"
                raise RuntimeError(msg)

            conn.close = _close_blows_up

            async def _execute_blows_up(*args: object, **kwargs: object) -> None:
                msg = "original pragma-read failure"
                raise ValueError(msg)

            conn.execute = _execute_blows_up
            return conn

        monkeypatch.setattr(service_manager_module.aiosqlite, "connect", _spy_connect)

        mgr2 = EngravaManager(data_dir=data_dir)
        with pytest.raises(ValueError, match="original pragma-read failure"):
            await mgr2.peek_schema_version("peeked")

        assert close_calls["n"] == 1, (
            "the cleanup close was never attempted -- a regression that "
            "drops the close call entirely would also let the original "
            "ValueError escape untouched, so that alone is not enough"
        )

    async def test_peek_schema_version_failure_survives_a_close_that_never_releases_anything(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cleanup close that fails before releasing anything must not win either.

        Mirrors ``test_create_store_failure_survives_a_close_that_never_releases_anything``
        for ``peek_schema_version``: the read failure propagates and the
        connection and its worker are still alive, because the failed close
        was reported and nothing forced a release.
        """
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            await mgr.get_store("peeked")  # creates the db file on disk

        opened: list[aiosqlite.Connection] = []
        real_connect = service_manager_module.aiosqlite.connect

        async def _spy_connect(*args: object, **kwargs: object) -> aiosqlite.Connection:
            conn = await real_connect(*args, **kwargs)
            opened.append(conn)

            async def _close_raises_before_releasing_anything() -> None:
                msg = "close blew up before releasing anything"
                raise RuntimeError(msg)

            conn.close = _close_raises_before_releasing_anything

            async def _execute_blows_up(*args: object, **kwargs: object) -> None:
                msg = "original pragma-read failure"
                raise ValueError(msg)

            conn.execute = _execute_blows_up
            return conn

        monkeypatch.setattr(service_manager_module.aiosqlite, "connect", _spy_connect)

        try:
            with pytest.raises(ValueError, match="original pragma-read failure"):
                await EngravaManager(data_dir=data_dir).peek_schema_version("peeked")

            assert opened, "the connect() spy never observed a connection being opened"
            for conn in opened:
                assert conn._connection is not None, (
                    "the connection was released although the close spy never "
                    "touched the real close -- a failed close was papered over"
                )
                assert worker_is_alive(conn), (
                    "the worker thread stopped although the close spy raised "
                    "before releasing anything"
                )
        finally:
            for conn in opened:
                await stop_worker(conn)

    async def test_peek_schema_version_close_failure_on_success_is_not_swallowed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A close failure after a successful read is not secondary to anything.

        Mirrors ``TestSuccessPathCloseFailureIsNotSwallowed`` in
        ``tests/test_cli.py``: an unconditional
        ``finally: await _close_quietly(conn)`` would silently turn a
        genuine close failure into a value that looks like a real schema
        version.
        """
        data_dir = tmp_path / "services"
        async with EngravaManager(data_dir=data_dir) as mgr:
            await mgr.get_store("peeked")

        real_connect = service_manager_module.aiosqlite.connect

        async def _spy_connect(*args: object, **kwargs: object) -> aiosqlite.Connection:
            conn = await real_connect(*args, **kwargs)
            real_close = conn.close

            async def _close_blows_up() -> None:
                await real_close()
                msg = "close blew up on the success path"
                raise RuntimeError(msg)

            conn.close = _close_blows_up
            return conn

        monkeypatch.setattr(service_manager_module.aiosqlite, "connect", _spy_connect)

        mgr2 = EngravaManager(data_dir=data_dir)
        with pytest.raises(RuntimeError, match="close blew up on the success path"):
            await mgr2.peek_schema_version("peeked")


# ------------------------------------------------------------------
# EngravaManager(base_config=...) — full configuration wiring
# ------------------------------------------------------------------


class _MarkerHooks(DefaultEngravaHooks):
    """A hooks class distinguishable from the "unconfigured" default.

    ``resolve_hooks(None)`` -- what a store gets when ``hooks_class`` is
    never set -- also returns a plain ``DefaultEngravaHooks``, so a test
    resolving that same class by dotted path could not tell "configured"
    apart from "never configured". Subclassing it keeps every method a
    no-op (satisfying ``EngravaHooksProtocol`` for free) while giving
    ``type(store._hooks) is _MarkerHooks`` a result only a real
    ``hooks_class`` wiring can produce.
    """


class _FailingEmbeddingProvider:
    """An embedding provider whose every call raises, to drive ``require_embedding``."""

    dimension = 4
    model_name = "failing-manager-provider"

    async def embed(self, text: str) -> list[float]:
        del text
        msg = "embedding provider offline"
        raise RuntimeError(msg)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        del texts
        msg = "embedding provider offline"
        raise RuntimeError(msg)


def _manager_thought(thought_id: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        essence=f"Essence {thought_id}",
        content=f"Content for {thought_id}",
        thought_type=ThoughtType.OBSERVATION,
        source="test",
        lifecycle_status=LifecycleStatus.ACTIVE,
        priority=Priority.P2,
        created_cycle=1,
        updated_cycle=1,
    )


def _install_construction_spies(
    mp: pytest.MonkeyPatch,
) -> tuple[list[str], list[dict[str, object]]]:
    """Patch ``SqliteEngravaCore``'s construction seam to record a call trace.

    Returns the ordered step trace and the captured ``__init__`` keyword
    arguments (positional ``db`` excluded -- the connection object
    necessarily differs between two opens and is not what a caller is
    proving equal here). Used to compare a direct ``from_config`` open
    against an ``EngravaManager``-built one end to end.
    """
    trace: list[str] = []
    init_kwargs: list[dict[str, object]] = []

    real_init = SqliteEngravaCore.__init__
    real_attach = SqliteEngravaCore.attach_dreaming_extension
    real_ensure_schema = SqliteEngravaCore.ensure_schema
    real_configure = SqliteEngravaCore._configure_vector_backend

    def _init(self: SqliteEngravaCore, db: object, *args: object, **kwargs: object) -> None:
        trace.append("init")
        init_kwargs.append(dict(kwargs))
        real_init(self, db, *args, **kwargs)  # type: ignore[arg-type]

    def _attach(self: SqliteEngravaCore, extension: object) -> None:
        trace.append("attach_dreaming_extension")
        real_attach(self, extension)  # type: ignore[arg-type]

    async def _ensure_schema(self: SqliteEngravaCore) -> None:
        trace.append("ensure_schema")
        await real_ensure_schema(self)

    async def _configure(
        self: SqliteEngravaCore,
        *,
        backend_name: str,
        embedding_dimension: int,
        budget: ContentionBudget | None = None,
    ) -> None:
        trace.append("configure_vector_backend")
        await real_configure(
            self,
            backend_name=backend_name,
            embedding_dimension=embedding_dimension,
            budget=budget,
        )

    mp.setattr(SqliteEngravaCore, "__init__", _init)
    mp.setattr(SqliteEngravaCore, "attach_dreaming_extension", _attach)
    mp.setattr(SqliteEngravaCore, "ensure_schema", _ensure_schema)
    mp.setattr(SqliteEngravaCore, "_configure_vector_backend", _configure)
    return trace, init_kwargs


class TestEngravaManagerBaseConfig:
    """``EngravaManager(base_config=...)`` applies the full configuration.

    Each store a manager builds this way is wired the same way
    ``SqliteEngravaCore.from_config`` wires one — journal, hygiene policy,
    TTL, hooks, dreaming and ``require_embedding``, none of which a manager
    without ``base_config`` ever configures (see
    ``TestEngravaManager`` above, whose stores keep behaving exactly as
    before this feature existed).
    """

    async def test_base_config_enables_the_journal_through_the_manager(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "services"
        base_config = EngravaConfig(
            database_path=data_dir / "unused.db",  # never read -- see base_config's docstring
            services=ServicesConfig(data_dir=data_dir),
            journal=JournalConfig(enabled=True),
        )
        manager = EngravaManager(data_dir=data_dir, base_config=base_config)
        try:
            store = await manager.get_store("alpha")
            assert store._journal_enabled is True
            await store.create_thought(_manager_thought("t-001"))
            result = await store.verify_journal()
            assert result.entries_checked >= 1
        finally:
            await manager.close_all()

    async def test_base_config_enables_require_embedding_through_the_manager(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "services"
        base_config = EngravaConfig(
            database_path=data_dir / "unused.db",
            services=ServicesConfig(data_dir=data_dir),
            embeddings=EmbeddingConfig(auto_embed=True, require_embedding=True),
        )
        # Built through EngravaManager.from_config, whose base_config feeds
        # _resolve_embedding_config's own fallback when default_embeddings
        # is left unset (see its docstring) -- auto_embed / require_embedding
        # are read off the *resolved* embeddings config. A direct
        # EngravaManager(...) construction gets the same fallback; see
        # TestDefaultEmbeddingsFallback below.
        manager = await EngravaManager.from_config(
            base_config,
            embedding_provider_factory=lambda _name: _FailingEmbeddingProvider(),
        )
        try:
            store = await manager.get_store("alpha")
            assert store._require_embedding is True
            with pytest.raises(EmbeddingGenerationError):
                await store.create_thought(_manager_thought("t-req"))
        finally:
            await manager.close_all()

    async def test_base_config_attaches_dreaming_through_the_manager(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        base_config = EngravaConfig(
            database_path=data_dir / "unused.db",
            services=ServicesConfig(data_dir=data_dir),
            dreaming=DreamingConfig(enabled=True),
        )
        manager = EngravaManager(data_dir=data_dir, base_config=base_config)
        try:
            store = await manager.get_store("alpha")
            assert store._dreaming_extension is not None
        finally:
            await manager.close_all()

    async def test_base_config_wires_hygiene_ttl_hooks_and_vector_backend(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every setting the shared builder passes to the store is checked against its value.

        Not just that a manager-built store and a ``from_config``-built store agree
        with each other (that comparison stays green even if both stop reading a
        setting at all) -- each assertion below compares the store's own attribute
        to the literal value ``base_config`` carries, so dropping any one setting's
        wiring in the builder turns the matching assertion red on its own.
        """
        import sys
        import types

        from engrava.domain.manifest import ExtensionManifest

        manifest_module_name = "_manager_config_wiring_probe_manifest_mod"
        manifest_module = types.ModuleType(manifest_module_name)
        manifest_module.MANIFEST = ExtensionManifest(  # type: ignore[attr-defined]
            name="manager-wiring-probe", version="0.0.1", hooks_class=DefaultEngravaHooks
        )
        sys.modules[manifest_module_name] = manifest_module
        try:
            data_dir = tmp_path / "services"
            base_config = EngravaConfig(
                database_path=data_dir / "unused.db",
                services=ServicesConfig(data_dir=data_dir),
                hygiene_policy=HygienePolicyConfig(enabled=True),
                ttl=TTLConfig(
                    strategy="delete", check_every_n_operations=5, default_ttl_seconds=3600
                ),
                hooks_class="tests.test_service_isolation._MarkerHooks",
                vector_backend="numpy",
                embedding_dimension=777,
                metrics=MetricsConfig(window_size=321, enabled=False),
                extension_manifest_paths=[f"{manifest_module_name}:MANIFEST"],
                dreaming=DreamingConfig(enabled=True),
                derive=DeriveGates(enabled=True, max_derived_per_source=8),
            )
            configure_calls: list[tuple[str, int]] = []
            real_configure = SqliteEngravaCore._configure_vector_backend

            async def _spy_configure(
                self: SqliteEngravaCore,
                *,
                backend_name: str,
                embedding_dimension: int,
                budget: ContentionBudget | None = None,
            ) -> None:
                configure_calls.append((backend_name, embedding_dimension))
                await real_configure(
                    self,
                    backend_name=backend_name,
                    embedding_dimension=embedding_dimension,
                    budget=budget,
                )

            monkeypatch.setattr(SqliteEngravaCore, "_configure_vector_backend", _spy_configure)

            # The manager's own, legacy constructor knob -- deliberately
            # different from base_config.embedding_dimension, so a value
            # reaching _configure_vector_backend proves it came from
            # base_config, not from this (otherwise-ignored) kwarg.
            manager = EngravaManager(
                data_dir=data_dir, base_config=base_config, embedding_dimension=111
            )
            try:
                store = await manager.get_store("alpha")

                assert store._hygiene_policy is not None
                assert store._hygiene_policy.enabled is True

                assert store._ttl_strategy == "delete"
                assert store._ttl_check_every_n == 5
                assert store._ttl_default_seconds == 3600

                assert type(store._hooks) is _MarkerHooks

                assert configure_calls == [("numpy", 777)]

                assert store._metrics_config.window_size == 321
                assert store._metrics_config.enabled is False

                assert [manifest.name for manifest in store._manifests] == ["manager-wiring-probe"]

                # dreaming.enabled with access_tracking_enabled left at its
                # own default (True) is what turns this on.
                assert store._access_tracking_enabled is True

                assert store._derive_gates.enabled is True
                assert store._derive_gates.max_derived_per_source == 8
            finally:
                await manager.close_all()
        finally:
            del sys.modules[manifest_module_name]

    async def test_per_service_embeddings_override_wins_with_base_config(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "services"
        base_config = EngravaConfig(
            database_path=data_dir / "unused.db",
            services=ServicesConfig(
                data_dir=data_dir,
                configs={
                    "special": ServiceConfig(
                        embeddings=EmbeddingConfig(provider=None, model="override-model")
                    ),
                },
            ),
            embeddings=EmbeddingConfig(provider=None, model="base-model"),
        )
        manager = await EngravaManager.from_config(base_config)
        try:
            overridden = manager._resolve_embedding_config("special")
            assert overridden is not None
            assert overridden.model == "override-model"

            plain = manager._resolve_embedding_config("plain")
            assert plain is not None
            assert plain.model == "base-model"
        finally:
            await manager.close_all()

    async def test_embedding_provider_factory_is_called_with_the_service_name(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "services"
        calls: list[str] = []
        provider = _FailingEmbeddingProvider()

        def _factory(service_name: str) -> _FailingEmbeddingProvider:
            calls.append(service_name)
            return provider

        manager = EngravaManager(data_dir=data_dir, embedding_provider_factory=_factory)
        try:
            store = await manager.get_store("alpha")
            assert calls == ["alpha"]
            assert store._embedding_provider is provider
        finally:
            await manager.close_all()

    async def test_factory_returning_none_falls_back_to_resolved_configuration(
        self, tmp_path: Path
    ) -> None:
        """Without ``base_config``, a factory that returns ``None`` is not the final word.

        It falls back to resolving a provider from the resolved embedding
        configuration, exactly as an unset factory already does -- "ollama" is
        resolved to a real ``OllamaProvider`` instance with no network call
        (construction is lazy; see its own docstring), so this needs no mock.
        """
        from engrava.embeddings.ollama import OllamaProvider

        data_dir = tmp_path / "services"
        manager = EngravaManager(
            data_dir=data_dir,
            default_embeddings=EmbeddingConfig(provider="ollama", model="nomic-embed-text"),
            embedding_provider_factory=lambda _name: None,
        )
        try:
            store = await manager.get_store("alpha")
            assert type(store._embedding_provider) is OllamaProvider
            assert store._embedding_provider.model_name == "nomic-embed-text"
        finally:
            await manager.close_all()

    async def test_verify_on_open_refuses_a_tampered_journal_through_the_manager(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "services"
        base_config = EngravaConfig(
            database_path=data_dir / "unused.db",
            services=ServicesConfig(data_dir=data_dir),
            journal=JournalConfig(enabled=True, verify_on_open=True),
        )

        manager = EngravaManager(data_dir=data_dir, base_config=base_config)
        try:
            store = await manager.get_store("alpha")
            await store.create_thought(_manager_thought("t-001"))
            await store.update_thought("t-001", essence="changed")
            db_path = manager._service_db_path("alpha")
        finally:
            await manager.close_all()

        conn = await aiosqlite.connect(str(db_path))
        try:
            await conn.execute(
                "UPDATE journal_entry SET delta = ? WHERE sequence_number = 1",
                (json.dumps({"before": None, "after": {"tampered": True}}),),
            )
            await conn.commit()
        finally:
            await conn.close()

        manager2 = EngravaManager(data_dir=data_dir, base_config=base_config)
        try:
            with pytest.raises(JournalIntegrityError):
                await manager2.get_store("alpha")
        finally:
            await manager2.close_all()

    def test_migrate_false_with_base_config_does_not_migrate_a_behind_schema_database(
        self, tmp_path: Path
    ) -> None:
        # A plain (non-async) test, like TestServiceSnapshot above: the CLI
        # invocation below runs its own asyncio.run() internally, which
        # cannot nest inside a pytest-asyncio event loop -- so the async
        # setup here is driven through explicit asyncio.run() calls instead
        # of an async test body.
        data_dir = tmp_path / "services"
        base_config = EngravaConfig(
            database_path=data_dir / "unused.db",
            services=ServicesConfig(data_dir=data_dir),
        )

        async def _build_to_head() -> None:
            # Build a service database to head, then roll its stamp back by
            # one -- the migration ladder's own steps are irrelevant here;
            # only the stamped user_version drives the migrate=False /
            # verify_on_open skip-logic under test.
            manager = EngravaManager(data_dir=data_dir, base_config=base_config)
            try:
                await manager.get_store("alpha")
            finally:
                await manager.close_all()
            db_path = data_dir / "alpha.db"
            conn = await aiosqlite.connect(str(db_path))
            try:
                await conn.execute(f"PRAGMA user_version = {CORE_SCHEMA_HEAD_VERSION - 1}")
                await conn.commit()
            finally:
                await conn.close()

        asyncio.run(_build_to_head())

        async def _open_without_migrating() -> int:
            manager2 = EngravaManager(data_dir=data_dir, base_config=base_config)
            try:
                store = await manager2.get_store("alpha", migrate=False)
                cursor = await store._db.execute("PRAGMA user_version")
                row = await cursor.fetchone()
                return int(row[0])
            finally:
                await manager2.close_all()

        assert asyncio.run(_open_without_migrating()) == CORE_SCHEMA_HEAD_VERSION - 1

        # The CLI's service snapshot path depends on this same migrate=False
        # behaviour (see service.py's `snapshot` command) and must still work
        # against this same behind-schema database.
        runner = CliRunner()
        config_path = tmp_path / "snapshot.yaml"
        config_path.write_text(
            f"database:\n  path: {data_dir / 'unused.db'}\n"
            f"services:\n  data_dir: {data_dir}\n  default_service: alpha\n",
            encoding="utf-8",
        )
        out = tmp_path / "behind.jsonl"
        result = runner.invoke(
            cli,
            [
                "--db",
                str(data_dir / "any.db"),
                "--config",
                str(config_path),
                "snapshot",
                "--service",
                "alpha",
                "-o",
                str(out),
            ],
        )
        assert result.exit_code == 0

    async def test_manager_and_from_config_build_byte_identical_stores(
        self, tmp_path: Path
    ) -> None:
        """A manager-built store's construction matches ``from_config``'s own, step for step.

        The one documented difference -- dreaming attached through
        ``attach_dreaming_extension`` rather than the private attribute
        write -- is not a difference here any more: ``from_config`` itself
        now goes through that same seam (see ``_build_configured_store``),
        so both traces below are expected to be identical, not merely
        compatible.
        """
        data_dir = tmp_path / "services"
        direct_db = tmp_path / "direct.db"
        yaml_path = tmp_path / "shared.yaml"
        yaml_path.write_text(
            f"database:\n  path: {direct_db}\n"
            "journal:\n  enabled: true\n"
            "hygiene_policy:\n  enabled: true\n"
            "ttl:\n  strategy: delete\n  check_every_n_operations: 3\n"
            "extensions:\n  dreaming:\n    enabled: true\n"
            f"services:\n  data_dir: {data_dir}\n",
            encoding="utf-8",
        )

        with pytest.MonkeyPatch.context() as mp:
            trace_a, kwargs_a = _install_construction_spies(mp)
            store_a = await SqliteEngravaCore.from_config(yaml_path)
            await store_a.close()

        parsed_config = load_config(yaml_path)
        assert parsed_config.services is not None
        with pytest.MonkeyPatch.context() as mp:
            trace_b, kwargs_b = _install_construction_spies(mp)
            manager = await EngravaManager.from_config(parsed_config)
            try:
                await manager.get_store(parsed_config.services.default_service)
            finally:
                await manager.close_all()

        assert (
            trace_a
            == trace_b
            == [
                "init",
                "attach_dreaming_extension",
                "ensure_schema",
                "configure_vector_backend",
            ]
        )

        assert len(kwargs_a) == len(kwargs_b) == 1
        hooks_a = kwargs_a[0].pop("hooks")
        hooks_b = kwargs_b[0].pop("hooks")
        assert type(hooks_a) is DefaultEngravaHooks
        assert type(hooks_b) is DefaultEngravaHooks
        assert kwargs_a == kwargs_b


class TestDefaultEmbeddingsFallback:
    """``default_embeddings`` left unset falls back to ``base_config.embeddings``.

    An explicit value -- including ``None`` -- always overrides that fallback,
    whether the manager is built directly or through ``from_config``. See
    ``EngravaManager._resolve_embedding_config``'s docstring for the exact
    resolution order.
    """

    async def test_direct_construction_with_base_config_resolves_embeddings_from_it(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "services"
        base_config = EngravaConfig(
            database_path=data_dir / "unused.db",
            services=ServicesConfig(data_dir=data_dir),
            embeddings=EmbeddingConfig(auto_embed=True, require_embedding=True),
        )
        # EngravaManager(...) directly, not through from_config, with
        # default_embeddings left unset -- the sentinel default is what
        # makes this fall back to base_config.embeddings.
        manager = EngravaManager(
            data_dir=data_dir,
            base_config=base_config,
            embedding_provider_factory=lambda _name: _FailingEmbeddingProvider(),
        )
        try:
            resolved = manager._resolve_embedding_config("alpha")
            assert resolved is base_config.embeddings

            store = await manager.get_store("alpha")
            assert store._require_embedding is True
            with pytest.raises(EmbeddingGenerationError):
                await store.create_thought(_manager_thought("t-req"))
        finally:
            await manager.close_all()

    async def test_explicit_default_embeddings_none_with_base_config_gets_no_provider(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "services"
        base_config = EngravaConfig(
            database_path=data_dir / "unused.db",
            services=ServicesConfig(data_dir=data_dir),
            embeddings=EmbeddingConfig(auto_embed=True, require_embedding=True),
        )
        # An explicit None wins over base_config.embeddings, exactly like the
        # CLI's restore without --re-embed.
        manager = EngravaManager(
            data_dir=data_dir,
            base_config=base_config,
            default_embeddings=None,
        )
        try:
            assert manager._resolve_embedding_config("alpha") is None

            store = await manager.get_store("alpha")
            assert store._embedding_provider is None
            assert store._require_embedding is False
        finally:
            await manager.close_all()

    async def test_no_base_config_default_embeddings_unset_behaves_as_at_the_base(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "services"
        manager = EngravaManager(data_dir=data_dir)
        try:
            assert manager._resolve_embedding_config("alpha") is None

            store = await manager.get_store("alpha")
            assert store._embedding_provider is None
            assert store._auto_embed is False
        finally:
            await manager.close_all()


# ------------------------------------------------------------------
# _close_quietly cancellation handling (infrastructure copy)
# ------------------------------------------------------------------


class _FakeConnection:
    """Stand-in aiosqlite connection for testing ``_close_quietly`` in isolation.

    ``started`` fires the instant ``close()`` begins running, so a test can
    wait for the close to genuinely be in flight before delivering a
    cancellation -- no wall-clock sleep needed to land the race. ``may_finish``
    then holds the close from completing until the test says so, which is
    what makes the outcome deterministic rather than sleep-tuned: the
    cancellation is guaranteed to land strictly before the close resolves,
    and the close is guaranteed not to resolve on its own before the test
    permits it.
    """

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.may_finish = asyncio.Event()
        self.finished = False

    async def close(self) -> None:
        self.started.set()
        await self.may_finish.wait()
        self.finished = True


class _FailingConnection:
    """A connection whose ``close()`` raises an ordinary exception."""

    async def close(self) -> None:
        msg = "close blew up"
        raise RuntimeError(msg)


class _SynchronouslyFailingConnection:
    """A connection whose ``close()`` raises before returning an awaitable.

    Not an ``async def`` -- calling ``conn.close()`` raises immediately,
    before ``asyncio.ensure_future`` ever gets a coroutine to schedule.
    Distinct from ``_FailingConnection``, whose exception only surfaces
    once the resulting coroutine is awaited.
    """

    def close(self) -> None:
        msg = "close blew up synchronously"
        raise RuntimeError(msg)


class TestCloseQuietlyCancellation:
    """``_close_quietly`` must close the connection even under cancellation.

    ``await conn.close()`` is a suspension point. A cancellation landing
    while the close itself is suspended is a ``BaseException``, not an
    ``Exception``, so a bare ``try: await conn.close() / except Exception``
    would let it escape -- correctly, cancellation must propagate -- but
    leave the close abandoned mid-flight, stranding aiosqlite's non-daemon
    connection worker thread. These exercise the helper directly, without a
    real database, since what matters is the shape of the exception handler
    rather than anything sqlite-specific.
    """

    async def test_the_close_still_completes_when_cancelled_mid_close(self) -> None:
        """A cancelled cleanup keeps waiting for the shielded close to finish.

        The cancellation is delivered only after ``conn.close()`` is
        observed to have actually started (``started.wait()``), and the
        close is held open (``may_finish`` stays unset) while the
        cancellation lands, so this exercises a cancellation landing while
        the close is suspended, without depending on timing.

        While the close is held, the cleanup task must **not** be done: it
        has to keep waiting for the shielded close rather than hand the
        cancellation back at once. That is what tells the real helper apart
        from one that shields the close but omits the second ``await`` in its
        ``CancelledError`` handler. Releasing the close straight after
        ``cancel()`` cannot tell them apart, because the close can finish
        before anything looks.
        Once the close is released, the cancellation must still reach the
        caller and the close must have run to completion.
        """
        conn = _FakeConnection()
        task = asyncio.create_task(_close_quietly(conn))
        await conn.started.wait()
        task.cancel()
        # Let the cancellation land while the close is still held open: a
        # helper that hands the cancellation straight back has done so within
        # these two loop iterations.
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert not conn.finished
        assert not task.done(), (
            "the cancelled cleanup returned while the close was still in "
            "flight -- it must keep waiting for the shielded close to finish"
        )

        conn.may_finish.set()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert conn.finished, (
            "conn.close() never ran to completion under cancellation -- the "
            "exact leak _close_quietly exists to prevent"
        )

    async def test_an_ordinary_exception_from_close_is_still_swallowed_and_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An ordinary exception from ``close()`` is logged and swallowed.

        This is the control for the cancellation tests above: a close() that
        raises a plain ``Exception`` -- no cancellation involved at all --
        is logged and swallowed, never propagated.
        """
        conn = _FailingConnection()
        with caplog.at_level(logging.WARNING):
            await _close_quietly(conn)

        assert "Error closing connection during cleanup" in caplog.text

    async def test_a_synchronous_close_failure_is_still_swallowed_and_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A close() that raises before returning an awaitable must not escape.

        ``close_task = asyncio.ensure_future(conn.close())`` evaluates
        ``conn.close()`` before scheduling anything -- if that line ever
        sits outside the ``try``, a synchronous failure there escapes
        instead of being logged and swallowed, changing the ordinary,
        uncancelled contract this helper exists to keep.
        """
        conn = _SynchronouslyFailingConnection()
        with caplog.at_level(logging.WARNING):
            await _close_quietly(conn)

        assert "Error closing connection during cleanup" in caplog.text


class TestRunCleanupStepQuietlyCancellation:
    """``_run_cleanup_step_quietly`` waits for its step and returns a cancellation.

    It is the helper behind ``_rollback_quietly`` and the migration cleanup.
    The test cancels the calling task while the step is held open and then
    lets the step finish normally. ``_FakeConnection.close`` serves as the
    held-open step.
    """

    async def test_a_cancelled_cleanup_waits_for_the_step_and_returns_the_cancellation(
        self,
    ) -> None:
        """A cancelled cleanup keeps waiting for its shielded step, then returns.

        The step is held open (``may_finish`` stays unset) while the
        cancellation lands, and the cleanup task must not be done yet. A
        helper that hands the cancellation back without waiting for the
        step, or that awaits the step without shielding it, fails here.
        Once the step is released, the task must finish normally with the
        ``CancelledError`` as its result rather than raising it.
        """
        conn = _FakeConnection()
        task = asyncio.create_task(_run_cleanup_step_quietly(conn.close, "closing the connection"))
        await conn.started.wait()
        task.cancel()
        # Let the cancellation land while the step is still held open.
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert not conn.finished
        assert not task.done(), (
            "the cancelled cleanup returned while its step was still in "
            "flight -- it must keep waiting for the shielded step to finish"
        )

        conn.may_finish.set()
        await asyncio.wait({task})

        assert not task.cancelled(), (
            "the cancellation was raised out of the cleanup -- it must be returned to the caller"
        )
        assert isinstance(task.result(), asyncio.CancelledError)
        assert conn.finished, "the step never ran to completion under cancellation"


class TestAexitPreservesBodyException:
    """``SqliteEngravaCore.__aexit__`` must not let a close failure replace the body's.

    If the ``async with`` body already raised and ``close()`` then raised
    its own ordinary exception, Python's own ``with``-statement semantics
    would make the ``__aexit__`` exception the one the caller sees -- the
    body's becomes only its ``__context__`` -- the outcome ``_close_quietly``
    prevents for a raw ``conn.close()``, here one layer up at
    :meth:`SqliteEngravaCore.close` itself, which ``__aexit__`` cannot
    route through that helper directly since it has no raw connection of
    its own. ``__aexit__`` logs the close failure instead.
    """

    async def test_body_exception_survives_a_failing_close(self, tmp_path: Path) -> None:
        """The body's exception must win over a close failure during __aexit__.

        Mirrors ``test_create_store_failure_survives_a_failing_cleanup_close``
        and ``test_peek_schema_version_failure_survives_a_failing_cleanup_close``
        above, one layer up: the close attempted here is
        ``SqliteEngravaCore.close()`` itself, not a raw ``conn.close()``.
        """
        db_path = tmp_path / "aexit.db"
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn)
        store._owns_connection = True
        await store.ensure_schema()

        close_calls = {"n": 0}
        real_close = conn.close

        async def _close_blows_up() -> None:
            # Still performs the real close -- only its own failure report
            # afterward is what this test is about.
            close_calls["n"] += 1
            await real_close()
            msg = "close blew up during __aexit__"
            raise RuntimeError(msg)

        conn.close = _close_blows_up

        msg = "original body failure"
        with pytest.raises(ValueError, match="original body failure"):
            async with store:
                raise ValueError(msg)

        assert close_calls["n"] == 1, (
            "the close on __aexit__ was never attempted -- a regression "
            "that stops calling close() entirely would also let the "
            "ValueError escape untouched, so that alone is not enough"
        )

    async def test_body_exception_survives_a_close_that_never_releases_anything(
        self, tmp_path: Path
    ) -> None:
        """A close that fails before releasing anything must not replace the body's exception.

        The close attempted by ``__aexit__`` here raises before the real close
        runs. The body's exception still wins, and the connection and its
        worker are still alive: a failed close is logged, not answered with a
        forced release.
        """
        db_path = tmp_path / "aexit_never_releases.db"
        conn = await aiosqlite.connect(str(db_path))
        try:
            conn.row_factory = aiosqlite.Row
            store = SqliteEngravaCore(conn)
            store._owns_connection = True
            await store.ensure_schema()

            async def _close_raises_before_releasing_anything() -> None:
                msg = "close blew up before releasing anything"
                raise RuntimeError(msg)

            conn.close = _close_raises_before_releasing_anything

            msg = "original body failure"
            with pytest.raises(ValueError, match="original body failure"):
                async with store:
                    raise ValueError(msg)

            assert conn._connection is not None, (
                "the connection was released although the close spy never "
                "touched the real close -- a failed close was papered over"
            )
            assert worker_is_alive(conn), (
                "the worker thread stopped although the close spy raised before releasing anything"
            )
        finally:
            await stop_worker(conn)

    async def test_close_failure_on_a_clean_exit_is_not_swallowed(self, tmp_path: Path) -> None:
        """When the body does not raise, a close failure is the only error there is.

        Mirrors ``test_peek_schema_version_close_failure_on_success_is_not_swallowed``
        above: an unconditional swallow-and-log in ``__aexit__`` would
        silently turn a genuine close failure on a clean exit into a
        successful-looking ``async with`` block.
        """
        db_path = tmp_path / "aexit_clean.db"
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn)
        store._owns_connection = True
        await store.ensure_schema()

        real_close = conn.close

        async def _close_blows_up() -> None:
            await real_close()
            msg = "close blew up on a clean exit"
            raise RuntimeError(msg)

        conn.close = _close_blows_up

        with pytest.raises(RuntimeError, match="close blew up on a clean exit"):
            async with store:
                pass


# ------------------------------------------------------------------
# Export/Import JSONL (snapshot/restore with new flags)
# ------------------------------------------------------------------


@pytest.fixture
def ms11_runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def ms11_populated_db(tmp_path: Path) -> Path:
    """Create a DB with sample data for export/import tests."""
    db_path = tmp_path / "test.db"

    async def _setup() -> None:
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn)
        await store.ensure_schema()

        for i in range(2):
            t = ThoughtRecord(
                thought_id=f"t-{i:03d}",
                essence=f"Thought {i}",
                content=f"Content number {i}",
                thought_type=ThoughtType.OBSERVATION,
                source="test",
                lifecycle_status=LifecycleStatus.ACTIVE,
                priority=Priority.P2,
                created_cycle=i,
                updated_cycle=i,
            )
            await store.create_thought(t)
            await store.store_embedding(f"t-{i:03d}", [float(i)] * 16)

        edge = EdgeRecord(
            edge_id="e-001",
            from_thought_id="t-000",
            to_thought_id="t-001",
            edge_type=EdgeType.ASSOCIATED,
            weight=0.8,
            created_cycle=1,
        )
        await store.create_edge(edge)

        # Lock embedding model in _metadata.
        await conn.execute(
            "INSERT OR REPLACE INTO _metadata (key, value) VALUES (?, ?)",
            ("embedding_model_name", "all-MiniLM-L12-v2"),
        )
        await conn.execute(
            "INSERT OR REPLACE INTO _metadata (key, value) VALUES (?, ?)",
            ("embedding_dimension", "16"),
        )
        await conn.commit()
        await conn.close()

    asyncio.run(_setup())
    return db_path


class TestSnapshotNewFormat:
    def test_snapshot_includes_metadata_header(
        self,
        ms11_runner: CliRunner,
        ms11_populated_db: Path,
        tmp_path: Path,
    ) -> None:
        out = tmp_path / "snap.jsonl"
        result = ms11_runner.invoke(
            cli,
            ["--db", str(ms11_populated_db), "snapshot", "-o", str(out)],
        )
        assert result.exit_code == 0
        lines = out.read_text(encoding="utf-8").strip().splitlines()
        header = json.loads(lines[0])
        assert header["_type"] == "metadata"
        assert header["schema_version"] == 22
        assert header["embedding_model_name"] == "all-MiniLM-L12-v2"
        assert header["embedding_dimension"] == 16

    def test_snapshot_data_records_use_type_field(
        self,
        ms11_runner: CliRunner,
        ms11_populated_db: Path,
        tmp_path: Path,
    ) -> None:
        out = tmp_path / "snap.jsonl"
        ms11_runner.invoke(
            cli,
            ["--db", str(ms11_populated_db), "snapshot", "-o", str(out)],
        )
        lines = out.read_text(encoding="utf-8").strip().splitlines()
        # Skip metadata header.
        for line in lines[1:]:
            record = json.loads(line)
            assert "_type" in record
            assert record["_type"] in {"thought", "edge", "embedding", "action"}
            assert "data" in record


class TestRestoreWithFlags:
    def test_restore_skip_embeddings(
        self,
        ms11_runner: CliRunner,
        ms11_populated_db: Path,
        tmp_path: Path,
    ) -> None:
        snap = tmp_path / "snap.jsonl"
        ms11_runner.invoke(
            cli,
            ["--db", str(ms11_populated_db), "snapshot", "-o", str(snap)],
        )
        new_db = tmp_path / "restored.db"
        result = ms11_runner.invoke(
            cli,
            ["--db", str(new_db), "restore", "-i", str(snap), "--skip-embeddings"],
        )
        assert result.exit_code == 0

        # Verify thoughts imported but embeddings skipped.
        async def _check() -> tuple[int, int]:
            conn = await aiosqlite.connect(str(new_db))
            conn.row_factory = aiosqlite.Row
            tc = await (await conn.execute("SELECT COUNT(*) FROM thought")).fetchone()
            ec = await (await conn.execute("SELECT COUNT(*) FROM embedding")).fetchone()
            await conn.close()
            return tc[0], ec[0]

        thought_count, embed_count = asyncio.run(_check())
        assert thought_count == 2
        assert embed_count == 0

    def test_restore_re_embed_and_skip_mutually_exclusive(
        self,
        ms11_runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        snap = tmp_path / "dummy.jsonl"
        snap.write_text("", encoding="utf-8")
        db = tmp_path / "test.db"
        result = ms11_runner.invoke(
            cli,
            ["--db", str(db), "restore", "-i", str(snap), "--re-embed", "--skip-embeddings"],
        )
        assert result.exit_code != 0
        assert "mutually exclusive" in result.output

    def test_restore_backward_compat_legacy_format(
        self,
        ms11_runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Ensure old-format snapshots ({"table": ...}) still import."""
        snap = tmp_path / "legacy.jsonl"
        snap.write_text(
            json.dumps(
                {
                    "table": "thought",
                    "data": {
                        "thought_id": "legacy-001",
                        "thought_type": "OBSERVATION",
                        "essence": "Legacy",
                        "content": "Legacy content",
                        "priority": "P2",
                        "lifecycle_status": "ACTIVE",
                        "source": "test",
                        "created_cycle": 1,
                        "updated_cycle": 1,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        new_db = tmp_path / "legacy-restore.db"
        result = ms11_runner.invoke(
            cli,
            ["--db", str(new_db), "restore", "-i", str(snap)],
        )
        assert result.exit_code == 0

        async def _check() -> int:
            conn = await aiosqlite.connect(str(new_db))
            conn.row_factory = aiosqlite.Row
            tc = await (await conn.execute("SELECT COUNT(*) FROM thought")).fetchone()
            await conn.close()
            return tc[0]

        assert asyncio.run(_check()) == 1

    def test_snapshot_restore_roundtrip_new_format(
        self,
        ms11_runner: CliRunner,
        ms11_populated_db: Path,
        tmp_path: Path,
    ) -> None:
        snap = tmp_path / "snap.jsonl"
        ms11_runner.invoke(
            cli,
            ["--db", str(ms11_populated_db), "snapshot", "-o", str(snap)],
        )
        new_db = tmp_path / "roundtrip.db"
        result = ms11_runner.invoke(
            cli,
            ["--db", str(new_db), "restore", "-i", str(snap)],
        )
        assert result.exit_code == 0

        check = ms11_runner.invoke(
            cli,
            ["--db", str(new_db), "--format", "json", "info"],
        )
        data = json.loads(check.output)
        assert data["thoughts"]["total"] == 2
        assert data["edges"]["total"] == 1


class TestServiceSnapshot:
    def test_snapshot_with_service(
        self,
        ms11_runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        data_dir = tmp_path / "services"

        async def _setup() -> None:
            async with EngravaManager(data_dir=data_dir) as mgr:
                store = await mgr.get_store("alpha")
                t = ThoughtRecord(
                    thought_id="svc-t-001",
                    essence="Service thought",
                    content="Alpha content",
                    thought_type=ThoughtType.OBSERVATION,
                    source="test",
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    priority=Priority.P2,
                    created_cycle=1,
                    updated_cycle=1,
                )
                await store.create_thought(t)

        asyncio.run(_setup())

        out = tmp_path / "alpha.jsonl"
        result = ms11_runner.invoke(
            cli,
            [
                "--db",
                str(data_dir / "any.db"),
                "snapshot",
                "--service",
                "alpha",
                "-o",
                str(out),
            ],
        )
        assert result.exit_code == 0
        lines = out.read_text(encoding="utf-8").strip().splitlines()
        # At least metadata + 1 thought.
        assert len(lines) >= 2

    def test_restore_to_service(
        self,
        ms11_runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        src_dir = tmp_path / "src-services"
        dst_dir = tmp_path / "dst-services"

        # Create source with data.
        async def _setup() -> None:
            async with EngravaManager(data_dir=src_dir) as mgr:
                store = await mgr.get_store("source")
                t = ThoughtRecord(
                    thought_id="cross-t-001",
                    essence="Cross-service",
                    content="Content",
                    thought_type=ThoughtType.OBSERVATION,
                    source="test",
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    priority=Priority.P2,
                    created_cycle=1,
                    updated_cycle=1,
                )
                await store.create_thought(t)

        asyncio.run(_setup())

        # Export from source.
        snap = tmp_path / "source.jsonl"
        ms11_runner.invoke(
            cli,
            [
                "--db",
                str(src_dir / "any.db"),
                "snapshot",
                "--service",
                "source",
                "-o",
                str(snap),
            ],
        )

        # Import into target.
        result = ms11_runner.invoke(
            cli,
            [
                "--db",
                str(dst_dir / "any.db"),
                "restore",
                "-i",
                str(snap),
                "--service",
                "target",
            ],
        )
        assert result.exit_code == 0

        # Verify target has the thought.
        async def _check() -> int:
            async with EngravaManager(data_dir=dst_dir) as mgr:
                store = await mgr.get_store("target")
                cursor = await store._db.execute("SELECT COUNT(*) FROM thought")
                row = await cursor.fetchone()
                return row[0]

        assert asyncio.run(_check()) == 1


class TestEngravaConfigServices:
    """Verify EngravaConfig includes services field."""

    def test_default_none(self) -> None:
        cfg = EngravaConfig(database_path=Path("./test.db"))
        assert cfg.services is None

    def test_with_services(self) -> None:
        svc = ServicesConfig(data_dir=Path("./data"))
        cfg = EngravaConfig(database_path=Path("./test.db"), services=svc)
        assert cfg.services is not None
        assert cfg.services.data_dir == Path("./data")


# ------------------------------------------------------------------
# Re-embed provider requirement, snapshot service guard, get_store concurrency, manager
# lifecycle lock ordering, default service, and service_exists
# ------------------------------------------------------------------


class TestReEmbedRequiresProvider:
    """``--re-embed`` must fail when no embedding provider is configured."""

    def test_re_embed_uses_top_level_provider_for_single_db(
        self,
        ms11_runner: CliRunner,
        ms11_populated_db: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        snap = tmp_path / "direct-source.jsonl"
        ms11_runner.invoke(
            cli,
            ["--db", str(ms11_populated_db), "snapshot", "-o", str(snap)],
        )
        target_db = tmp_path / "direct-target.db"
        config_path = tmp_path / "direct.yaml"
        config_path.write_text(
            f"database:\n  path: {target_db}\n"
            "embeddings:\n"
            "  provider: ollama\n"
            "  model: direct-model\n"
            '  query_prefix: "query: "\n'
            '  document_prefix: "passage: "\n',
            encoding="utf-8",
        )

        async def _seed_stale_metadata() -> None:
            conn = await aiosqlite.connect(str(target_db))
            store = SqliteEngravaCore(conn)
            await store.ensure_schema()
            await conn.executemany(
                "INSERT OR REPLACE INTO _metadata (key, value) VALUES (?, ?)",
                [
                    ("embedding_model_name", "stale-model"),
                    ("embedding_dimension", "999"),
                    ("embedding_document_prefix_fingerprint", "stale-document-prefix"),
                    ("embedding_query_prefix", "stale-query-prefix"),
                ],
            )
            await conn.execute(
                "CREATE TABLE embedding_vec(rowid INTEGER PRIMARY KEY, embedding BLOB)"
            )
            await conn.execute(
                "INSERT INTO embedding_vec(rowid, embedding) VALUES (1, X'00000000')"
            )
            await conn.commit()
            await conn.close()

        asyncio.run(_seed_stale_metadata())
        resolved_providers: list[str | None] = []

        def _resolve(config: EmbeddingConfig | None) -> _RestoreEmbeddingProvider | None:
            resolved_providers.append(config.provider if config else None)
            if config is None or config.provider is None:
                return None
            return _RestoreEmbeddingProvider(
                config.model or config.provider,
                query_prefix=config.query_prefix or "",
                document_prefix=config.document_prefix or "",
            )

        monkeypatch.setattr("engrava.cli.main.resolve_embedding_provider", _resolve)

        async def _load_existing_vec_index(_conn: aiosqlite.Connection) -> bool:
            return True

        monkeypatch.setattr(
            "engrava.infrastructure.sqlite.vector_sqlite_vec.load_sqlite_vec",
            _load_existing_vec_index,
        )

        result = ms11_runner.invoke(
            cli,
            [
                "--db",
                str(target_db),
                "--config",
                str(config_path),
                "restore",
                "-i",
                str(snap),
                "--re-embed",
            ],
        )

        assert result.exit_code == 0
        assert resolved_providers == ["ollama"]

        async def _read_corpus_identity() -> tuple[dict[str, str], set[str], bool]:
            conn = await aiosqlite.connect(str(target_db))
            metadata_cursor = await conn.execute(
                "SELECT key, value FROM _metadata WHERE key LIKE 'embedding_%' "
                "AND key != 'embedding_generation'"
            )
            metadata = {str(key): str(value) for key, value in await metadata_cursor.fetchall()}
            owner_cursor = await conn.execute("SELECT DISTINCT owner_type FROM embedding")
            owner_types = {str(row[0]) for row in await owner_cursor.fetchall()}
            vec_cursor = await conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'embedding_vec'"
            )
            vec_index_exists = await vec_cursor.fetchone() is not None
            await conn.close()
            return metadata, owner_types, vec_index_exists

        metadata, owner_types, vec_index_exists = asyncio.run(_read_corpus_identity())
        expected_fingerprint = hashlib.sha256(b"passage: ").hexdigest()
        assert metadata == {
            "embedding_model_name": "direct-model",
            "embedding_dimension": "3",
            "embedding_document_prefix_fingerprint": expected_fingerprint,
            "embedding_query_prefix": "query: ",
        }
        assert owner_types == {"THOUGHT"}
        assert not vec_index_exists

    @pytest.mark.parametrize(
        ("service_override", "expected_provider"),
        [
            (False, "ollama"),
            (True, "huggingface"),
        ],
    )
    def test_re_embed_service_provider_precedence(
        self,
        ms11_runner: CliRunner,
        ms11_populated_db: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        service_override: bool,
        expected_provider: str,
    ) -> None:
        snap = tmp_path / f"service-source-{expected_provider}.jsonl"
        ms11_runner.invoke(
            cli,
            ["--db", str(ms11_populated_db), "snapshot", "-o", str(snap)],
        )
        data_dir = tmp_path / f"services-{expected_provider}"
        target_db = data_dir / "target.db"
        override_yaml = (
            "  configs:\n"
            "    target:\n"
            "      embeddings:\n"
            "        provider: huggingface\n"
            "        model: service-model\n"
            if service_override
            else ""
        )
        config_path = tmp_path / f"service-{expected_provider}.yaml"
        config_path.write_text(
            f"database:\n  path: {target_db}\n"
            "embeddings:\n  provider: ollama\n  model: fallback-model\n"
            f"services:\n  data_dir: {data_dir}\n  default_service: target\n"
            f"{override_yaml}",
            encoding="utf-8",
        )
        resolved_providers: list[str | None] = []

        def _resolve(config: EmbeddingConfig | None) -> _RestoreEmbeddingProvider | None:
            resolved_providers.append(config.provider if config else None)
            if config is None or config.provider is None:
                return None
            return _RestoreEmbeddingProvider(config.model or config.provider)

        # A restore into a named service now applies the manager's full
        # configuration wiring, so the provider is resolved inside
        # SqliteEngravaCore._build_configured_store's own deferred import of
        # engrava.config.resolve_embedding_provider — not through the
        # manager module's own (now-unused for this path) import of it.
        monkeypatch.setattr(
            "engrava.config.resolve_embedding_provider",
            _resolve,
        )

        result = ms11_runner.invoke(
            cli,
            [
                "--db",
                str(target_db),
                "--config",
                str(config_path),
                "restore",
                "-i",
                str(snap),
                "--re-embed",
                "--service",
                "target",
            ],
        )

        assert result.exit_code == 0
        assert resolved_providers == [expected_provider]

    def test_re_embed_rejects_existing_embeddings_without_clear(
        self,
        ms11_runner: CliRunner,
        ms11_populated_db: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        snap = tmp_path / "nonempty-source.jsonl"
        ms11_runner.invoke(
            cli,
            ["--db", str(ms11_populated_db), "snapshot", "-o", str(snap)],
        )
        config_path = tmp_path / "nonempty.yaml"
        config_path.write_text(
            f"database:\n  path: {ms11_populated_db}\n"
            "embeddings:\n  provider: ollama\n  model: replacement-model\n",
            encoding="utf-8",
        )

        def _resolve(config: EmbeddingConfig | None) -> _RestoreEmbeddingProvider | None:
            if config is None or config.provider is None:
                return None
            return _RestoreEmbeddingProvider(config.model or config.provider)

        monkeypatch.setattr("engrava.cli.main.resolve_embedding_provider", _resolve)

        result = ms11_runner.invoke(
            cli,
            [
                "--db",
                str(ms11_populated_db),
                "--config",
                str(config_path),
                "restore",
                "-i",
                str(snap),
                "--re-embed",
            ],
        )

        assert result.exit_code != 0
        assert "empty embedding target or --clear" in result.output

    def test_re_embed_no_provider_single_db(
        self,
        ms11_runner: CliRunner,
        ms11_populated_db: Path,
        tmp_path: Path,
    ) -> None:
        snap = tmp_path / "snap.jsonl"
        ms11_runner.invoke(
            cli,
            ["--db", str(ms11_populated_db), "snapshot", "-o", str(snap)],
        )
        new_db = tmp_path / "target.db"
        result = ms11_runner.invoke(
            cli,
            ["--db", str(new_db), "restore", "-i", str(snap), "--re-embed"],
        )
        assert result.exit_code != 0
        assert "embedding provider" in result.output.lower()

    def test_re_embed_no_provider_service_mode(
        self,
        ms11_runner: CliRunner,
        ms11_populated_db: Path,
        tmp_path: Path,
    ) -> None:
        snap = tmp_path / "snap.jsonl"
        ms11_runner.invoke(
            cli,
            ["--db", str(ms11_populated_db), "snapshot", "-o", str(snap)],
        )
        dst_dir = tmp_path / "svc-dst"

        # Create the target service first so it exists.
        async def _seed() -> None:
            async with EngravaManager(data_dir=dst_dir) as mgr:
                await mgr.get_store("target")

        asyncio.run(_seed())

        result = ms11_runner.invoke(
            cli,
            [
                "--db",
                str(dst_dir / "any.db"),
                "restore",
                "-i",
                str(snap),
                "--re-embed",
                "--service",
                "target",
            ],
        )
        assert result.exit_code != 0
        assert "embedding provider" in result.output.lower()


class TestSnapshotServiceGuard:
    """``snapshot --service`` must fail for a non-existent service."""

    def test_snapshot_nonexistent_service_fails(
        self,
        ms11_runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        data_dir = tmp_path / "services"
        data_dir.mkdir()
        result = ms11_runner.invoke(
            cli,
            [
                "--db",
                str(data_dir / "placeholder.db"),
                "snapshot",
                "--service",
                "ghost",
            ],
        )
        assert result.exit_code != 0
        assert "not found" in result.output.lower()
        # Must NOT have created the ghost DB.
        assert not (data_dir / "ghost.db").exists()

    def test_snapshot_existing_service_still_works(
        self,
        ms11_runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        data_dir = tmp_path / "services"

        async def _setup() -> None:
            async with EngravaManager(data_dir=data_dir) as mgr:
                store = await mgr.get_store("real")
                t = ThoughtRecord(
                    thought_id="t-real",
                    essence="Real thought",
                    content="Content",
                    thought_type=ThoughtType.OBSERVATION,
                    source="test",
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    priority=Priority.P2,
                    created_cycle=1,
                    updated_cycle=1,
                )
                await store.create_thought(t)

        asyncio.run(_setup())

        out = tmp_path / "real.jsonl"
        result = ms11_runner.invoke(
            cli,
            [
                "--db",
                str(data_dir / "placeholder.db"),
                "snapshot",
                "--service",
                "real",
                "-o",
                str(out),
            ],
        )
        assert result.exit_code == 0
        lines = out.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) >= 2  # metadata + thought


class TestGetStoreConcurrency:
    """Concurrent ``get_store`` calls must not duplicate connections."""

    async def test_concurrent_get_store_same_service(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "concurrent"
        mgr = EngravaManager(data_dir=data_dir)
        try:
            results = await gather_structured(
                mgr.get_store("alpha"),
                mgr.get_store("alpha"),
                mgr.get_store("alpha"),
            )
            # All must be the exact same object — single connection.
            assert results[0] is results[1]
            assert results[1] is results[2]
            # Only one DB file.
            db_files = list(data_dir.glob("*.db"))
            assert len(db_files) == 1
        finally:
            await mgr.close_all()


class TestManagerLifecycleLockOrdering:
    """``get_store``, ``delete_service`` and ``close_all`` share one lock.

    Each test below barrier-controls one overlap between them, using the
    same started/may-finish ``asyncio.Event`` technique the cancellation
    tests above use, so the interleaving is deterministic rather than
    timing-dependent.
    """

    async def test_create_vs_close_all_closes_the_in_flight_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``close_all`` must not finish while a same-named creation is in flight.

        ``close_all`` snapshots ``_creating`` under the lock and waits for
        anything captured there to land before it can return, so the store
        this test stalls mid-creation is guaranteed to be closed by the time
        both calls finish, regardless of which one is "first".
        """
        data_dir = tmp_path / "lock-create-close"
        mgr = EngravaManager(data_dir=data_dir)

        started = asyncio.Event()
        may_finish = asyncio.Event()
        real_ensure_schema = SqliteEngravaCore.ensure_schema

        async def _stalled_ensure_schema(
            self: SqliteEngravaCore, *args: object, **kwargs: object
        ) -> None:
            started.set()
            await may_finish.wait()
            await real_ensure_schema(self, *args, **kwargs)

        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _stalled_ensure_schema)

        create_task = asyncio.create_task(mgr.get_store("stalled"))
        await started.wait()

        close_task = asyncio.create_task(mgr.close_all())
        # Give close_all() a chance to take its snapshot of the in-flight
        # creation (pure scheduler yields, no wall-clock race: the creation
        # itself cannot proceed past `may_finish.wait()` regardless of how
        # many turns this takes).
        for _ in range(10):
            await asyncio.sleep(0)
        may_finish.set()

        store = await create_task
        await close_task

        assert store is not None
        assert mgr._stores == {}, "close_all must not leave the in-flight store cached"
        db_path = data_dir / "stalled.db"
        assert db_path.exists(), "the store's schema was written before its connection closed"

        deadline = time.monotonic() + 2.0
        while worker_is_alive(store._db) and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        assert not worker_is_alive(store._db), (
            "close_all must close a store whose creation was already in "
            "flight when it started -- otherwise its connection (and its "
            "non-daemon worker thread) outlives shutdown"
        )

    async def test_create_vs_delete_never_unlinks_a_file_mid_write(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``delete_service`` must not race a same-named creation's file write.

        While a same-named ``_create_store`` is mid-flight (already holding
        the file open and writing its schema, but not yet in the cache),
        ``delete_service`` sees the in-flight creation in ``_creating`` and
        waits for it to finish before it re-checks.
        """
        data_dir = tmp_path / "lock-create-delete"
        mgr = EngravaManager(data_dir=data_dir)

        started = asyncio.Event()
        may_finish = asyncio.Event()
        real_ensure_schema = SqliteEngravaCore.ensure_schema

        async def _stalled_ensure_schema(
            self: SqliteEngravaCore, *args: object, **kwargs: object
        ) -> None:
            started.set()
            await may_finish.wait()
            await real_ensure_schema(self, *args, **kwargs)

        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _stalled_ensure_schema)

        create_task = asyncio.create_task(mgr.get_store("stalled"))
        await started.wait()

        delete_task = asyncio.create_task(mgr.delete_service("stalled"))
        # Give delete_service() a chance to observe the in-flight creation
        # and start waiting on it (pure scheduler yields -- the creation
        # itself is still held at `may_finish.wait()`).
        for _ in range(10):
            await asyncio.sleep(0)
        may_finish.set()

        store = await create_task
        await delete_task  # must not raise FileNotFoundError

        assert store is not None
        assert mgr._stores == {}, "delete_service must remove the store it deleted from the cache"
        db_path = data_dir / "stalled.db"
        assert not db_path.exists(), (
            "delete_service must delete the file the creation actually wrote"
        )
        for suffix in (".db-wal", ".db-shm"):
            assert not db_path.with_suffix(suffix).exists()

        deadline = time.monotonic() + 2.0
        while worker_is_alive(store._db) and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        assert not worker_is_alive(store._db), (
            "delete_service must close the connection it deletes the file for"
        )

    async def test_close_all_does_not_block_creation_of_a_different_service(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Closing one cached store must not corrupt or block another's creation.

        ``close_all`` iterates a snapshot of ``self._stores`` rather than the
        live cache, so an insertion into ``self._stores`` from a concurrent
        ``get_store()`` call for a different name, landing during an
        ``await store.close()`` in that loop, cannot raise
        ``RuntimeError: dictionary changed size during iteration``. This
        stalls the *close* of an already-cached store and, while that close
        is still in flight, creates a second, unrelated service -- asserting
        both that no ``RuntimeError`` occurs and that the second service ends
        up fully alive and cached afterward, untouched by the close of the
        first.
        """
        data_dir = tmp_path / "lock-close-create"
        mgr = EngravaManager(data_dir=data_dir)
        store_first = await mgr.get_store("first")

        close_started = asyncio.Event()
        may_finish_close = asyncio.Event()
        real_close = store_first.close

        async def _stalled_close() -> None:
            close_started.set()
            await may_finish_close.wait()
            await real_close()

        monkeypatch.setattr(store_first, "close", _stalled_close)

        close_task = asyncio.create_task(mgr.close_all())
        await close_started.wait()

        # "first" is still mid-close here. Creating an unrelated second
        # service must succeed on its own, without waiting for close_all()
        # and without raising from close_all()'s snapshot loop.
        store_second = await mgr.get_store("second")

        may_finish_close.set()
        await close_task  # must not raise

        assert store_second is not None
        assert mgr._stores == {"second": store_second}, (
            "close_all must drop only the store it closed, leaving a "
            "concurrently created, unrelated service cached"
        )
        assert (data_dir / "first.db").exists(), "close_all does not delete database files"
        assert (data_dir / "second.db").exists()

        deadline = time.monotonic() + 2.0
        while worker_is_alive(store_first._db) and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        assert not worker_is_alive(store_first._db), "close_all must still close the first store"
        assert worker_is_alive(store_second._db), (
            "the concurrently created second store must survive this close_all call"
        )

        # "second" surviving the first close_all() call is the assertion
        # above -- but a live, non-daemon worker thread left running past
        # this test's own teardown is a real leak regardless: nothing else
        # in this test closes it, and without an explicit close here it
        # keeps running until whenever the cyclic garbage collector gets to
        # the connection object, which can land during a later, unrelated
        # test. Close it through the manager's normal (unpatched) path --
        # the stalled `close` was set on `store_first`, not `store_second`
        # -- and wait for the thread to actually exit before returning.
        await mgr.close_all()
        deadline = time.monotonic() + 2.0
        while worker_is_alive(store_second._db) and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        assert not worker_is_alive(store_second._db), (
            "the second store's connection must not outlive this test"
        )


class TestDefaultServiceFromConfig:
    """The CLI resolves ``default_service`` from engrava.yaml."""

    def test_snapshot_uses_default_service(
        self,
        ms11_runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        data_dir = tmp_path / "svc"

        # Create a real service with data.
        async def _setup() -> None:
            async with EngravaManager(data_dir=data_dir) as mgr:
                store = await mgr.get_store("myapp")
                t = ThoughtRecord(
                    thought_id="t-cfg",
                    essence="Config test",
                    content="Content",
                    thought_type=ThoughtType.OBSERVATION,
                    source="test",
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    priority=Priority.P2,
                    created_cycle=1,
                    updated_cycle=1,
                )
                await store.create_thought(t)

        asyncio.run(_setup())

        # Write an engrava.yaml with default_service.
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            f"database:\n  path: {data_dir / 'myapp.db'}\n"
            f"services:\n"
            f"  data_dir: {data_dir}\n"
            f"  default_service: myapp\n",
            encoding="utf-8",
        )

        out = tmp_path / "out.jsonl"
        # No --service flag, but --config points to YAML with default_service.
        result = ms11_runner.invoke(
            cli,
            [
                "--db",
                str(data_dir / "any.db"),
                "--config",
                str(cfg_file),
                "snapshot",
                "-o",
                str(out),
            ],
        )
        assert result.exit_code == 0
        lines = out.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) >= 2  # metadata + thought

    def test_restore_uses_default_service(
        self,
        ms11_runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        data_dir = tmp_path / "svc"

        # Create source service.
        async def _setup() -> None:
            async with EngravaManager(data_dir=data_dir) as mgr:
                store = await mgr.get_store("myapp")
                t = ThoughtRecord(
                    thought_id="t-restore-cfg",
                    essence="Restore config test",
                    content="Content",
                    thought_type=ThoughtType.OBSERVATION,
                    source="test",
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    priority=Priority.P2,
                    created_cycle=1,
                    updated_cycle=1,
                )
                await store.create_thought(t)

        asyncio.run(_setup())

        # Snapshot from source.
        snap = tmp_path / "snap.jsonl"
        ms11_runner.invoke(
            cli,
            [
                "--db",
                str(data_dir / "any.db"),
                "snapshot",
                "--service",
                "myapp",
                "-o",
                str(snap),
            ],
        )

        # Restore using config with default_service.
        dst_dir = tmp_path / "dst"
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            f"database:\n  path: {dst_dir / 'myapp.db'}\n"
            f"services:\n"
            f"  data_dir: {dst_dir}\n"
            f"  default_service: myapp\n",
            encoding="utf-8",
        )

        result = ms11_runner.invoke(
            cli,
            [
                "--db",
                str(dst_dir / "any.db"),
                "--config",
                str(cfg_file),
                "restore",
                "-i",
                str(snap),
            ],
        )
        assert result.exit_code == 0
        assert "myapp" in result.output

        # Verify data landed.
        async def _check() -> int:
            async with EngravaManager(data_dir=dst_dir) as mgr:
                store = await mgr.get_store("myapp")
                cursor = await store._db.execute("SELECT COUNT(*) FROM thought")
                row = await cursor.fetchone()
                return row[0]

        assert asyncio.run(_check()) >= 1


class TestServiceExistsMethod:
    """EngravaManager.service_exists() returns correct results."""

    async def test_service_exists_false(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "svc"
        data_dir.mkdir()
        mgr = EngravaManager(data_dir=data_dir)
        assert not mgr.service_exists("nonexistent")

    async def test_service_exists_true(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "svc"
        async with EngravaManager(data_dir=data_dir) as mgr:
            await mgr.get_store("real")
            assert mgr.service_exists("real")

    @pytest.mark.parametrize("service_name", ["../escape", "UPPER", "", "two words"])
    def test_service_exists_rejects_invalid_name(
        self,
        tmp_path: Path,
        service_name: str,
    ) -> None:
        mgr = EngravaManager(data_dir=tmp_path / "svc")
        with pytest.raises(ConfigError, match="Invalid service name"):
            mgr.service_exists(service_name)


# ------------------------------------------------------------------
# Every file the manager addresses is named by the validated name
# ------------------------------------------------------------------


class TestServiceNameNeverEscapesTheDataDirectory:
    """The name that passed the pattern check is the name that reaches the disk.

    The pattern check cannot be fooled — ``re`` reads the real text — but that
    only constrains the caller's object at the instant it is checked. Every
    filesystem operation below builds its path by interpolating a name, which
    runs ``__format__`` on whatever object it was handed, so the guarantee holds
    only while the checked value and the used value are the same value.
    """

    async def test_delete_service_leaves_files_outside_the_data_directory_alone(
        self,
        tmp_path: Path,
    ) -> None:
        """A deletion touches its own database and nothing else on the disk."""
        data_dir = tmp_path / "data"
        async with EngravaManager(data_dir=data_dir) as mgr:
            await mgr.get_store("prod")
        target = data_dir / "prod.db"
        assert target.exists()

        victim = tmp_path / "escaped.db"
        victim.write_bytes(b"not engrava's to delete")

        mgr = EngravaManager(data_dir=data_dir)
        error: Exception | None = None
        try:
            await mgr.delete_service(_LyingName("prod"))
        except Exception as exc:  # noqa: BLE001 -- the effect is asserted first
            error = exc

        # State first: a test that only asserted "something was raised" would
        # pass just as happily against code that unlinks the file and *then*
        # fails, which is the outcome this exists to rule out.
        assert victim.exists()
        assert victim.read_bytes() == b"not engrava's to delete"
        assert not target.exists()
        assert error is None

    async def test_get_store_creates_no_database_outside_the_data_directory(
        self,
        tmp_path: Path,
    ) -> None:
        """Opening a service creates its file under ``data_dir`` and nowhere else."""
        data_dir = tmp_path / "data"
        async with EngravaManager(data_dir=data_dir) as mgr:
            await mgr.get_store(_LyingName("prod"))

        assert _entry_names(tmp_path) == ["data"]
        assert (data_dir / "prod.db").exists()

    async def test_service_exists_probes_only_the_data_directory(
        self,
        tmp_path: Path,
    ) -> None:
        """Existence is answered about the named service, not an arbitrary path."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (tmp_path / "escaped.db").write_bytes(b"someone else's file")

        mgr = EngravaManager(data_dir=data_dir)
        assert mgr.service_exists(_LyingName("prod")) is False

    async def test_the_same_service_opens_once_however_the_name_compares(
        self,
        tmp_path: Path,
    ) -> None:
        """The store cache is keyed on the validated name, not the caller's object."""
        async with EngravaManager(data_dir=tmp_path / "data") as mgr:
            first = await mgr.get_store("prod")
            second = await mgr.get_store(_LyingCacheKey("prod"))
            assert second is first

    async def test_legitimate_names_still_address_their_own_database(
        self,
        tmp_path: Path,
    ) -> None:
        """Ordinary names round-trip through create, exist, and delete unchanged."""
        data_dir = tmp_path / "data"
        names = ("main", "home-assistant", "coding_helper", "a1b2")
        async with EngravaManager(data_dir=data_dir) as mgr:
            for name in names:
                await mgr.get_store(name)
                assert mgr.service_exists(name)
            assert await mgr.list_services() == sorted(names)

        mgr = EngravaManager(data_dir=data_dir)
        await mgr.delete_service("main")
        assert await mgr.list_services() == sorted(names[1:])


class TestServicesConfigOwnsItsNames:
    """``ServicesConfig`` stores the names it validated, as plain strings."""

    def test_default_service_is_an_exact_str(self) -> None:
        cfg = ServicesConfig(data_dir=Path("./data"), default_service=_LyingName("prod"))
        assert type(cfg.default_service) is str
        assert cfg.default_service == "prod"

    def test_config_keys_are_the_validated_names(self) -> None:
        cfg = ServicesConfig(
            data_dir=Path("./data"),
            default_service="main",
            configs={_LyingCacheKey("prod"): ServiceConfig()},
        )
        assert [type(key) for key in cfg.configs] == [str]
        assert cfg.configs["prod"] == ServiceConfig()


def _look_alike_of(config: object) -> object:
    """Return *config* with its ``__class__`` reassigned to a non-subclass."""

    class _LookAlike:
        pass

    object.__setattr__(config, "__class__", _LookAlike)
    return config


class TestConfigObjectsMustBeExactlyTheirClass:
    """The store and the manager retain configuration and read it for themselves.

    Each is a public entry point, so each requires the exact class at its own
    boundary rather than assuming the other did. Subclassing a configuration is
    refused at the class now, so what still has to be caught here is a
    ``__class__`` reassigned to a look-alike that was never a subclass, and
    anything that was never a configuration at all.
    """

    async def test_the_store_refuses_a_look_alike_hygiene_policy(self) -> None:
        conn = await aiosqlite.connect(":memory:")
        try:
            with pytest.raises(ConfigError, match="must be exactly a HygienePolicyConfig"):
                SqliteEngravaCore(conn, hygiene_policy=_look_alike_of(HygienePolicyConfig()))
        finally:
            await conn.close()

    def test_a_hygiene_policy_cannot_be_subclassed_in_the_first_place(self) -> None:
        """The two-faced policy that reopened this needed a subclass to exist."""
        with pytest.raises(TypeError, match="may not be subclassed"):
            type("_TwoFacedPolicy", (HygienePolicyConfig,), {})

    @pytest.mark.parametrize(
        ("kwarg", "cls"),
        [
            ("search_config", SearchConfig),
            ("metrics_config", MetricsConfig),
            ("hygiene_policy", HygienePolicyConfig),
            ("derive_gates", DeriveGates),
        ],
    )
    async def test_every_config_the_store_retains_requires_its_exact_class(
        self,
        kwarg: str,
        cls: type,
    ) -> None:
        conn = await aiosqlite.connect(":memory:")
        try:
            with pytest.raises(ConfigError, match=f"must be exactly a {cls.__name__}"):
                SqliteEngravaCore(conn, **{kwarg: _look_alike_of(cls())})
        finally:
            await conn.close()

    @pytest.mark.parametrize(
        ("kwarg", "cls"),
        [
            ("default_embeddings", EmbeddingConfig),
            ("default_search", SearchConfig),
        ],
    )
    def test_every_config_the_manager_retains_requires_its_exact_class(
        self,
        tmp_path: Path,
        kwarg: str,
        cls: type,
    ) -> None:
        with pytest.raises(ConfigError, match=f"must be exactly a {cls.__name__}"):
            EngravaManager(data_dir=tmp_path / "data", **{kwarg: _look_alike_of(cls())})

    def test_the_manager_refuses_a_look_alike_services_config(self, tmp_path: Path) -> None:
        services = _look_alike_of(ServicesConfig(data_dir=tmp_path / "data"))
        with pytest.raises(ConfigError, match="must be exactly a ServicesConfig"):
            EngravaManager(data_dir=tmp_path / "data", services_config=services)

    async def test_the_exact_classes_are_still_accepted(self, tmp_path: Path) -> None:
        conn = await aiosqlite.connect(":memory:")
        try:
            store = SqliteEngravaCore(
                conn,
                search_config=SearchConfig(),
                metrics_config=MetricsConfig(),
                hygiene_policy=HygienePolicyConfig(),
                derive_gates=DeriveGates(),
            )
            assert store is not None
        finally:
            await conn.close()

        async with EngravaManager(
            data_dir=tmp_path / "data",
            default_search=SearchConfig(),
            services_config=ServicesConfig(data_dir=tmp_path / "data"),
        ) as manager:
            assert await manager.get_store("main") is not None


class TestStoreConstructorParametersAreOwned:
    """The store takes raw numbers straight from its caller, not only via config.

    The configuration sweep never sees these. The cadence in particular decides
    whether an automatic cleanup runs at all, and under the ``delete`` strategy
    that cleanup destroys rows.
    """

    async def test_a_cadence_that_denies_its_own_value_deletes_nothing(self) -> None:
        """Configured off, it stays off — whatever the value answers to ``< 1``."""

        class _CadenceThatDeniesItsOwnValue(int):
            __slots__ = ()

            def __lt__(self, other: object) -> bool:
                del other
                return False

        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        try:
            store = SqliteEngravaCore(
                conn,
                ttl_strategy="delete",
                ttl_check_every_n=_CadenceThatDeniesItsOwnValue(0),
            )
            await store.ensure_schema()
            expired = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)).isoformat()
            await store.create_thought(
                ThoughtRecord(
                    thought_id="victim",
                    thought_type=ThoughtType.OBSERVATION,
                    essence="e",
                    content="c",
                    priority=Priority.P3,
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    source="test",
                    expires_at=expired,
                )
            )
            await store.create_thought(
                ThoughtRecord(
                    thought_id="other",
                    thought_type=ThoughtType.OBSERVATION,
                    essence="e",
                    content="c",
                    priority=Priority.P3,
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    source="test",
                )
            )

            # State first: the row is the question. An automatic cleanup the
            # caller switched off must not have run at all.
            cursor = await conn.execute(
                "SELECT COUNT(*) FROM thought WHERE thought_id = ?", ("victim",)
            )
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == 1
        finally:
            await conn.close()

    async def test_the_stored_cadence_is_an_exact_int(self) -> None:
        class _Cadence(int):
            __slots__ = ()

        conn = await aiosqlite.connect(":memory:")
        try:
            store = SqliteEngravaCore(conn, ttl_check_every_n=_Cadence(5))
            assert type(store._ttl_check_every_n) is int
            assert store._ttl_check_every_n == 5
        finally:
            await conn.close()

    @pytest.mark.parametrize("kwarg", ["ttl_check_every_n", "ttl_default_seconds"])
    async def test_a_non_integer_is_a_configuration_error(self, kwarg: str) -> None:
        conn = await aiosqlite.connect(":memory:")
        try:
            with pytest.raises(ConfigError, match="must be an integer"):
                SqliteEngravaCore(conn, **{kwarg: "5"})
        finally:
            await conn.close()

    async def test_a_legitimate_cadence_still_runs_cleanup(self) -> None:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        try:
            store = SqliteEngravaCore(conn, ttl_strategy="delete", ttl_check_every_n=1)
            await store.ensure_schema()
            expired = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)).isoformat()
            await store.create_thought(
                ThoughtRecord(
                    thought_id="victim",
                    thought_type=ThoughtType.OBSERVATION,
                    essence="e",
                    content="c",
                    priority=Priority.P3,
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    source="test",
                    expires_at=expired,
                )
            )
            await store.create_thought(
                ThoughtRecord(
                    thought_id="other",
                    thought_type=ThoughtType.OBSERVATION,
                    essence="e",
                    content="c",
                    priority=Priority.P3,
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    source="test",
                )
            )
            cursor = await conn.execute(
                "SELECT COUNT(*) FROM thought WHERE thought_id = ?", ("victim",)
            )
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == 0
        finally:
            await conn.close()

    def test_the_manager_stores_an_exact_embedding_dimension(self, tmp_path: Path) -> None:
        class _Dimension(int):
            __slots__ = ()

        manager = EngravaManager(data_dir=tmp_path / "data", embedding_dimension=_Dimension(384))
        assert type(manager._embedding_dimension) is int
