"""The public openers: ``engrava.open_store`` and ``engrava.open_read_only``.

One ``async with`` opens a store from a database path. ``open_store`` is the
read-write opener, built on the same store builder as ``from_config`` and the
service manager. ``open_read_only`` is read-only at the SQLite level: it never
switches the journal mode, migrates, creates a file or writes, and yields a
``ReadOnlyEngrava``.

The tests are grouped by behaviour, not by function:

* both openers: pragmas, one ``async with``, exit precedence, failed open, path
  handling;
* the read-only opener: the view it yields, never creating a file, never writing
  (a statement spy and a logical before/after comparison), the vector backend,
  permissions, and the schema gate;
* the exports and the two exceptions the openers add.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import os
import pickle
import re
import sqlite3
import stat
import sys
import threading
from collections import Counter
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

import pytest
import yaml

import engrava
from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    DefaultEngravaHooks,
    DreamingConfig,
    EdgeRecord,
    EdgeType,
    EngravaConfig,
    EngravaReadProtocol,
    ExtensionManifest,
    FieldOp,
    FieldPredicate,
    JournalConfig,
    KnowledgeSource,
    LifecycleStatus,
    MetadataFilter,
    Priority,
    ReadOnlyEngrava,
    ReadOnlyOpenError,
    ReadOnlyViolationError,
    SchemaVersionError,
    SearchConfig,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    TTLConfig,
    VerificationStatus,
    open_read_only,
    open_store,
)
from engrava.infrastructure.read_only_store import _READS_BEYOND_THE_READ_PROTOCOL
from engrava.infrastructure.sqlite import engrava_core as engrava_core_module
from engrava.infrastructure.sqlite.core.schema_constants import CORE_SCHEMA_HEAD_VERSION
from engrava.infrastructure.sqlite.extension_migrations import ExtensionMigrationRunner
from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend
from engrava.mindql.parser import parse

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _thought(thought_id: str, text: str = "a note about the harbour") -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=text,
        content=f"{text} ({thought_id})",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source="test",
        updated_cycle=0,
    )


async def _pragma(store: SqliteEngravaCore, name: str) -> object:
    cursor = await store._db.execute(f"PRAGMA {name}")
    row = await cursor.fetchone()
    assert row is not None
    return row[0]


class _ConnectSpy:
    """Records every call the store builder makes to the internal ``connect`` helper.

    Every connection it hands out also traces the SQL statements it runs, from
    the first one, so a test can see exactly what an open sent to SQLite.
    """

    def __init__(self, real: Callable[..., object]) -> None:
        self.real = real
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.statements: list[str] = []

    async def __call__(self, database: str, **kwargs: object) -> object:
        self.calls.append((database, dict(kwargs)))
        connection = await self.real(database, **kwargs)  # type: ignore[misc]  # the real helper is awaited
        await connection.set_trace_callback(self.statements.append)  # type: ignore[attr-defined]  # an aiosqlite connection
        return connection


@pytest.fixture
def connect_spy(monkeypatch: pytest.MonkeyPatch) -> _ConnectSpy:
    """Wrap the builder's ``connect`` helper, so a test can see how it was called."""
    spy = _ConnectSpy(engrava_core_module.connect)
    monkeypatch.setattr(engrava_core_module, "connect", spy)
    return spy


@pytest.fixture
def thread_exceptions(monkeypatch: pytest.MonkeyPatch) -> list[threading.ExceptHookArgs]:
    """Capture every exception raised on a worker thread while a test runs."""
    seen: list[threading.ExceptHookArgs] = []
    monkeypatch.setattr(threading, "excepthook", seen.append)
    return seen


class _CloseFailureError(Exception):
    """The ordinary failure a patched ``close()`` raises."""


@pytest.fixture
def failing_close(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Return a function that makes ``close()`` close for real, then raise an ordinary failure.

    The patch is applied by calling the function, so a test can prepare its
    database through an unpatched opener first.
    """
    real = SqliteEngravaCore.close

    async def close_then_fail(self: SqliteEngravaCore) -> None:
        await real(self)
        msg = "close failed"
        raise _CloseFailureError(msg)

    return lambda: monkeypatch.setattr(SqliteEngravaCore, "close", close_then_fail)


@pytest.fixture
def cancelled_close(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Return a function that makes ``close()`` close for real, then raise a cancellation."""
    real = SqliteEngravaCore.close

    async def close_then_cancel(self: SqliteEngravaCore) -> None:
        await real(self)
        raise asyncio.CancelledError

    return lambda: monkeypatch.setattr(SqliteEngravaCore, "close", close_then_cancel)


# ---------------------------------------------------------------------------
# 1. Pragmas and parity with from_config
# ---------------------------------------------------------------------------


class TestPathOnlyOpenStore:
    """A path-only ``open_store`` is the store a config holding only the path gives."""

    async def test_pragmas_are_the_documented_values(self, tmp_path: Path) -> None:
        async with open_store(tmp_path / "memory.db") as store:
            assert await _pragma(store, "journal_mode") == "wal"
            assert await _pragma(store, "foreign_keys") == 1
            assert await _pragma(store, "synchronous") == 1
            assert await _pragma(store, "busy_timeout") == 5000
            assert await _pragma(store, "user_version") == CORE_SCHEMA_HEAD_VERSION

    async def test_search_settings_equal_from_config_on_a_path_only_yaml(
        self, tmp_path: Path
    ) -> None:
        yaml_path = tmp_path / "engrava.yaml"
        yaml_path.write_text(
            yaml.safe_dump({"database": {"path": str(tmp_path / "from_config.db")}}),
            encoding="utf-8",
        )
        async with await SqliteEngravaCore.from_config(yaml_path) as via_config:
            expected = via_config._search_config
        async with open_store(tmp_path / "opened.db") as store:
            assert store._search_config == expected
            assert store._search_config is not None
            assert store._search_config == SearchConfig()

    async def test_wiring_matches_from_config(self, tmp_path: Path) -> None:
        yaml_path = tmp_path / "engrava.yaml"
        yaml_path.write_text(
            yaml.safe_dump({"database": {"path": str(tmp_path / "from_config.db")}}),
            encoding="utf-8",
        )
        async with await SqliteEngravaCore.from_config(yaml_path) as via_config:
            expected = (
                via_config._journal_enabled,
                via_config._access_tracking_enabled,
                via_config._ttl_check_every_n,
                via_config._vector_backend,
                type(via_config._hooks),
            )
        async with open_store(tmp_path / "opened.db") as store:
            actual = (
                store._journal_enabled,
                store._access_tracking_enabled,
                store._ttl_check_every_n,
                store._vector_backend,
                type(store._hooks),
            )
        assert actual == expected

    async def test_a_str_path_and_a_path_object_open_the_same_file(self, tmp_path: Path) -> None:
        target = tmp_path / "same.db"
        async with open_store(str(target)) as first:
            await first.create_thought(_thought("t-1"))
        async with open_store(target) as second:
            assert (await second.get_thought("t-1")) is not None


class TestOpenStoreConfig:
    """``config`` is wired; its ``database_path`` is ignored."""

    async def test_a_given_config_is_wired_and_its_path_is_ignored(self, tmp_path: Path) -> None:
        ignored = tmp_path / "ignored.db"
        opened = tmp_path / "opened.db"
        config = EngravaConfig(
            database_path=ignored,
            search=SearchConfig(default_fts_weight=0.91),
        )
        async with open_store(opened, config=config) as store:
            assert store._search_config is not None
            assert store._search_config.default_fts_weight == 0.91
        assert opened.exists()
        assert not ignored.exists()

    async def test_wal_mode_false_is_honoured(self, tmp_path: Path) -> None:
        config = EngravaConfig(database_path=tmp_path / "ignored.db", wal_mode=False)
        async with open_store(tmp_path / "rollback.db", config=config) as store:
            assert await _pragma(store, "journal_mode") == "delete"

    async def test_an_embedding_provider_is_used_verbatim(self, tmp_path: Path) -> None:
        class _Provider:
            dimension = 3
            model_name = "fixed-test-model"

            def embed(self, text: str) -> list[float]:
                del text
                return [1.0, 0.0, 0.0]

            def embed_batch(self, texts: list[str]) -> list[list[float]]:
                return [self.embed(t) for t in texts]

        provider = _Provider()
        async with open_store(tmp_path / "p.db", embedding_provider=provider) as store:
            assert store._embedding_provider is provider

    def test_the_timeout_defaults_are_the_constructors_own(self) -> None:
        constructor = inspect.signature(SqliteEngravaCore.__init__).parameters
        opener = inspect.signature(open_store).parameters
        for name in ("write_lock_acquire_timeout_seconds", "close_timeout_seconds"):
            assert opener[name].default == constructor[name].default
            assert opener[name].default is constructor[name].default

    async def test_the_timeouts_reach_the_store(self, tmp_path: Path) -> None:
        async with open_store(
            tmp_path / "t.db",
            write_lock_acquire_timeout_seconds=12.5,
            close_timeout_seconds=7.5,
        ) as store:
            assert store._close_timeout_seconds == 7.5


# ---------------------------------------------------------------------------
# 2. One async with
# ---------------------------------------------------------------------------


class TestOneAsyncWith:
    """The store is usable in the block and its connection is closed after it."""

    async def test_the_store_works_inside_and_is_closed_after(self, tmp_path: Path) -> None:
        async with open_store(tmp_path / "once.db") as store:
            assert isinstance(store, SqliteEngravaCore)
            await store.create_thought(_thought("t-1"))
            assert (await store.get_thought("t-1")) is not None
        with pytest.raises(ValueError, match="no active connection"):
            await store._db.execute("SELECT 1")

    async def test_awaiting_the_opener_is_a_type_error(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError):
            await open_store(tmp_path / "x.db")  # type: ignore[misc]  # the awaited form is not offered
        assert not (tmp_path / "x.db").exists()

    async def test_an_in_memory_database_opens(self) -> None:
        async with open_store(":memory:") as store:
            await store.create_thought(_thought("t-1"))
            assert (await store.get_thought("t-1")) is not None
            assert await _pragma(store, "user_version") == CORE_SCHEMA_HEAD_VERSION


# ---------------------------------------------------------------------------
# 3. Exit precedence (the store's own exit rules, unchanged)
# ---------------------------------------------------------------------------


class _BodyFailureError(Exception):
    """The failure a test body raises."""


def _open(kind: str, path: Path) -> object:
    """Return the opener under test for *kind*, on *path*."""
    openers: dict[str, Callable[[Path], object]] = {
        "store": open_store,
        "read_only": open_read_only,
    }
    return openers[kind](path)


@pytest.fixture(params=["store", "read_only"])
def kind(request: pytest.FixtureRequest) -> str:
    """The opener under test: the read-write opener, then the read-only one."""
    return str(request.param)


async def _prepare(path: Path) -> None:
    async with open_store(path) as store:
        await store.create_thought(_thought("t-1"))


class TestExitPrecedence:
    """A body error wins over an ordinary close failure; a cancellation never loses."""

    async def test_a_body_error_wins_and_the_close_failure_is_logged(
        self,
        kind: str,
        tmp_path: Path,
        failing_close: Callable[[], None],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        path = tmp_path / "e1.db"
        await _prepare(path)
        failing_close()
        with caplog.at_level(logging.WARNING), pytest.raises(_BodyFailureError):
            async with _open(kind, path):  # type: ignore[attr-defined]  # the opener is an async context manager
                raise _BodyFailureError
        assert any("Error closing connection" in record.getMessage() for record in caplog.records)

    async def test_a_clean_body_raises_the_close_failure(
        self, kind: str, tmp_path: Path, failing_close: Callable[[], None]
    ) -> None:
        path = tmp_path / "e2.db"
        await _prepare(path)
        failing_close()
        with pytest.raises(_CloseFailureError):
            async with _open(kind, path):  # type: ignore[attr-defined]  # the opener is an async context manager
                pass

    async def test_a_cancellation_from_close_propagates_after_a_body_error(
        self, kind: str, tmp_path: Path, cancelled_close: Callable[[], None]
    ) -> None:
        path = tmp_path / "e3.db"
        await _prepare(path)
        cancelled_close()
        with pytest.raises(asyncio.CancelledError):
            async with _open(kind, path):  # type: ignore[attr-defined]  # the opener is an async context manager
                raise _BodyFailureError

    async def test_a_cancellation_from_close_propagates_after_a_clean_body(
        self, kind: str, tmp_path: Path, cancelled_close: Callable[[], None]
    ) -> None:
        path = tmp_path / "e4.db"
        await _prepare(path)
        cancelled_close()
        with pytest.raises(asyncio.CancelledError):
            async with _open(kind, path):  # type: ignore[attr-defined]  # the opener is an async context manager
                pass


# ---------------------------------------------------------------------------
# 4. A failed open
# ---------------------------------------------------------------------------


class TestFailedOpen:
    """A failed open goes through the internal ``connect`` helper and leaves no thread error."""

    async def test_open_store_under_a_missing_directory_is_an_operational_error(
        self,
        tmp_path: Path,
        connect_spy: _ConnectSpy,
        thread_exceptions: list[threading.ExceptHookArgs],
    ) -> None:
        target = tmp_path / "no-such-dir" / "a.db"
        with pytest.raises(sqlite3.OperationalError):
            async with open_store(target):
                pytest.fail("the open must not succeed")
        assert [call[0] for call in connect_spy.calls] == [str(target)]
        await asyncio.sleep(0.2)
        assert thread_exceptions == []
        assert not target.parent.exists()

    async def test_open_store_closes_the_connection_when_the_migration_refuses(
        self, tmp_path: Path, thread_exceptions: list[threading.ExceptHookArgs]
    ) -> None:
        target = tmp_path / "newer.db"
        with sqlite3.connect(target) as raw:
            raw.execute(f"PRAGMA user_version = {CORE_SCHEMA_HEAD_VERSION + 1}")
        raw.close()
        threads_before = set(threading.enumerate())
        with pytest.raises(SchemaVersionError) as caught:
            async with open_store(target):
                pytest.fail("the open must not succeed")
        assert caught.value.reason == "newer_than_head"
        await asyncio.sleep(0.2)
        assert thread_exceptions == []
        assert set(threading.enumerate()) - threads_before == set()


# ---------------------------------------------------------------------------
# 5. Path handling
# ---------------------------------------------------------------------------

_AWKWARD_NAMES = [
    "plain.db",
    "with space.db",
    "caf\u00e9-\u65e5\u672c.db",
    "50%.db",
    "what?.db",
    "tag#1.db",
    "100%25.db",
]


class TestPathHandling:
    """A path is a path: never a URI, resolved against the working directory."""

    @pytest.mark.parametrize("name", _AWKWARD_NAMES)
    async def test_a_relative_path_creates_that_file(
        self, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        async with open_store(name) as store:
            await store.create_thought(_thought("t-1"))
        names = await asyncio.to_thread(os.listdir, tmp_path)
        assert [n for n in names if not n.endswith(("-wal", "-shm"))] == [name]

    async def test_a_file_prefixed_name_is_a_literal_file_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        async with open_store("file:literal.db") as store:
            await store.create_thought(_thought("t-1"))
        assert (tmp_path / "file:literal.db").is_file()
        assert not (tmp_path / "literal.db").exists()

    async def test_the_connection_is_handed_an_absolute_name_never_a_relative_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connect_spy: _ConnectSpy
    ) -> None:
        """A name SQLite can never read as a URI, so no SQLite build treats ``file:`` as one."""
        monkeypatch.chdir(tmp_path)
        async with open_store("file:literal.db"):
            pass
        async with open_store("plain.db"):
            pass

        assert connect_spy.calls == [
            (str(tmp_path / "file:literal.db"), {}),
            (str(tmp_path / "plain.db"), {}),
        ]

    async def test_the_in_memory_name_is_handed_over_as_it_is(
        self, connect_spy: _ConnectSpy
    ) -> None:
        async with open_store(":memory:"):
            pass

        assert connect_spy.calls == [(":memory:", {})]

    async def test_a_relative_path_resolves_against_the_working_directory_at_open_time(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        opener = open_store("rel.db")
        monkeypatch.chdir(tmp_path / "b")
        async with opener:
            pass
        assert (tmp_path / "b" / "rel.db").is_file()
        assert not (tmp_path / "a" / "rel.db").exists()


# ---------------------------------------------------------------------------
# Builders for the read-only tests
# ---------------------------------------------------------------------------

MODEL = "fixed-test-model"
DIM = 4
HARBOUR = [1.0, 0.0, 0.0, 0.0]


class FixedProvider:
    """A deterministic embedding provider that records every text it embeds."""

    dimension = DIM
    model_name = MODEL

    def __init__(self) -> None:
        self.embedded: list[str] = []

    async def embed(self, text: str) -> list[float]:
        self.embedded.append(text)
        return list(HARBOUR) if "harbour" in text.lower() else [0.0, 0.0, 0.0, 1.0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


class OpenerHooks(DefaultEngravaHooks):
    """A hooks class named in a configuration by its dotted path."""


EXTENSION_MANIFEST: ExtensionManifest | None = None
_EXTENSION_TABLE = "opener_extension_items"


@pytest.fixture
def extension_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Publish a manifest with one pending migration; return its ``module:ATTRIBUTE`` path."""
    migration = tmp_path / "001_create_items.sql"
    migration.write_text(
        f"CREATE TABLE {_EXTENSION_TABLE} (id TEXT PRIMARY KEY);", encoding="utf-8"
    )
    manifest = ExtensionManifest(
        name="opener-extension",
        version="1.0.0",
        hooks_class=DefaultEngravaHooks,
        schema_migrations=[migration],
    )
    monkeypatch.setattr(sys.modules[__name__], "EXTENSION_MANIFEST", manifest)
    return f"{__name__}:EXTENSION_MANIFEST"


def _sqlite_vec_available() -> bool:
    """Whether the sqlite-vec extension can be loaded into a connection here."""
    try:
        import sqlite_vec
    except ImportError:
        return False
    connection = sqlite3.connect(":memory:")
    try:
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
    except (AttributeError, sqlite3.OperationalError):
        return False
    finally:
        connection.close()
    return True


needs_sqlite_vec = pytest.mark.skipif(
    not _sqlite_vec_available(), reason="sqlite-vec cannot be loaded here"
)


def _edge(edge_id: str, from_id: str, to_id: str) -> EdgeRecord:
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=from_id,
        to_thought_id=to_id,
        edge_type=EdgeType.ASSOCIATED,
        weight=1.0,
        created_cycle=0,
    )


def _action(action_id: str, thought_id: str) -> ActionRecord:
    return ActionRecord(
        action_id=action_id,
        source_thought_id=thought_id,
        action_type=ActionType.TOOL_CALL,
        intent="check the tide",
        status=ActionStatus.PLANNED,
        verification_status=VerificationStatus.PENDING,
    )


#: Thought id -> (essence, stored embedding). ``t-text`` is the strongest keyword
#: match for "harbour" and has an unrelated vector; ``t-vector`` shares the query
#: vector and never says "harbour". Default weights rank ``t-vector`` first; a
#: keyword-heavy weighting ranks ``t-text`` first.
_CORPUS = {
    "t-text": ("harbour harbour harbour logbook of the harbour", [0.0, 1.0, 0.0, 0.0]),
    "t-vector": ("tide tables for the northern coast", list(HARBOUR)),
    "t-plain": ("grocery list for the week", [0.0, 0.0, 1.0, 0.0]),
}
_KEYWORD_WEIGHTS = SearchConfig(default_fts_weight=0.9, default_vector_weight=0.05)


async def _seed(
    path: Path,
    *,
    wal: bool = True,
    backend: str = "numpy",
    journal: bool = False,
) -> None:
    """Create a head database holding every kind of record, then close it."""
    config = EngravaConfig(
        database_path=path,
        wal_mode=wal,
        vector_backend=backend,
        embedding_dimension=DIM,
        journal=JournalConfig(enabled=journal),
    )
    async with open_store(path, config=config) as store:
        for thought_id, (essence, vector) in _CORPUS.items():
            await store.create_thought(_thought(thought_id, essence))
            await store.store_embedding(thought_id, vector, model_name=MODEL)
        await store.create_edge(_edge("e-1", "t-text", "t-vector"))
        await store.create_action(_action("a-1", "t-text"))


def _logical_snapshot(path: Path) -> dict[str, object]:
    """Return what a fresh connection sees: schema, metadata, rows, stamp and mode."""
    connection = sqlite3.connect(path)
    try:
        master = connection.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
        ).fetchall()
        counts: dict[str, int | None] = {}
        for kind_, name, _, _ in master:
            if kind_ != "table":
                continue
            try:
                counts[name] = connection.execute(
                    f'SELECT COUNT(*) FROM "{name}"'  # noqa: S608 -- a name read from sqlite_master
                ).fetchone()[0]
            except sqlite3.OperationalError:
                counts[name] = None  # a virtual table whose module is not loaded here
        return {
            "master": master,
            "counts": counts,
            "metadata": connection.execute("SELECT * FROM _metadata ORDER BY 1").fetchall(),
            "thoughts": connection.execute("SELECT * FROM thought ORDER BY thought_id").fetchall(),
            "user_version": connection.execute("PRAGMA user_version").fetchone()[0],
            "journal_mode": connection.execute("PRAGMA journal_mode").fetchone()[0],
        }
    finally:
        connection.close()


_WRITE_STATEMENT = re.compile(
    r"^\s*(INSERT|UPDATE|DELETE|REPLACE|CREATE|DROP|ALTER|COMMIT|END|BEGIN|SAVEPOINT|RELEASE"
    r"|ROLLBACK|VACUUM|REINDEX|ANALYZE)\b|^\s*PRAGMA\s+(\w+\.)?(journal_mode|user_version\s*=)",
    re.IGNORECASE,
)


def _normalised(statement: str) -> str:
    """Return *statement* upper-cased with its whitespace removed, for a literal comparison."""
    return "".join(statement.upper().split())


def _write_statements(statements: list[str]) -> list[str]:
    """Return the traced statements that write, switch the journal, or end a transaction."""
    return [text for text in statements if _WRITE_STATEMENT.match(text)]


@pytest.fixture
def setup_calls(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Count every call to a setup step a read-only open must never reach."""
    calls: Counter[str] = Counter()

    def watch(owner: type, name: str) -> None:
        real = getattr(owner, name)

        async def counted(*args: object, **kwargs: object) -> object:
            calls[name] += 1
            return await real(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)

    watch(SqliteEngravaCore, "ensure_schema")
    watch(SqliteEngravaCore, "verify_embedding_model")
    watch(SqliteEngravaCore, "_ensure_embedding_model_lock")
    watch(SqliteEngravaCore, "verify_journal")
    watch(ExtensionMigrationRunner, "apply_pending")
    watch(SqliteVecSearchBackend, "ensure_index")
    watch(SqliteVecSearchBackend, "prepare_index")
    watch(SqliteVecSearchBackend, "sync_embeddings")
    watch(SqliteVecSearchBackend, "upsert_embedding")
    return calls


# ---------------------------------------------------------------------------
# 4 and 5, read-only half: a failed open, and the path the connection receives
# ---------------------------------------------------------------------------


class TestFailedReadOnlyOpen:
    """A failed read-only open is a ``ReadOnlyOpenError`` that went through ``connect``."""

    async def test_a_path_under_a_missing_directory_is_a_read_only_open_error(
        self,
        tmp_path: Path,
        connect_spy: _ConnectSpy,
        thread_exceptions: list[threading.ExceptHookArgs],
    ) -> None:
        target = tmp_path / "no-such-dir" / "a.db"
        with pytest.raises(ReadOnlyOpenError, match="does not exist") as caught:
            async with open_read_only(target):
                pytest.fail("the open must not succeed")
        assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
        assert len(connect_spy.calls) == 1
        assert connect_spy.calls[0][1] == {"uri": True}
        await asyncio.sleep(0.2)
        assert thread_exceptions == []
        assert not target.parent.exists()

    async def test_a_schema_refusal_closes_the_connection_and_leaves_no_thread_error(
        self, tmp_path: Path, thread_exceptions: list[threading.ExceptHookArgs]
    ) -> None:
        target = tmp_path / "behind.db"
        await _seed(target)
        _stamp(target, CORE_SCHEMA_HEAD_VERSION - 1)
        threads_before = set(threading.enumerate())
        with pytest.raises(SchemaVersionError):
            async with open_read_only(target):
                pytest.fail("the open must not succeed")
        await asyncio.sleep(0.2)
        assert thread_exceptions == []
        assert set(threading.enumerate()) - threads_before == set()


class TestReadOnlyPathHandling:
    """The read-only connect gets a percent-encoded ``mode=ro`` URI and nothing else."""

    @pytest.mark.parametrize("name", _AWKWARD_NAMES)
    async def test_a_relative_path_is_created_by_one_opener_and_read_by_the_other(
        self,
        name: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        connect_spy: _ConnectSpy,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        async with open_store(name) as store:
            await store.create_thought(_thought("t-1"))
        connect_spy.calls.clear()
        async with open_read_only(name) as view:
            assert (await view.get_thought("t-1")) is not None

        ((target, kwargs),) = connect_spy.calls
        assert kwargs == {"uri": True}
        parts = urlsplit(target)
        assert parts.scheme == "file"
        assert parts.query == "mode=ro"
        assert parts.fragment == ""
        assert "immutable=" not in target
        assert unquote(parts.path) == str((tmp_path / name).resolve())

    async def test_a_file_prefixed_name_is_a_literal_file_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        async with open_store("file:literal.db") as store:
            await store.create_thought(_thought("t-1"))
        async with open_read_only("file:literal.db") as view:
            assert (await view.get_thought("t-1")) is not None
        with pytest.raises(ReadOnlyOpenError):
            async with open_read_only("literal.db"):
                pytest.fail("the file-prefixed name must not be read as a URI")

    @pytest.mark.parametrize("name", ["file:what?.db", "file:tag#1.db", "file:50%.db"])
    async def test_a_file_prefixed_name_with_uri_characters_is_read_back_whole(
        self, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        async with open_store(name) as store:
            await store.create_thought(_thought("t-1"))
        names = await asyncio.to_thread(os.listdir, tmp_path)
        assert [n for n in names if not n.endswith(("-wal", "-shm"))] == [name]
        async with open_read_only(name) as view:
            assert (await view.get_thought("t-1")) is not None

    async def test_the_memory_database_is_refused(self) -> None:
        with pytest.raises(ValueError, match=":memory:"):
            async with open_read_only(":memory:"):
                pytest.fail("the open must not succeed")


def _stamp(path: Path, version: int) -> None:
    """Stamp *path* with a ``user_version`` without touching anything else."""
    connection = sqlite3.connect(path)
    try:
        connection.execute(f"PRAGMA user_version = {version}")
        connection.commit()
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# 6 and 7. The view, and never creating a file
# ---------------------------------------------------------------------------


class TestReadOnlyYieldsTheView:
    """``open_read_only`` yields a ``ReadOnlyEngrava`` whose reads stage nothing."""

    async def test_it_yields_the_view_and_refuses_one_write_per_family(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "view.db"
        await _seed(path)
        async with open_read_only(path) as view:
            assert isinstance(view, ReadOnlyEngrava)
            assert not isinstance(view, SqliteEngravaCore)
            writes: list[Awaitable[object]] = [
                view.create_thought(_thought("t-new")),
                view.update_thought("t-text", essence="changed"),
                view.delete_thought("t-text"),
                view.create_edge(_edge("e-new", "t-text", "t-plain")),
                view.create_action(_action("a-new", "t-text")),
                view.store_embedding("t-text", list(HARBOUR), model_name=MODEL),
                view.run_hygiene(current_cycle=1),
                view.flush_access_buffer(),
            ]
            for write in writes:
                with pytest.raises(ReadOnlyViolationError):
                    await write
        assert _logical_snapshot(path)["counts"]["thought"] == len(_CORPUS)  # type: ignore[index]  # a dict of counts

    async def test_reads_leave_access_count_unchanged(self, tmp_path: Path) -> None:
        path = tmp_path / "access.db"
        await _seed(path)
        before = _logical_snapshot(path)["thoughts"]
        config = EngravaConfig(
            database_path=path, dreaming=DreamingConfig(enabled=True, access_tracking_enabled=True)
        )
        provider = FixedProvider()
        async with open_read_only(path, config=config, embedding_provider=provider) as view:
            assert (await view.get_thought("t-text")) is not None
            result = await view.search_hybrid("harbour")
            assert result.results
            assert not view._inner._access_buffer
        assert _logical_snapshot(path)["thoughts"] == before

    async def test_a_missing_path_is_refused_and_creates_nothing(self, tmp_path: Path) -> None:
        target = tmp_path / "absent.db"
        with pytest.raises(ReadOnlyOpenError, match="does not exist"):
            async with open_read_only(target):
                pytest.fail("the open must not succeed")
        assert _names(tmp_path) == []


# ---------------------------------------------------------------------------
# 8. Never writes
# ---------------------------------------------------------------------------

_JOURNALS = ["rollback", "wal", "wal-with-another-connection"]
_BACKENDS = [
    "numpy",
    pytest.param("sqlite-vec", marks=needs_sqlite_vec),
]


@contextlib.contextmanager
def _another_connection_holding(path: Path, *, hold: bool) -> Iterator[None]:
    """Keep a second connection open on *path* (inside a read transaction) while the body runs."""
    if not hold:
        yield
        return
    holder = sqlite3.connect(path, isolation_level=None)
    try:
        holder.execute("BEGIN")
        holder.execute("SELECT COUNT(*) FROM thought").fetchone()
        yield
    finally:
        holder.close()


def _everything_configured(path: Path, *, backend: str, manifest: str) -> EngravaConfig:
    """A configuration that turns on every setting that could tempt a reader to write."""
    return EngravaConfig(
        database_path=path,
        hooks_class=f"{__name__}.OpenerHooks",
        vector_backend=backend,
        embedding_dimension=DIM,
        journal=JournalConfig(enabled=True, verify_on_open=True),
        dreaming=DreamingConfig(enabled=True, access_tracking_enabled=True),
        ttl=TTLConfig(check_every_n_operations=1, default_ttl_seconds=3600),
        search=_KEYWORD_WEIGHTS,
        extension_manifest_paths=[manifest],
    )


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("journal", _JOURNALS)
class TestReadOnlyNeverWrites:
    """With every write-capable setting on, a read-only open leaves the file as it was."""

    async def test_no_write_statement_and_no_setup_step(
        self,
        *,
        journal: str,
        backend: str,
        tmp_path: Path,
        extension_manifest: str,
        connect_spy: _ConnectSpy,
        setup_calls: Counter[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        path = tmp_path / "never.db"
        await _seed(path, wal=journal != "rollback", backend=backend, journal=True)
        before = _logical_snapshot(path)
        setup_calls.clear()
        connect_spy.statements.clear()
        provider = FixedProvider()
        config = _everything_configured(path, backend=backend, manifest=extension_manifest)
        with (
            _another_connection_holding(path, hold=journal == "wal-with-another-connection"),
            caplog.at_level(logging.INFO),
        ):
            async with open_read_only(path, config=config, embedding_provider=provider) as view:
                inner = view._inner
                assert isinstance(inner, SqliteEngravaCore)
                assert type(inner._hooks).__name__ == "OpenerHooks"
                assert inner._ttl_check_every_n == 0
                assert inner._access_tracking_enabled is False
                # A seeded sqlite-vec index is current, so the read-only store binds it.
                assert (inner._vector_backend is not None) is (backend == "sqlite-vec")
                hybrid = await view.search_hybrid("harbour")
                fetched = await view.get_thought("t-vector")
                listed = await view.list_thoughts(limit=10)
                counted = await view.count_thoughts()
                assert not inner._access_buffer

        assert _write_statements(connect_spy.statements) == []
        assert connect_spy.statements, "the statement trace saw nothing"
        settings = [_normalised(text) for text in connect_spy.statements[:4]]
        assert settings == [
            "PRAGMAFOREIGN_KEYS=ON",
            "PRAGMASYNCHRONOUS=NORMAL",
            "PRAGMABUSY_TIMEOUT=5000",
            "PRAGMAQUERY_ONLY=ON",
        ]
        assert _normalised(connect_spy.statements[4]) == "PRAGMAUSER_VERSION", (
            "the stamped version is the first read of the file"
        )
        assert setup_calls["ensure_schema"] == 0
        assert setup_calls["apply_pending"] == 0
        assert setup_calls["verify_embedding_model"] == 0
        assert setup_calls["_ensure_embedding_model_lock"] == 0
        assert setup_calls["ensure_index"] == 0
        assert setup_calls["sync_embeddings"] == 0
        assert setup_calls["prepare_index"] == 0
        assert setup_calls["upsert_embedding"] == 0
        assert setup_calls["verify_journal"] == 1, "journal.verify_on_open is applied (it reads)"

        assert _logical_snapshot(path) == before
        assert fetched is not None
        assert {t.thought_id for t in listed} == set(_CORPUS)
        assert counted == len(_CORPUS)
        assert provider.embedded == ["harbour"]
        ranked = [thought_id for thought_id, _ in hybrid.results]
        assert ranked[0] == "t-text", "the keyword-heavy weights decide the order"

    async def test_the_non_default_weights_change_the_order(
        self, journal: str, backend: str, tmp_path: Path
    ) -> None:
        """The fixture discriminates: default weights rank the vector match first."""
        path = tmp_path / "order.db"
        await _seed(path, wal=journal != "rollback", backend=backend)
        provider = FixedProvider()
        async with open_read_only(path, embedding_provider=provider) as view:
            default_order = [i for i, _ in (await view.search_hybrid("harbour")).results]
        config = EngravaConfig(database_path=path, search=_KEYWORD_WEIGHTS)
        async with open_read_only(path, config=config, embedding_provider=provider) as view:
            keyword_order = [i for i, _ in (await view.search_hybrid("harbour")).results]
        assert default_order[0] == "t-vector"
        assert keyword_order[0] == "t-text"


@pytest.mark.parametrize("wal", [False, True], ids=["rollback", "wal"])
class TestEveryReadThroughTheViewIsFreeOfWrites:
    """No read the view forwards sends a write statement, however it is called."""

    async def test_all_the_reads_leave_the_trace_clean(
        self, wal: bool, tmp_path: Path, connect_spy: _ConnectSpy
    ) -> None:
        path = tmp_path / "reads.db"
        await _seed(path, wal=wal)
        await _seed_reflection(path)
        connect_spy.statements.clear()
        before = _logical_snapshot(path)
        provider = FixedProvider()
        async with open_read_only(path, embedding_provider=provider) as view:
            await view.get_thought("t-text")
            await view.get_thought_versioned("t-text")
            await view.list_thoughts(limit=10)
            await view.count_thoughts()
            await view.recall("harbour")
            await view.search_hybrid("harbour", include_reflections=False)
            await view.search_fts("harbour")
            await view.search_similar(list(HARBOUR))
            await view.search_reflections_only("harbour", list(HARBOUR))
            await view.get_edges("t-text", limit=3)
            await view.list_edges()
            await view.get_embedding("t-text")
            await view.get_actions("t-text")
            await view.metrics()
            await view.max_cycle()
            await view.consolidated_member_ids("r-1")
            await view.consolidated_source_statuses("r-1")
            await view.reflections_consolidated_from("t-text")
            await view.thought_exists_by_source(
                source="dreaming:abc", thought_type_value="REFLECTION"
            )
            await view.execute_mindql(parse("FIND thoughts"))
        assert connect_spy.statements
        assert _write_statements(connect_spy.statements) == []
        assert _logical_snapshot(path) == before


class TestTheSpiesCanSeeAWrite:
    """The controls: the same spies fire on the read-write opener."""

    async def test_open_store_is_seen_writing_and_migrating(
        self, tmp_path: Path, connect_spy: _ConnectSpy, setup_calls: Counter[str]
    ) -> None:
        async with open_store(tmp_path / "control.db") as store:
            await store.create_thought(_thought("t-1"))
        kinds = {
            re.match(r"\s*(\w+)", text).group(1).upper()
            for text in _write_statements(connect_spy.statements)
        }  # type: ignore[union-attr]  # every traced statement starts with a word
        assert {"INSERT", "CREATE", "PRAGMA"} <= kinds
        assert any(text.strip().upper().startswith("COMMIT") for text in connect_spy.statements)
        assert setup_calls["ensure_schema"] == 1


# ---------------------------------------------------------------------------
# 9. The vector backend
# ---------------------------------------------------------------------------

_RE_EMBEDDED = [0.0, 0.0, 0.6, 0.8]
_ADDED = [0.5, 0.5, 0.5, 0.5]
_INDEX_SCENARIOS = ["complete", "empty-index", "stale-index"]


async def _numpy_writer(path: Path, work: Callable[[SqliteEngravaCore], Awaitable[None]]) -> None:
    """Run *work* on a NumPy-backend writer, which never touches an sqlite-vec index."""
    config = EngravaConfig(database_path=path, vector_backend="numpy", embedding_dimension=DIM)
    async with open_store(path, config=config) as writer:
        await work(writer)


async def _build_index_scenario(path: Path, scenario: str) -> dict[str, list[float]]:
    """Build one of the three sqlite-vec states; return the current vector of each thought."""
    current = {thought_id: list(vector) for thought_id, (_, vector) in _CORPUS.items()}
    if scenario == "complete":
        await _seed(path, backend="sqlite-vec")
        return current
    if scenario == "empty-index":
        config = EngravaConfig(
            database_path=path, vector_backend="sqlite-vec", embedding_dimension=DIM
        )
        async with open_store(path, config=config):
            pass  # the open creates the empty index table: an interrupted setup
        await _numpy_writer(path, _store_corpus)
        return current
    await _seed(path, backend="sqlite-vec")

    async def drift(writer: SqliteEngravaCore) -> None:
        await writer.create_thought(_thought("t-added", "a late addition"))
        await writer.store_embedding("t-added", list(_ADDED), model_name=MODEL)
        await writer.store_embedding("t-vector", list(_RE_EMBEDDED), model_name=MODEL)

    await _numpy_writer(path, drift)
    current["t-added"] = list(_ADDED)
    current["t-vector"] = list(_RE_EMBEDDED)
    return current


async def _store_corpus(writer: SqliteEngravaCore) -> None:
    for thought_id, (essence, vector) in _CORPUS.items():
        await writer.create_thought(_thought(thought_id, essence))
        await writer.store_embedding(thought_id, vector, model_name=MODEL)


@needs_sqlite_vec
@pytest.mark.parametrize("scenario", _INDEX_SCENARIOS)
class TestReadOnlyVectorBackend:
    """A read-only open binds the index, and each search leaves a stale one for NumPy."""

    async def test_searches_are_right_whatever_state_the_index_is_in(
        self,
        scenario: str,
        tmp_path: Path,
        setup_calls: Counter[str],
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path = tmp_path / "vec.db"
        current = await _build_index_scenario(path, scenario)
        before = _logical_snapshot(path)
        setup_calls.clear()
        config = EngravaConfig(
            database_path=path, vector_backend="sqlite-vec", embedding_dimension=DIM
        )
        with caplog.at_level(logging.INFO):
            async with open_read_only(path, config=config) as view:
                backend = view._inner._vector_backend
                assert backend is not None
                assert backend.tracked is True
                numpy_searches = 0
                real_numpy = view._inner._retrieval._search_similar_numpy

                async def counting(*args: object, **kwargs: object) -> object:
                    nonlocal numpy_searches
                    numpy_searches += 1
                    return await real_numpy(*args, **kwargs)  # type: ignore[arg-type]

                monkeypatch.setattr(view._inner._retrieval, "_search_similar_numpy", counting)
                for thought_id, vector in current.items():
                    hits = await view.search_similar(vector, top_k=1)
                    assert [hit[0] for hit in hits] == [thought_id], thought_id
                    assert hits[0][1] == pytest.approx(1.0)

        # A current index answers every search; a stale or empty one answers none.
        assert numpy_searches == (0 if scenario == "complete" else len(current))
        assert setup_calls["ensure_index"] == 0
        assert setup_calls["sync_embeddings"] == 0
        assert setup_calls["prepare_index"] == 0
        assert setup_calls["upsert_embedding"] == 0
        assert not [r for r in caplog.records if "NumPy vector backend" in r.getMessage()]
        assert _logical_snapshot(path) == before

    async def test_numpy_configured_logs_nothing_about_the_backend(
        self, scenario: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = tmp_path / "vec.db"
        await _build_index_scenario(path, scenario)
        with caplog.at_level(logging.INFO):
            async with open_read_only(path):
                pass
        assert not [r for r in caplog.records if "NumPy vector backend" in r.getMessage()]


# ---------------------------------------------------------------------------
# 10. Permissions (run only where the filesystem enforces them)
# ---------------------------------------------------------------------------


def _filesystem_enforces_permissions(directory: Path) -> bool:
    """Whether a file can be created in a directory with mode 0555 here (it must not)."""
    probe = directory / "permission-probe"
    probe.mkdir()
    probe.chmod(0o555)
    try:
        (probe / "created").write_text("x", encoding="utf-8")
    except PermissionError:
        return True
    finally:
        probe.chmod(0o755)
    return False


@contextlib.contextmanager
def _locked_down(directory: Path) -> Iterator[None]:
    """Make *directory* unwritable and its files read-only; restore both in ``finally``."""
    files = [entry for entry in directory.iterdir() if entry.is_file()]
    try:
        for entry in files:
            if entry.suffix == ".db":
                entry.chmod(0o444)
        directory.chmod(0o555)
        yield
    finally:
        directory.chmod(0o755)
        for entry in directory.iterdir():
            if entry.is_file():
                entry.chmod(0o644)


@pytest.fixture
def locked_directory(tmp_path: Path) -> Path:
    """A directory for a permission test; skips where permissions are not enforced."""
    if not _filesystem_enforces_permissions(tmp_path):
        pytest.skip("this filesystem does not enforce directory permissions (running as root?)")
    directory = tmp_path / "locked"
    directory.mkdir()
    return directory


def _names(directory: Path) -> list[str]:
    """Return the sorted names of the entries in *directory*."""
    return sorted(entry.name for entry in directory.iterdir())


def _sidecars(directory: Path) -> list[str]:
    return [name for name in _names(directory) if name.endswith(("-wal", "-shm"))]


class TestReadOnlyPermissions:
    """A database in a directory this process cannot write."""

    async def test_a_read_only_rollback_journal_database_reads(
        self, locked_directory: Path
    ) -> None:
        path = locked_directory / "rollback.db"
        await _seed(path, wal=False)
        with _locked_down(locked_directory):
            assert not os.access(locked_directory, os.W_OK)
            async with open_read_only(path) as view:
                assert (await view.get_thought("t-text")) is not None
                assert len(await view.list_thoughts(limit=10)) == len(_CORPUS)
        assert stat.S_IMODE(path.stat().st_mode) == 0o644

    async def test_a_wal_database_without_its_shared_memory_file_is_refused(
        self, locked_directory: Path
    ) -> None:
        path = locked_directory / "wal.db"
        await _seed(path, wal=True)
        assert _sidecars(locked_directory) == [], "a clean close leaves no -shm or -wal"
        with _locked_down(locked_directory), pytest.raises(ReadOnlyOpenError) as caught:
            async with open_read_only(path):
                pytest.fail("the open must not succeed")
        message = str(caught.value)
        assert "-shm" in message
        assert "WAL" in message
        assert "not writable" in message
        assert "rollback journal" in message
        assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
        assert _sidecars(locked_directory) == []

    async def test_the_same_database_reads_while_a_writer_holds_it_open(
        self, locked_directory: Path
    ) -> None:
        path = locked_directory / "wal.db"
        await _seed(path, wal=True)
        writer = sqlite3.connect(path)
        try:
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("SELECT COUNT(*) FROM thought").fetchone()
            assert _sidecars(locked_directory), "the writer's connection created the sidecars"
            with _locked_down(locked_directory):
                async with open_read_only(path) as view:
                    assert len(await view.list_thoughts(limit=10)) == len(_CORPUS)
        finally:
            writer.close()

    async def test_an_immutable_fallback_is_never_used(
        self, locked_directory: Path, connect_spy: _ConnectSpy
    ) -> None:
        path = locked_directory / "wal.db"
        await _seed(path, wal=True)
        connect_spy.calls.clear()
        with _locked_down(locked_directory), pytest.raises(ReadOnlyOpenError):
            async with open_read_only(path):
                pytest.fail("the open must not succeed")
        assert len(connect_spy.calls) == 1
        assert urlsplit(connect_spy.calls[0][0]).query == "mode=ro"


# ---------------------------------------------------------------------------
# 11. The schema gate
# ---------------------------------------------------------------------------


class TestReadOnlySchemaGate:
    """A read-only open reads the stamp first and refuses anything but head."""

    @pytest.mark.parametrize("behind_by", [1, CORE_SCHEMA_HEAD_VERSION])
    async def test_a_schema_behind_head_is_refused_and_left_unchanged(
        self, behind_by: int, tmp_path: Path, setup_calls: Counter[str]
    ) -> None:
        path = tmp_path / "behind.db"
        await _seed(path)
        stamp = CORE_SCHEMA_HEAD_VERSION - behind_by
        _stamp(path, stamp)
        before = _logical_snapshot(path)
        setup_calls.clear()
        with pytest.raises(SchemaVersionError) as caught:
            async with open_read_only(path):
                pytest.fail("the open must not succeed")
        assert caught.value.reason == "behind_head_read_only"
        assert caught.value.current_version == stamp
        message = str(caught.value)
        assert f"user_version={stamp}" in message
        assert f"v{CORE_SCHEMA_HEAD_VERSION}" in message
        assert setup_calls["ensure_schema"] == 0
        assert _logical_snapshot(path) == before
        assert before["user_version"] == stamp

    async def test_a_schema_above_head_is_refused_and_left_unchanged(self, tmp_path: Path) -> None:
        path = tmp_path / "ahead.db"
        await _seed(path)
        _stamp(path, CORE_SCHEMA_HEAD_VERSION + 1)
        before = _logical_snapshot(path)
        with pytest.raises(SchemaVersionError) as caught:
            async with open_read_only(path):
                pytest.fail("the open must not succeed")
        assert caught.value.reason == "newer_than_head"
        assert caught.value.current_version == CORE_SCHEMA_HEAD_VERSION + 1
        assert _logical_snapshot(path) == before

    async def test_a_head_database_opens(self, tmp_path: Path) -> None:
        path = tmp_path / "head.db"
        await _seed(path)
        async with open_read_only(path) as view:
            assert (await view.get_thought("t-text")) is not None

    async def test_the_read_only_open_does_not_migrate_where_the_read_write_open_does(
        self, tmp_path: Path
    ) -> None:
        """The control: the behind database is one the read-write opener brings to head."""
        path = tmp_path / "behind.db"
        await _seed(path)
        _stamp(path, CORE_SCHEMA_HEAD_VERSION - 1)
        with pytest.raises(SchemaVersionError):
            async with open_read_only(path):
                pytest.fail("the open must not succeed")
        assert _logical_snapshot(path)["user_version"] == CORE_SCHEMA_HEAD_VERSION - 1
        async with open_store(path):
            pass
        assert _logical_snapshot(path)["user_version"] == CORE_SCHEMA_HEAD_VERSION
        async with open_read_only(path) as view:
            assert (await view.get_thought("t-text")) is not None


# ---------------------------------------------------------------------------
# 12. The view: the added reads, and the store's full keyword set
# ---------------------------------------------------------------------------


async def _seed_reflection(path: Path) -> None:
    """Add two REFLECTIONs (the first consolidated from two sources) and an expired note."""
    async with open_store(path) as store:
        expired = _thought("t-old", "an expired note").model_copy(
            update={"expires_at": "2000-01-01T00:00:00+00:00"}
        )
        await store.create_thought(expired)
        for reflection_id, vector, metadata in (
            ("r-1", list(HARBOUR), {}),
            ("r-2", [0.6, 0.8, 0.0, 0.0], {"topic": "tide"}),
        ):
            await store.create_thought(
                _thought(reflection_id, "a reflection on the harbour").model_copy(
                    update={
                        "thought_type": ThoughtType.REFLECTION,
                        "source": "dreaming:abc" if reflection_id == "r-1" else "dreaming:def",
                        "source_type": KnowledgeSource.DREAMING,
                        "metadata": metadata,
                    }
                )
            )
            await store.store_embedding(reflection_id, vector, model_name=MODEL)
        for source_id in ("t-text", "t-vector"):
            await store.create_edge(
                EdgeRecord(
                    edge_id=f"cf-{source_id}",
                    from_thought_id="r-1",
                    to_thought_id=source_id,
                    edge_type=EdgeType.CONSOLIDATED_FROM,
                    weight=1.0,
                    created_cycle=0,
                )
            )


class TestTheViewForwardsTheAddedReads:
    """Each added read returns what the store returns."""

    async def test_every_added_read_matches_the_store(self, tmp_path: Path) -> None:
        path = tmp_path / "reads.db"
        await _seed(path)
        await _seed_reflection(path)
        tide = MetadataFilter([FieldPredicate("$.topic", FieldOp.EQ, "tide")])
        async with open_store(path) as store, open_read_only(path) as view:
            total = len(_CORPUS) + 2
            assert await view.count_thoughts() == await store.count_thoughts() == total
            assert (
                await view.count_thoughts(thought_type="REFLECTION", priority="P3")
                == await store.count_thoughts(thought_type="REFLECTION", priority="P3")
                == 2
            )
            assert (
                await view.count_thoughts(filters=tide)
                == await store.count_thoughts(filters=tide)
                == 1
            )
            assert (
                await view.count_thoughts(lifecycle_status="ARCHIVED")
                == await store.count_thoughts(lifecycle_status="ARCHIVED")
                == 0
            )
            assert await view.count_thoughts(include_expired=True) == total + 1
            assert await store.count_thoughts(include_expired=True) == total + 1
            assert await view.consolidated_member_ids("r-1") == await store.consolidated_member_ids(
                "r-1"
            )
            assert sorted(await view.consolidated_member_ids("r-1")) == ["t-text", "t-vector"]
            assert await view.consolidated_source_statuses("r-1") == ["ACTIVE", "ACTIVE"]
            assert await view.reflections_consolidated_from("t-text") == ["r-1"]
            assert await view.reflections_consolidated_from("t-plain") == []
            for source, expected in (("dreaming:abc", True), ("dreaming:other", False)):
                assert (
                    await view.thought_exists_by_source(
                        source=source, thought_type_value="REFLECTION"
                    )
                    is await store.thought_exists_by_source(
                        source=source, thought_type_value="REFLECTION"
                    )
                    is expected
                )
            assert not await view.thought_exists_by_source(
                source="dreaming:abc", thought_type_value="OBSERVATION"
            )
            via_view = await view.search_reflections_only("harbour", list(HARBOUR), top_k=5)
            direct = await store.search_reflections_only("harbour", list(HARBOUR), top_k=5)
            assert via_view == direct
            assert [thought_id for thought_id, _ in via_view.results] == ["r-1", "r-2"]
            one = await view.search_reflections_only("harbour", list(HARBOUR), top_k=1)
            assert one == await store.search_reflections_only("harbour", list(HARBOUR), top_k=1)
            assert [thought_id for thought_id, _ in one.results] == ["r-1"]

    async def test_the_two_counters_read_the_stores_counters(self, tmp_path: Path) -> None:
        path = tmp_path / "counters.db"
        await _seed(path)
        async with open_read_only(path) as view:
            assert view.vector_arm_degradation_count == 0
            assert view.fts_match_failure_count == 0
            await view.search_similar([0.0, 0.0, 0.0, 0.0])
            assert view.vector_arm_degradation_count == 1
            await view.search_fts('"unbalanced')
            assert view.fts_match_failure_count == view._inner.fts_match_failure_count
            assert view.vector_arm_degradation_count == view._inner.vector_arm_degradation_count

    async def test_the_counters_cannot_be_assigned_through_the_view(self, tmp_path: Path) -> None:
        path = tmp_path / "counters.db"
        await _seed(path)
        async with open_read_only(path) as view:
            with pytest.raises(AttributeError):
                view.fts_match_failure_count = 5  # type: ignore[misc]  # a read-only property


class TestTheMcpServersNineCalls:
    """The nine reads engrava-mcp's read-only mode makes, with the keywords it passes."""

    async def test_each_call_succeeds_against_the_view(self, tmp_path: Path) -> None:
        path = tmp_path / "nine.db"
        await _seed(path)
        provider = FixedProvider()
        async with open_read_only(path, embedding_provider=provider) as view:
            assert (await view.get_thought("t-text")) is not None
            assert len(await view.list_thoughts(limit=10, offset=0, include_expired=False)) == 3
            hybrid = await view.search_hybrid(
                "harbour",
                top_k=5,
                include_reflections=False,
                recency_now=None,
                include_archived=False,
            )
            assert hybrid.results
            assert await view.search_fts("harbour", top_k=5)
            assert await view.count_thoughts() == len(_CORPUS)
            assert (await view.metrics()) is not None
            assert len(await view.get_edges("t-text", direction="BOTH", limit=5)) == 1
            assert await view.get_edges("t-text", direction="OUT", limit=0) == []
            assert (
                len(await view.list_edges(edge_type=None, source=None, filters=None, limit=10)) == 1
            )
            result = await view.execute_mindql(parse("FIND thoughts"))
            assert result is not None

    async def test_the_extra_search_keywords_reach_the_store(self, tmp_path: Path) -> None:
        path = tmp_path / "keywords.db"
        await _seed(path)
        await _seed_reflection(path)
        provider = FixedProvider()
        async with open_store(path, embedding_provider=provider) as store:
            expected = await store.search_hybrid(
                "harbour", priority_weight=0.0, graph_weight=0.0, reflection_boost=0.0
            )
        async with open_read_only(path, embedding_provider=provider) as view:
            actual = await view.search_hybrid(
                "harbour", priority_weight=0.0, graph_weight=0.0, reflection_boost=0.0
            )
            without = await view.search_hybrid("harbour", include_reflections=False)
            with_reflections = await view.search_hybrid("harbour", include_reflections=True)
        assert actual == expected
        assert "r-1" not in [thought_id for thought_id, _ in without.results]
        assert "r-1" in [thought_id for thought_id, _ in with_reflections.results]


# ---------------------------------------------------------------------------
# 12. Signature parity: the view cannot drift from the store again
# ---------------------------------------------------------------------------


def _forwarded_reads() -> list[str]:
    """Every read the view forwards: the read protocol's, plus the view module's declared extras."""
    declared = {
        name
        for klass in EngravaReadProtocol.__mro__
        for name in vars(klass)
        if not name.startswith("_")
    }
    return sorted(declared | _READS_BEYOND_THE_READ_PROTOCOL)


def _public_parameters(function: Callable[..., object]) -> dict[str, tuple[str, object]]:
    """Map each parameter name to its kind and default; a leading-underscore one is internal."""
    return {
        name: (parameter.kind.name, parameter.default)
        for name, parameter in inspect.signature(function).parameters.items()
        if name != "self" and not name.startswith("_")
    }


class TestSignatureParity:
    """A forwarded read accepts exactly the keywords of the store method it forwards."""

    def test_the_forwarded_reads_are_found(self) -> None:
        reads = _forwarded_reads()
        assert {"search_hybrid", "get_edges", "count_thoughts", "execute_mindql"} <= set(reads)
        assert len(reads) >= 20

    @pytest.mark.parametrize("name", _forwarded_reads())
    def test_the_view_has_the_stores_parameters(self, name: str) -> None:
        view_parameters = _public_parameters(getattr(ReadOnlyEngrava, name))
        store_parameters = _public_parameters(getattr(SqliteEngravaCore, name))
        assert view_parameters == store_parameters

    def test_the_comparison_sees_a_dropped_keyword(self) -> None:
        """The counter-case: a view method that lost a keyword compares unequal."""

        async def search_hybrid(self: object, query_text: str) -> None:
            """A view method that dropped everything but the query."""

        assert _public_parameters(search_hybrid) != _public_parameters(
            SqliteEngravaCore.search_hybrid
        )

    @pytest.mark.parametrize(
        "name", sorted(["fts_match_failure_count", "vector_arm_degradation_count"])
    )
    def test_the_counters_are_properties_on_both(self, name: str) -> None:
        assert isinstance(getattr(ReadOnlyEngrava, name), property)
        assert isinstance(getattr(SqliteEngravaCore, name), property)


# ---------------------------------------------------------------------------
# 13. Exports and exceptions
# ---------------------------------------------------------------------------


class TestExportsAndExceptions:
    """The new names are public, and the exceptions survive a pickle round-trip."""

    @pytest.mark.parametrize("name", ["open_store", "open_read_only", "ReadOnlyOpenError"])
    def test_the_name_is_exported_and_importable(self, name: str) -> None:
        assert name in engrava.__all__
        assert hasattr(engrava, name)

    def test_read_only_open_error_is_an_engrava_error_that_pickles(self) -> None:
        original = ReadOnlyOpenError("cannot open it read-only")
        assert isinstance(original, engrava.EngravaError)
        restored = pickle.loads(pickle.dumps(original))  # noqa: S301 -- round-trip of an object built here
        assert type(restored) is ReadOnlyOpenError
        assert restored.args == original.args
        assert restored.message == original.message

    def test_the_behind_head_refusal_pickles_with_all_its_fields(self) -> None:
        original = SchemaVersionError.behind_head_read_only(5, 9)
        restored = pickle.loads(pickle.dumps(original))  # noqa: S301 -- round-trip of an object built here
        assert type(restored) is SchemaVersionError
        assert restored.reason == "behind_head_read_only"
        assert restored.current_version == 5
        assert str(restored) == str(original)

    def test_the_behind_head_refusal_names_both_versions_and_the_way_out(self) -> None:
        text = str(SchemaVersionError.behind_head_read_only(5, 9))
        assert "user_version=5" in text
        assert "v9" in text
        assert "read-write" in text
        assert "engrava migrate" in text

    @pytest.mark.parametrize(
        "make",
        [
            lambda: SchemaVersionError.populated_sub_floor(1, 2),
            lambda: SchemaVersionError.stale_shape_sub_floor(1, 2),
            lambda: SchemaVersionError.newer_than_head(30, 29),
        ],
    )
    def test_the_other_reasons_pickle_too(self, make: Callable[[], SchemaVersionError]) -> None:
        original = make()
        restored = pickle.loads(pickle.dumps(original))  # noqa: S301 -- round-trip of an object built here
        assert (restored.reason, restored.current_version) == (
            original.reason,
            original.current_version,
        )
