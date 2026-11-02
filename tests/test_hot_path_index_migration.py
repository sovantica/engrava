"""Schema migration tests for the hot-path indexes (core-13 -> core-14).

Exercises ``_migrate_core_v13_to_v14`` directly (idempotence, table-absence
tolerance, index creation) and the full ``ensure_schema`` cascade so a
database stamped at v13 converges on the head ``user_version`` with the four
new hot-path indexes on ``thought``, ``edge`` and ``embedding``.

The migration is purely additive: it creates indexes that back the equality
filters and the sort column hit on every common read, without touching any
row or column. A freshly bootstrapped database must carry exactly the same
indexes as one upgraded in place from v13.

Also verifies the connection-init PRAGMA tuning (``synchronous=NORMAL`` and
``busy_timeout=5000``) on both connection-init paths
(``SqliteEngravaCore.from_config`` and ``ServiceManager``), and that the new
equality / sort indexes are actually chosen by the query planner.
"""

from __future__ import annotations

import random
import tempfile
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore, parse
from tests.test_migration_upgrade_chains import _bootstrap_core_at_version, _seed_legacy_rows

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence

# The four indexes introduced by the v13 -> v14 migration, grouped by the
# table they live on. The two on ``thought`` stay at head.
_NEW_THOUGHT_INDEXES = (
    "idx_thought_updated_cycle",
    "idx_thought_type",
)
_NEW_EDGE_INDEXES = ("idx_edge_to_thought",)
_NEW_EMBEDDING_INDEXES = ("idx_embedding_owner",)
_ALL_NEW_INDEXES = _NEW_THOUGHT_INDEXES + _NEW_EDGE_INDEXES + _NEW_EMBEDDING_INDEXES

# The three composite indexes on ``thought`` that the v21 -> v22 step adds.
_HEAD_THOUGHT_INDEXES = (
    "idx_thought_cycle_id",
    "idx_thought_type_cycle_id",
    "idx_thought_type_id",
)
_HEAD_HOT_PATH_INDEXES = _ALL_NEW_INDEXES + _HEAD_THOUGHT_INDEXES

_HEAD_VERSION = 22


# ---------------------------------------------------------------------------
# Helpers (mirror test_valid_time_migration.py)
# ---------------------------------------------------------------------------


async def _user_version(db: aiosqlite.Connection) -> int:
    cursor = await db.execute("PRAGMA user_version")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _index_names(db: aiosqlite.Connection, table: str) -> set[str]:
    cursor = await db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = ?",
        (table,),
    )
    rows = await cursor.fetchall()
    return {row["name"] for row in rows if row["name"] is not None}


async def _index_exists(db: aiosqlite.Connection, name: str) -> bool:
    cursor = await db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?",
        (name,),
    )
    return await cursor.fetchone() is not None


async def _row_count(db: aiosqlite.Connection, table: str) -> int:
    cursor = await db.execute(f"SELECT COUNT(*) AS n FROM {table}")  # noqa: S608
    row = await cursor.fetchone()
    assert row is not None
    return int(row["n"])


async def _table_names(db: aiosqlite.Connection) -> set[str]:
    cursor = await db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    rows = await cursor.fetchall()
    return {row["name"] for row in rows}


async def _assert_hot_path_indexes_at_head(db: aiosqlite.Connection) -> None:
    """The head index set: the four hot-path indexes of v14 and the three composite thought ones."""
    for index_name in _HEAD_HOT_PATH_INDEXES:
        assert await _index_exists(db, index_name), index_name


async def _bootstrap_core_at_v13(db: aiosqlite.Connection) -> None:
    """Recreate a faithful core-13 ``thought`` + ``edge`` + ``embedding`` schema.

    Mirrors what ``schema_core.sql`` looked like at ``user_version=13``
    (valid-time axis present, but without the four hot-path indexes the
    v14 upgrade adds). The pre-v14 indexes a real v13 install carries on
    these tables are recreated too, so that after the upgrade a migrated
    database is structurally identical to a freshly bootstrapped one. The
    four new indexes are deliberately absent — that is precisely the
    surface the upgrade re-adds.
    """
    await db.executescript(
        """
        CREATE TABLE IF NOT EXISTS thought (
            thought_id        TEXT    PRIMARY KEY,
            thought_type      TEXT    NOT NULL,
            essence           TEXT    NOT NULL,
            content           TEXT    NOT NULL,
            content_hash      TEXT,
            priority          TEXT    NOT NULL,
            lifecycle_status  TEXT    NOT NULL DEFAULT 'CREATED',
            created_cycle     INTEGER NOT NULL DEFAULT 0,
            updated_cycle     INTEGER NOT NULL DEFAULT 0,
            source            TEXT    NOT NULL DEFAULT 'human',
            confidence        REAL,
            embedding_ref     TEXT,
            source_type       TEXT    NOT NULL DEFAULT 'EXPERIENCE',
            confirmation_count INTEGER NOT NULL DEFAULT 0,
            consolidated_from TEXT,
            visibility        TEXT    NOT NULL DEFAULT 'selective',
            access_count      INTEGER NOT NULL DEFAULT 0,
            last_accessed_at  TEXT,
            created_at        TEXT,
            updated_at        TEXT,
            expires_at        TEXT,
            metadata_json     TEXT    NOT NULL DEFAULT '{}',
            valid_from        TEXT,
            valid_until       TEXT
        );
        CREATE TABLE IF NOT EXISTS edge (
            edge_id           TEXT PRIMARY KEY,
            from_thought_id   TEXT NOT NULL,
            to_thought_id     TEXT NOT NULL,
            edge_type         TEXT NOT NULL,
            weight            REAL NOT NULL DEFAULT 0.5,
            created_cycle     INTEGER NOT NULL DEFAULT 0,
            source            TEXT NOT NULL DEFAULT 'EXPERIENCE',
            decay_multiplier  REAL NOT NULL DEFAULT 1.0,
            valid_from        TEXT,
            valid_until       TEXT,
            UNIQUE(from_thought_id, to_thought_id, edge_type),
            FOREIGN KEY (from_thought_id) REFERENCES thought(thought_id) ON DELETE CASCADE,
            FOREIGN KEY (to_thought_id) REFERENCES thought(thought_id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS embedding (
            embedding_id TEXT PRIMARY KEY,
            owner_type   TEXT    NOT NULL,
            owner_id     TEXT    NOT NULL,
            model_name   TEXT    NOT NULL,
            dimension    INTEGER NOT NULL,
            vector_blob  BLOB    NOT NULL,
            created_at   TEXT    NOT NULL,
            FOREIGN KEY (owner_id) REFERENCES thought(thought_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_thought_expires ON thought(expires_at)
            WHERE expires_at IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_thought_content_hash ON thought(content_hash);
        CREATE INDEX IF NOT EXISTS idx_edge_type_from ON edge(edge_type, from_thought_id);
        CREATE INDEX IF NOT EXISTS idx_thought_valid_from ON thought(valid_from);
        CREATE INDEX IF NOT EXISTS idx_thought_valid_until ON thought(valid_until)
            WHERE valid_until IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_thought_valid_range
            ON thought(valid_from, valid_until);
        CREATE INDEX IF NOT EXISTS idx_edge_valid_from ON edge(valid_from);
        CREATE INDEX IF NOT EXISTS idx_edge_valid_until ON edge(valid_until)
            WHERE valid_until IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_edge_valid_range ON edge(valid_from, valid_until);
        PRAGMA user_version = 13;
        """,
    )
    await db.commit()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def fresh_db() -> AsyncIterator[aiosqlite.Connection]:
    """Empty in-memory SQLite (``user_version`` starts at 0)."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    yield conn
    await conn.close()


@pytest.fixture(params=["analysed", "no-statistics"])
def planner_statistics(request: pytest.FixtureRequest) -> str:
    """Whether the planner has statistics: the engine never runs ``ANALYZE``, a caller may.

    Every plan test that builds its store through this fixture runs twice, once on a
    store that was analysed and once on one that never was, which is the store an
    engrava user has unless they ran ``ANALYZE`` themselves.
    """
    return str(request.param)


async def _has_statistics(db: aiosqlite.Connection) -> bool:
    """Whether ``sqlite_stat1`` holds statistics of ``thought``."""
    cursor = await db.execute("SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'")
    if await cursor.fetchone() is None:
        return False
    cursor = await db.execute("SELECT 1 FROM sqlite_stat1 WHERE tbl = 'thought' LIMIT 1")
    return await cursor.fetchone() is not None


async def _gather_statistics(db: aiosqlite.Connection, planner_statistics: str) -> None:
    """Run ``ANALYZE`` on an analysed store; on the other, check that it holds no statistics."""
    if planner_statistics == "analysed":
        await db.execute("ANALYZE")
        await db.commit()
        return
    assert not await _has_statistics(db), "the store was analysed"


class _Templates:
    """Large databases, each built once per module and copied into the connection of a test.

    Building a store of 20000 or 40000 thoughts takes a second or more; copying it page
    by page into an in-memory database takes a few hundredths of a second. A test gets a
    copy of its own, so one that writes (or analyses, or plans) leaves nothing for the
    next, and no test depends on the order of the others: whichever needs a database
    first builds it. The copy is of the very database a test used to build itself, in
    the same in-memory form, so a bound calibrated on it holds.
    """

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._paths: dict[tuple[str, str], Path] = {}

    async def copy_into(
        self,
        db: aiosqlite.Connection,
        name: str,
        planner_statistics: str,
        build: Callable[[aiosqlite.Connection, str], Awaitable[None]],
    ) -> None:
        """Copy the database ``build`` makes into the empty ``db``, building it first if needed."""
        key = (name, planner_statistics)
        path = self._paths.get(key)
        if path is None:
            path = self._directory / f"{len(self._paths)}.db"
            path.unlink(missing_ok=True)  # the leftover of a build that failed half way
            async with aiosqlite.connect(path) as source:
                source.row_factory = aiosqlite.Row
                await source.execute("PRAGMA synchronous = OFF")
                await source.execute("PRAGMA journal_mode = MEMORY")
                await build(source, planner_statistics)
            self._paths[key] = path
        async with aiosqlite.connect(f"file:{path}?mode=ro", uri=True) as source:
            await source.backup(db)
        assert await _has_statistics(db) == (planner_statistics == "analysed")


@pytest.fixture(scope="module")
def templates() -> Iterator[_Templates]:
    """The databases the tests of this module copy; removed when the module is done."""
    with tempfile.TemporaryDirectory() as directory:
        yield _Templates(Path(directory))


async def _store_over_copy(
    db: aiosqlite.Connection,
    templates: _Templates,
    name: str,
    planner_statistics: str,
    build: Callable[[aiosqlite.Connection, str], Awaitable[None]],
) -> SqliteEngravaCore:
    """A store over a copy of the database ``build`` makes, which is built once per module."""
    await templates.copy_into(db, name, planner_statistics, build)
    store = SqliteEngravaCore(db)
    await store.ensure_schema()
    return store


# ---------------------------------------------------------------------------
# Helper-level tests (direct ``_migrate_core_v13_to_v14``)
# ---------------------------------------------------------------------------


async def test_v13_base_lacks_the_new_indexes(fresh_db: aiosqlite.Connection) -> None:
    """Guard: the v13 base fixture genuinely omits the four new indexes.

    A v13 database has none of the hot-path indexes, so the migration tests
    below start from a schema where the migration has something to create.
    """
    await _bootstrap_core_at_v13(fresh_db)
    for index_name in _ALL_NEW_INDEXES:
        assert not await _index_exists(fresh_db, index_name), index_name


async def test_migrate_v13_to_v14_creates_all_four_indexes(
    fresh_db: aiosqlite.Connection,
) -> None:
    """The migration creates all four hot-path indexes."""
    await _bootstrap_core_at_v13(fresh_db)
    store = SqliteEngravaCore(fresh_db)
    await store._migrator._migrate_core_v13_to_v14()

    for index_name in _ALL_NEW_INDEXES:
        assert await _index_exists(fresh_db, index_name), index_name


async def test_migrate_v13_to_v14_idempotent(fresh_db: aiosqlite.Connection) -> None:
    """Re-running the helper is safe: no duplicate indexes, no error."""
    await _bootstrap_core_at_v13(fresh_db)
    store = SqliteEngravaCore(fresh_db)

    for _ in range(3):
        await store._migrator._migrate_core_v13_to_v14()

    for index_name in _ALL_NEW_INDEXES:
        assert await _index_exists(fresh_db, index_name), index_name


async def test_migrate_v13_to_v14_tolerates_absent_edge_and_embedding(
    fresh_db: aiosqlite.Connection,
) -> None:
    """A thought-only partial bootstrap migrates cleanly.

    Some databases carry only the ``thought`` table at this point — the
    ``edge`` and ``embedding`` tables are created lazily. The migration
    must skip the edge / embedding indexes rather than raising ``no such
    table``, while still indexing ``thought`` fully.
    """
    await fresh_db.executescript(
        """
        CREATE TABLE thought (
            thought_id    TEXT PRIMARY KEY,
            thought_type  TEXT NOT NULL,
            essence       TEXT NOT NULL,
            content       TEXT NOT NULL,
            priority      TEXT NOT NULL,
            updated_cycle INTEGER NOT NULL DEFAULT 0,
            created_at    TEXT
        );
        PRAGMA user_version = 13;
        """,
    )
    await fresh_db.commit()
    tables = await _table_names(fresh_db)
    assert "edge" not in tables
    assert "embedding" not in tables

    store = SqliteEngravaCore(fresh_db)
    await store._migrator._migrate_core_v13_to_v14()  # must not raise

    for index_name in _NEW_THOUGHT_INDEXES:
        assert await _index_exists(fresh_db, index_name), index_name
    for index_name in _NEW_EDGE_INDEXES + _NEW_EMBEDDING_INDEXES:
        assert not await _index_exists(fresh_db, index_name), index_name


async def test_migrate_v13_to_v14_tolerates_absent_indexed_column(
    fresh_db: aiosqlite.Connection,
) -> None:
    """A minimal legacy ``thought`` table missing ``updated_cycle`` migrates cleanly.

    A hand-rolled or very old schema may carry a ``thought`` table that
    predates a now-indexed column. The migration must skip that single
    index (guarded by ``_column_exists``) rather than raising ``no such
    column``, while still creating the indexes for the columns present.
    """
    await fresh_db.executescript(
        """
        CREATE TABLE thought (
            thought_id    TEXT PRIMARY KEY,
            thought_type  TEXT NOT NULL,
            essence       TEXT NOT NULL,
            content       TEXT NOT NULL,
            priority      TEXT NOT NULL
        );
        PRAGMA user_version = 13;
        """,
    )
    await fresh_db.commit()

    store = SqliteEngravaCore(fresh_db)
    await store._migrator._migrate_core_v13_to_v14()  # must not raise

    # thought_type is present, so its index is created.
    assert await _index_exists(fresh_db, "idx_thought_type")
    # updated_cycle is absent, so its index is skipped (not fabricated).
    assert not await _index_exists(fresh_db, "idx_thought_updated_cycle")


# ---------------------------------------------------------------------------
# ensure_schema cascade tests
# ---------------------------------------------------------------------------


async def test_ensure_schema_fresh_db_lands_at_head(
    fresh_db: aiosqlite.Connection,
) -> None:
    """An empty DB bootstraps straight to head with the head hot-path indexes."""
    store = SqliteEngravaCore(fresh_db)
    await store.ensure_schema()

    assert await _user_version(fresh_db) == _HEAD_VERSION
    await _assert_hot_path_indexes_at_head(fresh_db)


async def test_ensure_schema_from_v13_to_head(fresh_db: aiosqlite.Connection) -> None:
    """A v13 DB walks the ``< 14`` branch up to head and gains the indexes."""
    await _bootstrap_core_at_v13(fresh_db)
    assert await _user_version(fresh_db) == 13

    store = SqliteEngravaCore(fresh_db)
    await store.ensure_schema()

    assert await _user_version(fresh_db) == _HEAD_VERSION
    await _assert_hot_path_indexes_at_head(fresh_db)


async def test_ensure_schema_from_empty_v13_base_to_head(
    fresh_db: aiosqlite.Connection,
) -> None:
    """An *empty* (no rows) v13 base also lands at head with the indexes."""
    await _bootstrap_core_at_v13(fresh_db)
    assert await _row_count(fresh_db, "thought") == 0

    store = SqliteEngravaCore(fresh_db)
    await store.ensure_schema()

    assert await _user_version(fresh_db) == _HEAD_VERSION
    await _assert_hot_path_indexes_at_head(fresh_db)


async def test_ensure_schema_idempotent_at_head(
    fresh_db: aiosqlite.Connection,
) -> None:
    """Repeated ``ensure_schema`` calls stay at head without error."""
    store = SqliteEngravaCore(fresh_db)
    await store.ensure_schema()
    assert await _user_version(fresh_db) == _HEAD_VERSION

    for _ in range(3):
        await store.ensure_schema()

    assert await _user_version(fresh_db) == _HEAD_VERSION
    await _assert_hot_path_indexes_at_head(fresh_db)


@pytest.mark.parametrize("source_version", [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
async def test_cascade_from_any_version_to_head(
    fresh_db: aiosqlite.Connection,
    source_version: int,
) -> None:
    """A DB stamped at any historical core version cascades to the head version.

    Only the ``user_version`` PRAGMA is seeded; ``ensure_schema`` walks
    the matching elif branch up to head, exactly as an in-place upgrade
    from an older install would.
    """
    bootstrap = SqliteEngravaCore(fresh_db)
    await bootstrap.ensure_schema()
    await fresh_db.execute(f"PRAGMA user_version = {source_version}")
    await fresh_db.commit()
    assert await _user_version(fresh_db) == source_version

    store = SqliteEngravaCore(fresh_db)
    await store.ensure_schema()

    assert await _user_version(fresh_db) == _HEAD_VERSION
    await _assert_hot_path_indexes_at_head(fresh_db)


async def test_ensure_schema_from_v13_preserves_row_counts(
    fresh_db: aiosqlite.Connection,
) -> None:
    """The additive migration changes no row counts (zero data loss)."""
    await _bootstrap_core_at_v13(fresh_db)
    await fresh_db.executemany(
        """
        INSERT INTO thought (thought_id, thought_type, essence, content, priority)
        VALUES (?, 'OBSERVATION', 'e', 'c', 'P2')
        """,
        [("t-1",), ("t-2",), ("t-3",)],
    )
    await fresh_db.execute(
        """
        INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type)
        VALUES (?, 't-1', 't-2', 'ASSOCIATED'), (?, 't-2', 't-3', 'CONSOLIDATED_FROM')
        """,
        ("e-1", "e-2"),
    )
    await fresh_db.execute(
        """
        INSERT INTO embedding
            (embedding_id, owner_type, owner_id, model_name, dimension,
             vector_blob, created_at)
        VALUES (?, 'THOUGHT', 't-1', 'm', 3, ?, '2026-01-01T00:00:00+00:00')
        """,
        ("emb-1", b"\x00\x01\x02"),
    )
    await fresh_db.commit()
    thoughts_before = await _row_count(fresh_db, "thought")
    edges_before = await _row_count(fresh_db, "edge")
    embeddings_before = await _row_count(fresh_db, "embedding")

    store = SqliteEngravaCore(fresh_db)
    await store.ensure_schema()

    assert await _user_version(fresh_db) == _HEAD_VERSION
    assert await _row_count(fresh_db, "thought") == thoughts_before == 3
    assert await _row_count(fresh_db, "edge") == edges_before == 2
    assert await _row_count(fresh_db, "embedding") == embeddings_before == 1


# ---------------------------------------------------------------------------
# Fresh-head == migrated-head structural equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("table", ["thought", "edge", "embedding"])
async def test_fresh_equals_migrated_schema(table: str) -> None:
    """A fresh-bootstrap head DB has the same index set as a migrated head DB.

    Compares the set of indexes for ``table`` between a database that ran
    the fresh-create DDL and one upgraded in place from v13. The migration
    must leave the on-disk index surface identical to a fresh bootstrap.
    """
    fresh = await aiosqlite.connect(":memory:")
    fresh.row_factory = aiosqlite.Row
    migrated = await aiosqlite.connect(":memory:")
    migrated.row_factory = aiosqlite.Row
    try:
        await SqliteEngravaCore(fresh).ensure_schema()

        await _bootstrap_core_at_v13(migrated)
        await SqliteEngravaCore(migrated).ensure_schema()

        assert await _user_version(fresh) == await _user_version(migrated) == _HEAD_VERSION
        assert await _index_names(fresh, table) == await _index_names(migrated, table)
    finally:
        await fresh.close()
        await migrated.close()


# ---------------------------------------------------------------------------
# PRAGMA tuning at connection init (both paths)
# ---------------------------------------------------------------------------


async def _read_pragma(db: aiosqlite.Connection, pragma: str) -> int:
    cursor = await db.execute(f"PRAGMA {pragma}")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    """Write a minimal YAML config file pointing at a temp database file."""
    db_file = tmp_path / "engrava.db"
    config_file = tmp_path / "engrava.yaml"
    config_file.write_text(
        f"database:\n  path: {db_file}\n  wal_mode: true\n",
        encoding="utf-8",
    )
    return config_file


async def test_from_config_sets_synchronous_normal_and_busy_timeout(
    config_path: Path,
) -> None:
    """``from_config`` tunes ``synchronous=NORMAL`` and ``busy_timeout=5000``."""
    async with await SqliteEngravaCore.from_config(config_path) as store:
        # synchronous=NORMAL reports as 1.
        assert await _read_pragma(store._db, "synchronous") == 1
        assert await _read_pragma(store._db, "busy_timeout") == 5000


async def test_service_manager_sets_synchronous_normal_and_busy_timeout(
    tmp_path: Path,
) -> None:
    """``EngravaManager`` tunes ``synchronous=NORMAL`` and ``busy_timeout=5000``."""
    from engrava.infrastructure.service_manager import EngravaManager

    async with EngravaManager(data_dir=tmp_path) as manager:
        store = await manager.get_store("svc-pragma")
        assert await _read_pragma(store._db, "synchronous") == 1
        assert await _read_pragma(store._db, "busy_timeout") == 5000


# ---------------------------------------------------------------------------
# Query-plan tests — the planner actually uses the new indexes
# ---------------------------------------------------------------------------


def _scanned_object(plan_rows: list[aiosqlite.Row]) -> set[str]:
    """Return the exact table tokens a query plan reports a SCAN over.

    The plan detail reads e.g. ``SCAN thought`` or ``SEARCH edge USING
    INDEX idx_edge_to_thought (...)``. We parse the token immediately
    after ``SCAN`` so a substring such as ``thought`` does not spuriously
    match ``thought_fts`` — the exact object name is asserted, not a
    substring (the planner reports the precise table token here).
    """
    scanned: set[str] = set()
    for row in plan_rows:
        detail = str(row["detail"])
        if detail.startswith("SCAN "):
            scanned.add(detail.split()[1])
    return scanned


def _indexes_used(plan_rows: list[aiosqlite.Row]) -> set[str]:
    """Return the index names the plan reports with ``USING [COVERING] INDEX``."""
    used: set[str] = set()
    for row in plan_rows:
        detail = str(row["detail"])
        for marker in ("USING INDEX ", "USING COVERING INDEX "):
            if marker in detail:
                used.add(detail.split(marker, 1)[1].split(maxsplit=1)[0])
    return used


async def _explain(
    db: aiosqlite.Connection, sql: str, params: tuple[object, ...]
) -> list[aiosqlite.Row]:
    cursor = await db.execute(f"EXPLAIN QUERY PLAN {sql}", params)
    return list(await cursor.fetchall())


async def _statement_run_by(
    store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
    call: Awaitable[object],
) -> tuple[str, tuple[object, ...]]:
    """Await ``call`` and return the one statement it ran with its bound parameters.

    The store's connection is wrapped while ``call`` runs, so the statement and
    its bound parameters are the ones the store really executed, not a copy
    kept in the test. Exactly one statement must have run.

    The store reads ``PRAGMA encoding`` once, before it hydrates its first row,
    and builds the select lists of ``thought`` and ``edge`` once, from
    ``PRAGMA table_info``. Those reads are warmed here, before the capture, so
    the one statement left to capture is the listing's own.
    """
    await store._database_codec()
    await store._candidate_select_list()
    await store._edge_select_list()
    db = store._db
    executed: list[tuple[str, tuple[object, ...]]] = []
    real_execute = db.execute

    async def spy(sql: str, parameters: Sequence[object] | None = None) -> aiosqlite.Cursor:
        executed.append((sql, tuple(parameters or ())))
        return await real_execute(sql, parameters)

    with monkeypatch.context() as patch:
        patch.setattr(db, "execute", spy)
        await call

    assert len(executed) == 1, executed
    return executed[0]


async def _plan_of_the_statement_run_by(
    store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
    call: Awaitable[object],
) -> list[aiosqlite.Row]:
    """Await ``call`` and return the query plan of the one statement it ran."""
    sql, params = await _statement_run_by(store, monkeypatch, call)
    return await _explain(store._db, sql, params)


def _sorts(plan_rows: list[aiosqlite.Row]) -> list[str]:
    """Return the sort steps a query plan reports (``USE TEMP B-TREE ...``)."""
    return [str(row["detail"]) for row in plan_rows if "TEMP B-TREE" in str(row["detail"])]


@pytest.fixture
async def populated_store(
    fresh_db: aiosqlite.Connection, planner_statistics: str
) -> SqliteEngravaCore:
    """A head-version store with enough rows that the planner prefers indexes."""
    store = SqliteEngravaCore(fresh_db)
    await store.ensure_schema()

    row_count = 200
    await fresh_db.executemany(
        """
        INSERT INTO thought
            (thought_id, thought_type, essence, content, priority, updated_cycle)
        VALUES (?, ?, 'e', 'c', 'P2', ?)
        """,
        [(f"t-{i}", "REFLECTION" if i % 2 else "OBSERVATION", i) for i in range(row_count)],
    )
    await fresh_db.executemany(
        """
        INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type)
        VALUES (?, ?, ?, 'ASSOCIATED')
        """,
        [(f"e-{i}", f"t-{i}", f"t-{(i + 1) % row_count}") for i in range(row_count)],
    )
    await fresh_db.executemany(
        """
        INSERT INTO embedding
            (embedding_id, owner_type, owner_id, model_name, dimension,
             vector_blob, created_at)
        VALUES (?, 'THOUGHT', ?, 'm', 3, ?, '2026-01-01T00:00:00+00:00')
        """,
        [(f"emb-{i}", f"t-{i}", b"\x00\x01\x02") for i in range(row_count)],
    )
    await fresh_db.commit()
    await _gather_statistics(fresh_db, planner_statistics)
    return store


async def test_get_edges_query_uses_to_thought_index(
    populated_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inbound ``get_edges`` statement searches via ``idx_edge_to_thought``, not a scan."""
    plan = await _plan_of_the_statement_run_by(
        populated_store,
        monkeypatch,
        populated_store.get_edges("t-5", direction="IN"),
    )

    assert "edge" not in _scanned_object(plan)
    assert "idx_edge_to_thought" in _indexes_used(plan)


async def test_get_edges_with_a_limit_still_searches_via_the_index(
    populated_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``weight``/``edge_id`` order of a bounded read sorts only the edges found."""
    plan = await _plan_of_the_statement_run_by(
        populated_store,
        monkeypatch,
        populated_store.get_edges("t-5", direction="IN", limit=5),
    )

    assert "edge" not in _scanned_object(plan)
    assert "idx_edge_to_thought" in _indexes_used(plan)


async def test_get_embedding_query_uses_owner_index(
    populated_store: SqliteEngravaCore,
) -> None:
    """``WHERE owner_id = ?`` searches via ``idx_embedding_owner``, not a scan."""
    db = populated_store._db
    plan = await _explain(
        db,
        "SELECT * FROM embedding WHERE owner_type = 'THOUGHT' AND owner_id = ?",
        ("t-5",),
    )

    assert "embedding" not in _scanned_object(plan)
    assert "idx_embedding_owner" in _indexes_used(plan)


async def test_list_thoughts_order_uses_the_cycle_and_id_index(
    populated_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default ``list_thoughts`` order is read through ``idx_thought_cycle_id``.

    The statement is the one ``list_thoughts()`` really runs. Its order is
    ``updated_cycle`` then ``thought_id``, both descending, and the index holds
    both keys, so SQLite reads rows in that order and holds no sort step at all.
    """
    plan = await _plan_of_the_statement_run_by(
        populated_store, monkeypatch, populated_store.list_thoughts()
    )

    assert "idx_thought_cycle_id" in _indexes_used(plan)
    assert _sorts(plan) == []


async def test_list_thoughts_wall_time_order_is_not_indexed(
    populated_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``order_by='updated_at'`` has no index: it sorts the rows the filters keep.

    The documentation says so; if an index is ever added for the wall-time
    orders, this test and the performance page change together.
    """
    plan = await _plan_of_the_statement_run_by(
        populated_store, monkeypatch, populated_store.list_thoughts(order_by="updated_at")
    )

    assert "idx_thought_cycle_id" not in _indexes_used(plan)
    details = [str(row["detail"]) for row in plan]
    assert "USE TEMP B-TREE FOR ORDER BY" in details


async def test_thought_type_filter_uses_the_type_cycle_and_id_index(
    populated_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``list_thoughts(thought_type=...)`` searches via ``idx_thought_type_cycle_id``.

    The index serves the filter and holds the whole order, so there is no scan
    and no sort. The exact table token after SCAN/SEARCH is asserted so the FTS
    shadow table ``thought_fts`` is never mistaken for ``thought``.
    """
    plan = await _plan_of_the_statement_run_by(
        populated_store,
        monkeypatch,
        populated_store.list_thoughts(thought_type="REFLECTION"),
    )

    assert "thought" not in _scanned_object(plan)
    assert "idx_thought_type_cycle_id" in _indexes_used(plan)
    assert _sorts(plan) == []


# ---------------------------------------------------------------------------
# Query plans over three distributions of thoughts
# ---------------------------------------------------------------------------

_ROTATING_TYPES = ("OBSERVATION", "REFLECTION", "TASK", "BELIEF")


async def _fill_distribution(
    db: aiosqlite.Connection, distribution: str, planner_statistics: str
) -> None:
    """Insert 20000 thoughts shaped as ``distribution`` names, then gather statistics if asked.

    * ``rare``: every thought an OBSERVATION with a rising cycle, statistics
      gathered, and only then one REFLECTION added, so the statistics describe a
      table in which the type asked for does not occur.
    * ``rotating``: four types in turn, with a rising cycle.
    * ``one-cycle``: every thought an OBSERVATION and every cycle ``0``, the
      store of a caller that never advances a cycle.
    """
    insert = """
        INSERT INTO thought
            (thought_id, thought_type, essence, content, priority, updated_cycle)
        VALUES (?, ?, 'e', 'c', 'P2', ?)
    """
    if distribution == "rotating":
        rows = [(f"t-{i:05d}", _ROTATING_TYPES[i % 4], i) for i in range(20000)]
    elif distribution == "one-cycle":
        rows = [(f"t-{i:05d}", "OBSERVATION", 0) for i in range(20000)]
    else:
        rows = [(f"t-{i:05d}", "OBSERVATION", i) for i in range(20000)]
    await db.executemany(insert, rows)
    await db.commit()
    await _gather_statistics(db, planner_statistics)
    if distribution == "rare":
        await db.execute(insert, ("t-rare", "REFLECTION", 5))
        await db.commit()


def _listing(**kwargs: object) -> tuple[str, dict[str, object]]:
    """A ``list_thoughts`` case, with a page of 20."""
    return ("list", {"limit": 20, **kwargs})


def _find(text: str) -> tuple[str, str]:
    """A MindQL ``FIND`` case; its page is the ``LIMIT 20`` in the text."""
    return ("find", text)


_FIND_TYPE = "FIND thoughts WHERE thought_type = '{t}' LIMIT 20"
_FIND_TYPE_CYCLE = "FIND thoughts WHERE thought_type = '{t}' ORDER BY updated_cycle DESC LIMIT 20"
_FIND_TYPE_CYCLE_ASC = (
    "FIND thoughts WHERE thought_type = '{t}' ORDER BY updated_cycle ASC LIMIT 20"
)
_FIND_CYCLE_ASC = "FIND thoughts ORDER BY updated_cycle ASC LIMIT 20"

# (distribution, the call, the index the plan must use, a fragment of its key)
_PLAN_CASES = [
    pytest.param("rare", _listing(), "idx_thought_cycle_id", "", id="rare-list-unfiltered"),
    pytest.param(
        "rare",
        _listing(thought_type="REFLECTION"),
        "idx_thought_type_cycle_id",
        "thought_type=?",
        id="rare-list-rare-type",
    ),
    pytest.param(
        "rare",
        _listing(thought_type="OBSERVATION"),
        "idx_thought_type_cycle_id",
        "thought_type=?",
        id="rare-list-common-type",
    ),
    pytest.param(
        "rare",
        _listing(thought_type="OBSERVATION", min_cycle=19000),
        "idx_thought_type_cycle_id",
        "thought_type=? AND updated_cycle>?",
        id="rare-list-common-type-min-cycle",
    ),
    pytest.param(
        "rare",
        _find(_FIND_TYPE.format(t="REFLECTION")),
        "idx_thought_type_id",
        "thought_type=?",
        id="rare-find-rare-type",
    ),
    pytest.param(
        "rare",
        _find(_FIND_TYPE.format(t="OBSERVATION")),
        "idx_thought_type_id",
        "thought_type=?",
        id="rare-find-common-type",
    ),
    pytest.param(
        "rare",
        _find(_FIND_TYPE_CYCLE.format(t="REFLECTION")),
        "idx_thought_type_cycle_id",
        "thought_type=?",
        id="rare-find-rare-type-by-cycle",
    ),
    pytest.param(
        "rare",
        _find(_FIND_TYPE_CYCLE.format(t="OBSERVATION")),
        "idx_thought_type_cycle_id",
        "thought_type=?",
        id="rare-find-common-type-by-cycle",
    ),
    pytest.param(
        "rare",
        _find("FIND thoughts LIMIT 20"),
        "sqlite_autoindex_thought_1",
        "",
        id="rare-find-unfiltered",
    ),
    pytest.param("rotating", _listing(), "idx_thought_cycle_id", "", id="rotating-list-unfiltered"),
    pytest.param(
        "rotating",
        _listing(thought_type="OBSERVATION"),
        "idx_thought_type_cycle_id",
        "thought_type=?",
        id="rotating-list-type",
    ),
    pytest.param(
        "rotating",
        _listing(thought_type="OBSERVATION", min_cycle=19000),
        "idx_thought_type_cycle_id",
        "thought_type=? AND updated_cycle>?",
        id="rotating-list-type-min-cycle",
    ),
    pytest.param(
        "rotating",
        _find(_FIND_TYPE.format(t="OBSERVATION")),
        "idx_thought_type_id",
        "thought_type=?",
        id="rotating-find-type",
    ),
    pytest.param(
        "rotating",
        _find(_FIND_TYPE_CYCLE.format(t="OBSERVATION")),
        "idx_thought_type_cycle_id",
        "thought_type=?",
        id="rotating-find-type-by-cycle",
    ),
    pytest.param(
        "rotating",
        _find("FIND thoughts LIMIT 20"),
        "sqlite_autoindex_thought_1",
        "",
        id="rotating-find-unfiltered",
    ),
    pytest.param(
        "one-cycle", _listing(), "idx_thought_cycle_id", "", id="one-cycle-list-unfiltered"
    ),
    pytest.param(
        "one-cycle",
        _listing(thought_type="OBSERVATION"),
        "idx_thought_type_cycle_id",
        "thought_type=?",
        id="one-cycle-list-type",
    ),
    pytest.param(
        "one-cycle",
        _listing(thought_type="OBSERVATION", min_cycle=0),
        "idx_thought_type_cycle_id",
        "thought_type=? AND updated_cycle>?",
        id="one-cycle-list-type-min-cycle",
    ),
    pytest.param(
        "one-cycle",
        _find(_FIND_TYPE.format(t="OBSERVATION")),
        "idx_thought_type_id",
        "thought_type=?",
        id="one-cycle-find-type",
    ),
    pytest.param(
        "one-cycle",
        _find(_FIND_TYPE_CYCLE.format(t="OBSERVATION")),
        "idx_thought_type_cycle_id",
        "thought_type=?",
        id="one-cycle-find-type-by-cycle",
    ),
    pytest.param(
        "one-cycle",
        _find("FIND thoughts LIMIT 20"),
        "sqlite_autoindex_thought_1",
        "",
        id="one-cycle-find-unfiltered",
    ),
    *(
        param
        for distribution, type_name in (
            ("rare", "OBSERVATION"),
            ("rotating", "OBSERVATION"),
            ("one-cycle", "OBSERVATION"),
        )
        for param in (
            pytest.param(
                distribution,
                _find(_FIND_TYPE_CYCLE_ASC.format(t=type_name)),
                "idx_thought_type_cycle_id",
                "thought_type=?",
                id=f"{distribution}-find-type-by-cycle-ascending",
            ),
            pytest.param(
                distribution,
                _find(_FIND_CYCLE_ASC),
                "idx_thought_cycle_id",
                "",
                id=f"{distribution}-find-by-cycle-ascending",
            ),
        )
    ),
    pytest.param(
        "rare",
        _find(_FIND_TYPE_CYCLE_ASC.format(t="REFLECTION")),
        "idx_thought_type_cycle_id",
        "thought_type=?",
        id="rare-find-rare-type-by-cycle-ascending",
    ),
    *(
        param
        for distribution, (low, high, mid_low, mid_high) in (
            ("rare", (19000, 1000, 5000, 9000)),
            ("rotating", (19000, 1000, 5000, 9000)),
            ("one-cycle", (0, 0, 0, 0)),
        )
        for param in (
            pytest.param(
                distribution,
                _listing(min_cycle=low),
                "idx_thought_cycle_id",
                "updated_cycle>?",
                id=f"{distribution}-list-min-cycle",
            ),
            pytest.param(
                distribution,
                _listing(max_cycle=high),
                "idx_thought_cycle_id",
                "updated_cycle<?",
                id=f"{distribution}-list-max-cycle",
            ),
            pytest.param(
                distribution,
                _listing(min_cycle=mid_low, max_cycle=mid_high),
                "idx_thought_cycle_id",
                "updated_cycle>? AND updated_cycle<?",
                id=f"{distribution}-list-both-cycle-bounds",
            ),
            pytest.param(
                distribution,
                _listing(thought_type="OBSERVATION", max_cycle=high),
                "idx_thought_type_cycle_id",
                "thought_type=? AND updated_cycle<?",
                id=f"{distribution}-list-type-max-cycle",
            ),
            pytest.param(
                distribution,
                _listing(thought_type="OBSERVATION", min_cycle=mid_low, max_cycle=mid_high),
                "idx_thought_type_cycle_id",
                "thought_type=? AND updated_cycle>? AND updated_cycle<?",
                id=f"{distribution}-list-type-both-cycle-bounds",
            ),
            pytest.param(
                distribution,
                _find("FIND thoughts ORDER BY updated_cycle DESC LIMIT 20"),
                "idx_thought_cycle_id",
                "",
                id=f"{distribution}-find-by-cycle-descending",
            ),
            pytest.param(
                distribution,
                _find(
                    f"FIND thoughts WHERE updated_cycle >= {low} "
                    "ORDER BY updated_cycle DESC LIMIT 20"
                ),
                "idx_thought_cycle_id",
                "updated_cycle>?",
                id=f"{distribution}-find-cycle-range-by-cycle",
            ),
            pytest.param(
                distribution,
                _find(
                    "FIND thoughts WHERE thought_type = 'OBSERVATION' "
                    f"AND updated_cycle >= {low} ORDER BY updated_cycle DESC LIMIT 20"
                ),
                "idx_thought_type_cycle_id",
                "thought_type=? AND updated_cycle>?",
                id=f"{distribution}-find-type-cycle-range-by-cycle",
            ),
            pytest.param(
                distribution,
                _find(
                    f"FIND thoughts WHERE updated_cycle >= {low} "
                    "ORDER BY updated_cycle ASC LIMIT 20"
                ),
                "idx_thought_cycle_id",
                "updated_cycle>?",
                id=f"{distribution}-find-cycle-range-by-cycle-ascending",
            ),
            pytest.param(
                distribution,
                _find(
                    "FIND thoughts WHERE thought_type = 'OBSERVATION' "
                    f"AND updated_cycle >= {low} ORDER BY updated_cycle ASC LIMIT 20"
                ),
                "idx_thought_type_cycle_id",
                "thought_type=? AND updated_cycle>?",
                id=f"{distribution}-find-type-cycle-range-by-cycle-ascending",
            ),
            pytest.param(
                distribution,
                _find(
                    "FIND thoughts WHERE thought_type = 'OBSERVATION' "
                    "ORDER BY thought_id ASC LIMIT 20"
                ),
                "idx_thought_type_id",
                "thought_type=?",
                id=f"{distribution}-find-type-by-id-ascending",
            ),
            pytest.param(
                distribution,
                _find("FIND thoughts ORDER BY thought_id ASC LIMIT 20"),
                "sqlite_autoindex_thought_1",
                "",
                id=f"{distribution}-find-by-id-ascending",
            ),
        )
    ),
]


@pytest.mark.parametrize(("distribution", "case", "index", "key"), _PLAN_CASES)
async def test_a_page_is_read_in_order_through_one_index_with_no_sort(
    fresh_db: aiosqlite.Connection,
    monkeypatch: pytest.MonkeyPatch,
    templates: _Templates,
    planner_statistics: str,
    *,
    distribution: str,
    case: tuple[str, dict[str, object] | str],
    index: str,
    key: str,
) -> None:
    """A page of a listing or a ``FIND`` is read through the index that holds its order.

    Each case is a statement the store really runs. The index serves the filter,
    the range if there is one, and the whole order, so the plan reports no sort
    step whatever the share of the type: a store that is all one type, one with a
    rare type the statistics never saw, four types in turn, and a store whose
    thoughts all share a cycle. A page then costs the rows on the page.
    """

    async def build(source: aiosqlite.Connection, statistics_asked: str) -> None:
        await SqliteEngravaCore(source).ensure_schema()
        await _fill_distribution(source, distribution, statistics_asked)

    store = await _store_over_copy(
        fresh_db, templates, f"distribution-{distribution}", planner_statistics, build
    )
    kind, argument = case
    call = (
        store.list_thoughts(**argument)  # type: ignore[arg-type]  # the keywords are the case
        if kind == "list"
        else store.execute_mindql(parse(str(argument)))
    )

    sql, params = await _statement_run_by(store, monkeypatch, call)
    plan = await _explain(fresh_db, sql, params)

    assert _sorts(plan) == [], sql
    assert index in _indexes_used(plan), plan
    assert any(key in str(row["detail"]) for row in plan), plan


async def _claim_thought_statistics(
    db: aiosqlite.Connection, entries: list[tuple[str, str]]
) -> None:
    """Replace the planner statistics of ``thought`` with ``entries`` of (index, stat)."""
    await db.execute("DELETE FROM sqlite_stat1 WHERE tbl = 'thought'")
    await db.executemany(
        "INSERT INTO sqlite_stat1 (tbl, idx, stat) VALUES ('thought', ?, ?)", entries
    )
    await db.commit()
    # Running ANALYZE makes SQLite reload sqlite_stat1; sqlite_master has no statistics of its own.
    await db.execute("ANALYZE sqlite_master")
    await db.commit()


@pytest.mark.parametrize(
    ("case", "index"),
    [
        pytest.param(
            _listing(thought_type="REFLECTION"), "idx_thought_type_cycle_id", id="list-type"
        ),
        pytest.param(
            _listing(thought_type="REFLECTION", min_cycle=100),
            "idx_thought_type_cycle_id",
            id="list-type-min-cycle",
        ),
        pytest.param(
            _find(_FIND_TYPE.format(t="REFLECTION")), "idx_thought_type_id", id="find-type"
        ),
        pytest.param(
            _find(_FIND_TYPE_CYCLE.format(t="REFLECTION")),
            "idx_thought_type_cycle_id",
            id="find-type-by-cycle",
        ),
    ],
)
@pytest.mark.parametrize("planner_statistics", ["analysed"])
async def test_a_type_filtered_page_ignores_statistics_that_make_the_type_look_useless(
    populated_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, dict[str, object] | str],
    index: str,
) -> None:
    """The statistics ``sqlite_stat1`` holds do not move a type-filtered page off its index.

    They say here that the type matches every row of a 20000-row table, and that
    the cycle and primary-key indexes are as selective as they can be. The index
    that holds the filter and the whole order is still the one used, with no
    sort: the order does not depend on a guess about the share of the type.
    """
    await _claim_thought_statistics(
        populated_store._db,
        [
            ("idx_thought_type_cycle_id", "20000 20000 1 1"),
            ("idx_thought_type_id", "20000 20000 1"),
            ("idx_thought_cycle_id", "20000 1 1"),
            ("idx_thought_type", "20000 20000"),
            ("idx_thought_updated_cycle", "20000 1"),
            ("sqlite_autoindex_thought_1", "20000 1"),
        ],
    )
    kind, argument = case
    call = (
        populated_store.list_thoughts(**argument)  # type: ignore[arg-type]  # the keywords are the case
        if kind == "list"
        else populated_store.execute_mindql(parse(str(argument)))
    )

    plan = await _plan_of_the_statement_run_by(populated_store, monkeypatch, call)

    assert index in _indexes_used(plan), plan
    assert _sorts(plan) == []


# ---------------------------------------------------------------------------
# An id order is served by the primary key of every table a FIND reads
# ---------------------------------------------------------------------------


async def _build_every_table(db: aiosqlite.Connection, planner_statistics: str) -> None:
    """2000 rows in each of ``thought``, ``edge``, ``embedding`` and ``action``."""
    await SqliteEngravaCore(db).ensure_schema()
    count = 2000
    await db.executemany(
        """
        INSERT INTO thought
            (thought_id, thought_type, essence, content, priority, updated_cycle)
        VALUES (?, 'OBSERVATION', 'e', 'c', 'P2', ?)
        """,
        [(f"t-{i:05d}", i) for i in range(count)],
    )
    await db.executemany(
        "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type) "
        "VALUES (?, ?, ?, 'ASSOCIATED')",
        [(f"e-{i:05d}", f"t-{i:05d}", f"t-{(i + 1) % count:05d}") for i in range(count)],
    )
    await db.executemany(
        "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, dimension,"
        " vector_blob, created_at)"
        " VALUES (?, 'THOUGHT', ?, 'm', 3, ?, '2026-01-01T00:00:00+00:00')",
        [(f"m-{i:05d}", f"t-{i:05d}", b"\x00\x01\x02") for i in range(count)],
    )
    await db.executemany(
        "INSERT INTO action (action_id, source_thought_id, action_type, intent) "
        "VALUES (?, ?, 'probe', 'probe intent')",
        [(f"a-{i:05d}", f"t-{i:05d}") for i in range(count)],
    )
    await db.commit()
    await _gather_statistics(db, planner_statistics)


@pytest.fixture
async def every_table_store(
    fresh_db: aiosqlite.Connection, templates: _Templates, planner_statistics: str
) -> SqliteEngravaCore:
    """A copy of the store of 2000 rows in each table."""
    return await _store_over_copy(
        fresh_db, templates, "every-table", planner_statistics, _build_every_table
    )


@pytest.mark.parametrize(
    ("noun", "table", "id_column"),
    [
        pytest.param("thoughts", "thought", "thought_id", id="thought"),
        pytest.param("edges", "edge", "edge_id", id="edge"),
        pytest.param("embeddings", "embedding", "embedding_id", id="embedding"),
        pytest.param("actions", "action", "action_id", id="action"),
    ],
)
@pytest.mark.parametrize("order", ["", " ORDER BY {id} ASC", " ORDER BY {id} DESC"])
async def test_an_id_order_is_read_through_the_primary_key_of_its_table(
    every_table_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
    *,
    noun: str,
    table: str,
    id_column: str,
    order: str,
) -> None:
    """A ``FIND`` in its default order, or ordered by the id, reads the primary key, unsorted."""
    text = f"FIND {noun}{order.format(id=id_column)} LIMIT 20"

    plan = await _plan_of_the_statement_run_by(
        every_table_store, monkeypatch, every_table_store.execute_mindql(parse(text))
    )

    assert f"sqlite_autoindex_{table}_1" in _indexes_used(plan), plan
    assert _sorts(plan) == [], plan


# ---------------------------------------------------------------------------
# A count reads the narrow index, which visits the table in row order
# ---------------------------------------------------------------------------


async def _build_mixed_uuid(db: aiosqlite.Connection, planner_statistics: str) -> None:
    """Random uuid4 ids, 90% OBSERVATION and 10% REFLECTION, one cycle."""
    await SqliteEngravaCore(db).ensure_schema()
    rng = random.Random(20260102)  # noqa: S311 - ids for a fixture, not a secret
    await db.executemany(
        """
        INSERT INTO thought
            (thought_id, thought_type, essence, content, priority, lifecycle_status, updated_cycle)
        VALUES (?, ?, 'e', 'c', 'P2', 'ACTIVE', 0)
        """,
        [
            (
                str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                "OBSERVATION" if rng.random() < 0.9 else "REFLECTION",
            )
            for _ in range(_UUID_THOUGHTS)
        ],
    )
    await db.commit()
    await _gather_statistics(db, planner_statistics)


@pytest.fixture
async def mixed_uuid_store(
    fresh_db: aiosqlite.Connection, templates: _Templates, planner_statistics: str
) -> SqliteEngravaCore:
    """A copy of the store of random uuid4 ids, 90% one type, one cycle."""
    return await _store_over_copy(
        fresh_db, templates, "mixed-uuid", planner_statistics, _build_mixed_uuid
    )


_TYPE_INDEXES = frozenset({"idx_thought_type", "idx_thought_type_id", "idx_thought_type_cycle_id"})


def _reads_a_type_index_without_table_lookups_in_id_order(plan: list[aiosqlite.Row]) -> bool:
    """Whether a count over a type reads the narrow index, or a composite one that covers it.

    A composite index holds the rows in id order, so reading it and then the table visits
    the table in random uuid order, several times slower than the narrow index. It is as
    fast, or faster, when it also holds every column the count needs: then the table is
    not read at all.
    """
    used = _indexes_used(plan)
    covering = any("USING COVERING INDEX" in str(row["detail"]) for row in plan)
    return used == {"idx_thought_type"} or (used <= _TYPE_INDEXES and covering)


@pytest.mark.parametrize("thought_type", ["OBSERVATION", "REFLECTION"])
@pytest.mark.parametrize("lifecycle_status", [None, "ACTIVE"])
async def test_a_type_filtered_count_never_reads_the_table_in_id_order(
    mixed_uuid_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
    thought_type: str,
    lifecycle_status: str | None,
) -> None:
    """``count_thoughts(thought_type=...)`` reads ``idx_thought_type`` or a covering composite.

    The composite type indexes hold the same thoughts but in id order, so a count that
    went through one and then read the table would visit its rows in random uuid order
    instead of row order. On a store of 100,000 thoughts that took about four times as
    long. A composite index that covers the count reads no table row at all.
    """
    plan = await _plan_of_the_statement_run_by(
        mixed_uuid_store,
        monkeypatch,
        mixed_uuid_store.count_thoughts(
            thought_type=thought_type, lifecycle_status=lifecycle_status
        ),
    )

    assert _reads_a_type_index_without_table_lookups_in_id_order(plan), plan


@pytest.mark.parametrize("thought_type", ["OBSERVATION", "REFLECTION"])
@pytest.mark.parametrize("lifecycle_status", [None, "ACTIVE"])
async def test_a_type_filtered_count_is_read_from_the_index_alone(
    mixed_uuid_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
    thought_type: str,
    lifecycle_status: str | None,
) -> None:
    """``count_thoughts(thought_type=...)`` is covered by a composite index.

    The count needs the type, the status and the expiry, and each composite index
    that ends with ``lifecycle_status`` and ``expires_at`` holds them, so no table
    row is read. On a store of 100,000 thoughts that took about a fifth of the time
    the narrow index and the table took.
    """
    plan = await _plan_of_the_statement_run_by(
        mixed_uuid_store,
        monkeypatch,
        mixed_uuid_store.count_thoughts(
            thought_type=thought_type, lifecycle_status=lifecycle_status
        ),
    )

    assert any("USING COVERING INDEX" in str(row["detail"]) for row in plan), plan
    assert _indexes_used(plan) <= _TYPE_INDEXES - {"idx_thought_type"}, plan


async def test_a_count_over_a_cycle_range_reads_the_narrow_cycle_index(
    mixed_uuid_store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A MindQL ``COUNT`` over ``updated_cycle`` reads the narrow index, not the composite one."""
    plan = await _plan_of_the_statement_run_by(
        mixed_uuid_store,
        monkeypatch,
        mixed_uuid_store.execute_mindql(parse("COUNT thoughts WHERE updated_cycle >= 0")),
    )

    assert _indexes_used(plan) == {"idx_thought_updated_cycle"}, plan


# ---------------------------------------------------------------------------
# The v21 -> v22 step adds three thought indexes
# ---------------------------------------------------------------------------

_HEAD_INDEX_COLUMNS = {
    "idx_thought_cycle_id": [
        "updated_cycle DESC",
        "thought_id DESC",
        "lifecycle_status",
        "expires_at",
    ],
    "idx_thought_type_cycle_id": [
        "thought_type",
        "updated_cycle DESC",
        "thought_id DESC",
        "lifecycle_status",
        "expires_at",
    ],
    "idx_thought_type_id": ["thought_type", "thought_id DESC", "lifecycle_status", "expires_at"],
}


async def _index_columns(db: aiosqlite.Connection, index: str) -> list[str]:
    """The key columns of ``index`` in order, each with ``DESC`` when declared descending."""
    cursor = await db.execute(f"PRAGMA index_xinfo({index})")
    return [
        f"{row['name']} DESC" if row["desc"] else str(row["name"])
        for row in await cursor.fetchall()
        if row["key"]
    ]


async def _v21_database(db: aiosqlite.Connection) -> SqliteEngravaCore:
    """A real-shape v21 database with three thoughts, and the store over it."""
    await _bootstrap_core_at_version(db, 21)
    await _seed_legacy_rows(db)
    return SqliteEngravaCore(db)


async def test_v21_database_has_the_two_narrow_indexes_and_not_the_three_composite_ones(
    fresh_db: aiosqlite.Connection,
) -> None:
    """Guard: the v21 fixture is the schema a 0.7.2 database has."""
    await _v21_database(fresh_db)

    assert await _user_version(fresh_db) == 21
    for index_name in _NEW_THOUGHT_INDEXES:
        assert await _index_exists(fresh_db, index_name), index_name
    for index_name in _HEAD_THOUGHT_INDEXES:
        assert not await _index_exists(fresh_db, index_name), index_name


async def test_ensure_schema_from_v21_adds_the_composite_thought_indexes(
    fresh_db: aiosqlite.Connection,
) -> None:
    """A 21 database gains the three composite indexes and keeps the two narrow ones."""
    store = await _v21_database(fresh_db)
    thoughts_before = await _row_count(fresh_db, "thought")

    await store.ensure_schema()

    assert await _user_version(fresh_db) == _HEAD_VERSION
    await _assert_hot_path_indexes_at_head(fresh_db)
    for index_name, columns in _HEAD_INDEX_COLUMNS.items():
        assert await _index_columns(fresh_db, index_name) == columns, index_name
    assert await _row_count(fresh_db, "thought") == thoughts_before == 2


async def test_migrate_v21_to_v22_is_idempotent(fresh_db: aiosqlite.Connection) -> None:
    """Running the step again changes nothing and raises nothing."""
    store = await _v21_database(fresh_db)

    await store._migrator._migrate_core_v21_to_v22()
    await store._migrator._migrate_core_v21_to_v22()

    await _assert_hot_path_indexes_at_head(fresh_db)
    for index_name, columns in _HEAD_INDEX_COLUMNS.items():
        assert await _index_columns(fresh_db, index_name) == columns, index_name


_LEGACY_THOUGHT_COLUMNS = {
    "thought_type": "thought_type TEXT NOT NULL",
    "updated_cycle": "updated_cycle INTEGER NOT NULL DEFAULT 0",
    "lifecycle_status": "lifecycle_status TEXT NOT NULL DEFAULT 'CREATED'",
    "expires_at": "expires_at TEXT",
}


@pytest.mark.parametrize(
    ("lacking", "expected"),
    [
        (("thought_type",), {"idx_thought_cycle_id"}),
        (("updated_cycle",), {"idx_thought_type_id", "idx_thought_type"}),
        (("lifecycle_status",), {"idx_thought_type"}),
        (("expires_at",), {"idx_thought_type"}),
        (("updated_cycle", "lifecycle_status", "expires_at"), {"idx_thought_type"}),
        (tuple(_LEGACY_THOUGHT_COLUMNS), set()),
        ((), {*_HEAD_THOUGHT_INDEXES, "idx_thought_type"}),
    ],
    ids=["no-type", "no-cycle", "no-status", "no-expiry", "type-only", "none-of-four", "all-four"],
)
async def test_migrate_v21_to_v22_tolerates_a_legacy_thought_table_without_an_indexed_column(
    fresh_db: aiosqlite.Connection,
    lacking: tuple[str, ...],
    expected: set[str],
) -> None:
    """A ``thought`` table that predates an indexed column skips only the indexes that need it.

    The guard step 14 gives its two indexes: an index is created when every column it
    names exists and never fabricated, and the postcondition asks for exactly the ones
    created, so the step completes instead of raising ``no such column``.
    """
    declarations = [
        "thought_id TEXT PRIMARY KEY",
        "essence TEXT NOT NULL",
        "content TEXT NOT NULL",
        "priority TEXT NOT NULL",
        *(sql for column, sql in _LEGACY_THOUGHT_COLUMNS.items() if column not in lacking),
    ]
    await fresh_db.executescript(
        f"CREATE TABLE thought ({', '.join(declarations)}); PRAGMA user_version = 21;"
    )
    await fresh_db.commit()
    store = SqliteEngravaCore(fresh_db)
    ours = {*_HEAD_THOUGHT_INDEXES, "idx_thought_type"}

    await store._migrator._migrate_core_v21_to_v22()  # must not raise

    assert ours & await _index_names(fresh_db, "thought") == expected
    for index_name in expected - {"idx_thought_type"}:
        assert await _index_columns(fresh_db, index_name) == _HEAD_INDEX_COLUMNS[index_name]

    await store._migrator._migrate_core_v21_to_v22()  # again: nothing more, nothing raised
    assert ours & await _index_names(fresh_db, "thought") == expected


async def test_a_v21_step_that_fails_adds_no_index_and_keeps_the_version(
    fresh_db: aiosqlite.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The new indexes and the stamp are one transaction: a failure undoes them all."""
    store = await _v21_database(fresh_db)

    async def refuse(_target_version: int) -> None:
        msg = "the edge check failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(store._migrator, "_require_edge_type_unrestricted", refuse)
    with pytest.raises(RuntimeError, match="the edge check failed"):
        await store.ensure_schema()

    assert await _user_version(fresh_db) == 21
    for index_name in _NEW_THOUGHT_INDEXES:
        assert await _index_exists(fresh_db, index_name), index_name
    for index_name in _HEAD_THOUGHT_INDEXES:
        assert not await _index_exists(fresh_db, index_name), index_name

    monkeypatch.undo()
    await store.ensure_schema()

    assert await _user_version(fresh_db) == _HEAD_VERSION
    await _assert_hot_path_indexes_at_head(fresh_db)


async def _build_migrated(db: aiosqlite.Connection, planner_statistics: str) -> None:
    """A v21 database of 5000 random-uuid thoughts (90% one type, cycles 0 to 6), migrated."""
    store = await _v21_database(db)
    rng = random.Random(20260103)  # noqa: S311 - ids for a fixture, not a secret
    await db.executemany(
        """
        INSERT INTO thought
            (thought_id, thought_type, essence, content, priority, updated_cycle)
        VALUES (?, ?, 'e', 'c', 'P2', ?)
        """,
        [
            (
                str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                "OBSERVATION" if rng.random() < 0.9 else "REFLECTION",
                i % 7,
            )
            for i in range(5000)
        ],
    )
    await db.commit()
    await store.ensure_schema()
    await _gather_statistics(db, planner_statistics)


async def _migrated_store(
    fresh_db: aiosqlite.Connection, templates: _Templates, planner_statistics: str
) -> SqliteEngravaCore:
    """A copy of the migrated v21 database of 5000 thoughts."""
    return await _store_over_copy(
        fresh_db, templates, "migrated", planner_statistics, _build_migrated
    )


@pytest.mark.parametrize(
    ("case", "index"),
    [
        pytest.param(_listing(), "idx_thought_cycle_id", id="list"),
        pytest.param(
            _listing(thought_type="REFLECTION"), "idx_thought_type_cycle_id", id="list-type"
        ),
        pytest.param(
            _find(_FIND_TYPE.format(t="REFLECTION")), "idx_thought_type_id", id="find-type"
        ),
        pytest.param(
            _find(_FIND_TYPE_CYCLE_ASC.format(t="OBSERVATION")),
            "idx_thought_type_cycle_id",
            id="find-type-by-cycle-ascending",
        ),
        pytest.param(_find(_FIND_CYCLE_ASC), "idx_thought_cycle_id", id="find-by-cycle-ascending"),
        pytest.param(
            ("count", {"thought_type": "OBSERVATION"}), _TYPE_INDEXES, id="count-common-type"
        ),
        pytest.param(
            ("count", {"thought_type": "REFLECTION", "lifecycle_status": "CREATED"}),
            _TYPE_INDEXES,
            id="count-rare-type-with-a-status",
        ),
        pytest.param(
            ("exists", {"source": "dreaming:none", "thought_type_value": "REFLECTION"}),
            "idx_thought_type",
            id="source-within-a-type",
        ),
    ],
)
async def test_a_database_migrated_from_v21_plans_like_a_fresh_one(
    fresh_db: aiosqlite.Connection,
    monkeypatch: pytest.MonkeyPatch,
    templates: _Templates,
    planner_statistics: str,
    *,
    case: tuple[str, dict[str, object] | str],
    index: str | frozenset[str],
) -> None:
    """The indexes the 22 step adds serve the same orders as those a fresh database has.

    The 22 step creates the composite indexes and then creates ``idx_thought_type``
    again, so it is the newest, as in a fresh database, which is where SQLite looks
    first when two indexes cost the same. The narrow index visits the table in row order
    and is several times faster for the scan of a source within a type. A composite
    index that covers a count may serve it instead.
    """
    store = await _migrated_store(fresh_db, templates, planner_statistics)
    kind, argument = case
    call = (
        store.list_thoughts(**argument)  # type: ignore[arg-type]  # the keywords are the case
        if kind == "list"
        else store.count_thoughts(**argument)  # type: ignore[arg-type]  # the keywords are the case
        if kind == "count"
        else store.thought_exists_by_source(**argument)  # type: ignore[arg-type]  # the keywords are the case
        if kind == "exists"
        else store.execute_mindql(parse(str(argument)))
    )

    plan = await _plan_of_the_statement_run_by(store, monkeypatch, call)

    expected = {index} if isinstance(index, str) else set(index)
    assert _indexes_used(plan) & expected, plan
    assert _sorts(plan) == [], plan


# ---------------------------------------------------------------------------
# A store of random-uuid thoughts that share a type, a priority and a cycle
# ---------------------------------------------------------------------------

#: Thoughts in the store below. The step counts in the comments are for this many.
_UUID_THOUGHTS = 20000

#: Most steps a sort over an unindexed column may take on those thoughts.
#:
#: Counted with a progress handler on SQLite 3.46.1 and 3.53.1: the order reads the
#: ids of the type's index in the direction of the tiebreak and takes about 181,000
#: steps (a table scan takes about 185,000); read in the opposite direction, every id
#: displaces an entry of the top 20 and it takes about 840,000. The ceiling is under
#: twice the first and well under the second.
_SORT_STEP_CEILING = 300_000

#: Most steps a page read in index order may take; a page takes about 750.
_PAGE_STEP_CEILING = 5_000


async def _build_uuid(db: aiosqlite.Connection, planner_statistics: str) -> None:
    """Random uuid4 ids (from a fixed seed), one type, one priority, one cycle."""
    await SqliteEngravaCore(db).ensure_schema()
    rng = random.Random(20260101)  # noqa: S311 - ids for a fixture, not a secret
    await db.executemany(
        """
        INSERT INTO thought
            (thought_id, thought_type, essence, content, priority, updated_cycle)
        VALUES (?, 'OBSERVATION', 'e', 'c', 'P2', 0)
        """,
        [(str(uuid.UUID(int=rng.getrandbits(128), version=4)),) for _ in range(_UUID_THOUGHTS)],
    )
    await db.commit()
    await _gather_statistics(db, planner_statistics)


@pytest.fixture
async def uuid_store(
    fresh_db: aiosqlite.Connection, templates: _Templates, planner_statistics: str
) -> SqliteEngravaCore:
    """A copy of the store of random uuid4 ids, one type, one priority, one cycle."""
    return await _store_over_copy(fresh_db, templates, "uuid", planner_statistics, _build_uuid)


async def _plan_and_steps(
    store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, text: str
) -> tuple[list[aiosqlite.Row], int]:
    """The plan of the statement a ``FIND`` runs, and the VM steps one run of it takes."""
    await store.execute_mindql(parse(text))  # warm the reads that are not the statement's own
    plan = await _plan_of_the_statement_run_by(
        store, monkeypatch, store.execute_mindql(parse(text))
    )
    counted = [0]

    def tick() -> int:
        counted[0] += 1
        return 0

    db = store._db
    await db.set_progress_handler(tick, 1)
    try:
        await store.execute_mindql(parse(text))
    finally:
        await db.set_progress_handler(None, 1)
    return plan, counted[0]


@pytest.mark.parametrize("direction", ["ASC", "DESC"])
async def test_a_type_filtered_sort_on_an_unindexed_column_reads_ids_the_way_its_tiebreak_wants(
    uuid_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
    planner_statistics: str,
    direction: str,
) -> None:
    """``ORDER BY priority`` over a type most thoughts share is not slower than a table scan.

    The statement ends ``thought_id DESC``. On an analysed store the type index is
    declared descending on the id, so reading it forward hands the sort ids in that
    direction and almost none displaces an entry of its top 20. Declared ascending, the
    same search costs four to five times as many steps. A store that was never analysed
    reads the narrow type index instead, as 0.7.2 did, which hands the sort the rows in
    the order they were inserted: random ids here, and as cheap.
    """
    plan, steps = await _plan_and_steps(
        uuid_store,
        monkeypatch,
        f"FIND thoughts WHERE thought_type = 'OBSERVATION' ORDER BY priority {direction} LIMIT 20",
    )

    allowed = {"idx_thought_type_id"}
    if planner_statistics != "analysed":
        allowed.add("idx_thought_type")
    assert _indexes_used(plan) <= allowed, plan
    assert steps < _SORT_STEP_CEILING, steps


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "FIND thoughts WHERE thought_type = 'OBSERVATION' ORDER BY updated_cycle ASC LIMIT 20",
            id="type-filtered",
        ),
        pytest.param("FIND thoughts ORDER BY updated_cycle ASC LIMIT 20", id="unfiltered"),
    ],
)
async def test_an_ascending_cycle_find_over_tied_cycles_is_read_in_index_order(
    uuid_store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """``ORDER BY updated_cycle ASC`` ends ``thought_id ASC`` and is a backward index scan.

    Every thought is in one cycle, so a sort would read all of them to cut a page:
    about 900,000 steps. Read backward, the index holds the whole order.
    """
    plan, steps = await _plan_and_steps(uuid_store, monkeypatch, text)

    assert _sorts(plan) == [], plan
    assert steps < _PAGE_STEP_CEILING, steps


async def test_a_cycle_range_sorted_on_another_column_reads_the_narrow_cycle_index(
    fresh_db: aiosqlite.Connection,
    monkeypatch: pytest.MonkeyPatch,
    templates: _Templates,
    planner_statistics: str,
) -> None:
    """After a migration, a cycle range sorted on ``priority`` reads ``idx_thought_updated_cycle``.

    It sorts either way, and the narrow index costs less than the composite one for it,
    so the range is read in row order rather than in id order.
    """
    store = await _migrated_store(fresh_db, templates, planner_statistics)

    plan = await _plan_of_the_statement_run_by(
        store,
        monkeypatch,
        store.execute_mindql(
            parse("FIND thoughts WHERE updated_cycle >= 5 ORDER BY priority ASC LIMIT 20")
        ),
    )

    assert _indexes_used(plan) == {"idx_thought_updated_cycle"}, plan


# ---------------------------------------------------------------------------
# A selective filter on a column the composite indexes carry costs no table lookup
# ---------------------------------------------------------------------------

#: Thoughts in the stores below, each with 500 bytes of content so the table is far
#: larger than SQLite's page cache, as a store of real thoughts is.
_WIDE_THOUGHTS = 40_000


async def _build_wide(
    db: aiosqlite.Connection,
    planner_statistics: str,
    *,
    status_of: Callable[[int], str] = lambda _i: "ACTIVE",
    expiry_of: Callable[[int], str | None] = lambda _i: None,
) -> None:
    """Random-uuid thoughts, 90% OBSERVATION, cycles 0 to 6, with the status and expiry given."""
    await SqliteEngravaCore(db).ensure_schema()
    rng = random.Random(20260104)  # noqa: S311 - ids for a fixture, not a secret
    content = "x" * 500
    await db.executemany(
        """
        INSERT INTO thought
            (thought_id, thought_type, essence, content, priority, lifecycle_status,
             updated_cycle, expires_at)
        VALUES (?, ?, 'e', ?, 'P2', ?, ?, ?)
        """,
        [
            (
                str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                "OBSERVATION" if rng.random() < 0.9 else "REFLECTION",
                content,
                status_of(i),
                i % 7,
                expiry_of(i),
            )
            for i in range(_WIDE_THOUGHTS)
        ],
    )
    await db.commit()
    await _gather_statistics(db, planner_statistics)


async def _build_archived(db: aiosqlite.Connection, planner_statistics: str) -> None:
    await _build_wide(
        db,
        planner_statistics,
        status_of=lambda i: "ARCHIVED" if i % 10_000 == 17 else "ACTIVE",
    )


async def _build_expired(db: aiosqlite.Connection, planner_statistics: str) -> None:
    await _build_wide(
        db,
        planner_statistics,
        expiry_of=lambda i: None if i % 2000 == 5 else "2020-01-01T00:00:00+00:00",
    )


@pytest.fixture
async def archived_store(
    fresh_db: aiosqlite.Connection, templates: _Templates, planner_statistics: str
) -> SqliteEngravaCore:
    """A copy of the store of four ARCHIVED thoughts among 40000 ACTIVE ones: a selective status."""
    return await _store_over_copy(
        fresh_db, templates, "archived", planner_statistics, _build_archived
    )


@pytest.fixture
async def expired_store(
    fresh_db: aiosqlite.Connection, templates: _Templates, planner_statistics: str
) -> SqliteEngravaCore:
    """A copy of the store of twenty live thoughts among 40000, the rest expired."""
    return await _store_over_copy(
        fresh_db, templates, "expired", planner_statistics, _build_expired
    )


#: How many times each plan is measured, once per round, alternating which goes first.
_TIMING_ROUNDS = 9


async def _read_to_the_end(db: aiosqlite.Connection, sql: str, params: tuple[object, ...]) -> None:
    """Run ``sql`` and fetch every row."""
    cursor = await db.execute(sql, params)
    await cursor.fetchall()


async def _cpu_milliseconds(
    db: aiosqlite.Connection, sql: str, params: tuple[object, ...]
) -> float:
    """The CPU time one run of ``sql`` takes, in milliseconds.

    ``time.process_time`` counts this process's CPU time, the worker thread aiosqlite runs
    each query on included. A process that waits for a CPU accrues none, so time the host
    spends running something else is not in it.
    """
    started = time.process_time()
    await _read_to_the_end(db, sql, params)
    return (time.process_time() - started) * 1000


async def _best_cpu_milliseconds(
    db: aiosqlite.Connection, new_sql: str, old_sql: str, params: tuple[object, ...]
) -> tuple[float, float]:
    """The least CPU time of ``new_sql`` and of ``old_sql``, in milliseconds.

    One run of each warms the page cache. Then each round measures both statements, and the
    order swaps every round, so a drift in speed falls on both. CPU time still moves a
    little (shared cores and caches, the event loop, tracing under coverage, garbage
    collection), and the least of the rounds is the one that moved least.
    """
    await _read_to_the_end(db, new_sql, params)
    await _read_to_the_end(db, old_sql, params)
    new_times: list[float] = []
    old_times: list[float] = []
    for round_number in range(_TIMING_ROUNDS):
        measured = [(new_sql, new_times), (old_sql, old_times)]
        if round_number % 2:
            measured.reverse()
        for sql, times in measured:
            times.append(await _cpu_milliseconds(db, sql, params))
    return min(new_times), min(old_times)


async def _against_the_old_plan(
    store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, call: Awaitable[object], hint: str
) -> tuple[list[aiosqlite.Row], float, float]:
    """The plan of the statement ``call`` runs, and its CPU time and the old plan's, in ms.

    The old plan is the same statement forced onto the index 0.7.2 would have read
    (``hint`` is ``INDEXED BY idx_thought_type`` or ``NOT INDEXED``), in the same database.
    Each time is the least of several alternating runs, see :func:`_best_cpu_milliseconds`.
    """
    sql, params = await _statement_run_by(store, monkeypatch, call)
    plan = await _explain(store._db, sql, params)
    old_sql = sql.replace("FROM thought", f"FROM thought {hint}", 1)
    assert old_sql != sql
    new, old = await _best_cpu_milliseconds(store._db, sql, old_sql, params)
    return plan, new, old


@pytest.mark.parametrize(
    ("case", "index", "hint", "ratio"),
    [
        pytest.param(
            _listing(thought_type="OBSERVATION", lifecycle_status="ARCHIVED"),
            "idx_thought_type_cycle_id",
            "INDEXED BY idx_thought_type",
            1.0,
            id="list-type-and-status",
        ),
        pytest.param(
            _listing(lifecycle_status="ARCHIVED"),
            "idx_thought_cycle_id",
            "NOT INDEXED",
            1.0,
            id="list-status",
        ),
        pytest.param(
            _find(
                "FIND thoughts WHERE thought_type = 'OBSERVATION' "
                "AND lifecycle_status = 'ARCHIVED' LIMIT 20"
            ),
            "idx_thought_type_id",
            "INDEXED BY idx_thought_type",
            1.0,
            id="find-type-and-status",
        ),
        pytest.param(
            _find("FIND thoughts WHERE lifecycle_status = 'ARCHIVED' LIMIT 20"),
            "sqlite_autoindex_thought_1",
            "INDEXED BY sqlite_autoindex_thought_1",
            1.5,
            id="find-status",
        ),
    ],
)
async def test_a_selective_status_is_rejected_on_the_index_not_in_the_table(
    archived_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
    *,
    case: tuple[str, dict[str, object] | str],
    index: str,
    hint: str,
    ratio: float,
) -> None:
    """A page of a rare status is no slower than the plan 0.7.2 chose.

    Four of 40000 thoughts are ARCHIVED. The composite indexes end with
    ``lifecycle_status``, so the walk down the order rejects a row on the index entry.
    Without that column every row it passed cost a lookup in the table in random uuid
    order, and the page took two to four times as long as 0.7.2's read of the narrow
    index in row order. The plan names no table lookup either way; the time does.
    """
    kind, argument = case
    call = (
        archived_store.list_thoughts(**argument)  # type: ignore[arg-type]  # the keywords are the case
        if kind == "list"
        else archived_store.execute_mindql(parse(str(argument)))
    )

    plan, new, old = await _against_the_old_plan(archived_store, monkeypatch, call, hint)

    assert index in _indexes_used(plan), plan
    assert new <= old * ratio, f"{new:.2f} ms against {old:.2f} ms of CPU time for the old plan"


@pytest.mark.parametrize(
    ("case", "index", "hint"),
    [
        pytest.param(
            _listing(), "idx_thought_cycle_id", "INDEXED BY idx_thought_updated_cycle", id="list"
        ),
        pytest.param(
            _listing(thought_type="OBSERVATION"),
            "idx_thought_type_cycle_id",
            "INDEXED BY idx_thought_type",
            id="list-type",
        ),
    ],
)
async def test_an_expired_row_is_rejected_on_the_index_not_in_the_table(
    expired_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, dict[str, object]],
    index: str,
    hint: str,
) -> None:
    """A default listing of a store that is almost all expired is no slower than 0.7.2's.

    Every listing applies the expiry predicate. Twenty of 40000 thoughts are live, so
    the walk down the order passes thousands of expired rows. The composite indexes
    end with ``expires_at``, so each is rejected on its index entry and costs no
    lookup in the table.
    """
    _kind, argument = case
    call = expired_store.list_thoughts(**argument)  # type: ignore[arg-type]  # the keywords are the case

    plan, new, old = await _against_the_old_plan(expired_store, monkeypatch, call, hint)

    assert index in _indexes_used(plan), plan
    assert new <= old, f"{new:.2f} ms against {old:.2f} ms of CPU time for the old plan"


@pytest.mark.parametrize("lifecycle_status", [None, "ARCHIVED"])
async def test_a_type_filtered_count_is_no_slower_than_the_old_plan(
    archived_store: SqliteEngravaCore,
    monkeypatch: pytest.MonkeyPatch,
    lifecycle_status: str | None,
) -> None:
    """``count_thoughts(thought_type=...)`` reads a type index no slower than 0.7.2 did."""
    plan, new, old = await _against_the_old_plan(
        archived_store,
        monkeypatch,
        archived_store.count_thoughts(
            thought_type="OBSERVATION", lifecycle_status=lifecycle_status
        ),
        "INDEXED BY idx_thought_type",
    )

    assert _reads_a_type_index_without_table_lookups_in_id_order(plan), plan
    assert new <= old * 1.25, f"{new:.2f} ms against {old:.2f} ms of CPU time for the old plan"
