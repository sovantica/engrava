"""Integration tests for from_config() and async context manager."""

from __future__ import annotations

import datetime
import importlib.util
import types
from typing import TYPE_CHECKING

import aiosqlite

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
import pytest

from engrava import DefaultEngravaHooks, DeriveContext, DerivedRecord, DerivedRecordError
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite import engrava_core as _core_module
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

# ------------------------------------------------------------------
# from_config integration
# ------------------------------------------------------------------


class TestFromConfig:
    async def test_from_config_creates_store(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            f"database:\n  path: {db_path}\n",
            encoding="utf-8",
        )

        store = await SqliteEngravaCore.from_config(cfg_file)
        try:
            thought = ThoughtRecord(
                thought_id="t1",
                thought_type=ThoughtType.TASK,
                essence="test from_config",
                content="integration test content",
                priority=Priority.P2,
                lifecycle_status=LifecycleStatus.CREATED,
                created_cycle=0,
                updated_cycle=0,
                source="test",
            )
            created = await store.create_thought(thought)
            assert created.thought_id == "t1"

            fetched = await store.get_thought("t1")
            assert fetched is not None
            assert fetched.essence == "test from_config"

            # FTS should be available
            fts_results = await store.search_fts("from_config")
            assert len(fts_results) >= 1
        finally:
            await store.close()

    async def test_from_config_async_context_manager(self, tmp_path: Path) -> None:
        db_path = tmp_path / "ctx.db"
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            f"database:\n  path: {db_path}\n",
            encoding="utf-8",
        )

        async with await SqliteEngravaCore.from_config(cfg_file) as store:
            thought = ThoughtRecord(
                thought_id="t2",
                thought_type=ThoughtType.OBSERVATION,
                essence="ctx manager test",
                content="async with works",
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.CREATED,
                created_cycle=0,
                updated_cycle=0,
                source="test",
            )
            await store.create_thought(thought)
            assert await store.get_thought("t2") is not None

        # Connection should be closed after __aexit__
        assert store._owns_connection is True

    async def test_from_config_wal_mode(self, tmp_path: Path) -> None:
        db_path = tmp_path / "wal.db"
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            f"database:\n  path: {db_path}\n  wal_mode: true\n",
            encoding="utf-8",
        )

        async with await SqliteEngravaCore.from_config(cfg_file) as store:
            cursor = await store._db.execute("PRAGMA journal_mode")
            row = await cursor.fetchone()
            assert row[0] == "wal"

    async def test_from_config_no_wal(self, tmp_path: Path) -> None:
        db_path = tmp_path / "nowal.db"
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            f"database:\n  path: {db_path}\n  wal_mode: false\n",
            encoding="utf-8",
        )

        async with await SqliteEngravaCore.from_config(cfg_file) as store:
            # Default for new dbs is 'delete' when WAL not explicitly set
            cursor = await store._db.execute("PRAGMA journal_mode")
            row = await cursor.fetchone()
            assert row[0] != "wal"

    async def test_from_config_hooks_class(self, tmp_path: Path) -> None:
        db_path = tmp_path / "hooks.db"
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            f"database:\n  path: {db_path}\n"
            f"hooks:\n  class: engrava.domain.protocols.hooks.DefaultEngravaHooks\n",
            encoding="utf-8",
        )

        async with await SqliteEngravaCore.from_config(cfg_file) as store:
            from engrava.domain.protocols.hooks import DefaultEngravaHooks

            assert isinstance(store._hooks, DefaultEngravaHooks)

    async def test_from_config_invalid_config_raises(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "bad.yaml"
        cfg_file.write_text("not_database: true\n", encoding="utf-8")

        from engrava.config import ConfigError

        with pytest.raises(ConfigError):
            await SqliteEngravaCore.from_config(cfg_file)

    async def test_from_config_numpy_backend_default(self, tmp_path: Path) -> None:
        db_path = tmp_path / "numpy.db"
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            f"database:\n  path: {db_path}\n",
            encoding="utf-8",
        )

        async with await SqliteEngravaCore.from_config(cfg_file) as store:
            assert store._vector_backend is None  # numpy fallback

    async def test_from_config_sqlite_vec_backend(self, tmp_path: Path) -> None:
        """from_config with sqlite-vec constructs without crashing.

        Construction must never raise regardless of whether the optional
        ``sqlite-vec`` package is installed.  The configured backend then
        reflects availability: a live ``SqliteVecSearchBackend`` when the
        package imports, or ``None`` (numpy fallback) when it does not.
        """
        from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend

        sqlite_vec_available = importlib.util.find_spec("sqlite_vec") is not None

        db_path = tmp_path / "vec_backend.db"
        cfg_file = tmp_path / "engrava.yaml"
        cfg_file.write_text(
            f"database:\n  path: {db_path}\nextensions:\n  vector:\n    backend: sqlite-vec\n",
            encoding="utf-8",
        )

        # No crash on construction is the primary regression assertion.
        async with await SqliteEngravaCore.from_config(cfg_file) as store:
            if sqlite_vec_available:
                assert isinstance(store._vector_backend, SqliteVecSearchBackend)
            else:
                assert store._vector_backend is None


# ------------------------------------------------------------------
# A section of the YAML changes what the opened store does
# ------------------------------------------------------------------


class _TwoChildProducer(DefaultEngravaHooks):
    """A hooks class a YAML names by dotted path: derives two children of every stored thought."""

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        return [
            DerivedRecord(
                content=f"{thought.content} child {n}",
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
            )
            for n in (1, 2)
        ]


def _plain_thought(thought_id: str, *, expires_at: str | None = None) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        expires_at=expires_at,
    )


def _an_hour_ago() -> str:
    return (datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=1)).isoformat()


_FROZEN_NOW = datetime.datetime(2030, 6, 1, 12, 0, 0, 500_000, tzinfo=datetime.UTC)


class _FrozenClock(datetime.datetime):
    """``datetime.datetime`` whose ``now`` is the frozen instant."""

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
        return _FROZEN_NOW if tz is None else _FROZEN_NOW.astimezone(tz)


def _freeze_the_stamping_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Freeze the clock the store reads when it stamps a new thought (the core module's)."""
    shim = types.SimpleNamespace(
        **{name: getattr(datetime, name) for name in dir(datetime) if not name.startswith("__")}
    )
    shim.datetime = _FrozenClock
    monkeypatch.setattr(_core_module, "datetime", shim)


async def _open_yaml(tmp_path: Path, sections: str) -> SqliteEngravaCore:
    """Open a store from a YAML file holding the database path and *sections*."""
    cfg_file = tmp_path / "engrava.yaml"
    cfg_file.write_text(f"database:\n  path: {tmp_path / 'y.db'}\n{sections}", encoding="utf-8")
    return await SqliteEngravaCore.from_config(cfg_file)


class TestAYamlSectionDrivesWhatTheOpenedStoreDoes:
    async def test_journal_enabled_records_the_write_and_its_absence_records_nothing(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "on").mkdir()
        (tmp_path / "off").mkdir()
        async with await _open_yaml(tmp_path / "on", "journal:\n  enabled: true\n") as on:
            await on.create_thought(_plain_thought("j1"))
            assert (await on.verify_journal()).entries_checked > 0
        async with await _open_yaml(tmp_path / "off", "") as off:
            await off.create_thought(_plain_thought("j1"))
            assert (await off.verify_journal()).entries_checked == 0

    async def test_default_ttl_seconds_stamps_an_expiry_on_a_new_thought(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with await _open_yaml(tmp_path, "ttl:\n  default_ttl_seconds: 3600\n") as store:
            _freeze_the_stamping_clock(monkeypatch)

            created = await store.create_thought(_plain_thought("ttl1"))

            assert created.expires_at is not None
            assert datetime.datetime.fromisoformat(created.expires_at) == (
                _FROZEN_NOW + datetime.timedelta(seconds=3600)
            )

    @pytest.mark.parametrize(("strategy", "survives"), [("archive", True), ("delete", False)])
    async def test_ttl_strategy_decides_whether_an_expired_thought_is_archived_or_deleted(
        self, tmp_path: Path, strategy: str, survives: bool
    ) -> None:
        async with await _open_yaml(tmp_path, f"ttl:\n  strategy: {strategy}\n") as store:
            await store.create_thought(_plain_thought("exp", expires_at=_an_hour_ago()))
            result = await store.cleanup_expired()
            assert result.expired_count == 1
            kept = await store.get_thought("exp")
            assert (kept is not None) is survives
            if kept is not None:
                assert kept.lifecycle_status == LifecycleStatus.ARCHIVED

    async def test_check_every_n_operations_runs_the_cleanup_on_that_cadence(
        self, tmp_path: Path
    ) -> None:
        # The expired row is already in the file when the configured store opens, so none of that
        # store's writes excludes it: only the cadence decides which write sweeps it.
        async with await _open_yaml(tmp_path, "") as seed:
            await seed.create_thought(_plain_thought("exp", expires_at=_an_hour_ago()))
        async with await _open_yaml(tmp_path, "ttl:\n  check_every_n_operations: 2\n") as store:
            await store.create_thought(_plain_thought("first"))
            after_first = await store.get_thought("exp")
            assert after_first is not None
            assert after_first.lifecycle_status == LifecycleStatus.ACTIVE

            await store.create_thought(_plain_thought("second"))
            after_second = await store.get_thought("exp")
            assert after_second is not None
            assert after_second.lifecycle_status == LifecycleStatus.ARCHIVED

    async def test_metrics_section_sets_the_enabled_flag_and_the_window(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "off").mkdir()
        async with await _open_yaml(tmp_path / "off", "metrics:\n  enabled: false\n") as off:
            assert (await off.metrics()).measured is False
        async with await _open_yaml(tmp_path, "metrics:\n  window_size: 2\n") as store:
            await store.create_thought(_plain_thought("m1"))
            for _ in range(3):
                await store.search_fts("essence")
            snapshot = await store.metrics()
            assert snapshot.measured is True
            assert snapshot.search_latency.sample_count == 2

    @pytest.mark.parametrize(
        ("section", "children", "raises"),
        [
            ("", 0, False),
            ("derive:\n  enabled: true\n  max_derived_per_source: 2\n", 2, False),
            ("derive:\n  enabled: true\n  max_derived_per_source: 1\n", 0, False),
            ("derive:\n  enabled: true\n  max_derived_per_source: 1\n  on_error: raise\n", 0, True),
        ],
        ids=["absent", "enabled-cap-2", "enabled-cap-1-log", "enabled-cap-1-raise"],
    )
    async def test_derive_section_gates_the_derived_records(
        self, tmp_path: Path, section: str, children: int, raises: bool
    ) -> None:
        hooks = "hooks:\n  class: tests.test_from_config_integration._TwoChildProducer\n"
        async with await _open_yaml(tmp_path, hooks + section) as store:
            if raises:
                with pytest.raises(DerivedRecordError):
                    await store.create_thought(_plain_thought("src"))
            else:
                await store.create_thought(_plain_thought("src"))
            assert await store.count_thoughts() == 1 + children


# ------------------------------------------------------------------
# Manual constructor backward compatibility
# ------------------------------------------------------------------


class TestManualConstructorCompat:
    async def test_manual_constructor_no_owns_connection(self) -> None:
        db = await aiosqlite.connect(":memory:")
        db.row_factory = aiosqlite.Row
        try:
            store = SqliteEngravaCore(db)
            assert store._owns_connection is False
            await store.close()  # Should be no-op
            # DB should still be usable
            await store.ensure_schema()
            thought = ThoughtRecord(
                thought_id="t-manual",
                thought_type=ThoughtType.TASK,
                essence="manual ctor",
                content="still works",
                priority=Priority.P2,
                lifecycle_status=LifecycleStatus.CREATED,
                created_cycle=0,
                updated_cycle=0,
                source="test",
            )
            await store.create_thought(thought)
            assert await store.get_thought("t-manual") is not None
        finally:
            await db.close()

    async def test_search_similar_delegates_to_numpy(self) -> None:
        """Without vector backend, search_similar uses numpy."""
        db = await aiosqlite.connect(":memory:")
        db.row_factory = aiosqlite.Row
        try:
            store = SqliteEngravaCore(db)
            await store.ensure_schema()
            # No embeddings → empty result
            results = await store.search_similar([0.1, 0.2, 0.3], top_k=5)
            assert results == []
        finally:
            await db.close()
