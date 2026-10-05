"""Call-order gate for ``SqliteEngravaCore.ensure_schema`` after the D1-1 split.

``ensure_schema``'s body is now a single delegating call into
``CoreSchemaMigrator.ensure_core``, followed by its unchanged tail:
re-enabling foreign-key enforcement, probing for ``thought_fts``, then
applying any pending extension migrations. The migrator must run first --
foreign-key enforcement and the FTS probe both assume the core schema
already exists -- so this proves the order mechanically rather than by
reading the source once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite

from engrava import SqliteEngravaCore
from engrava.domain.manifest import ExtensionManifest
from engrava.domain.protocols.hooks import DefaultEngravaHooks
from engrava.infrastructure.sqlite.core.migrator import CoreSchemaMigrator
from engrava.infrastructure.sqlite.extension_migrations import ExtensionMigrationRunner

if TYPE_CHECKING:
    import pytest


async def test_ensure_schema_runs_the_migrator_before_foreign_keys_fts_probe_and_manifests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The migrator runs first, then ``PRAGMA foreign_keys=ON``, the FTS probe, the manifests."""
    calls: list[str] = []

    real_ensure_core = CoreSchemaMigrator.ensure_core

    async def _tracked_ensure_core(self: CoreSchemaMigrator) -> None:
        calls.append("ensure_core")
        await real_ensure_core(self)

    real_probe_fts = SqliteEngravaCore._probe_fts

    async def _tracked_probe_fts(self: SqliteEngravaCore) -> None:
        calls.append("probe_fts")
        await real_probe_fts(self)

    real_apply_pending = ExtensionMigrationRunner.apply_pending

    async def _tracked_apply_pending(
        self: ExtensionMigrationRunner, manifest: ExtensionManifest, db: aiosqlite.Connection
    ) -> None:
        calls.append("manifests")
        await real_apply_pending(self, manifest, db)

    monkeypatch.setattr(CoreSchemaMigrator, "ensure_core", _tracked_ensure_core)
    monkeypatch.setattr(ExtensionMigrationRunner, "apply_pending", _tracked_apply_pending)
    monkeypatch.setattr(SqliteEngravaCore, "_probe_fts", _tracked_probe_fts)

    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    real_execute = conn.execute

    async def _tracked_execute(sql: str, *args: object, **kwargs: object) -> object:
        if sql == "PRAGMA foreign_keys=ON":
            calls.append("foreign_keys_on")
        return await real_execute(sql, *args, **kwargs)

    monkeypatch.setattr(conn, "execute", _tracked_execute)

    try:
        manifest = ExtensionManifest(
            name="call-order-probe", version="1.0.0", hooks_class=DefaultEngravaHooks
        )
        store = SqliteEngravaCore(conn, manifests=[manifest])
        await store.ensure_schema()
    finally:
        await conn.close()

    assert calls == ["ensure_core", "foreign_keys_on", "probe_fts", "manifests"], (
        "ensure_schema must run the migrator, then re-enable foreign keys, "
        "then probe for thought_fts, then apply extension manifests -- in that order"
    )


async def test_embedding_model_lock_reaches_the_migrator_without_ensure_schema() -> None:
    """The facade's one outside call into the migrator still creates ``_metadata``.

    ``_ensure_embedding_model_lock`` runs the v4 -> v5 step itself, so a store
    used before ``ensure_schema`` can still lock its embedding model. Without
    that delegation the lock fails with "no such table: _metadata".
    """
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    try:
        store = SqliteEngravaCore(conn)
        await store._ensure_embedding_model_lock("model-a", 3)
        cursor = await conn.execute(
            "SELECT value FROM _metadata WHERE key = 'embedding_model_name'"
        )
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == "model-a"
    finally:
        await conn.close()
